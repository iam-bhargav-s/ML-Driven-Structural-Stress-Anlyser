"""
(Original version: uniform load stages, reads results.json. The traffic version is build_bridges.py.)
Step 4 - Blender: build and animate the Pratt vs Howe bridges from results.json.

HOW TO RUN (Blender 4.x / 5.x):
  1. Open Blender and start a NEW file (File > New > General).
     This script deletes everything in the current scene.
  2. Go to the "Scripting" tab, click "Open", choose this file (build_bridges.py).
  3. Click "Run Script" (the play button). Then press Space in the 3D view to play.

What it builds:
  * two 20 m steel truss bridges side by side (Pratt in front, Howe behind),
    built from the exact joint coordinates in results.json
  * every bar is coloured by its ML-predicted stress (blue -> green/yellow ->
    orange -> glowing red) and the bridges sag by the ML-predicted displacement
  * 4 load stages: unloaded -> half design load -> design load -> overload
  * an on-screen panel with the load, peak stress, utilisation and status
"""
import json
import math
import os

import bpy
import bmesh
from mathutils import Vector

DECK_WIDTH = 3.0          # m, distance between the left and right truss
BRIDGE_GAP = 10.0         # m, distance between the two bridges
CHORD_SIZE = 0.16         # m, drawn thickness of chord bars
WEB_SIZE = 0.11           # m, drawn thickness of verticals / diagonals
CAMERA_LOC = Vector((-15.5, -27.0, 10.5))
CAMERA_TARGET = Vector((0.8, 1.5, -0.2))


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def find_project_dir():
    candidates = []
    try:
        txt = bpy.context.space_data.text
        if txt is not None and txt.filepath:
            candidates.append(os.path.dirname(bpy.path.abspath(txt.filepath)))
    except Exception:
        pass
    if "__file__" in globals():
        candidates.append(os.path.dirname(os.path.abspath(__file__)))
    if bpy.data.filepath:
        candidates.append(os.path.dirname(bpy.data.filepath))
    candidates.append(r"D:\clg\arvr proj")
    for c in candidates:
        if c and os.path.exists(os.path.join(c, "results.json")):
            return c
    raise FileNotFoundError("results.json not found. Put build_bridges.py in the project folder "
                            "next to results.json (run predict_scenarios.py first).")


def clear_scene():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for coll in list(bpy.data.collections):
        bpy.data.collections.remove(coll)
    for blocks in (bpy.data.meshes, bpy.data.materials, bpy.data.curves, bpy.data.cameras,
                   bpy.data.lights, bpy.data.actions):
        for b in list(blocks):
            if b.users == 0:
                blocks.remove(b)


def new_collection(name):
    coll = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(coll)
    return coll


def unit_box_mesh(name):
    """1 x 1 x 1 box centred on the origin; bars are this box scaled to (length, t, t)."""
    me = bpy.data.meshes.new(name)
    verts = [(x - 0.5, y - 0.5, z - 0.5) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me.from_pydata(verts, [], faces)
    me.update()
    return me


def sphere_mesh(name, radius):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=radius)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def make_object(name, mesh, coll, mat=None):
    """Objects share meshes, so each object gets its OWN material slot (link = OBJECT)."""
    ob = bpy.data.objects.new(name, mesh)
    coll.objects.link(ob)
    if mat is not None and len(ob.material_slots) > 0:
        ob.material_slots[0].link = "OBJECT"
        ob.material_slots[0].material = mat
    return ob


def _fresh_tree(mat):
    try:
        mat.use_nodes = True
    except Exception:
        pass
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (300, 0)
    return nt, out


def principled_material(name, color, metallic=0.6, roughness=0.35, emission=None, strength=0.0):
    mat = bpy.data.materials.new(name)
    nt, out = _fresh_tree(mat)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    em = emission_input(bsdf)
    if em is not None:
        em.default_value = (*(emission or color), 1.0)
    bsdf.inputs["Emission Strength"].default_value = strength
    mat.diffuse_color = (*color, 1.0)
    return mat, bsdf


def emission_input(bsdf):
    return bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")


def emission_material(name, color, strength=1.0):
    mat = bpy.data.materials.new(name)
    nt, out = _fresh_tree(mat)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    mat.diffuse_color = (*color, 1.0)
    return mat


# Colour bands (from the proposal), driven by utilisation u = demand / capacity
#   u < 0.40  (0-100 MPa)   : cool blue  -> SAFE
#   0.40-0.72 (100-180 MPa) : green -> yellow -> MODERATE
#   0.72-1.00 (180-250 MPa) : orange -> WARNING
#   u >= 1.0  (> 250 MPa)   : bright glowing red -> FAILURE
COLOR_STOPS = [
    (0.00, (0.02, 0.12, 0.85)),
    (0.40, (0.05, 0.55, 1.00)),
    (0.46, (0.05, 0.85, 0.35)),
    (0.72, (1.00, 0.82, 0.02)),
    (0.78, (1.00, 0.45, 0.02)),
    (0.999, (1.00, 0.22, 0.00)),
    (1.00, (1.00, 0.00, 0.00)),
]
STATUS_COLOR = {"SAFE": (0.10, 0.55, 1.0), "MODERATE": (0.20, 0.90, 0.35),
                "WARNING": (1.0, 0.55, 0.05), "CRITICAL FAILURE": (1.0, 0.05, 0.05)}


def stress_color(u):
    u = max(0.0, u)
    if u >= 1.0:
        return COLOR_STOPS[-1][1]
    for (u0, c0), (u1, c1) in zip(COLOR_STOPS, COLOR_STOPS[1:]):
        if u0 <= u <= u1:
            f = (u - u0) / (u1 - u0) if u1 > u0 else 0
            return tuple(a + (b - a) * f for a, b in zip(c0, c1))
    return COLOR_STOPS[-1][1]


def stress_emission(u):
    return 8.0 if u >= 1.0 else 0.4 + 2.0 * u


def place_bar(ob, p, q, thick):
    d = q - p
    ob.location = (p + q) / 2
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector((1, 0, 0)).rotation_difference(d)
    ob.scale = (max(d.length, 1e-4), thick, thick)


def key_transform(ob, frame):
    ob.keyframe_insert("location", frame=frame)
    ob.keyframe_insert("rotation_quaternion", frame=frame)
    ob.keyframe_insert("scale", frame=frame)


def add_text(name, body, coll, size, mat, align_x="LEFT", align_y="TOP"):
    cu = bpy.data.curves.new(name, type="FONT")
    cu.body = body
    cu.size = size
    cu.align_x = align_x
    cu.align_y = align_y
    ob = bpy.data.objects.new(name, cu)
    ob.data.materials.append(mat)
    coll.objects.link(ob)
    return ob


def show_between(ob, frame_on, frame_off, frame_end):
    """Visible only from frame_on up to frame_off - 1 (constant keys)."""
    def key(f, hidden):
        ob.hide_viewport = hidden
        ob.hide_render = hidden
        ob.keyframe_insert("hide_viewport", frame=f)
        ob.keyframe_insert("hide_render", frame=f)
    if frame_on > 1:
        key(1, True)
    key(frame_on, False)
    if frame_off <= frame_end:
        key(frame_off, True)


# --------------------------------------------------------------------------
# main build
# --------------------------------------------------------------------------
def build():
    project = find_project_dir()
    with open(os.path.join(project, "results.json"), "r", encoding="utf-8") as f:
        R = json.load(f)

    clear_scene()
    scene = bpy.context.scene
    timeline = R["timeline"]
    frame_end = R["frame_end"]
    scene.frame_start, scene.frame_end = 1, frame_end
    scene.render.fps = 30
    k_scale = R["deformation_scale"]

    bar_mesh = unit_box_mesh("BarUnit")
    joint_mesh = sphere_mesh("JointUnit", 0.12)
    steel = principled_material("Steel_Neutral", (0.32, 0.34, 0.38), 0.8, 0.35)[0]
    deck_mat = principled_material("Deck", (0.05, 0.06, 0.08), 0.1, 0.6)[0]
    concrete = principled_material("Concrete", (0.28, 0.28, 0.30), 0.0, 0.85)[0]
    bar_mesh.materials.append(steel)      # one slot; each object overrides it
    joint_mesh.materials.append(steel)

    order = [("pratt", -BRIDGE_GAP / 2), ("howe", BRIDGE_GAP / 2)]   # Pratt in front
    top_z = 0.0
    for key, y0 in order:
        B = R["bridges"][key]
        coll = new_collection(f"{key.capitalize()}_Bridge")
        nodes = {n["id"]: n for n in B["nodes"]}
        stages = B["stages"]
        top_z = max(top_z, max(n["z"] for n in B["nodes"]))

        def node_pos(nid, stage, side_y):
            n = nodes[nid]
            dx, dz = stages[stage]["node_disp_m"][nid]
            return Vector((n["x"] + k_scale * dx, side_y, n["z"] + k_scale * dz))

        sides = {"L": y0 - DECK_WIDTH / 2, "R": y0 + DECK_WIDTH / 2}

        # stress-coloured truss bars (one material per bar, shared by L and R)
        for bar in B["bars"]:
            thick = CHORD_SIZE if "chord" in bar["kind"] or bar["kind"] == "end_post" else WEB_SIZE
            mat, bsdf = principled_material(f"{key.capitalize()}_Bar_{bar['id']:02d}_Mat",
                                            stress_color(0), 0.5, 0.3, strength=0.4)
            obs = []
            for side, sy in sides.items():
                ob = make_object(f"{key.capitalize()}_Bar_{bar['id']:02d}_{side}", bar_mesh, coll, mat)
                obs.append((ob, sy))
            em = emission_input(bsdf)
            for seg in timeline:
                s = seg["stage"]
                u = stages[s]["bar_utilisation"][bar["id"]]
                col = stress_color(u)
                for frame in (seg["start"], seg["end"]):
                    for ob, sy in obs:
                        place_bar(ob, node_pos(bar["start"], s, sy), node_pos(bar["end"], s, sy), thick)
                        key_transform(ob, frame)
                    bsdf.inputs["Base Color"].default_value = (*col, 1)
                    bsdf.inputs["Base Color"].keyframe_insert("default_value", frame=frame)
                    if em is not None:
                        em.default_value = (*col, 1)
                        em.keyframe_insert("default_value", frame=frame)
                    bsdf.inputs["Emission Strength"].default_value = stress_emission(u)
                    bsdf.inputs["Emission Strength"].keyframe_insert("default_value", frame=frame)
                    mat.diffuse_color = (*col, 1)
                    mat.keyframe_insert("diffuse_color", frame=frame)

        # joints (gusset plates) and cross members between the two trusses
        n_bottom = sum(1 for b in B["bars"] if b["kind"] == "bottom_chord") + 1
        bottom_ids = sorted([n["id"] for n in B["nodes"] if n["id"] < n_bottom],
                            key=lambda i: nodes[i]["x"])
        top_ids = sorted([n["id"] for n in B["nodes"] if n["id"] >= n_bottom],
                         key=lambda i: nodes[i]["x"])
        joints = []
        for nid in nodes:
            for side, sy in sides.items():
                ob = make_object(f"{key.capitalize()}_Joint_{nid:02d}_{side}", joint_mesh, coll, steel)
                joints.append((ob, nid, sy))
        cross = []
        for nid in bottom_ids + top_ids:
            ob = make_object(f"{key.capitalize()}_Cross_{nid:02d}", bar_mesh, coll, steel)
            cross.append((ob, nid, 0.10 if nid in bottom_ids else 0.07))
        for seg in timeline:
            s = seg["stage"]
            for frame in (seg["start"], seg["end"]):
                for ob, nid, sy in joints:
                    ob.location = node_pos(nid, s, sy)
                    ob.keyframe_insert("location", frame=frame)
                for ob, nid, t in cross:
                    place_bar(ob, node_pos(nid, s, sides["L"]), node_pos(nid, s, sides["R"]), t)
                    key_transform(ob, frame)

        # road deck (follows the bottom chord, animated with shape keys)
        verts = []
        for nid in bottom_ids:
            for sy in (sides["L"] + 0.12, sides["R"] - 0.12):   # inset: keep chords visible
                n = nodes[nid]
                verts.append((n["x"], sy, n["z"] + 0.09))
        faces = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(len(bottom_ids) - 1)]
        me = bpy.data.meshes.new(f"{key.capitalize()}_Deck")
        me.from_pydata(verts, [], faces)
        me.update()
        deck = make_object(f"{key.capitalize()}_Deck", me, coll)
        deck.active_material = deck_mat
        sol = deck.modifiers.new("Thickness", "SOLIDIFY")
        sol.thickness = 0.12
        deck.shape_key_add(name="Basis")
        skeys = {}
        for s in range(1, len(stages)):
            sk = deck.shape_key_add(name=f"Stage_{s}", from_mix=False)
            for i, nid in enumerate(bottom_ids):
                dx, dz = stages[s]["node_disp_m"][nid]
                for j in range(2):
                    v = Vector(verts[2 * i + j])
                    sk.data[2 * i + j].co = v + Vector((k_scale * dx, 0, k_scale * dz))
            skeys[s] = sk
        for seg in timeline:
            for frame in (seg["start"], seg["end"]):
                for s, sk in skeys.items():
                    sk.value = 1.0 if s == seg["stage"] else 0.0
                    sk.keyframe_insert("value", frame=frame)

        # concrete abutments under both supports
        for sx in (-1, 1):
            ab = make_object(f"{key.capitalize()}_Abutment_{'W' if sx < 0 else 'E'}", bar_mesh, coll,
                             concrete)
            ab.location = (sx * 10.55, y0, -1.25)
            ab.scale = (1.3, DECK_WIDTH + 1.0, 2.3)

    # --------------------------------------------------------------------
    # environment, camera, lights
    # --------------------------------------------------------------------
    env = new_collection("Scene_Setup")
    ground = make_object("Ground", bar_mesh, env,
                         principled_material("Ground", (0.012, 0.014, 0.02), 0.0, 0.45)[0])
    ground.location = (0, 0, -2.45)
    ground.scale = (120, 120, 0.1)

    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    try:
        world.use_nodes = True
    except Exception:
        pass
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.006, 0.009, 0.02, 1)
        bg.inputs["Strength"].default_value = 1.0

    def light(name, kind, loc, energy, color=(1, 1, 1), size=None, target=Vector((0, 0, 0))):
        ld = bpy.data.lights.new(name, kind)
        ld.energy = energy
        ld.color = color
        if size is not None and hasattr(ld, "size"):
            ld.size = size
        ob = bpy.data.objects.new(name, ld)
        env.objects.link(ob)
        ob.location = loc
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = (target - Vector(loc)).to_track_quat("-Z", "Y")
        return ob

    light("Key_Sun", "SUN", (-10, -20, 25), 2.0, (0.85, 0.9, 1.0))
    light("Rim_Back", "AREA", (8, 30, 9), 4000, (0.35, 0.55, 1.0), size=12)
    light("Fill_Left", "AREA", (-30, -5, 8), 1500, (0.7, 0.75, 1.0), size=10)

    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 35
    cam = bpy.data.objects.new("Camera", cam_data)
    env.objects.link(cam)
    cam.location = CAMERA_LOC
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = (CAMERA_TARGET - CAMERA_LOC).to_track_quat("-Z", "Y")
    scene.camera = cam

    # --------------------------------------------------------------------
    # labels and on-screen panel (HUD)
    # --------------------------------------------------------------------
    hud = new_collection("HUD")
    white = emission_material("HUD_White", (0.92, 0.94, 1.0), 1.2)
    grey = emission_material("HUD_Grey", (0.55, 0.6, 0.7), 1.0)
    name_mat = {"pratt": emission_material("Label_Pratt", (0.25, 0.55, 1.0), 2.5),
                "howe": emission_material("Label_Howe", (1.0, 0.5, 0.2), 2.5)}

    for key, y0 in order:
        # low, in front of the west abutment, so it never overlaps a truss
        lbl = add_text(f"{key.capitalize()}_Label", R["bridges"][key]["name"], hud, 0.75,
                       name_mat[key], align_x="LEFT", align_y="BOTTOM")
        lbl.location = (-11.6, y0 - DECK_WIDTH / 2 - 0.9, -1.25)
        lbl.rotation_mode = "QUATERNION"
        lbl.rotation_quaternion = (CAMERA_LOC - Vector(lbl.location)).to_track_quat("Z", "Y")

    def hud_text(name, body, x, y, size, mat, align_x="LEFT"):
        ob = add_text(name, body, hud, size, mat, align_x=align_x)
        ob.parent = cam
        ob.location = (x, y, -2.0)
        return ob

    sec = R["steel"]["section"].split(" (")[0]
    model = R["model"]["pratt"] if isinstance(R.get("model"), dict) else str(R.get("model", "ML"))
    r2 = R.get("model_test_metrics", {}).get("pratt", {}).get("force_R2")
    hud_text("HUD_Title", "ML-PREDICTED STRESS  |  PRATT vs HOWE TRUSS", -0.98, 0.555, 0.048, white)
    hud_text("HUD_Subtitle", f"20 m span, identical joints  |  steel {sec}, 250 MPa  |  model: {model}"
             + (f" (test R2 {r2:.3f})" if r2 else "") + f"  |  deformation x{k_scale:g}",
             -0.98, 0.495, 0.026, grey)

    # switch the stage texts half-way through each ramp
    switch = [1] + [(timeline[i - 1]["end"] + timeline[i]["start"]) // 2 for i in range(1, len(timeline))]
    for i, seg in enumerate(timeline):
        s = seg["stage"]
        on, off = switch[i], (switch[i + 1] if i + 1 < len(switch) else frame_end + 1)
        st0 = R["bridges"]["pratt"]["stages"][s]
        t = hud_text(f"HUD_Stage_{s}", f"STAGE {s + 1}/4:  {st0['name'].upper()}  ({st0['load_t']:.0f} t on bridge)",
                     -0.98, 0.44, 0.036, white)
        show_between(t, on, off, frame_end)
        for row, (key, _) in enumerate(order):
            st = R["bridges"][key]["stages"][s]
            mat = emission_material(f"HUD_Status_{key}_{s}", STATUS_COLOR[st["status"]], 2.0)
            if st["load_t"] > 0:
                bar = R["bridges"][key]["bars"][st["critical_bar"]]
                body = (f"{key.upper()}:  {st['peak_stress_MPa']:.0f} MPa  |  "
                        f"{st['peak_utilisation'] * 100:.0f}% of capacity  |  {st['status']}\n"
                        f"critical: {bar['kind'].replace('_', ' ')} "
                        f"({st['bar_mode'][st['critical_bar']].replace('-', ' ')}), "
                        f"sag {st['max_sag_mm']:.0f} mm")
            else:
                body = f"{key.upper()}:  no load  |  0 MPa  |  SAFE"
            t = hud_text(f"HUD_{key}_{s}", body, -0.98, -0.37 - 0.10 * row, 0.03, mat)
            show_between(t, on, off, frame_end)

    # colour legend (bottom right)
    legend = [("0-100 MPa  SAFE", 0.2), ("100-180 MPa  MODERATE", 0.6),
              ("180-250 MPa  WARNING", 0.86), ("> 250 MPa  FAILURE", 1.0)]
    for i, (txt, u) in enumerate(legend):
        y = -0.33 - i * 0.055
        sw = make_object(f"HUD_Legend_Swatch_{i}", bar_mesh, hud,
                         emission_material(f"Legend_{i}", stress_color(u), 2.0))
        sw.parent = cam
        sw.location = (0.62, y + 0.012, -2.0)
        sw.scale = (0.04, 0.03, 0.001)
        hud_text(f"HUD_Legend_Text_{i}", txt, 0.66, y + 0.03, 0.026, white)
    hud_text("HUD_Legend_Title", "Bar colour = ML-predicted utilisation", 0.60, -0.27, 0.024, grey)

    # --------------------------------------------------------------------
    # render settings
    # --------------------------------------------------------------------
    engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        if eng in engines:
            scene.render.engine = eng
            break
    try:
        scene.eevee.use_bloom = True          # Blender 4.1 and older
        scene.eevee.bloom_intensity = 0.08
    except Exception:
        add_glare(scene)                       # Blender 4.2+: bloom via compositor
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    scene.render.resolution_percentage = 100
    scene.render.filepath = "//renders/pratt_vs_howe_demo"
    try:
        if hasattr(scene.render.image_settings, "media_type"):   # Blender 5.x
            scene.render.image_settings.media_type = "VIDEO"
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
    except Exception:
        scene.render.image_settings.file_format = "PNG"

    # viewport: look through the camera with materials visible
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.shading.type = "MATERIAL"
                        space.region_3d.view_perspective = "CAMERA"
    scene.frame_set(1)

    try:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(project, "bridge_comparison.blend"))
        saved = True
    except Exception as e:
        print("Could not save the .blend automatically:", e)
        saved = False
    print(f"Built Pratt vs Howe scene from {project}\\results.json "
          f"({'saved bridge_comparison.blend' if saved else 'not saved'}). Press Space to play.")
    return {"project": project, "saved": saved, "frames": frame_end}


def add_glare(scene):
    """Add a bloom glare in the compositor (Blender 4.2+). Skipped quietly if the API differs."""
    try:
        if hasattr(scene, "compositing_node_group"):          # Blender 5.x
            tree = bpy.data.node_groups.new("Bridge_Compositor", "CompositorNodeTree")
            scene.compositing_node_group = tree
            rl = tree.nodes.new("CompositorNodeRLayers")
            glare = tree.nodes.new("CompositorNodeGlare")
            out = tree.nodes.new("NodeGroupOutput")
            tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        else:                                                 # Blender 4.2 - 4.5
            scene.use_nodes = True
            tree = scene.node_tree
            tree.nodes.clear()
            rl = tree.nodes.new("CompositorNodeRLayers")
            glare = tree.nodes.new("CompositorNodeGlare")
            out = tree.nodes.new("CompositorNodeComposite")
        try:
            glare.glare_type = "BLOOM"
        except Exception:
            glare.glare_type = "FOG_GLOW"
        for attr, val in (("quality", "HIGH"), ("threshold", 1.0), ("size", 7)):
            try:
                setattr(glare, attr, val)
            except Exception:
                pass
        tree.links.new(rl.outputs["Image"], glare.inputs[0])
        tree.links.new(glare.outputs[0], out.inputs[0])
    except Exception as e:
        print("Bloom/glare not added:", e)


result = build()
