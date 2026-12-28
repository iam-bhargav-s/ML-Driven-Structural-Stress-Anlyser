"""
Step 5 - Blender: Pratt vs Howe bridges with LIVE ML stress under moving traffic.

HOW TO RUN (Blender 4.x / 5.x):
  1. Open Blender, File > New > General (this script clears the scene).
  2. Scripting tab > Open > build_bridges.py > Run Script.
  3. Go back to the Layout tab and press Space to play. Saved as bridge_traffic.blend.

Design: a clean late-morning river crossing - sky, one sun, soft shadows, water reflections,
two bridges with solid stress colours (no glow), a slow camera move and small corner cards.

  * bicycles, cars, a van and trucks drive over both bridges (identical traffic)
  * live_ml.py runs every frame: vehicle axle loads x the neural network's predicted
    influence lines -> force in every bar -> steel check -> bar colour, sag, HUD meters
  * when the 24 t truck stops, the Pratt top chord buckles (slow motion close-up), the span breaks
    and both halves fall into the river; the Howe truss holds; a final card compares the two
  * dashed bars = compression, solid bars = tension; each board has a live influence-line graph
  * TEST_TRUCK (15 t) is parked out of shot, right of the front road: select it in the
    Outliner, press N and set Location X = 0, Y = -7 (Pratt) or Y = 7 (Howe); the ML
    prediction updates instantly. Its weight is the custom property "weight_t".

Needs, in the same folder: results_traffic.json (from predict_traffic.py) and live_ml.py.
"""
import json
import math
import os

import bpy
import bmesh
from mathutils import Vector

LENS = 35.0
HW = 2.0 * 18.0 / LENS            # half width of the view 2 m in front of the camera
HH = HW * 9.0 / 16.0              # half height (16:9)
LAYOUT = {
    "bridge_y": {"pratt": -7.0, "howe": 7.0}, "deck_width": 4.0, "deck_lift": 0.30,
    "cross_lift": 0.06, "chord_size": 0.16, "web_size": 0.11,
    # deck-following strips: name, y from, y to (relative to the bridge centre line), height above deck, thickness
    "strips": [["Deck", -1.95, 1.95, 0.0, 0.18], ["BikeLane", -1.92, -1.42, 0.006, 0.0],
               ["LaneLine", -1.42, -1.34, 0.010, 0.0], ["CurbL", -2.10, -1.92, 0.15, 0.33],
               ["CurbR", 1.92, 2.10, 0.15, 0.33]],
    "hud": {"hw": HW, "hh": HH},
    # roadside display board at each bridge's left entrance (local units = metres on the board)
    # roadside boards beside each bridge's left approach road; the front (Pratt) board stands low and the
    # back (Howe) board on taller legs, so the Howe board's legs stay visible above the Pratt board
    "board": {"x": -16.6, "offset": 0.9, "w": 5.2, "h": 3.3, "clear": {"pratt": 0.2, "howe": 1.2},
              "meter_x": -2.4, "meter_w": 3.2, "meter_z": 0.65, "meter_h": 0.26, "meter_max": 1.25,
              # text rows: x of the left edge, z of the top, letter size (all in metres on the board)
              "rows": {"name": [-2.4, 1.46, 0.58], "pct": [0.95, 0.88, 0.48], "status": [-2.4, 0.37, 0.38],
                       "load": [-2.4, -0.12, 0.24], "crit": [-2.4, -0.47, 0.24], "graph": [-2.4, -0.80, 0.17]},
              # live influence-line graph at the bottom of the board: x = truck position -12..12 m on the span
              "graph": {"x0": -2.4, "x1": 2.4, "z0": -1.53, "h": 0.50, "umax": 1.25, "span": [-12.0, 12.0], "n": 49}},
}
SUN_DIRECTION = (0.55, 0.62, -0.42)    # light travels this way: from the front-left, about 27 deg up (long shadows)

# failure sequence after the overloaded truck stops on the bridge that fails (frames at 30 fps)
FAILURE = {"alarm": 30,       # red flash on the board, bars pulse
           "buckle": 60,      # slow motion: the critical top chord bows, the deck sags at the kink
           "fall": 75,        # the span breaks at the kink; both halves swing down into the river
           "settle": 30,      # splash, everything comes to rest
           "outro": 120}      # wide shot + comparison card
BOW_MAX = 0.38                 # m, buckling bow of the failing bar (in the truss plane, downwards)
KINK_SAG = 0.30                # m, extra sag of the deck at the kink just before the break
# camera shots: (moment, camera position, aim point). Positions were solved so that both complete
# bridges and both roadside boards stay inside the clear area between the corner cards, every board
# has a clear line of sight to the camera, and no board covers any part of either bridge.
SHOTS = [("start", (-21.43, -30.52, 12.05), (-9.0, -9.0, 1.5)),
         ("truck", (-17.29, -33.24, 12.03), (-7.5, -9.0, 2.0)),
         ("jam", (-8.59, -38.44, 11.77), (-5.5, -9.0, 1.0)),
         ("heavy", (-13.36, -36.52, 11.77), (-6.5, -9.0, 2.0)),
         ("failure", (-17.36, -33.4, 11.58), (-7.5, -9.0, 2.0)),
         ("end", (-18.08, -32.75, 9.95), (-7.5, -9.0, 1.0))]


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
        if c and os.path.exists(os.path.join(c, "results_traffic.json")) and \
                os.path.exists(os.path.join(c, "live_ml.py")):
            return c
    raise FileNotFoundError("results_traffic.json / live_ml.py not found next to build_bridges.py "
                            "(run predict_traffic.py first).")


def clear_scene():
    for h in (bpy.app.handlers.frame_change_pre, bpy.app.handlers.depsgraph_update_post):
        for f in list(h):
            if getattr(f, "__name__", "").startswith("bridge_live_ml"):
                h.remove(f)
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for coll in list(bpy.data.collections):
        bpy.data.collections.remove(coll)
    for blocks in (bpy.data.meshes, bpy.data.materials, bpy.data.curves, bpy.data.cameras,
                   bpy.data.lights, bpy.data.actions):
        for b in list(blocks):
            if b.users == 0:
                blocks.remove(b)
    for name in ("bridge_ml_data.json", "live_ml.py"):
        t = bpy.data.texts.get(name)
        if t is not None:
            bpy.data.texts.remove(t)


def new_collection(name):
    coll = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(coll)
    return coll


def box_mesh(name):
    me = bpy.data.meshes.new(name)
    verts = [(x - 0.5, y - 0.5, z - 0.5) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me.from_pydata(verts, [], faces)
    me.update()
    return me


def cylinder_mesh(name, segments=16):
    """radius 1, height 1, axis = local Z"""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=1.0, radius2=1.0, depth=1.0)
    bm.to_mesh(me)
    bm.free()
    return me


def sphere_mesh(name, radius=1.0):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=radius)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def make_object(name, mesh, coll, mat=None, loc=(0, 0, 0), scale=(1, 1, 1), parent=None, rot=None):
    """Objects share meshes, so each object gets its OWN material slot (link = OBJECT)."""
    if mat is not None and mesh is not None and len(mesh.materials) == 0:
        mesh.materials.append(mat)          # a mesh without a slot would render plain white
    ob = bpy.data.objects.new(name, mesh)
    coll.objects.link(ob)
    if parent is not None:
        ob.parent = parent
    ob.location = loc
    ob.scale = scale
    if rot is not None:
        ob.rotation_euler = rot
    if mat is not None and len(ob.material_slots) > 0:
        ob.material_slots[0].link = "OBJECT"
        ob.material_slots[0].material = mat
    return ob


def make_empty(name, coll, loc=(0, 0, 0)):
    ob = bpy.data.objects.new(name, None)
    ob.empty_display_type = "PLAIN_AXES"
    ob.empty_display_size = 0.6
    coll.objects.link(ob)
    ob.location = loc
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


def principled(name, color, metallic=0.0, roughness=0.5, strength=0.0):
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name)
    nt, out = _fresh_tree(mat)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.name = "BSDF"
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    em = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
    if em is not None:
        em.default_value = (*color, 1.0)
    bsdf.inputs["Emission Strength"].default_value = strength
    mat.diffuse_color = (*color, 1.0)
    return mat


def emission(name, color, strength=1.0):
    """Unlit material - used only for the on-screen cards (HUD), never in the scene."""
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name)
    nt, out = _fresh_tree(mat)
    em = nt.nodes.new("ShaderNodeEmission")
    em.name = "EMIT"
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    mat.diffuse_color = (*color, 1.0)
    return mat


def card_material(name, alpha=0.55):
    """Dark see-through card behind the on-screen text."""
    mat = principled(name, (0.01, 0.015, 0.03), 0.0, 0.6)
    bsdf = mat.node_tree.nodes.get("BSDF")
    try:
        bsdf.inputs["Alpha"].default_value = alpha
    except Exception:
        pass
    for attr, val in (("blend_method", "BLEND"), ("surface_render_method", "BLENDED"), ("shadow_method", "NONE")):
        try:
            setattr(mat, attr, val)
        except Exception:
            pass
    return mat


HAZE = (0.60, 0.68, 0.78)          # colour far-away land fades to (aerial perspective)


def _haze_chain(nt, color_out, near=90.0, far=450.0, amount=0.55):
    """colour -> colour faded towards HAZE with distance from the bridges (world position)."""
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    dist = nt.nodes.new("ShaderNodeVectorMath")
    dist.operation = "LENGTH"
    nt.links.new(geo.outputs["Position"], dist.inputs[0])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = near
    mr.inputs["From Max"].default_value = far
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = amount
    nt.links.new(dist.outputs["Value"], mr.inputs["Value"])
    haze = nt.nodes.new("ShaderNodeRGB")
    haze.outputs[0].default_value = (*HAZE, 1.0)
    return _lerp(nt, color_out, haze.outputs[0], mr.outputs["Result"])


def _lerp(nt, a, b, f):
    """a + (b - a) * f with vector-math nodes (works in every Blender 3.x-5.x)."""
    sub = nt.nodes.new("ShaderNodeVectorMath")
    sub.operation = "SUBTRACT"
    nt.links.new(b, sub.inputs[0])
    nt.links.new(a, sub.inputs[1])
    sc = nt.nodes.new("ShaderNodeVectorMath")
    sc.operation = "SCALE"
    nt.links.new(sub.outputs[0], sc.inputs[0])
    nt.links.new(f, sc.inputs["Scale"])
    add = nt.nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    nt.links.new(a, add.inputs[0])
    nt.links.new(sc.outputs[0], add.inputs[1])
    return add.outputs[0]


def _ramp(nt, fac, stops, constant=False):
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    if constant:
        ramp.color_ramp.interpolation = "CONSTANT"
    el = ramp.color_ramp.elements
    el[0].position, el[0].color = stops[0][0], (*stops[0][1], 1)
    el[1].position, el[1].color = stops[-1][0], (*stops[-1][1], 1)
    for pos, col in stops[1:-1]:
        e = el.new(pos)
        e.color = (*col, 1)
    nt.links.new(fac, ramp.inputs["Fac"])
    return ramp.outputs["Color"]


def grass_material():
    """Lawn-like grass near the bridges; further out a patchwork of fields with darker hedgerows,
    fading into a blue-grey haze in the distance."""
    mat = principled("Grass", (0.12, 0.19, 0.06), 0.0, 0.92)
    try:
        nt = mat.node_tree
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        pos = geo.outputs["Position"]
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 0.08
        nt.links.new(pos, noise.inputs["Vector"])
        near = _ramp(nt, noise.outputs["Fac"], [(0.35, (0.085, 0.15, 0.05)), (0.55, (0.12, 0.20, 0.06)),
                                                 (0.72, (0.16, 0.24, 0.08))])
        grain = nt.nodes.new("ShaderNodeTexNoise")              # small-scale grain so the lawn is not flat
        grain.inputs["Scale"].default_value = 1.3
        nt.links.new(pos, grain.inputs["Vector"])
        gmr = nt.nodes.new("ShaderNodeMapRange")
        gmr.inputs["To Min"].default_value = 0.86
        gmr.inputs["To Max"].default_value = 1.12
        nt.links.new(grain.outputs["Fac"], gmr.inputs["Value"])
        gsc = nt.nodes.new("ShaderNodeVectorMath")
        gsc.operation = "SCALE"
        nt.links.new(near, gsc.inputs[0])
        nt.links.new(gmr.outputs["Result"], gsc.inputs["Scale"])
        near = gsc.outputs[0]
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.inputs["Scale"].default_value = 0.016
        nt.links.new(pos, vor.inputs["Vector"])
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(vor.outputs["Color"], sep.inputs[0])
        fields = _ramp(nt, sep.outputs["X"], [(0.0, (0.11, 0.19, 0.05)), (0.25, (0.18, 0.25, 0.07)),
                                              (0.45, (0.34, 0.31, 0.12)), (0.62, (0.09, 0.16, 0.05)),
                                              (0.8, (0.24, 0.21, 0.11)), (1.0, (0.20, 0.27, 0.08))], constant=True)
        edge = nt.nodes.new("ShaderNodeTexVoronoi")
        edge.feature = "DISTANCE_TO_EDGE"
        edge.inputs["Scale"].default_value = 0.016
        nt.links.new(pos, edge.inputs["Vector"])
        hedge = nt.nodes.new("ShaderNodeMapRange")
        hedge.inputs["From Min"].default_value = 0.0
        hedge.inputs["From Max"].default_value = 0.035
        hedge.inputs["To Min"].default_value = 0.45
        hedge.inputs["To Max"].default_value = 1.0
        nt.links.new(edge.outputs["Distance"], hedge.inputs["Value"])
        fsc = nt.nodes.new("ShaderNodeVectorMath")
        fsc.operation = "SCALE"
        nt.links.new(fields, fsc.inputs[0])
        nt.links.new(hedge.outputs["Result"], fsc.inputs["Scale"])
        dist = nt.nodes.new("ShaderNodeVectorMath")
        dist.operation = "LENGTH"
        nt.links.new(pos, dist.inputs[0])
        blend = nt.nodes.new("ShaderNodeMapRange")
        blend.inputs["From Min"].default_value = 45.0
        blend.inputs["From Max"].default_value = 110.0
        nt.links.new(dist.outputs["Value"], blend.inputs["Value"])
        col = _lerp(nt, near, fsc.outputs[0], blend.outputs["Result"])
        nt.links.new(_haze_chain(nt, col), nt.nodes.get("BSDF").inputs["Base Color"])
    except Exception as e:
        print("grass variation skipped:", e)
    return mat


def smooth01(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def terrain_height(x, y):
    """Rolling hills around the river valley; flat (0) near the bridges and along the river."""
    ax = abs(x)
    base = max(smooth01((ax - 40.0) / 70.0), smooth01((y - 35.0) / 100.0), smooth01((-y - 90.0) / 120.0))
    valley = smooth01((ax - 14.0) / (10.0 + 30.0 * (1.0 - smooth01((y - 40.0) / 140.0))))   # narrows far away
    n = 0.55 + 0.25 * math.sin(x / 41.0 + 1.3) * math.cos(y / 57.0) + 0.2 * math.sin((x - y) / 29.0)
    return base * valley * (4.0 + 28.0 * n)


def build_landscape(coll):
    """Distant hills, a far forest, sandy river banks - all static, so they cost nothing per frame."""
    grass = grass_material()
    xs = [-420.0 + 12.0 * i for i in range(71)]
    ys = [-220.0 + 12.0 * j for j in range(62)]
    verts = [(x, y, -2.5 + terrain_height(x, y)) for y in ys for x in xs]
    nx = len(xs)
    faces = [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i)
             for j in range(len(ys) - 1) for i in range(nx - 1)]
    me = bpy.data.meshes.new("Hills")
    me.from_pydata(verts, [], faces)
    me.update()
    for poly in me.polygons:
        poly.use_smooth = True
    ob = bpy.data.objects.new("Hills", me)
    coll.objects.link(ob)
    ob.data.materials.append(grass)

    # far forest: real little trees (trunks, branch tiers, leaf clumps), never overlapping each other or the
    # near trees, only behind and beside the scene (never in front of it)
    taken = [(x, y, 0.32 * h) for x, y, h in TREES] + [(x, y, r) for x, y, r in BUSHES] + \
            [(36.0, -14.0, 5.5)] + [(x, y, 1.0) for x, y in LAMPS]          # test-truck pad, street lamps
    spots = []                                           # (x, y, height, kind)
    for gi, (gx, gy, n, kind) in enumerate(GROVES):
        for k in range(n):
            rad = 5.2 * math.sqrt(k) if k else 0.0           # sunflower spiral: evenly spaced, no clumping
            ang = k * 2.39996 + gi
            h = (10.5 if k == 0 else 9.0) + 2.5 * (((gi * 7 + k * 3) % 5) / 4.0)
            spots.append((gx + rad * math.cos(ang), gy + rad * math.sin(ang), h, kind))
    for k, (x, y) in enumerate(LONE_TREES):
        spots.append((x, y, 9.0 + 2.0 * (k % 3), "broad" if k % 2 else "pine"))
    forest = FOREST or Forest()
    FAR_TREES.clear()
    for i, (x, y, h, kind) in enumerate(spots):
        r = 0.3 * h
        if abs(x) - r < 16.0:                              # an open, tree-free strip along the river
            continue
        if any((x - tx) ** 2 + (y - ty) ** 2 < (1.1 * (r + tr)) ** 2 for tx, ty, tr in taken):
            continue                                       # crowns never touch
        taken.append((x, y, r))
        z0 = -2.5 + terrain_height(x, y)
        forest.add(i + 100, x, y, z0, h, kind)
        FAR_TREES.append((x, y, z0, h, r))
    forest.build(coll)

    # sandy banks along both sides of the river
    sand = principled("Sand", (0.40, 0.34, 0.23), 0.0, 0.95)
    bank_me = box_mesh("Bank_Box")
    for sx in (-1, 1):
        make_object(f"River_Bank_{sx}", bank_me, coll, sand, loc=(sx * 10.95, 0.0, -2.415), scale=(1.5, 2000.0, 0.05))


def water_material(frame_end=828):
    mat = principled("River", (0.02, 0.075, 0.09), 0.0, 0.04)
    try:
        nt = mat.node_tree
        geo = nt.nodes.new("ShaderNodeNewGeometry")              # world position: ripples ~1.5 m across
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.name = "FLOW"
        nt.links.new(geo.outputs["Position"], mp.inputs["Vector"])
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 0.65
        nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.06
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], nt.nodes.get("BSDF").inputs["Normal"])
        try:                                   # colour: deep teal mid-river, lighter and greener at the banks
            sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            nt.links.new(geo.outputs["Position"], sep.inputs[0])
            ax = nt.nodes.new("ShaderNodeMath")
            ax.operation = "ABSOLUTE"
            nt.links.new(sep.outputs["X"], ax.inputs[0])
            mr = nt.nodes.new("ShaderNodeMapRange")
            mr.inputs["From Min"].default_value = 4.0
            mr.inputs["From Max"].default_value = 10.2
            nt.links.new(ax.outputs[0], mr.inputs["Value"])
            col = _ramp(nt, mr.outputs["Result"], [(0.0, (0.015, 0.075, 0.10)), (0.7, (0.03, 0.13, 0.14)),
                                                   (1.0, (0.08, 0.20, 0.17))])
            nt.links.new(col, nt.nodes.get("BSDF").inputs["Base Color"])
        except Exception as e:
            print("water colour skipped:", e)
        # gentle flow: the ripple pattern drifts downstream (keyframed, so no scripts are needed)
        loc = mp.inputs["Location"]
        loc.default_value = (0.0, 0.0, 0.0)
        loc.keyframe_insert("default_value", frame=1)
        loc.default_value = (0.0, -0.017 * frame_end, 0.0)             # about 0.5 m/s downstream
        loc.keyframe_insert("default_value", frame=frame_end)
        try:
            ad = nt.animation_data
            fcs = list(ad.action.fcurves) if ad and ad.action and hasattr(ad.action, "fcurves") else []
            for fc in fcs:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
        except Exception:
            pass
    except Exception as e:
        print("water ripples skipped:", e)
    return mat


def add_text(name, body, coll, size, mat, align_x="LEFT", align_y="TOP", parent=None, loc=(0, 0, 0), rot=None):
    cu = bpy.data.curves.new(name, type="FONT")
    cu.body = body
    cu.size = size
    cu.align_x = align_x
    cu.align_y = align_y
    ob = bpy.data.objects.new(name, cu)
    ob.data.materials.append(mat)
    coll.objects.link(ob)
    if parent is not None:
        ob.parent = parent
    ob.location = loc
    if rot is not None:
        ob.rotation_euler = rot
    return ob


def place_bar(ob, p, q, thick):
    d = q - p
    ob.location = (p + q) / 2
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector((1, 0, 0)).rotation_difference(d)
    ob.scale = (max(d.length, 1e-4), thick, thick)


def strip_mesh(name, coll, xs, zs, y0, ya, yb, dz, mat, gap=None):
    """Strip along the deck. 'gap' = index i where no face joins point i and i+1 (the break line)."""
    verts = []
    for x, z in zip(xs, zs):
        verts += [(x, y0 + ya, z + dz), (x, y0 + yb, z + dz)]
    faces = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(len(xs) - 1) if i != gap]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    ob.data.materials.append(mat)
    return ob


def cone_mesh(name, segments=10):
    """radius 1 at the bottom, point at the top, height 1, base at z = 0"""
    me = bpy.data.meshes.new(name)
    verts = [(math.cos(2 * math.pi * i / segments), math.sin(2 * math.pi * i / segments), 0.0) for i in range(segments)]
    verts += [(0.0, 0.0, 1.0), (0.0, 0.0, 0.0)]
    top, bot = segments, segments + 1
    faces = [(i, (i + 1) % segments, top) for i in range(segments)] + \
            [((i + 1) % segments, i, bot) for i in range(segments)]
    me.from_pydata(verts, [], faces)
    me.update()
    return me


def ring_mesh(name, inner=0.86, segments=40):
    """flat ring in the XY plane, outer radius 1 (splash ripple)"""
    me = bpy.data.meshes.new(name)
    verts = []
    for i in range(segments):
        a = 2 * math.pi * i / segments
        verts += [(math.cos(a), math.sin(a), 0.0), (inner * math.cos(a), inner * math.sin(a), 0.0)]
    faces = [(2 * i, 2 * ((i + 1) % segments), 2 * ((i + 1) % segments) + 1, 2 * i + 1) for i in range(segments)]
    me.from_pydata(verts, [], faces)
    me.update()
    return me


def tube_mesh(name, coll, mat, pieces, points):
    """'pieces' separate square tubes of 'points' rings each; live_ml.py moves the vertices (buckling bar).
    All vertices start at the origin, so the tube is invisible until it is used."""
    verts, faces = [], []
    for p in range(pieces):
        base = p * points * 4
        for i in range(points):
            verts += [(0.0, 0.0, 0.0)] * 4
            if i < points - 1:
                a, b = base + 4 * i, base + 4 * (i + 1)
                for k in range(4):
                    faces.append((a + k, a + (k + 1) % 4, b + (k + 1) % 4, b + k))
        faces.append(tuple(base + k for k in (3, 2, 1, 0)))
        end = base + 4 * (points - 1)
        faces.append(tuple(end + k for k in range(4)))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    ob.data.materials.append(mat)
    return ob


def bar_material(name):
    """Stress colour set by live_ml.py ('STRESS' node). Compression bars are drawn dashed (darker gaps across
    the bar), tension bars solid with a light centre line, so pulled and pushed members read at a glance."""
    mat = bpy.data.materials.new(name)
    nt, out = _fresh_tree(mat)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.name = "BSDF"
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    bsdf.inputs["Metallic"].default_value = 0.35
    bsdf.inputs["Roughness"].default_value = 0.35
    bsdf.inputs["Emission Strength"].default_value = 0.0
    mat.diffuse_color = (0.03, 0.16, 0.60, 1.0)
    try:
        rgb = nt.nodes.new("ShaderNodeRGB")
        rgb.name = "STRESS"
        rgb.outputs[0].default_value = (0.03, 0.16, 0.60, 1.0)
        comp = nt.nodes.new("ShaderNodeValue")
        comp.name = "COMP"
        comp.outputs[0].default_value = 0.0
        dash = nt.nodes.new("ShaderNodeValue")
        dash.name = "DASH"
        dash.outputs[0].default_value = 6.0
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Object"], sep.inputs[0])

        def math_node(op, a, b=None, value_b=None):
            nd = nt.nodes.new("ShaderNodeMath")
            nd.operation = op
            nt.links.new(a, nd.inputs[0])
            if b is not None:
                nt.links.new(b, nd.inputs[1])
            elif value_b is not None:
                nd.inputs[1].default_value = value_b
            return nd.outputs[0]

        # dashes along the bar (object X runs along the bar, -0.5..0.5): gap where fract(X * DASH) > 0.62
        phase = math_node("MULTIPLY", sep.outputs["X"], dash.outputs[0])
        gap = math_node("GREATER_THAN", math_node("FRACT", phase), value_b=0.62)
        k_dark = math_node("MULTIPLY", math_node("MULTIPLY", gap, comp.outputs[0]), value_b=0.62)
        # light centre line along a tension bar (object Z across the visible side face)
        stripe = math_node("LESS_THAN", math_node("ABSOLUTE", sep.outputs["Z"]), value_b=0.14)
        not_comp = nt.nodes.new("ShaderNodeMath")
        not_comp.operation = "SUBTRACT"
        not_comp.inputs[0].default_value = 1.0
        nt.links.new(comp.outputs[0], not_comp.inputs[1])
        k_light = math_node("MULTIPLY", math_node("MULTIPLY", stripe, not_comp.outputs[0]), value_b=0.38)
        keep = nt.nodes.new("ShaderNodeMath")
        keep.operation = "SUBTRACT"
        keep.inputs[0].default_value = 1.0
        nt.links.new(k_dark, keep.inputs[1])

        def vmath(op, a, b=None, scale=None):
            nd = nt.nodes.new("ShaderNodeVectorMath")
            nd.operation = op
            nt.links.new(a, nd.inputs[0])
            if b is not None:
                nt.links.new(b, nd.inputs[1])
            if scale is not None:
                nt.links.new(scale, nd.inputs["Scale"])
            return nd.outputs[0]

        darkened = vmath("SCALE", rgb.outputs[0], scale=keep.outputs[0])
        white = nt.nodes.new("ShaderNodeRGB")
        white.outputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
        towards_white = vmath("SCALE", vmath("SUBTRACT", white.outputs[0], darkened), scale=k_light)
        final = vmath("ADD", darkened, towards_white)
        nt.links.new(final, bsdf.inputs["Base Color"])
        em = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
        if em is not None:
            nt.links.new(final, em)
    except Exception as e:                       # very old Blender: plain colour still works
        print("bar pattern skipped:", e)
    return mat


def fade_material(name, color, strength=1.0):
    """Unlit, see-through-able material (alpha set by live_ml.py) for splash rings and droplets."""
    mat = principled(name, color, 0.0, 0.3, strength)
    try:
        mat.node_tree.nodes.get("BSDF").inputs["Alpha"].default_value = 0.0
    except Exception:
        pass
    for attr, val in (("blend_method", "BLEND"), ("surface_render_method", "BLENDED"), ("shadow_method", "NONE")):
        try:
            setattr(mat, attr, val)
        except Exception:
            pass
    return mat


def critical_bars(R, frame):
    """Utilisation of every bar of each bridge at 'frame' (same calculation as live_ml.py)."""
    import numpy as np
    cap = R["steel"]["A_m2"] * R["steel"]["fy_MPa"] * 1e3
    out = {}
    for key, B in R["bridges"].items():
        xs = [R["deck"]["ends_x"][0]] + B["top_x"] + [R["deck"]["ends_x"][1]]
        p = np.zeros(len(xs))
        for v in R["vehicles"]:
            fr = [k[0] for k in v["keys"]]
            xv = float(np.interp(frame, fr, [k[1] for k in v["keys"]]))
            for off, share in v["axles"]:
                x = xv + off
                if x <= xs[0] or x >= xs[-1]:
                    continue
                k = int(np.searchsorted(xs, x)) - 1
                f = (x - xs[k]) / (xs[k + 1] - xs[k])
                p[k] += v["weight_t"] * share / 2 * (1 - f)
                p[k + 1] += v["weight_t"] * share / 2 * f
        F = np.array(B["infl_force_kN_per_t"]) @ p[1:-1]
        pcr = np.array([b["pcr_kN"] for b in B["bars"]])
        u = np.abs(F) / cap
        u = np.where(F < 0, np.maximum(u, np.abs(F) / pcr), u)
        out[key] = u
    return out


# --------------------------------------------------------------------------
# vehicles (simple generic low-poly models; x = forward, z = up, road at z = 0)
# --------------------------------------------------------------------------
class Kit:
    def __init__(self):
        self.box = box_mesh("Kit_Box")
        self.cyl = cylinder_mesh("Kit_Wheel")
        self.sph = sphere_mesh("Kit_Sphere")
        for m in (self.box, self.cyl, self.sph):
            m.materials.append(principled("Kit_Default", (0.5, 0.5, 0.5)))
        self.rubber = principled("Rubber", (0.02, 0.02, 0.02), 0.0, 0.8)
        self.metal = principled("Rim", (0.7, 0.72, 0.75), 0.9, 0.3)
        self.glass = principled("Glass", (0.03, 0.05, 0.08), 0.2, 0.08)
        self.head = principled("Headlight", (0.9, 0.9, 0.85), 0.0, 0.1, 0.5)
        self.tail = principled("Taillight", (0.6, 0.02, 0.02), 0.0, 0.2, 0.5)
        self.chassis = principled("Chassis", (0.05, 0.05, 0.06), 0.3, 0.6)


def wheel(kit, name, parent, coll, x, y, r, width):
    w = make_object(name, kit.cyl, coll, kit.rubber, loc=(x, y, r), scale=(r, r, width), parent=parent,
                    rot=(math.pi / 2, 0, 0))
    w["radius"] = r
    make_object(name + "_spoke", kit.box, coll, kit.metal, scale=(1.75, 0.2, 1.06), parent=w)
    return w


def build_vehicle(kit, prefix, v, coll):
    root = make_empty(prefix, coll, loc=(-200, 0, -60))
    s = v.get("scale", 1.0)
    root.scale = (s, s, s)
    axles = [o / s for o, _ in v["axles"]]
    col = tuple(v["color"])
    paint = principled(f"{prefix}_Paint", col, 0.5, 0.25)
    B = kit.box
    t = v["type"]
    if t == "car":
        make_object(prefix + "_body", B, coll, paint, (0, 0, 0.62), (4.3, 1.8, 0.62), root)
        make_object(prefix + "_cabin", B, coll, kit.glass, (-0.3, 0, 1.17), (2.2, 1.62, 0.56), root)
        for yy in (-0.6, 0.6):
            make_object(prefix + f"_hl{yy}", B, coll, kit.head, (2.16, yy, 0.7), (0.04, 0.32, 0.12), root)
            make_object(prefix + f"_tl{yy}", B, coll, kit.tail, (-2.16, yy, 0.72), (0.04, 0.32, 0.1), root)
        r, wy, ww = 0.32, 0.82, 0.22
    elif t == "van":
        make_object(prefix + "_body", B, coll, paint, (0, 0, 1.22), (5.5, 2.0, 1.85), root)
        make_object(prefix + "_screen", B, coll, kit.glass, (2.76, 0, 1.62), (0.06, 1.8, 0.72), root)
        for yy in (-0.7, 0.7):
            make_object(prefix + f"_hl{yy}", B, coll, kit.head, (2.77, yy, 0.75), (0.04, 0.32, 0.14), root)
            make_object(prefix + f"_tl{yy}", B, coll, kit.tail, (-2.77, yy, 0.8), (0.04, 0.3, 0.14), root)
        r, wy, ww = 0.36, 0.92, 0.24
    elif t == "truck":
        over = v.get("label", "").startswith("OVER")
        cargo = principled(f"{prefix}_Cargo", (0.85, 0.3, 0.04) if over else (0.82, 0.83, 0.85), 0.1, 0.5)
        make_object(prefix + "_chassis", B, coll, kit.chassis, (0, 0, 0.62), (8.0, 1.1, 0.3), root)
        make_object(prefix + "_cab", B, coll, paint, (2.95, 0, 1.75), (2.0, 2.3, 2.3), root)
        make_object(prefix + "_screen", B, coll, kit.glass, (3.96, 0, 2.25), (0.06, 2.0, 0.9), root)
        make_object(prefix + "_cargo", B, coll, cargo, (-1.1, 0, 2.15), (5.7, 2.4, 2.6), root)
        for yy in (-0.85, 0.85):
            make_object(prefix + f"_hl{yy}", B, coll, kit.head, (3.97, yy, 1.0), (0.04, 0.35, 0.16), root)
            make_object(prefix + f"_tl{yy}", B, coll, kit.tail, (-3.97, yy, 1.0), (0.04, 0.3, 0.16), root)
        if v.get("label"):
            tm = principled(f"{prefix}_LabelMat", (0.97, 0.97, 0.97) if over else (0.04, 0.04, 0.06), 0.0, 0.5)
            size = 0.42 if over else 0.8
            for side, yy, rz in (("L", -1.215, 0.0), ("R", 1.215, math.pi)):
                add_text(prefix + f"_label{side}", v["label"], coll, size, tm, "CENTER", "CENTER", root,
                         (-1.1, yy, 2.15), (math.pi / 2, 0, rz))
        r, wy, ww = 0.5, 1.05, 0.34
    else:  # bicycle with rider
        rider = principled(f"{prefix}_Shirt", col, 0.0, 0.6)
        frame = principled(f"{prefix}_Frame", (0.85, 0.85, 0.9), 0.8, 0.3)
        make_object(prefix + "_top", B, coll, frame, (0.0, 0, 0.8), (0.9, 0.04, 0.04), root, (0, -0.15, 0))
        make_object(prefix + "_seat", B, coll, frame, (-0.28, 0, 0.6), (0.05, 0.04, 0.55), root, (0, 0.25, 0))
        make_object(prefix + "_fork", B, coll, frame, (0.48, 0, 0.58), (0.04, 0.04, 0.55), root, (0, -0.3, 0))
        make_object(prefix + "_legs", B, coll, rider, (-0.08, 0, 0.78), (0.14, 0.3, 0.55), root, (0, 0.2, 0))
        make_object(prefix + "_torso", B, coll, rider, (-0.1, 0, 1.28), (0.3, 0.38, 0.62), root, (0, -0.4, 0))
        make_object(prefix + "_helmet", kit.sph, coll, rider, (0.1, 0, 1.7), (0.13, 0.13, 0.13), root)
        r, wy, ww = 0.34, 0.0, 0.05
    for i, ax in enumerate(axles):
        for j, yy in enumerate((-wy, wy) if wy else (0.0,)):
            wheel(kit, f"{prefix}_Wheel_{i}{j}", root, coll, ax, yy, r, ww)
    return root


# --------------------------------------------------------------------------
# environment: daylight sky, sun, grass, river
# --------------------------------------------------------------------------
def build_sky(scene):
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    try:
        world.use_nodes = True
        nt = world.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputWorld")
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        mr = nt.nodes.new("ShaderNodeMapRange")
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        bg = nt.nodes.new("ShaderNodeBackground")
        nt.links.new(tc.outputs["Generated"], sep.inputs[0])      # view direction; Z = height above horizon
        mr.inputs["From Min"].default_value = -1.0
        mr.inputs["From Max"].default_value = 1.0
        nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
        el = ramp.color_ramp.elements
        el[0].position, el[0].color = 0.45, (0.30, 0.31, 0.29, 1)       # below the horizon
        el[1].position, el[1].color = 1.0, (0.16, 0.33, 0.72, 1)        # zenith
        for pos, col in ((0.5, (0.80, 0.86, 0.93)), (0.58, (0.45, 0.62, 0.88))):
            e = el.new(pos)
            e.color = (*col, 1)
        sky_col = ramp.outputs["Color"]
        try:                                  # soft clouds above the horizon
            cl = nt.nodes.new("ShaderNodeTexNoise")
            cl.inputs["Scale"].default_value = 2.2
            cl.inputs["Detail"].default_value = 6.0
            nt.links.new(tc.outputs["Generated"], cl.inputs["Vector"])
            dens = nt.nodes.new("ShaderNodeMapRange")
            dens.inputs["From Min"].default_value = 0.52
            dens.inputs["From Max"].default_value = 0.72
            dens.inputs["To Max"].default_value = 0.85
            nt.links.new(cl.outputs["Fac"], dens.inputs["Value"])
            above = nt.nodes.new("ShaderNodeMapRange")
            above.inputs["From Min"].default_value = 0.02
            above.inputs["From Max"].default_value = 0.18
            nt.links.new(sep.outputs["Z"], above.inputs["Value"])
            mask = nt.nodes.new("ShaderNodeMath")
            mask.operation = "MULTIPLY"
            nt.links.new(dens.outputs["Result"], mask.inputs[0])
            nt.links.new(above.outputs["Result"], mask.inputs[1])
            white = nt.nodes.new("ShaderNodeRGB")
            white.outputs[0].default_value = (0.95, 0.96, 0.98, 1.0)
            sky_col = _lerp(nt, sky_col, white.outputs[0], mask.outputs[0])
        except Exception as e:
            print("clouds skipped:", e)
        nt.links.new(sky_col, bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 1.0
        nt.links.new(bg.outputs[0], out.inputs["Surface"])
    except Exception as e:
        print("sky gradient skipped:", e)


def build_sun(coll):
    ld = bpy.data.lights.new("Sun", "SUN")
    ld.energy = 4.2
    ld.color = (1.0, 0.94, 0.84)            # warm late-morning light
    for attr, val in (("angle", math.radians(1.2)), ("shadow_cascade_max_distance", 120.0)):
        try:
            setattr(ld, attr, val)
        except Exception:
            pass
    ob = bpy.data.objects.new("Sun", ld)
    coll.objects.link(ob)
    ob.location = (-20, -30, 30)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector(SUN_DIRECTION).to_track_quat("-Z", "Y")


TREES = [  # (x, y, height) a few trees near the bridges, kept clear of the bridges, boards and camera lines
    (-29.5, 21.0, 8.0), (-33.0, 13.5, 6.5), (-24.0, 30.0, 8.5),
    (27.5, 22.0, 8.0), (33.0, 14.0, 6.5), (28.0, -23.5, 7.5), (36.0, -2.0, 7.0)]
# small bushes and river rocks (x, y, size); like the trees they keep clear of every camera line
BUSHES = [(-27.0, 12.0, 1.1), (-31.0, 25.5, 1.0), (24.5, 19.5, 0.9), (24.0, -21.0, 0.9), (33.5, -9.0, 1.1),
          (30.5, 1.5, 0.9)]
# the distant trees stand in neat groves with open meadows between them: (centre x, centre y, trees, kind)
GROVES = [(-42.0, 52.0, 5, "pine"), (-75.0, 78.0, 6, "broad"), (-55.0, 122.0, 5, "pine"), (-118.0, 98.0, 7, "pine"),
          (-95.0, 160.0, 6, "broad"), (-160.0, 135.0, 7, "pine"), (44.0, 58.0, 5, "broad"), (80.0, 88.0, 6, "pine"),
          (58.0, 132.0, 5, "broad"), (125.0, 108.0, 7, "pine"), (100.0, 172.0, 6, "broad"), (165.0, 145.0, 7, "pine"),
          (75.0, -22.0, 4, "broad"), (115.0, 8.0, 5, "pine")]
LONE_TREES = [(-35.0, 75.0), (-62.0, 40.0), (-20.0, 95.0), (34.0, 85.0), (62.0, 45.0), (22.0, 110.0),
              (95.0, 40.0), (-95.0, 55.0)]
ROCKS = [(-11.3, 16.0, 0.55), (-11.0, 22.5, 0.4), (11.4, 17.5, 0.5), (11.1, 25.0, 0.6), (11.6, -16.5, 0.45),
         (-11.5, 31.0, 0.5), (11.3, 33.0, 0.4)]
LAMPS = [(x, 7.0 + 2.55) for x in (-40.0, -28.0, 18.0, 30.0, 42.0)] + [(x, -7.0 + 2.55) for x in (-40.0, 18.0, 30.0, 42.0)]
TREE_GREENS = [(0.05, 0.16, 0.05), (0.08, 0.22, 0.06), (0.13, 0.27, 0.07), (0.04, 0.12, 0.045)]
TREE_AUTUMN = [(0.55, 0.28, 0.05), (0.62, 0.45, 0.08)]


def blob_mesh(name):
    """Faceted low-poly ball (flat shading) for round tree crowns, bushes and rocks."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0)
    bm.to_mesh(me)
    bm.free()
    return me


def _icosphere(subdiv=1):
    """Unit icosphere (pure Python, so it needs no bmesh): returns (verts, faces)."""
    t = (1.0 + 5 ** 0.5) / 2.0
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    v = [tuple(c / math.sqrt(sum(a * a for a in p)) for c in p) for p in v]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    for _ in range(subdiv):
        cache, nf = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                p = [(x + y) / 2 for x, y in zip(v[a], v[b])]
                n = math.sqrt(sum(c * c for c in p))
                v.append(tuple(c / n for c in p))
                cache[key] = len(v) - 1
            return cache[key]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return v, f


ICO = _icosphere(1)


class Forest:
    """Collects tree geometry into a few big meshes (one per material): trunks + crowns.
    Pines: a trunk and four star-shaped tiers of branches. Broadleaf: a trunk, two short limbs
    and a cluster of soft round leaf clumps."""
    LEAF_COLOURS = {"pine_dark": (0.035, 0.11, 0.05), "pine": (0.05, 0.15, 0.06), "broad": (0.10, 0.22, 0.05),
                    "broad_light": (0.16, 0.28, 0.06), "autumn": (0.55, 0.30, 0.06)}

    def __init__(self):
        self.parts = {k: ([], [], []) for k in list(self.LEAF_COLOURS) + ["bark"]}   # verts, faces, smooth flags

    def _add(self, part, verts, faces, smooth):
        vs, fs, sm = self.parts[part]
        base = len(vs)
        vs += verts
        fs += [tuple(base + i for i in f) for f in faces]
        sm += [smooth] * len(faces)

    def _prism(self, part, x, y, z0, z1, r0, r1, seg=6, lean=(0.0, 0.0)):
        verts = [(x + r0 * math.cos(2 * math.pi * k / seg), y + r0 * math.sin(2 * math.pi * k / seg), z0)
                 for k in range(seg)]
        verts += [(x + lean[0] + r1 * math.cos(2 * math.pi * k / seg), y + lean[1] + r1 * math.sin(2 * math.pi * k / seg),
                   z1) for k in range(seg)]
        faces = [(k, (k + 1) % seg, seg + (k + 1) % seg, seg + k) for k in range(seg)]
        faces.append(tuple(range(2 * seg - 1, seg - 1, -1)))
        self._add(part, verts, faces, False)

    def _tier(self, part, x, y, zb, zt, r, rot, points=9):
        """star-shaped cone: alternating long and short spokes look like branch tips."""
        n = 2 * points
        verts = []
        for k in range(n):
            a = rot + 2 * math.pi * k / n
            rr = r if k % 2 == 0 else 0.62 * r
            droop = -0.06 * r if k % 2 == 0 else 0.04 * r
            verts.append((x + rr * math.cos(a), y + rr * math.sin(a), zb + droop))
        verts += [(x, y, zt), (x, y, zb + 0.12 * (zt - zb))]
        faces = [(k, (k + 1) % n, n) for k in range(n)] + [((k + 1) % n, k, n + 1) for k in range(n)]
        self._add(part, verts, faces, False)

    def _blob(self, part, cx, cy, cz, r, squash=0.85, seed=0):
        v, f = ICO
        verts = []
        for i, (a, b, c) in enumerate(v):
            j = 1.0 + 0.10 * math.sin(i * 12.9898 + seed * 78.233)           # lumpy, not a perfect ball
            verts.append((cx + a * r * j, cy + b * r * j, cz + c * r * squash * j))
        self._add(part, verts, f, True)

    def pine(self, x, y, z0, h, seed, colour="pine"):
        self._prism("bark", x, y, z0 - 0.3, z0 + 0.42 * h, 0.05 * h, 0.03 * h)
        for t in range(4):
            zb = z0 + (0.20 + 0.18 * t) * h
            zt = zb + (0.34 - 0.03 * t) * h
            self._tier(colour, x, y, zb, min(zt, z0 + h), 0.30 * h * (1 - 0.21 * t), seed * 0.7 + t * 0.35)

    def broadleaf(self, x, y, z0, h, seed, colour="broad"):
        lean = (0.03 * h * math.cos(seed), 0.03 * h * math.sin(seed))
        self._prism("bark", x, y, z0 - 0.3, z0 + 0.62 * h, 0.06 * h, 0.035 * h, 7, lean)
        for k in range(2):                                     # two short limbs
            a = seed + k * 2.6
            self._prism("bark", x + lean[0] * 0.6, y + lean[1] * 0.6, z0 + 0.45 * h, z0 + 0.66 * h, 0.025 * h,
                        0.015 * h, 5, (0.16 * h * math.cos(a), 0.16 * h * math.sin(a)))
        cx, cy, cz = x + lean[0], y + lean[1], z0 + 0.66 * h
        self._blob(colour, cx, cy, cz, 0.30 * h, 0.85, seed)
        for k in range(4):
            a = seed * 1.7 + k * 1.57
            self._blob(colour, cx + 0.15 * h * math.cos(a), cy + 0.15 * h * math.sin(a),
                       cz + (-0.06 + 0.06 * (k % 2)) * h, (0.18 + 0.03 * (k % 2)) * h, 0.8, seed + k)
        self._blob(colour, cx, cy, cz + 0.2 * h, 0.2 * h, 0.85, seed + 9)

    def add(self, i, x, y, z0, h, kind=None):
        """kind: None = choose by index (about 60 % pines)."""
        kind = kind or ("broad" if i % 5 in (1, 3) else "pine")
        if kind == "pine":
            self.pine(x, y, z0, h, i, "pine_dark" if i % 3 == 0 else "pine")
        else:
            col = "autumn" if i in (118, 139) else ("broad_light" if i % 2 else "broad")
            self.broadleaf(x, y, z0, h * 0.85, i, col)

    def build(self, coll, haze=True):
        bark = principled("Bark", (0.16, 0.10, 0.06), 0.0, 0.9)
        for part, (verts, faces, smooth) in self.parts.items():
            if not faces:
                continue
            me = bpy.data.meshes.new(f"Trees_{part}")
            me.from_pydata(verts, [], faces)
            me.update()
            for poly, sm in zip(me.polygons, smooth):
                poly.use_smooth = sm
            if part == "bark":
                mat = bark
            else:
                col = self.LEAF_COLOURS[part]
                mat = principled(f"Leaves_{part}", col, 0.0, 0.85)
                if haze:
                    try:
                        rgb = mat.node_tree.nodes.new("ShaderNodeRGB")
                        rgb.outputs[0].default_value = (*col, 1.0)
                        mat.node_tree.links.new(_haze_chain(mat.node_tree, rgb.outputs[0], 60.0, 380.0, 0.6),
                                                mat.node_tree.nodes.get("BSDF").inputs["Base Color"])
                    except Exception as e:
                        print("tree haze skipped:", e)
            me.materials.append(mat)
            ob = bpy.data.objects.new(f"Trees_{part}", me)
            coll.objects.link(ob)


FOREST = None
FAR_TREES = []          # (x, y, base z, height, radius) of the distant trees, for the tests


def build_trees(coll):
    """Near trees (pines and broadleaf trees with trunks), bushes and rocks. The trees go into the
    shared Forest meshes, which build_landscape() finishes with the distant forest."""
    global FOREST
    FOREST = Forest()
    for i, (x, y, h) in enumerate(TREES):
        FOREST.add(i, x, y, -2.45, h, "broad" if i % 3 == 1 else "pine")
    blob = blob_mesh("Tree_Blob")
    bush_mats = [principled(f"Bush_{i}", c, 0.0, 0.85) for i, c in
                 enumerate(((0.07, 0.20, 0.05), (0.11, 0.25, 0.06), (0.30, 0.22, 0.05)))]
    for i, (x, y, r) in enumerate(BUSHES):
        make_object(f"Bush_{i:02d}", blob, coll, bush_mats[i % 3], loc=(x, y, -2.45 + 0.45 * r),
                    scale=(r * 1.2, r, r * 0.75), rot=(0, 0, 0.8 * i))
    stone = principled("Rock", (0.36, 0.35, 0.33), 0.0, 0.85)
    for i, (x, y, r) in enumerate(ROCKS):
        make_object(f"Rock_{i:02d}", blob, coll, stone, loc=(x, y, -2.42), scale=(r * 1.3, r, r * 0.6),
                    rot=(0.2, 0.1, 1.3 * i))


def build_lamps(coll, box):
    """Street lamps on the far side of the approach roads (switched off: it is daytime)."""
    pole = cylinder_mesh("Lamp_Pole", 8)
    metal = principled("Lamp_Metal", (0.32, 0.34, 0.36), 0.8, 0.35)
    glass = principled("Lamp_Glass", (0.85, 0.85, 0.80), 0.0, 0.2)
    for i, (x, y) in enumerate(LAMPS):
        ground = 1.22                                        # top of the road embankment
        yc = 7.0 if y > 0 else -7.0
        toward = -1.0 if y > yc else 1.0                      # arm reaches over the road
        root = make_empty(f"Lamp_{i:02d}", coll, loc=(x, y, ground))
        make_object(f"Lamp_{i:02d}_pole", pole, coll, metal, loc=(0, 0, 2.6), scale=(0.07, 0.07, 5.2), parent=root)
        make_object(f"Lamp_{i:02d}_arm", box, coll, metal, loc=(0, toward * 0.55, 5.15), scale=(0.08, 1.1, 0.08),
                    parent=root)
        make_object(f"Lamp_{i:02d}_head", box, coll, glass, loc=(0, toward * 1.05, 5.05), scale=(0.28, 0.5, 0.12),
                    parent=root)


def build_splash(coll, R):
    """Ripple rings + spray droplets where the broken span hits the water (driven by live_ml.py)."""
    fs = R["failure_seq"]
    ring = ring_mesh("Splash_Ring")
    drop = sphere_mesh("Splash_Drop", 1.0)
    y0 = LAYOUT["bridge_y"][fs["bridge"]]
    for i in range(3):
        make_object(f"Splash_Ring_{i}", ring, coll, fade_material(f"Splash_Ring_{i}_Mat", (0.85, 0.92, 0.95), 0.3),
                    loc=(fs["x_break"], y0, fs["water_z"] + 0.03), scale=(1e-4, 1e-4, 1e-4))
    for i in range(14):
        make_object(f"Splash_Drop_{i:02d}", drop, coll, fade_material(f"Splash_Drop_{i:02d}_Mat", (0.88, 0.94, 0.97), 0.3),
                    loc=(fs["x_break"], y0, fs["water_z"]), scale=(1e-4, 1e-4, 1e-4))


# split-screen cameras for the collapse (render_video.py puts them side by side: Pratt left, Howe right)
SPLIT_CAMS = {"pratt": {"loc": (14.0, -15.0, 5.0), "aim": (3.0, -6.5, 0.5), "lens": 28.0},
              "howe": {"loc": (14.0, 0.0, 5.0), "aim": (3.0, 7.5, 0.5), "lens": 28.0}}
SPLIT_RES = (960, 1080)


def build_split_cameras(coll, R, box):
    fs = R["failure_seq"]
    white = emission("HUD_White", (0.96, 0.97, 1.0), 1.0)
    grey = emission("HUD_Grey", (0.70, 0.75, 0.84), 1.0)
    card = card_material("HUD_Card", 0.55)
    aspect = SPLIT_RES[1] / SPLIT_RES[0]
    for key, c in SPLIT_CAMS.items():
        # its labels live in their own collection, hidden except while render_video.py renders this camera
        hud = new_collection(f"Split_{key}")
        for attr in ("hide_render", "hide_viewport"):
            try:
                setattr(hud, attr, True)
            except Exception:
                pass
        cd = bpy.data.cameras.new(f"Camera_Split_{key}")
        cd.lens = c["lens"]
        cd.clip_end = 3000
        try:
            cd.sensor_fit = "HORIZONTAL"
        except Exception:
            pass
        cam = bpy.data.objects.new(f"Camera_Split_{key}", cd)
        coll.objects.link(cam)
        cam.location = c["loc"]
        cam.rotation_mode = "QUATERNION"
        cam.rotation_quaternion = (Vector(c["aim"]) - Vector(c["loc"])).to_track_quat("-Z", "Y")
        hw = 2.0 * 18.0 / c["lens"]               # half width 2 m in front of the camera (36 mm sensor)
        hh = hw * aspect
        u = fs["u_stop"][key]
        failed = key == fs["bridge"]
        title = R["bridges"][key]["name"]
        line = (f"{u * 100:.0f}% of capacity  -  top chord buckles  -  COLLAPSES" if failed else
                f"{u * 100:.0f}% of capacity  -  WARNING  -  STILL STANDING")
        make_object(f"Split_{key}_card", box, hud, card, loc=(0, 0.83 * hh, -2.02), scale=(1.9 * hw, 0.3 * hh, 0.001),
                    parent=cam)
        make_object(f"Split_{key}_stripe", box, hud, emission(f"Board_{key}_accent", BOARD_ACCENT[key], 1.5),
                    loc=(0, 0.975 * hh, -2.015), scale=(1.9 * hw, 0.012 * hh, 0.001), parent=cam)
        add_text(f"Split_{key}_title", title, hud, 0.085 * hh, white, "CENTER", "TOP", parent=cam,
                 loc=(0, 0.95 * hh, -2.0))
        add_text(f"Split_{key}_line", line, hud, 0.04 * hh,
                 emission(f"Split_{key}_line_mat", (1.0, 0.35, 0.25) if failed else (0.45, 0.95, 0.5), 1.2),
                 "CENTER", "TOP", parent=cam, loc=(0, 0.79 * hh, -2.0))


# --------------------------------------------------------------------------
# roadside display board (bridge name + live stress), standing beside each bridge's entrance
# --------------------------------------------------------------------------
BOARD_ACCENT = {"pratt": (0.15, 0.49, 0.88), "howe": (0.96, 0.45, 0.19)}     # same blue/orange as the charts


def board_position(key, R, y0):
    """Centre of the board panel (world) and the ground level under it (top of the embankment)."""
    bd = LAYOUT["board"]
    nodes = {n["id"]: n for n in R["bridges"][key]["nodes"]}
    ground = nodes[R["bridges"][key]["top_joints"][0]]["z"] + LAYOUT["deck_lift"] - 0.3
    y = y0 - LAYOUT["deck_width"] / 2 - bd["offset"]
    return Vector((bd["x"], y, ground + bd["clear"][key] + bd["h"] / 2)), ground


def build_board(key, R, y0, look, coll, box):
    bd = LAYOUT["board"]
    centre, ground = board_position(key, R, y0)
    root = make_empty(f"Board_{key}", coll, loc=centre)
    d = look - centre
    root.rotation_euler = (0.0, 0.0, math.atan2(d.x, -d.y))     # board front (-Y) faces the camera
    w, h = bd["w"], bd["h"]
    frame = principled("Board_Frame", (0.30, 0.31, 0.33), 0.7, 0.4)
    panel = principled("Board_Panel", (0.012, 0.014, 0.02), 0.2, 0.35)
    make_object(f"Board_{key}_frame", box, coll, frame, loc=(0, 0.03, 0), scale=(w + 0.16, 0.10, h + 0.16), parent=root)
    make_object(f"Board_{key}_panel", box, coll, panel, loc=(0, -0.03, 0), scale=(w, 0.06, h), parent=root)
    make_object(f"Board_{key}_stripe", box, coll, emission(f"Board_{key}_accent", BOARD_ACCENT[key], 1.5),
                loc=(0, -0.065, h / 2 - 0.06), scale=(w, 0.01, 0.07), parent=root)
    post_h = bd["clear"][key] + 0.3
    for i, px in enumerate((-w / 2 + 0.6, w / 2 - 0.6)):
        make_object(f"Board_{key}_post{i}", box, coll, frame, loc=(px, 0.03, -h / 2 - post_h / 2 + 0.15),
                    scale=(0.12, 0.12, post_h), parent=root)
    face = (math.pi / 2, 0.0, 0.0)          # text lies in the board plane, facing -Y (the front)
    rows = bd["rows"]

    def led(name, body, colr, strength=1.6):
        x, z, size = rows[name]
        return add_text(f"Board_{key}_{name}", body, coll, size, emission(f"Board_{key}_{name}_mat", colr, strength),
                        "LEFT", "TOP", parent=root, loc=(x, -0.075, z), rot=face)

    led("name", R["bridges"][key]["name"], (0.97, 0.97, 1.0))
    mz, mh = bd["meter_z"], bd["meter_h"]
    make_object(f"Board_{key}_track", box, coll, emission("Board_Track", (0.10, 0.11, 0.14), 1.0),
                loc=(bd["meter_x"] + bd["meter_w"] / 2, -0.07, mz), scale=(bd["meter_w"], 0.01, mh), parent=root)
    make_object(f"Board_{key}_fill", box, coll, emission(f"Board_{key}_fill_mat", (0.3, 0.65, 1.0), 1.6),
                loc=(bd["meter_x"] + 0.005, -0.075, mz), scale=(0.01, 0.01, mh), parent=root)
    tick = bd["meter_x"] + bd["meter_w"] / bd["meter_max"]
    make_object(f"Board_{key}_tick", box, coll, emission("Board_Tick", (0.95, 0.95, 0.95), 1.2),
                loc=(tick, -0.08, mz), scale=(0.03, 0.01, mh + 0.14), parent=root)
    led("pct", "0%", (0.3, 0.65, 1.0))
    led("status", "NO LOAD", (0.6, 0.65, 0.72))
    led("load", "", (0.80, 0.84, 0.90), 1.3)
    led("crit", "", (0.62, 0.67, 0.76), 1.3)

    # live influence-line graph: stress in the critical bar for the heaviest vehicle at every position on
    # the span (curve), with a dot where that vehicle is right now. live_ml.py updates curve, dot and label.
    led("graph", "", (0.62, 0.67, 0.76), 1.3)
    g = bd["graph"]
    gw = g["x1"] - g["x0"]
    make_object(f"Board_{key}_graph_axis", box, coll, emission("Board_Track", (0.10, 0.11, 0.14), 1.0),
                loc=(g["x0"] + gw / 2, -0.07, g["z0"] - 0.01), scale=(gw, 0.01, 0.02), parent=root)
    z100 = g["z0"] + g["h"] / g["umax"]
    make_object(f"Board_{key}_graph_100", box, coll, emission("Board_Graph100", (0.75, 0.22, 0.18), 1.2),
                loc=(g["x0"] + gw / 2, -0.072, z100), scale=(gw, 0.01, 0.012), parent=root)
    add_text(f"Board_{key}_graph_100_label", "100%", coll, 0.11, emission("Board_Graph100", (0.75, 0.22, 0.18), 1.2),
             "RIGHT", "TOP", parent=root, loc=(g["x1"], -0.075, z100 - 0.025), rot=face)
    for i, xm in enumerate((-10.0, 10.0)):            # bridge ends on the graph's x axis
        gx = g["x0"] + (xm - g["span"][0]) / (g["span"][1] - g["span"][0]) * gw
        make_object(f"Board_{key}_graph_end{i}", box, coll, emission("Board_Track", (0.10, 0.11, 0.14), 1.0),
                    loc=(gx, -0.07, g["z0"] + g["h"] / 2), scale=(0.015, 0.01, g["h"]), parent=root)
    try:
        cu = bpy.data.curves.new(f"Board_{key}_curve", type="CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth = 0.022
        cu.bevel_resolution = 0
        sp = cu.splines.new("POLY")
        sp.points.add(g["n"] - 1)
        for i, pt in enumerate(sp.points):
            pt.co = (g["x0"] + gw * i / (g["n"] - 1), -0.085, g["z0"], 1.0)
        cob = bpy.data.objects.new(f"Board_{key}_curve", cu)
        cob.data.materials.append(emission(f"Board_{key}_curve_mat", BOARD_ACCENT[key], 2.0))
        coll.objects.link(cob)
        cob.parent = root
    except Exception as e:
        print("graph curve skipped:", e)
    dot = sphere_mesh(f"Board_{key}_dot_mesh", 0.07)
    make_object(f"Board_{key}_dot", dot, coll, emission("Board_Dot", (1.0, 1.0, 1.0), 2.0),
                loc=(g["x0"], -0.1, g["z0"]), parent=root)
    return root


# --------------------------------------------------------------------------
# main build
# --------------------------------------------------------------------------
def build():
    project = find_project_dir()
    with open(os.path.join(project, "results_traffic.json"), "r", encoding="utf-8") as f:
        R = json.load(f)
    R["layout"] = LAYOUT
    W = LAYOUT["deck_width"]

    # ---------------- failure sequence: when, which bar, where the span breaks ----------------
    stop = int(R["overload"].get("stop_frame", R["frame_end"] - 120))
    seq = {"fail": stop}
    seq["buckle"] = seq["fail"] + FAILURE["alarm"]
    seq["collapse"] = seq["buckle"] + FAILURE["buckle"]
    seq["impact"] = seq["collapse"] + FAILURE["fall"]
    seq["settle"] = seq["impact"] + FAILURE["settle"]
    seq["end"] = seq["settle"] + FAILURE["outro"]
    fails = R["overload"].get("fails", "Pratt").lower()
    u_stop = critical_bars(R, stop)
    crit = {k: int(max(range(len(u)), key=lambda j: u[j])) for k, u in u_stop.items()}
    Bf = R["bridges"][fails]
    nodes_f = {n["id"]: n for n in Bf["nodes"]}
    cb = Bf["bars"][crit[fails]]
    x_break = (nodes_f[cb["start"]]["x"] + nodes_f[cb["end"]]["x"]) / 2
    # bars that cross the break line: the failing bar splits in two, the others stay with one half
    cross = {}
    for i, bar in enumerate(b_ for b_ in Bf["bars"]
                            if (nodes_f[b_["start"]]["x"] - x_break) * (nodes_f[b_["end"]]["x"] - x_break) < 0
                            and b_["id"] != cb["id"]):
        cross[str(bar["id"])] = "R" if bar["kind"] == "bottom_chord" else "L"
    supports = sorted(Bf["nodes"], key=lambda n: n["x"])
    R["failure_seq"] = {**seq, "bridge": fails, "bar": cb["id"], "x_break": x_break, "cross": cross,
                        "crit_bar": crit, "u_stop": {k: float(max(u)) for k, u in u_stop.items()},
                        "pivots": [[supports[0]["x"], supports[0]["z"]], [supports[-1]["x"], supports[-1]["z"]]],
                        "bow": BOW_MAX, "kink_sag": KINK_SAG, "water_z": -2.40, "rest_z": -2.62,
                        "fall_len": FAILURE["fall"], "settle_len": FAILURE["settle"]}
    R["frame_end"] = seq["end"]
    for ph_ in R["phases"]:
        if ph_["end"] > stop:
            ph_["end"] = seq["end"] + 1

    clear_scene()
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, R["frame_end"]
    scene.render.fps = R["fps"]

    box = box_mesh("BarUnit")
    joint = sphere_mesh("JointUnit", 0.12)
    steel = principled("Steel_Neutral", (0.45, 0.47, 0.50), 0.8, 0.35)
    box.materials.append(steel)
    joint.materials.append(steel)
    concrete = principled("Concrete", (0.55, 0.54, 0.52), 0.0, 0.8)
    curb = principled("Curb", (0.68, 0.67, 0.64), 0.0, 0.75)
    asphalt = principled("Asphalt", (0.045, 0.047, 0.052), 0.0, 0.6)
    bank = grass_material()               # embankments blend into the surrounding grass
    bike_green = principled("BikeLane", (0.06, 0.32, 0.12), 0.0, 0.6)
    line_white = principled("LaneLine", (0.85, 0.85, 0.82), 0.0, 0.5)
    strip_mats = {"Deck": asphalt, "BikeLane": bike_green, "LaneLine": line_white, "CurbL": curb, "CurbR": curb}

    for key, y0 in LAYOUT["bridge_y"].items():
        B = R["bridges"][key]
        Key = key.capitalize()
        coll = new_collection(f"{Key}_Bridge")
        nodes = {n["id"]: n for n in B["nodes"]}
        tops = B["top_joints"]
        z_end = [nodes[tops[0]]["z"] + LAYOUT["deck_lift"], nodes[tops[-1]]["z"] + LAYOUT["deck_lift"]]

        def P(nid, sy):
            return Vector((nodes[nid]["x"], sy, nodes[nid]["z"]))

        sides = (("L", y0 - W / 2), ("R", y0 + W / 2))
        for bar in B["bars"]:
            thick = LAYOUT["chord_size"] if ("chord" in bar["kind"] or bar["kind"] == "end_post") else LAYOUT["web_size"]
            mat = bar_material(f"{Key}_Bar_{bar['id']:02d}_Mat")
            for side, sy in sides:
                ob = make_object(f"{Key}_Bar_{bar['id']:02d}_{side}", box, coll, mat)
                place_bar(ob, P(bar["start"], sy), P(bar["end"], sy), thick)
        for nid in nodes:
            for side, sy in sides:
                make_object(f"{Key}_Joint_{nid:02d}_{side}", joint, coll, steel, loc=P(nid, sy))
            ob = make_object(f"{Key}_Cross_{nid:02d}", box, coll, steel)
            ob["thick"] = 0.12 if nid in tops else 0.07
            a, b = P(nid, y0 - W / 2), P(nid, y0 + W / 2)
            if nid in tops:
                a.z += LAYOUT["cross_lift"]
                b.z += LAYOUT["cross_lift"]
            place_bar(ob, a, b, ob["thick"])

        # deck, bike lane, lane line and curbs (all follow the sagging deck, moved by live_ml.py)
        # (the break line x_break appears twice with no face between, so the deck can split there)
        xs = [R["deck"]["ends_x"][0] - 0.2] + [nodes[t]["x"] for t in tops] + [R["deck"]["ends_x"][1] + 0.2]
        zs = [z_end[0]] + [nodes[t]["z"] + LAYOUT["deck_lift"] for t in tops] + [z_end[1]]
        gi = max(i for i, x in enumerate(xs) if x < x_break)
        zb = zs[gi] + (zs[gi + 1] - zs[gi]) * (x_break - xs[gi]) / (xs[gi + 1] - xs[gi])
        xs = xs[:gi + 1] + [x_break, x_break] + xs[gi + 1:]
        zs = zs[:gi + 1] + [zb, zb] + zs[gi + 1:]
        for name, ya, yb, dz, thick in LAYOUT["strips"]:
            ob = strip_mesh(f"{Key}_{name}", coll, xs, zs, y0, ya, yb, dz, strip_mats[name], gap=gi + 1)
            if thick > 0:
                ob.modifiers.new("Thickness", "SOLIDIFY").thickness = thick
        if key == fails:              # the failing bar's buckled shape: two tube pieces per side (left | right)
            for side, sy in sides:
                tube_mesh(f"{Key}_Buckle_{side}", coll, bpy.data.materials.get(f"{Key}_Bar_{cb['id']:02d}_Mat"), 2, 9)

        # abutments, bearings, approach roads (bike lane, line, curbs) and embankments
        for sx, ze in ((-1, z_end[0]), (1, z_end[1])):
            make_object(f"{Key}_Abutment_{sx}", box, coll, concrete,
                        loc=(sx * 11.5, y0, (ze - 0.18 - 2.45) / 2), scale=(2.6, W + 1.2, ze - 0.18 + 2.45))
            for side, sy in sides:
                make_object(f"{Key}_Bearing_{sx}{side}", box, coll, concrete, loc=(sx * 10.05, sy, -0.32),
                            scale=(0.55, 0.55, 0.4))
            x_out = R["deck"]["road_end"] if sx > 0 else R["deck"]["road_start"]
            mid, length = (sx * 10.2 + x_out) / 2, abs(x_out - sx * 10.2)
            make_object(f"{Key}_Road_{sx}", box, coll, asphalt, loc=(mid, y0, ze - 0.15), scale=(length, W, 0.3))
            make_object(f"{Key}_RoadBike_{sx}", box, coll, bike_green, loc=(mid, y0 - 1.67, ze + 0.004),
                        scale=(length, 0.5, 0.01))
            make_object(f"{Key}_RoadLine_{sx}", box, coll, line_white, loc=(mid, y0 - 1.38, ze + 0.006),
                        scale=(length, 0.08, 0.01))
            for cy in (-2.01, 2.01):
                make_object(f"{Key}_RoadCurb_{sx}_{cy}", box, coll, curb, loc=(mid, y0 + cy, ze + 0.075),
                            scale=(length, 0.18, 0.15))
            make_object(f"{Key}_Embankment_{sx}", box, coll, bank,
                        loc=((sx * 12.8 + x_out) / 2, y0, (ze - 0.3 - 2.45) / 2),
                        scale=(abs(x_out - sx * 12.8), W + 4.0, ze - 0.3 + 2.45))

    # ---------------- traffic ----------------
    kit = Kit()
    for key in LAYOUT["bridge_y"]:
        coll = new_collection(f"{key.capitalize()}_Traffic")
        for v in R["vehicles"]:
            build_vehicle(kit, f"{key.capitalize()}_VEH_{v['name']}", v, coll)

    # test truck, parked out of shot right of the front road (for the live demo)
    test_coll = new_collection("Test_Truck")
    yp = LAYOUT["bridge_y"]["pratt"]
    z_park = R["bridges"]["pratt"]["nodes"][R["bridges"]["pratt"]["top_joints"][-1]]["z"] + LAYOUT["deck_lift"]
    tt_w = float(R["test_truck"]["weight_t"])
    tt_v = {"type": "truck", "axles": R["test_truck"]["axles"], "color": [0.45, 0.15, 0.75], "label": f"TEST {tt_w:.0f} t"}
    tt = build_vehicle(kit, "TEST_TRUCK", tt_v, test_coll)
    TT_X, TT_Y = 36.0, yp - W / 2 - 5.0
    tt.location = (TT_X, TT_Y, z_park)
    for ch in tt.children:
        if "radius" in ch:
            del ch["radius"]                      # the test truck's wheels do not spin
    tt["weight_t"] = tt_w
    try:
        tt.id_properties_ui("weight_t").update(min=0.0, max=60.0, description="Test truck weight (tonnes)")
    except Exception:
        pass
    make_object("Test_Truck_Pad", box, test_coll, concrete, loc=(TT_X, TT_Y, (z_park - 2.45) / 2),
                scale=(10.0, 3.6, z_park + 2.45))

    # ---------------- environment ----------------
    env = new_collection("Scene_Setup")
    build_sky(scene)
    build_sun(env)
    make_object("Ground", box, env, grass_material(), loc=(0, 0, -2.5), scale=(2000, 2000, 0.1))
    make_object("River", box, env, water_material(R["frame_end"]), loc=(0, 0, -2.42), scale=(20.4, 2000, 0.04))
    build_trees(env)                       # near trees, bushes, rocks (trees go into the shared forest meshes)
    build_lamps(env, box)
    build_landscape(env)                   # hills, distant forest, river banks; builds all tree meshes
    build_splash(env, R)

    # ---------------- camera: wide 3/4 view -> drift -> push in on the failing bar -> wide outro ----------------
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = LENS
    cam_data.clip_end = 3000
    cam = bpy.data.objects.new("Camera", cam_data)
    env.objects.link(cam)
    target = make_empty("Camera_Target", env)
    con = cam.constraints.new("TRACK_TO")
    con.target = target
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    scene.camera = cam
    ph = [p["start"] for p in R["phases"]]
    moments = {"start": 1, "truck": ph[1], "jam": ph[2], "heavy": ph[3], "failure": seq["fail"], "end": seq["settle"]}
    wide = [(moments[name], cl, tl) for name, cl, tl in SHOTS]
    yf = LAYOUT["bridge_y"][fails]
    end_c, end_t = Vector(SHOTS[-1][1]), Vector(SHOTS[-1][2])
    close = [
        (seq["buckle"], SHOTS[4][1], SHOTS[4][2]),                                             # hold during the alarm
        (seq["buckle"] + 40, (x_break - 2.3, yf - 7.6, 1.55), (x_break, yf - 2.0, 0.75)),     # close on the bar
        (seq["collapse"], (x_break - 2.0, yf - 7.0, 1.45), (x_break, yf - 2.0, 0.7)),
        (seq["collapse"] + 35, (-14.0, yf - 20.0, 6.5), (-1.0, yf + 3.0, -0.6)),               # pull back for the fall
        (seq["end"], tuple(end_c + (end_c - end_t).normalized() * 1.5), tuple(end_t)),          # slow drift back
    ]
    shots = sorted(wide + close, key=lambda s_: s_[0])
    for f, cl, tl in shots:
        cam.location = cl
        cam.keyframe_insert("location", frame=f)
        target.location = tl
        target.keyframe_insert("location", frame=f)
    cam.location, target.location = shots[0][1], shots[0][2]
    build_split_cameras(env, R, box)

    # ---------------- roadside display boards: bridge name + live ML stress, next to each bridge ----------------
    boards = new_collection("Display_Boards")
    look = sum((Vector(cl) for _, cl, _ in wide), Vector()) / len(wide)    # boards face the average wide shot
    for key, y0 in LAYOUT["bridge_y"].items():
        build_board(key, R, y0, look, boards, box)

    # ---------------- HUD: small cards in the corners ----------------
    hud = new_collection("HUD")
    white = emission("HUD_White", (0.96, 0.97, 1.0), 1.0)
    grey = emission("HUD_Grey", (0.70, 0.75, 0.84), 1.0)
    amber = emission("HUD_Phase", (1.0, 0.80, 0.35), 1.0)
    dark = emission("HUD_MeterBack", (0.12, 0.14, 0.18), 1.0)
    card = card_material("HUD_Card", 0.55)

    def text(name, body, fx, fy, size, mat, align_x="LEFT"):
        return add_text(name, body, hud, size * HH, mat, align_x, "TOP", parent=cam, loc=(fx * HW, fy * HH, -2.0))

    def rect(name, fx0, fy0, fx1, fy1, mat, z=-2.0):
        return make_object(name, box, hud, mat, loc=((fx0 + fx1) / 2 * HW, (fy0 + fy1) / 2 * HH, z),
                           scale=(abs(fx1 - fx0) * HW, abs(fy1 - fy0) * HH, 0.001), parent=cam)

    m = R["model"]["metrics"]
    r2 = m.get("pratt", {}).get("influence_force_R2", 0)
    # top left: title + phase
    rect("HUD_Card_Title", -0.98, 0.975, -0.30, 0.785, card, -2.02)
    text("HUD_Title", "LIVE ML STRESS PREDICTION", -0.955, 0.945, 0.06, white)
    text("HUD_Subtitle", f"Pratt vs Howe  |  same traffic  |  NN test R2 {r2:.3f}  |  sag x{R['deformation_scale']:g}",
         -0.955, 0.872, 0.033, grey)
    text("HUD_Phase", "", -0.955, 0.832, 0.042, amber)
    # top right: colour legend + model accuracy (the per-bridge numbers are on the boards in the scene)
    rect("HUD_Card_Legend", 0.50, 0.975, 0.98, 0.66, card, -2.02)
    text("HUD_Legend_Title", "Bar colour = ML-predicted utilisation", 0.52, 0.948, 0.029, grey)
    legend = [("0-100 MPa   safe", (0.03, 0.22, 0.68)), ("100-180 MPa   moderate", (0.45, 0.62, 0.08)),
              ("180-250 MPa   warning", (0.90, 0.45, 0.04)), ("> 250 MPa   failure", (0.78, 0.02, 0.02))]
    for i, (label, colr) in enumerate(legend):
        fy = 0.895 - i * 0.05
        rect(f"HUD_Legend_Swatch_{i}", 0.525, fy - 0.004, 0.545, fy - 0.034, emission(f"Legend_{i}", colr, 1.0))
        text(f"HUD_Legend_Text_{i}", label, 0.562, fy, 0.031, white)
    text("HUD_Model", "solid bar = tension (pulled)   dashed = compression", 0.52, 0.70, 0.026, grey)

    # centre-bottom banner: a short title card at the start of each phase and when the bridge fails
    fs = R["failure_seq"]
    red = (0.95, 0.22, 0.15)
    banners = [[1, 75, "LIVE ML STRESS: PRATT vs HOWE", "same bridges, same traffic - bar colours computed every frame",
                (0.30, 0.65, 1.0)]]
    for p_ in R["phases"][1:]:
        cap_ = p_["caption"].split("  ", 1)[-1]
        banners.append([p_["start"], 60, f"PHASE {p_['caption'].split('/')[0]}", cap_, (1.0, 0.80, 0.35)])
    fname = R["bridges"][fs["bridge"]]["name"]
    banners.append([fs["fail"], fs["collapse"] - fs["fail"], f"{fname}: {fs['u_stop'][fs['bridge']] * 100:.0f}% OF CAPACITY",
                    "the top chord is overloaded and starts to buckle", red])
    R["banners"] = banners
    ban = make_empty("HUD_Banner", hud, loc=(0, -0.70 * HH, -2.0))
    ban.parent = cam
    ban.location = (0, -0.70 * HH, -2.0)
    ban.scale = (1e-4, 1e-4, 1e-4)
    make_object("HUD_Banner_card", box, hud, card, loc=(0, 0, -0.02), scale=(1.15 * HW, 0.2 * HH, 0.001), parent=ban)
    make_object("HUD_Banner_stripe", box, hud, emission("HUD_Banner_accent", (0.30, 0.65, 1.0), 1.5),
                loc=(0, 0.1 * HH - 0.004, -0.015), scale=(1.15 * HW, 0.012 * HH, 0.001), parent=ban)
    add_text("HUD_Banner_title", "", hud, 0.058 * HH, white, "CENTER", "CENTER", parent=ban, loc=(0, 0.032 * HH, 0))
    add_text("HUD_Banner_sub", "", hud, 0.034 * HH, grey, "CENTER", "CENTER", parent=ban, loc=(0, -0.045 * HH, 0))

    # final comparison card (after the collapse)
    cmp_ = make_empty("HUD_Compare", hud, loc=(0, -0.58 * HH, -2.0))
    cmp_.parent = cam
    cmp_.location = (0, -0.58 * HH, -2.0)
    cmp_.scale = (1e-4, 1e-4, 1e-4)
    up, uh = fs["u_stop"]["pratt"], fs["u_stop"]["howe"]
    make_object("HUD_Compare_card", box, hud, card_material("HUD_Card_Strong", 0.72), loc=(0, 0, -0.02),
                scale=(1.6 * HW, 0.36 * HH, 0.001), parent=cmp_)
    add_text("HUD_Compare_head", f"SAME {R['overload']['weight_t']:g} t TRUCK  -  SAME JOINTS  -  ONLY THE DIAGONALS DIFFER", hud, 0.04 * HH, white,
             "CENTER", "CENTER", parent=cmp_, loc=(0, 0.115 * HH, 0))
    add_text("HUD_Compare_pratt", f"PRATT  {up * 100:.0f}%  ->  COLLAPSED", hud, 0.06 * HH,
             emission("HUD_Compare_red", red, 1.3), "CENTER", "CENTER", parent=cmp_, loc=(-0.42 * HW, -0.02 * HH, 0))
    add_text("HUD_Compare_howe", f"HOWE  {uh * 100:.0f}%  ->  STANDING", hud, 0.06 * HH,
             emission("HUD_Compare_green", (0.40, 0.92, 0.45), 1.3), "CENTER", "CENTER", parent=cmp_,
             loc=(0.42 * HW, -0.02 * HH, 0))
    add_text("HUD_Compare_note", "Pratt diagonals are pulled, Howe diagonals are pushed - the load takes a different path",
             hud, 0.03 * HH, grey, "CENTER", "CENTER", parent=cmp_, loc=(0, -0.13 * HH, 0))

    # ---------------- render settings ----------------
    engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        if eng in engines:
            scene.render.engine = eng
            break
    for attr, val in (("use_bloom", False), ("use_gtao", True), ("gtao_distance", 1.2), ("use_ssr", False),
                      ("use_soft_shadows", True), ("use_motion_blur", False), ("taa_render_samples", 32),
                      ("shadow_cascade_size", "1024"), ("use_raytracing", False)):
        try:
            setattr(scene.eevee, attr, val)
        except Exception:
            pass
    for vt, looks in (("AgX", ("AgX - Medium High Contrast", "Medium High Contrast")),
                      ("Filmic", ("Medium High Contrast",))):
        try:
            scene.view_settings.view_transform = vt
        except Exception:
            continue
        for lk in looks:
            try:
                scene.view_settings.look = lk
                break
            except Exception:
                pass
        break
    scene.render.use_lock_interface = True        # safe for the per-frame live script while rendering
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    scene.render.filepath = "//renders/traffic_demo"
    try:
        if hasattr(scene.render.image_settings, "media_type"):
            scene.render.image_settings.media_type = "VIDEO"
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
    except Exception:
        scene.render.image_settings.file_format = "PNG"

    # viewport: look through the camera, real lighting, no helper lines/grid (looks like the render)
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type != "VIEW_3D":
                continue
            for space in area.spaces:
                if space.type != "VIEW_3D":
                    continue
                space.shading.type = "RENDERED"
                space.region_3d.view_perspective = "CAMERA"
                ov = space.overlay
                for attr in ("show_relationship_lines", "show_floor", "show_axis_x", "show_axis_y", "show_axis_z",
                             "show_extras", "show_cursor", "show_object_origins", "show_text"):
                    try:
                        setattr(ov, attr, False)
                    except Exception:
                        pass

    # ---------------- store data + live ML engine inside the .blend, start it ----------------
    bpy.data.texts.new("bridge_ml_data.json").from_string(json.dumps(R))
    with open(os.path.join(project, "live_ml.py"), "r", encoding="utf-8") as f:
        src = f.read()
    txt = bpy.data.texts.new("live_ml.py")
    txt.from_string(src)
    txt.use_module = True                         # re-registers on file open (if auto-run is allowed)
    exec(compile(src, "live_ml.py", "exec"), {"__name__": "live_ml"})
    scene.frame_set(1)

    try:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(project, "bridge_traffic.blend"))
        saved = True
    except Exception as e:
        print("Could not save the .blend automatically:", e)
        saved = False
    print(f"Built the live traffic scene ({'saved bridge_traffic.blend' if saved else 'not saved'}). "
          "Press Space to play.")
    return {"project": project, "saved": saved, "frames": R["frame_end"]}


result = build()
