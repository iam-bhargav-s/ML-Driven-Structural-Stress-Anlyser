"""
Blender: render one PNG per traffic phase (at that phase's highest stress) and four of the failure
sequence into renders/.

Run AFTER build_bridges.py, in the same Blender file:
  Scripting tab > Open > render_stills.py > Run Script
(Blender is busy for a minute or two while it renders.)
"""
import json
import os

import bpy

txt = bpy.data.texts.get("bridge_ml_data.json")
if txt is None:
    raise RuntimeError("Run build_bridges.py first (it stores the data inside the .blend).")
R = json.loads(txt.as_string())
proj = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else r"D:\clg\arvr proj"
out_dir = os.path.join(proj, "renders")
os.makedirs(out_dir, exist_ok=True)

scene = bpy.context.scene
img = scene.render.image_settings
old_path, old_fmt = scene.render.filepath, img.file_format
timeline = R["bridges"]["pratt"]["peak_utilisation_timeline"]
names = ["1_light_traffic", "2_truck", "3_traffic_jam", "4_overloaded_truck"]
try:
    if hasattr(img, "media_type"):          # Blender 5.x
        img.media_type = "IMAGE"
    img.file_format = "PNG"
    for ph, name in zip(R["phases"], names):
        a, b = ph["start"], min(ph["end"], R["frame_end"])
        seg = timeline[a - 1:b - 1]
        frame = a + max(range(len(seg)), key=lambda i: seg[i]) if seg else a
        scene.frame_set(frame)
        scene.render.filepath = os.path.join(out_dir, f"traffic_{name}.png")
        bpy.ops.render.render(write_still=True)
        print("saved", scene.render.filepath, "(frame", frame, ")")
    fs = R.get("failure_seq")
    if fs:                                   # the failure sequence: buckling close-up, the fall, the final card
        for name, frame in (("5_buckling_closeup", fs["buckle"] + 50), ("6_collapse", fs["impact"] - 12),
                            ("7_splash", fs["impact"] + 10), ("8_comparison", fs["end"] - 20)):
            scene.frame_set(frame)
            scene.render.filepath = os.path.join(out_dir, f"traffic_{name}.png")
            bpy.ops.render.render(write_still=True)
            print("saved", scene.render.filepath, "(frame", frame, ")")
finally:
    scene.render.filepath = old_path
    try:
        if hasattr(img, "media_type"):
            img.media_type = "VIDEO"
        img.file_format = old_fmt
    except Exception:
        pass
print("Stills saved in", out_dir)
