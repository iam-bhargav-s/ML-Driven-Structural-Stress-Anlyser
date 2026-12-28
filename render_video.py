"""Safe, resumable render of the traffic animation (run by render_video.bat, no Blender window needed).

    blender -b -y bridge_traffic.blend --python render_video.py -- [full|fast]

1. Renders every frame to renders/frames_<version>/frame_0001.png ... with lighter EEVEE settings (no ray
   tracing, fewer samples), which avoids the GPU crash seen when rendering straight to MP4 from
   the Blender window. 'full' also turns on a little motion blur; 'fast' = half size, quick test.
2. During the collapse the video is a split screen: the Pratt camera (left) and the Howe camera
   (right) are rendered at half width and joined side by side.
3. Frames that already exist are skipped, so if Blender stops, just run it again to continue.
4. When all frames exist, joins them into renders/traffic_demo_XXXX-YYYY.mp4 (30 fps, H.264).
"""
import bpy, os, sys, glob, json

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
FAST = "fast" in argv

scene = bpy.data.scenes[0]
for s in bpy.data.scenes:
    if s.camera is not None:
        scene = s
        break
project = os.path.dirname(bpy.data.filepath)
out_dir = os.path.join(project, "renders")

# ---- make sure the live ML engine is running (it colours the bars every frame) ----
names = [getattr(h, "__name__", "") for h in bpy.app.handlers.frame_change_pre]
if "bridge_live_ml_frame" not in names:
    txt = bpy.data.texts.get("live_ml.py")
    if txt is None:
        raise SystemExit("live_ml.py text block not found - run build_bridges.py in Blender first")
    exec(compile(txt.as_string(), "live_ml.py", "exec"), {"__name__": "live_ml", "__file__": "live_ml.py"})
# only the frame handler is needed for rendering; the viewport handler can re-enter during a render
for h in list(bpy.app.handlers.depsgraph_update_post):
    if getattr(h, "__name__", "") == "bridge_live_ml_depsgraph":
        bpy.app.handlers.depsgraph_update_post.remove(h)
print("[render] live ML handler active:",
      "bridge_live_ml_frame" in [getattr(h, "__name__", "") for h in bpy.app.handlers.frame_change_pre])

data = json.loads(bpy.data.texts["bridge_ml_data.json"].as_string())
fs = data.get("failure_seq")
split = (fs["collapse"], fs["settle"]) if fs else None        # split screen for frames [collapse, settle)
# one folder per version of the scene and quality, so old or test frames are never mixed in
tag = f"{data['frame_end']}f" + ("_fast" if FAST else "")
frames_dir = os.path.join(out_dir, f"frames_{tag}")
split_dir = os.path.join(out_dir, f"frames_split_{tag}")
os.makedirs(frames_dir, exist_ok=True)
os.makedirs(split_dir, exist_ok=True)

# ---- lighter, stable render settings ----
r = scene.render
r.use_lock_interface = True
pct = 50 if FAST else 100
r.resolution_percentage = pct
for attr, val in (("taa_render_samples", 8 if FAST else 24), ("use_raytracing", False), ("use_ssr", False),
                  ("use_bloom", False), ("shadow_cascade_size", "1024"), ("shadow_pool_size", "512"),
                  ("use_motion_blur", not FAST), ("motion_blur_shutter", 0.35), ("motion_blur_steps", 1)):
    try:
        setattr(scene.eevee, attr, val)
    except Exception:
        pass
try:
    r.use_motion_blur = not FAST          # newer Blender keeps the switch on the render settings
    r.motion_blur_shutter = 0.35
except Exception:
    pass
if hasattr(r.image_settings, "media_type"):
    try:
        r.image_settings.media_type = "IMAGE"
    except Exception:
        pass
r.image_settings.file_format = "PNG"
r.image_settings.color_mode = "RGB"
r.image_settings.compression = 15
r.use_overwrite = False          # skip frames that are already rendered
r.use_placeholder = True         # lets the render resume after a stop


def set_hidden(coll_name, hidden):
    c = bpy.data.collections.get(coll_name)
    if c is not None:
        c.hide_render = hidden


def render_range(cam_name, first, last, path, res):
    if last < first:
        return
    scene.camera = bpy.data.objects[cam_name]
    r.resolution_x, r.resolution_y = res
    scene.frame_start, scene.frame_end = first, last
    r.filepath = path
    print(f"[render] {cam_name}: frames {first}-{last} -> {os.path.dirname(path)}  ({pct}% of {res[0]}x{res[1]})")
    bpy.ops.render.render(animation=True, scene=scene.name)


main_cam = "Camera"
f0, f1 = 1, data["frame_end"]
# pass 1: main camera (corner cards on, split labels off)
set_hidden("HUD", False)
for k in ("pratt", "howe"):
    set_hidden(f"Split_{k}", True)
if split:
    render_range(main_cam, f0, split[0] - 1, os.path.join(frames_dir, "frame_"), (1920, 1080))
    render_range(main_cam, split[1], f1, os.path.join(frames_dir, "frame_"), (1920, 1080))
    # pass 2: the two split cameras at half width, each with its own label
    set_hidden("HUD", True)
    for k in ("pratt", "howe"):
        for k2 in ("pratt", "howe"):
            set_hidden(f"Split_{k2}", k2 != k)
        render_range(f"Camera_Split_{k}", split[0], split[1] - 1, os.path.join(split_dir, f"{k}_"), (960, 1080))
    set_hidden("HUD", False)
    for k in ("pratt", "howe"):
        set_hidden(f"Split_{k}", True)
else:
    render_range(main_cam, f0, f1, os.path.join(frames_dir, "frame_"), (1920, 1080))
scene.camera = bpy.data.objects[main_cam]
scene.frame_start, scene.frame_end = f0, f1
r.resolution_x, r.resolution_y = 1920, 1080


# ---- join the two half frames side by side (Pratt left, Howe right) ----
def compose(f):
    out = os.path.join(frames_dir, f"frame_{f:04d}.png")
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return True
    a, b = (os.path.join(split_dir, f"{k}_{f:04d}.png") for k in ("pratt", "howe"))
    if not (os.path.exists(a) and os.path.exists(b) and os.path.getsize(a) > 0 and os.path.getsize(b) > 0):
        return False
    import numpy as np
    ia, ib = bpy.data.images.load(a), bpy.data.images.load(b)
    w, h = ia.size
    pa = np.empty(w * h * 4, dtype=np.float32)
    pb = np.empty(w * h * 4, dtype=np.float32)
    ia.pixels.foreach_get(pa)
    ib.pixels.foreach_get(pb)
    full = np.zeros((h, 2 * w, 4), dtype=np.float32)
    full[:, :w] = pa.reshape(h, w, 4)
    full[:, w:] = pb.reshape(h, w, 4)
    d = max(2, w // 240)                                     # thin dark divider
    full[:, w - d:w + d, :3] = 0.03
    full[..., 3] = 1.0
    img = bpy.data.images.new("split_join", 2 * w, h, alpha=False)
    img.pixels.foreach_set(full.ravel())
    img.filepath_raw = out
    img.file_format = "PNG"
    img.save()
    for im in (ia, ib, img):
        bpy.data.images.remove(im)
    return True


if split:
    missing = [f for f in range(split[0], split[1]) if not compose(f)]
    if missing:
        raise SystemExit(f"[render] split frames missing ({len(missing)}) - run render_video.bat again to continue")

# ---- join the frames into an MP4 ----
files = sorted(f for f in glob.glob(os.path.join(frames_dir, "frame_*.png")) if os.path.getsize(f) > 0)
expected = f1 - f0 + 1
if len(files) < expected:
    raise SystemExit(f"[render] only {len(files)} of {expected} frames finished - run render_video.bat again to continue")

vs = bpy.data.scenes.new("VideoAssembly")
vs.render.fps = scene.render.fps
vs.render.resolution_x, vs.render.resolution_y = 1920, 1080
vs.render.resolution_percentage = pct
vs.view_settings.view_transform = "Standard"   # frames already carry the final colours
try:
    vs.view_settings.look = "None"
except Exception:
    pass
ed = vs.sequence_editor_create()
coll = getattr(ed, "strips", None) or ed.sequences
strip = coll.new_image(name="frames", filepath=files[0], channel=1, frame_start=1)
for f in files[1:]:
    strip.elements.append(os.path.basename(f))
vs.frame_start, vs.frame_end = 1, len(files)
if hasattr(vs.render.image_settings, "media_type"):
    vs.render.image_settings.media_type = "VIDEO"
vs.render.image_settings.file_format = "FFMPEG"
vs.render.ffmpeg.format = "MPEG4"
vs.render.ffmpeg.codec = "H264"
vs.render.ffmpeg.constant_rate_factor = "HIGH"
vs.render.ffmpeg.audio_codec = "NONE"
vs.render.use_sequencer = True
vs.render.filepath = os.path.join(out_dir, "traffic_demo_")
bpy.ops.render.render(animation=True, scene=vs.name)
print("[render] video written to", out_dir)
