"""
LIVE ML ENGINE (runs inside Blender every frame)

For each bridge, every frame:
  1. read where every vehicle is (traffic schedule) + the draggable TEST_TRUCK
  2. spread each axle load onto the deck joints (lever rule)
  3. bar forces = ML-predicted influence lines (neural network) x joint loads
     (the physics solver's influence lines are evaluated too, as an on-screen check)
  4. steel check per bar: utilisation = stress / yield, or force / Euler buckling load
  5. update bar colours (dashed = compression, solid = tension), the bridge's sag, the vehicles
     riding on the deck and the roadside display board next to each bridge (name, live stress
     meter, status, and a live influence-line graph of the critical bar)
  6. after the overloaded truck stops: the critical bar buckles (slow motion), the span breaks
     at the kink and both halves swing down into the river (splash), then a comparison card

build_bridges.py stores this file as a text block and runs it. If you reopen the .blend
and nothing moves: Scripting tab > choose "live_ml.py" in the text editor > Run Script.
"""
import json
import math

import bpy
import numpy as np
from bpy.app.handlers import persistent
from mathutils import Vector

STATE = {"data": None, "tt_sig": None, "busy": False}
HIDE = 1e-4        # "hidden" objects are shrunk to this scale (exact zero scale can upset the renderer)

# solid, slightly dark colours (no glow): deep blue -> green -> amber -> orange -> deep red
COLOR_STOPS = [
    (0.00, (0.03, 0.16, 0.60)), (0.40, (0.04, 0.38, 0.75)), (0.46, (0.06, 0.50, 0.18)),
    (0.72, (0.85, 0.66, 0.04)), (0.78, (0.90, 0.38, 0.04)), (0.999, (0.85, 0.18, 0.03)),
    (1.00, (0.78, 0.02, 0.02)),
]
STATUS_COLOR = {"SAFE": (0.30, 0.65, 1.0), "MODERATE": (0.35, 0.90, 0.40), "WARNING": (1.0, 0.65, 0.15),
                "CRITICAL FAILURE": (1.0, 0.20, 0.15), "NO LOAD": (0.60, 0.65, 0.72), "COLLAPSED": (1.0, 0.12, 0.08)}


def stress_color(u):
    u = max(0.0, float(u))
    if u >= 1.0:
        return COLOR_STOPS[-1][1]
    for (u0, c0), (u1, c1) in zip(COLOR_STOPS, COLOR_STOPS[1:]):
        if u0 <= u <= u1:
            f = (u - u0) / (u1 - u0) if u1 > u0 else 0.0
            return tuple(a + (b - a) * f for a, b in zip(c0, c1))
    return COLOR_STOPS[-1][1]


def status_of(u):
    if u >= 1.0:
        return "CRITICAL FAILURE"
    if u >= 0.72:
        return "WARNING"
    if u >= 0.40:
        return "MODERATE"
    return "SAFE"


def load_data():
    txt = bpy.data.texts.get("bridge_ml_data.json")
    if txt is None:
        raise RuntimeError("bridge_ml_data.json text block missing - run build_bridges.py first")
    R = json.loads(txt.as_string())
    for B in R["bridges"].values():
        B["_Gf"] = np.array(B["infl_force_kN_per_t"])
        B["_Gf_fea"] = np.array(B["infl_force_kN_per_t_fea"])
        B["_Gd"] = np.array(B["infl_disp_m_per_t"])
        B["_pcr"] = np.array([b["pcr_kN"] for b in B["bars"]])
        B["_xs"] = np.array([R["deck"]["ends_x"][0]] + B["top_x"] + [R["deck"]["ends_x"][1]])
        B["_xz"] = np.array([[n["x"], n["z"]] for n in B["nodes"]])
        tj = B["top_joints"]
        B["_z_end"] = [B["_xz"][tj[0], 1] + R["layout"]["deck_lift"],      # approach-road level
                       B["_xz"][tj[-1], 1] + R["layout"]["deck_lift"]]
    for v in R["vehicles"]:
        v["_f"] = np.array([k[0] for k in v["keys"]])
        v["_x"] = np.array([k[1] for k in v["keys"]])
    R["_capacity"] = R["steel"]["A_m2"] * R["steel"]["fy_MPa"] * 1e3   # kN at yield
    fs = R.get("failure_seq")
    if fs:
        B = R["bridges"][fs["bridge"]]
        xb = fs["x_break"]
        B["_side"] = ["L" if x < xb else "R" for x in B["_xz"][:, 0]]
        xs0 = [R["deck"]["ends_x"][0] - 0.2] + [float(B["_xz"][t, 0]) for t in B["top_joints"]] + \
              [R["deck"]["ends_x"][1] + 0.2]
        fs["_gi"] = max(i for i, x in enumerate(xs0) if x < xb)
        # how far each half must swing for its lowest point to settle just under the water surface
        zs0 = [B["_z_end"][0]] + [float(B["_xz"][t, 1]) + R["layout"]["deck_lift"] for t in B["top_joints"]] + \
              [B["_z_end"][1]]
        zb = float(np.interp(xb, xs0, zs0))
        pts = {"L": [(xb, zb), (xb, zb - 0.5)], "R": [(xb, zb), (xb, zb - 0.5)]}
        for n, side in zip(B["_xz"], B["_side"]):
            pts[side].append((float(n[0]), float(n[1])))
        for bid, side in fs["cross"].items():
            bar = B["bars"][int(bid)]
            for nid in (bar["start"], bar["end"]):
                pts[side].append(tuple(B["_xz"][nid]))
        fs["_theta"] = {}
        for side in ("L", "R"):
            lo, hi = 0.0, math.radians(70)
            for _ in range(40):
                mid = (lo + hi) / 2
                zmin = min(rotate(side, x, z, mid, fs["pivots"])[1] for x, z in pts[side])
                lo, hi = (mid, hi) if zmin > fs["rest_z"] else (lo, mid)
            fs["_theta"][side] = lo
    return R


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def rotate(side, x, z, th, pivots):
    """Swing a point of the left half clockwise about the left bearing (right half: anticlockwise)."""
    px, pz = pivots[0] if side == "L" else pivots[1]
    dx, dz = x - px, z - pz
    c, s = math.cos(th), math.sin(th)
    if side == "L":
        return px + dx * c + dz * s, pz + dz * c - dx * s
    return px + dx * c - dz * s, pz + dz * c + dx * s


def failure_state(fs, t):
    """bow (m), extra kink sag (m) and swing fraction (0..1) of the failing bridge at time t."""
    if not fs or t < fs["buckle"]:
        return 0.0, 0.0, 0.0
    grow = smooth((t - fs["buckle"]) / max(fs["collapse"] - fs["buckle"], 1))
    tau = (t - fs["collapse"]) / fs["fall_len"]
    if tau <= 0:
        frac = 0.0
    elif tau < 1:
        frac = tau * tau                                   # falls faster and faster (gravity), in slow motion
    else:
        u = min((t - fs["impact"]) / max(fs["settle_len"], 1), 1.0)
        frac = 1.0 - 0.05 * math.sin(math.pi * u) * (1.0 - u)   # small rebound, then rest
    return fs["bow"] * grow, fs["kink_sag"] * grow, frac


def joint_loads(xs, vehicles):
    """Lever rule: axle loads (t) -> loads on the deck joints of ONE truss."""
    p = np.zeros(len(xs))
    for xc, w, axles in vehicles:
        for off, share in axles:
            x = xc + off
            if x <= xs[0] or x >= xs[-1]:
                continue
            k = int(np.searchsorted(xs, x)) - 1
            f = (x - xs[k]) / (xs[k + 1] - xs[k])
            load = w * share / 2.0          # two trusses share the deck
            p[k] += load * (1 - f)
            p[k + 1] += load * f
    return p[1:-1]


def utilisation(F, pcr, capacity):
    u = np.abs(F) / capacity
    return np.where(F < 0, np.maximum(u, np.abs(F) / pcr), u)


def place_bar(ob, p, q, thick):
    d = q - p
    ob.location = (p + q) / 2
    ob.rotation_quaternion = Vector((1, 0, 0)).rotation_difference(d)
    ob.scale = (max(d.length, 1e-4), thick, thick)


def set_bar_material(mat, col, strength, compression=False, length=2.0):
    nt = mat.node_tree
    nodes = nt.nodes if nt else None
    rgb = nodes.get("STRESS") if nodes else None
    bsdf = nodes.get("BSDF") if nodes else None
    if rgb is not None:                       # patterned bar: colour + dashed (compression) / solid (tension)
        rgb.outputs[0].default_value = (*col, 1)
        c = nodes.get("COMP")
        if c is not None:
            c.outputs[0].default_value = 1.0 if compression else 0.0
        d = nodes.get("DASH")
        if d is not None:
            d.outputs[0].default_value = max(2.0, round(length * 2.2))
    elif bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*col, 1)
        em = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
        if em is not None:
            em.default_value = (*col, 1)
    if bsdf is not None:
        bsdf.inputs["Emission Strength"].default_value = strength
    mat.diffuse_color = (*col, 1)


def set_emit_color(mat, col):
    if mat is None:
        return
    nd = mat.node_tree.nodes.get("EMIT") if mat.node_tree else None
    if nd is not None:
        nd.inputs["Color"].default_value = (*col, 1)
    mat.diffuse_color = (*col, 1)


def road_height(xs_deck, zs_deck, x):
    return float(np.interp(x, xs_deck, zs_deck))


def update(scene):
    if STATE["busy"]:
        return
    STATE["busy"] = True
    try:
        _update(scene)
    finally:
        STATE["busy"] = False


def _update(scene):
    if STATE["data"] is None:
        STATE["data"] = load_data()
    R = STATE["data"]
    lay = R["layout"]
    t = scene.frame_current + getattr(scene, "frame_subframe", 0.0)     # sub-frames: motion blur
    k_def = R["deformation_scale"]
    W = lay["deck_width"]
    fs = R.get("failure_seq")
    obj = {o.name: o for o in bpy.data.objects}      # one fast lookup table per frame
    mats = {m.name: m for m in bpy.data.materials}
    tt = obj.get("TEST_TRUCK")
    pulse = 0.5 + 0.5 * math.sin(t * 0.5)
    bow, kink, frac = failure_state(fs, t)

    for key, B in R["bridges"].items():
        Key = key.capitalize()
        y0 = lay["bridge_y"][key]
        failing = bool(fs) and key == fs["bridge"] and t >= fs["buckle"]
        collapsed = bool(fs) and key == fs["bridge"] and t >= fs["collapse"]
        th = {s_: frac * fs["_theta"][s_] for s_ in ("L", "R")} if failing else {"L": 0.0, "R": 0.0}

        # 1. vehicles on this bridge right now
        moving = [(v, float(np.interp(t, v["_f"], v["_x"]))) for v in R["vehicles"]]
        loads = [(x, v["weight_t"], v["axles"]) for v, x in moving]
        if tt is not None and abs(tt.location.y - y0) <= W / 2:
            loads.append((tt.location.x, float(tt.get("weight_t", 15.0)), R["test_truck"]["axles"]))
        on_span = sum(w * s for xc, w, ax in loads for o, s in ax
                      if R["deck"]["ends_x"][0] < xc + o < R["deck"]["ends_x"][1])

        # 2-4. ML influence lines x joint loads -> forces -> steel check
        p = joint_loads(B["_xs"], loads)
        F = B["_Gf"] @ p
        u = utilisation(F, B["_pcr"], R["_capacity"])
        u_fea = utilisation(B["_Gf_fea"] @ p, B["_pcr"], R["_capacity"])
        disp = (B["_Gd"] @ p).reshape(-1, 2)
        base = B["_xz"] + k_def * disp                   # deformed joints (truss plane: x, z)
        if failing and kink > 0:                         # the deck starts to sag at the kink
            base[:, 1] -= kink * np.clip(1.0 - np.abs(base[:, 0] - fs["x_break"]) / 7.0, 0.0, 1.0)

        def xf(side, x, z):                              # swing of one half during the collapse
            if not failing or frac <= 0:
                return x, z
            return rotate(side, x, z, th[side], fs["pivots"])

        side_of = B.get("_side") if failing else None
        nodes = base.copy()
        if failing and frac > 0:
            for i, sd in enumerate(side_of):
                nodes[i] = xf(sd, base[i, 0], base[i, 1])

        def P(nid, sy, side=None):
            if side is None:
                return Vector((nodes[nid, 0], sy, nodes[nid, 1]))
            x, z = xf(side, base[nid, 0], base[nid, 1])
            return Vector((x, sy, z))

        # 5a. bars: stress colour, dashed = compression; failing bars pulse between two reds
        for bar in B["bars"]:
            j = bar["id"]
            mat = mats.get(f"{Key}_Bar_{j:02d}_Mat")
            if mat is not None:
                if u[j] >= 1.0:
                    col = (0.55 + 0.4 * pulse, 0.02 + 0.08 * pulse, 0.02)
                    set_bar_material(mat, col, 0.15 * pulse, F[j] < 0, bar["length_m"])
                else:
                    set_bar_material(mat, stress_color(u[j]), 0.0, F[j] < 0, bar["length_m"])
            thick = lay["chord_size"] if ("chord" in bar["kind"] or bar["kind"] == "end_post") else lay["web_size"]
            stays = fs["cross"].get(str(j)) if failing else None
            for side, sy in (("L", y0 - W / 2), ("R", y0 + W / 2)):
                ob = obj.get(f"{Key}_Bar_{j:02d}_{side}")
                if ob is None:
                    continue
                if failing and j == fs["bar"]:            # replaced by the buckled tube below
                    ob.location = P(bar["start"], sy)
                    ob.scale = (1e-4, 1e-4, 1e-4)
                    continue
                if stays:                                  # crosses the break: stays rigid with one half
                    place_bar(ob, P(bar["start"], sy, stays), P(bar["end"], sy, stays), thick)
                else:
                    place_bar(ob, P(bar["start"], sy), P(bar["end"], sy), thick)
        if fs and key == fs["bridge"]:
            update_buckle(obj, B, fs, Key, y0, W, lay["chord_size"], base, xf, bow if failing else None)
        for n in B["nodes"]:
            for side, sy in (("L", y0 - W / 2), ("R", y0 + W / 2)):
                ob = obj.get(f"{Key}_Joint_{n['id']:02d}_{side}")
                if ob is not None:
                    ob.location = P(n["id"], sy)
            ob = obj.get(f"{Key}_Cross_{n['id']:02d}")
            if ob is not None:
                lift = lay["cross_lift"] if n["id"] in B["top_joints"] else 0.0
                a, b = P(n["id"], y0 - W / 2), P(n["id"], y0 + W / 2)
                a.z += lift
                b.z += lift
                place_bar(ob, a, b, ob.get("thick", 0.1))

        # 5b. deck, lane markings and curbs follow the deformed top joints (split at the break line)
        xs_pre = [R["deck"]["ends_x"][0] - 0.2] + [float(base[t_, 0]) for t_ in B["top_joints"]] + \
                 [R["deck"]["ends_x"][1] + 0.2]
        zs_pre = [B["_z_end"][0]] + [float(base[t_, 1]) + lay["deck_lift"] for t_ in B["top_joints"]] + \
                 [B["_z_end"][1]]
        if fs:
            gi = fs["_gi"]
            xb = fs["x_break"]
            zb = float(np.interp(xb, xs_pre, zs_pre))
            xs_pre = xs_pre[:gi + 1] + [xb, xb] + xs_pre[gi + 1:]
            zs_pre = zs_pre[:gi + 1] + [zb, zb] + zs_pre[gi + 1:]
            deck_side = ["L"] * (gi + 2) + ["R"] * (len(xs_pre) - gi - 2)
        else:
            deck_side = ["L"] * len(xs_pre)
        pts = [xf(sd, x, z) for sd, x, z in zip(deck_side, xs_pre, zs_pre)]
        xs_deck, zs_deck = [p_[0] for p_ in pts], [p_[1] for p_ in pts]
        for strip_def in lay["strips"]:
            name, ya, yb, dz = strip_def[:4]
            strip = obj.get(f"{Key}_{name}")
            if strip is not None:
                me = strip.data
                if len(me.vertices) != 2 * len(xs_deck):
                    continue
                for i, (x, z) in enumerate(zip(xs_deck, zs_deck)):
                    me.vertices[2 * i].co = (x, y0 + ya, z + dz)
                    me.vertices[2 * i + 1].co = (x, y0 + yb, z + dz)
                me.update()

        # 5c. vehicles ride on the deck (pitch with the slope, wheels spin); on a falling span they ride the halves
        def on_deck(xa):
            z = road_height(xs_pre, zs_pre, xa)
            if failing and frac > 0 and R["deck"]["ends_x"][0] - 0.2 < xa < R["deck"]["ends_x"][1] + 0.2:
                return xf("L" if xa < fs["x_break"] else "R", xa, z)
            return xa, z

        for v, x in moving:
            root = obj.get(f"{Key}_VEH_{v['name']}")
            if root is None:
                continue
            if not (R["deck"]["road_start"] - 1.0 <= x <= R["deck"]["road_end"] + 1.0):
                root.location = (x, y0, -60.0)       # parked out of sight beyond the road ends
                continue
            offs = [o for o, s in v["axles"]]
            xfr, zf = on_deck(x + max(offs))
            xr, zr = on_deck(x + min(offs))
            root.location = ((xfr + xr) / 2 - (max(offs) + min(offs)) / 2, y0 + v.get("lane_y", 0.0), (zf + zr) / 2)
            root.rotation_euler = (0.0, -math.atan2(zf - zr, max(xfr - xr, 0.3)), 0.0)
            for wheel in root.children:
                r = wheel.get("radius")
                if r:
                    wheel.rotation_euler = (math.pi / 2, x / (r * root.scale.x), 0.0)
        if tt is not None and abs(tt.location.y - y0) <= W / 2 and not failing:   # test truck sits on this deck
            offs = [o for o, s in R["test_truck"]["axles"]]
            zf = road_height(xs_deck, zs_deck, tt.location.x + max(offs))
            zr = road_height(xs_deck, zs_deck, tt.location.x + min(offs))
            if abs(tt.location.z - (zf + zr) / 2) > 1e-4:
                tt.location.z = (zf + zr) / 2
                tt.rotation_euler = (0.0, -math.atan2(zf - zr, max(offs) - min(offs)), 0.0)

        # 5d. roadside display board next to this bridge: meter, numbers, live influence-line graph
        pk = int(np.argmax(u))
        peak = float(u[pk])
        loaded = on_span > 0.01
        st = status_of(peak) if loaded else "NO LOAD"
        if collapsed:
            st = "COLLAPSED"
        col = STATUS_COLOR.get(st, (0.6, 0.65, 0.72))
        bar = B["bars"][pk]
        mode = "tension" if F[pk] >= 0 else ("buckling" if B["_pcr"][pk] < R["_capacity"] else "compression")
        bd = lay["board"]
        fill = obj.get(f"Board_{key}_fill")
        if fill is not None:
            w = max(min(peak, bd["meter_max"]) / bd["meter_max"] * bd["meter_w"], 0.01)
            fill.location.x = bd["meter_x"] + w / 2          # board-local metres; grows from the left
            fill.scale.x = w
            set_emit_color(mats.get(f"Board_{key}_fill_mat"), col)
        texts = {
            "pct": f"{peak * 100:.0f}%" if loaded else "0%",
            "status": st,
            "load": f"{on_span:4.1f} t on bridge    physics check {u_fea.max() * 100:.0f}%",
            "crit": (f"failed: {bar['kind'].replace('_', ' ')} - buckled" if collapsed else
                     f"worst bar: {bar['kind'].replace('_', ' ')} ({mode})" if loaded else "no vehicles on the span"),
        }
        texts["graph"] = update_graph(obj, R, B, key, loads, tt)
        for name, body in texts.items():
            t_ob = obj.get(f"Board_{key}_{name}")
            if t_ob is not None and t_ob.data.body != body:
                t_ob.data.body = body
        for name in ("pct", "status"):
            m = mats.get(f"Board_{key}_{name}_mat")
            set_emit_color(m, col)
            nd = m.node_tree.nodes.get("EMIT") if m is not None and m.node_tree else None
            if nd is not None:      # a failing bridge's numbers blink
                nd.inputs["Strength"].default_value = (1.0 + 1.6 * pulse) if st == "CRITICAL FAILURE" else 1.6
        # the accent stripe flashes red while the bridge is failing, and stays red once it has collapsed
        acc = mats.get(f"Board_{key}_accent")
        if acc is not None and fs:
            base_c = BOARD_ACCENT.get(key, (0.5, 0.5, 0.5))
            if collapsed:
                set_emit_color(acc, (0.85, 0.06, 0.04))
            elif key == fs["bridge"] and t >= fs["fail"]:
                fl = 0.5 + 0.5 * math.sin((t - fs["fail"]) * 0.9)
                set_emit_color(acc, tuple(a + (b - a) * fl for a, b in zip(base_c, (1.0, 0.08, 0.05))))
            else:
                set_emit_color(acc, base_c)

    update_hud(obj, mats, R, t)
    if fs:
        update_splash(obj, mats, R, t)


BOARD_ACCENT = {"pratt": (0.15, 0.49, 0.88), "howe": (0.96, 0.45, 0.19)}


def update_buckle(obj, B, fs, Key, y0, W, size, base, xf, bow):
    """Buckled shape of the failing bar: a half-sine bow in the truss plane, split in two at the break."""
    bar = B["bars"][fs["bar"]]
    p, q = base[bar["start"]], base[bar["end"]]
    d = q - p
    n = np.array([d[1], -d[0]]) / max(np.linalg.norm(d), 1e-9)
    if n[1] > 0:
        n = -n                                           # bow downwards, away from the deck
    side_a = B["_side"][bar["start"]]
    side_b = B["_side"][bar["end"]]
    h = size / 2
    for side, sy in (("L", y0 - W / 2), ("R", y0 + W / 2)):
        ob = obj.get(f"{Key}_Buckle_{side}")
        if ob is None:
            continue
        me = ob.data
        npts = len(me.vertices) // 8
        if bow is None:
            for v in me.vertices:
                v.co = (0.0, 0.0, 0.0)
            me.update()
            continue
        k = 0
        for piece, (s0, s1, sd) in enumerate(((0.0, 0.5, side_a), (0.5, 1.0, side_b))):
            for i in range(npts):
                sp = s0 + (s1 - s0) * i / (npts - 1)
                x, z = p + d * sp + n * bow * math.sin(math.pi * sp)
                cx, cz = xf(sd, x, z)
                nx, nz = xf(sd, x + n[0] * h, z + n[1] * h)
                ox, oz = nx - cx, nz - cz
                for dy, dn in ((-h, -1), (h, -1), (h, 1), (-h, 1)):
                    me.vertices[k].co = (cx + dn * ox, sy + dy, cz + dn * oz)
                    k += 1
        me.update()


def update_graph(obj, R, B, key, loads, tt):
    """Board graph: stress in the critical bar for the heaviest vehicle at every position on the span."""
    g = R["layout"]["board"]["graph"]
    fs = R.get("failure_seq") or {}
    j = int(fs.get("crit_bar", {}).get(key, 0))
    span0, span1 = g["span"]
    near = [(w, x, ax) for x, w, ax in loads if span0 - 2 < x < span1 + 2]
    curve = obj.get(f"Board_{key}_curve")
    dot = obj.get(f"Board_{key}_dot")
    gw = g["x1"] - g["x0"]

    def gx(s):
        return g["x0"] + (min(max(s, span0), span1) - span0) / (span1 - span0) * gw

    def gz(uu):
        return g["z0"] + min(uu, g["umax"]) / g["umax"] * g["h"]

    def u_one(s, w, ax):
        pp = joint_loads(B["_xs"], [(s, w, ax)])
        f = float(B["_Gf"][j] @ pp)
        uu = abs(f) / R["_capacity"]
        return max(uu, abs(f) / B["_pcr"][j]) if f < 0 else uu

    if not near or max(n_[0] for n_ in near) < 1.0:
        if curve is not None:
            for i, pt in enumerate(curve.data.splines[0].points):
                pt.co = (g["x0"] + gw * i / (len(curve.data.splines[0].points) - 1), -0.085, g["z0"], 1.0)
        if dot is not None:
            dot.scale = (HIDE, HIDE, HIDE)
        return "critical bar vs truck position: no truck"
    w, x_now, ax = max(near, key=lambda n_: n_[0])
    if curve is not None:
        pts = curve.data.splines[0].points
        for i, pt in enumerate(pts):
            s = span0 + (span1 - span0) * i / (len(pts) - 1)
            pt.co = (gx(s), -0.085, gz(u_one(s, w, ax)), 1.0)
    if dot is not None:
        dot.scale = (1.0, 1.0, 1.0)
        dot.location = (gx(x_now), -0.11, gz(u_one(x_now, w, ax)))
    who = "test truck" if tt is not None and abs(x_now - tt.location.x) < 1e-6 and w == float(tt.get("weight_t", 15.0)) \
        else "truck" if w >= 5 else "van" if w >= 3 else "car"
    return f"critical bar vs {w:g} t {who} position"


def pop(a, dur, edge=8.0):
    """0 -> 1 -> 0 scale for a card shown for 'dur' frames starting at a = 0 (slight overshoot)."""
    if a < 0 or a > dur:
        return 0.0
    k = min(a / edge, 1.0)
    grow = 1.0 + 0.12 * math.sin(math.pi * k) if k < 1 else 1.0
    grow *= smooth(k)
    return grow * (1.0 - smooth((a - (dur - edge)) / edge))


def update_hud(obj, mats, R, t):
    fs = R.get("failure_seq")
    cap = obj.get("HUD_Phase")
    if cap is not None:
        if fs and t >= fs["collapse"]:
            body = "The Pratt truss collapses - the Howe truss holds"
        else:
            ph = [p_ for p_ in R["phases"] if p_["start"] <= t < p_["end"]]
            body = ph[0]["caption"] if ph else ""
        if cap.data.body != body:
            cap.data.body = body
    ban = obj.get("HUD_Banner")
    if ban is not None:
        s, cur = 0.0, None
        for b in R.get("banners", []):
            a = t - b[0]
            if 0 <= a <= b[1]:
                s, cur = pop(a, b[1]), b
        s = max(s, HIDE)
        ban.scale = (s, s, s)
        if cur is not None:
            for name, body in (("HUD_Banner_title", cur[2]), ("HUD_Banner_sub", cur[3])):
                ob = obj.get(name)
                if ob is not None and ob.data.body != body:
                    ob.data.body = body
            set_emit_color(mats.get("HUD_Banner_accent"), tuple(cur[4]))
    cmp_ = obj.get("HUD_Compare")
    if cmp_ is not None and fs:
        a = t - fs["settle"] - 10
        s = max(pop(a, 1e9) if a >= 0 else 0.0, HIDE)
        cmp_.scale = (s, s, s)


def update_splash(obj, mats, R, t):
    fs = R["failure_seq"]
    y0 = R["layout"]["bridge_y"][fs["bridge"]]
    x0, z0 = fs["x_break"], fs["water_z"]
    for i in range(3):
        ob = obj.get(f"Splash_Ring_{i}")
        if ob is None:
            continue
        a = (t - fs["impact"] - 7 * i) / 55.0
        if 0 <= a < 1:
            r = 0.6 + 6.0 * (1 - (1 - a) ** 2)
            ob.scale = (r, r * 0.8, 1.0)
            set_alpha(mats.get(f"Splash_Ring_{i}_Mat"), 0.7 * (1 - a))
        else:
            ob.scale = (HIDE, HIDE, HIDE)
    for i in range(14):
        ob = obj.get(f"Splash_Drop_{i:02d}")
        if ob is None:
            continue
        tau = (t - fs["impact"]) / 30.0 * 0.55             # seconds, slow motion
        ang = i * 2.39996
        vh = 1.0 + 0.9 * ((i * 37) % 7) / 7.0
        vz = 3.2 + 1.8 * ((i * 53) % 5) / 5.0
        z = z0 + vz * tau - 4.9 * tau * tau
        if tau <= 0 or z < z0 - 0.05:
            ob.scale = (HIDE, HIDE, HIDE)
            continue
        sz = 0.07 + 0.06 * ((i * 17) % 3)
        ob.location = (x0 + math.cos(ang) * vh * tau * 1.6, y0 + math.sin(ang) * vh * tau, z)
        ob.scale = (sz, sz, sz)
        set_alpha(mats.get(f"Splash_Drop_{i:02d}_Mat"), 0.85)


def set_alpha(mat, a):
    if mat is None or not mat.node_tree:
        return
    bsdf = mat.node_tree.nodes.get("BSDF")
    if bsdf is not None and "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = a


@persistent
def bridge_live_ml_frame(scene, depsgraph=None):
    update(scene)


@persistent
def bridge_live_ml_depsgraph(scene, depsgraph=None):
    """Re-run when the TEST_TRUCK is moved or its weight is changed (no frame change needed)."""
    if STATE["busy"]:
        return
    tt = bpy.data.objects.get("TEST_TRUCK")
    if tt is None:
        return
    sig = (round(tt.location.x, 3), round(tt.location.y, 3), float(tt.get("weight_t", 15.0)))
    if sig != STATE["tt_sig"]:
        STATE["tt_sig"] = sig
        update(scene)


def register():
    for lst in (bpy.app.handlers.frame_change_pre, bpy.app.handlers.depsgraph_update_post):
        for h in list(lst):
            if getattr(h, "__name__", "").startswith("bridge_live_ml"):
                lst.remove(h)
    bpy.app.handlers.frame_change_pre.append(bridge_live_ml_frame)
    bpy.app.handlers.depsgraph_update_post.append(bridge_live_ml_depsgraph)
    STATE["data"] = None
    update(bpy.context.scene)
    print("Live ML engine running: bar stresses are recomputed every frame.")


register()
