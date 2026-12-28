"""
Step 4c - Traffic scenario for Blender.

* picks a typical Pratt/Howe test pair (truck capacities close to the medians, smooth deck)
* the trained network predicts its influence lines (ML) - the physics solver gives a check
* builds a traffic scenario: bicycles and cars -> a 12 t truck -> a traffic jam -> an
  overloaded truck heavy enough to fail one design but not the other
* computes the stress in every bar for every frame (ML), saves a timeline chart, and exports
  everything Blender's live script needs to results_traffic.json

Usage:  python predict_traffic.py
"""
import json

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bridge_common import (PROCESSED_DIR, MODELS_DIR, CHARTS_DIR, PROJECT_DIR, TRUSS_TYPES, MAIN_PANELS,
                           TEST_SEEDS, SECTION_NAME, SECTION_A, SECTION_I, E_STEEL, FY_STEEL, G,
                           SAFE_LIMIT, WARNING_LIMIT, VEHICLES, make_features, all_node_xz, top_joint_ids,
                           unit_load_responses, axle_loads_to_joints, status_from_util)
from train_model import TYPE_COLOR, TEXT, TEXT2
from train_traffic_model import truck_util_per_tonne, TRUCK_POSITIONS

FPS = 30
DECK_ENDS = (-10.0, 10.0)
ROAD_START, ROAD_END = -48.0, 48.0     # visible approach roads
SPAWN_X, EXIT_X = -51.0, 51.0          # vehicles appear / disappear just beyond the road ends
MAX_SHOWN_SAG_M = 0.45
MIN_GAP = 1.5                          # metres kept to the vehicle in front
BIKE_LANE_Y = -1.70                    # bicycles ride at the edge of the deck so cars can overtake them
DYNAMICS = {"bicycle": (1.0, 2.5), "car": (2.5, 4.0), "van": (2.0, 3.5), "truck": (1.2, 3.0)}  # accel, brake


# ---------------------------------------------------------------------------
# traffic simulation (one lane for motor traffic + a bicycle lane; no overtaking within a lane)
# ---------------------------------------------------------------------------
def simulate(plan, t_end):
    """
    plan: list of dicts with name, type, length_m, lane, t_enter, speed, and optionally
          stop_x + release_t (stop at stop_x until release_t; release_t = None -> stay stopped).
    Every vehicle accelerates/brakes smoothly, never gets closer than MIN_GAP to the vehicle
    in front in its lane, and stops exactly at its stop position. Returns frame-by-frame x.
    """
    n_frames = int(round(t_end * FPS)) + 1
    dt = 1.0 / FPS
    xs = {v["name"]: np.full(n_frames, SPAWN_X) for v in plan}
    state = {v["name"]: {"x": SPAWN_X, "v": 0.0, "on": False} for v in plan}
    for k in range(n_frames):
        t = k * dt
        for lane in {v["lane"] for v in plan}:
            group = [v for v in plan if v["lane"] == lane]
            for v in group:                                       # enter when the road is clear
                st = state[v["name"]]
                earlier_waiting = any(not state[o["name"]]["on"] for o in group if o["t_enter"] < v["t_enter"])
                if not st["on"] and t >= v["t_enter"] and not earlier_waiting:      # keep the planned order
                    rear_free = all(not state[o["name"]]["on"] or
                                    state[o["name"]]["x"] - o["length_m"] / 2 - MIN_GAP > SPAWN_X + v["length_m"] / 2
                                    for o in group if o is not v)
                    if rear_free:
                        st.update(on=True, v=v["speed"])
            active = sorted([v for v in group if state[v["name"]]["on"]], key=lambda v: -state[v["name"]]["x"])
            leader = None
            for v in active:                                      # front vehicle first
                st = state[v["name"]]
                acc, brake = DYNAMICS[v["type"]]
                v_t = min(v["speed"], st["v"] + acc * dt)
                limit = EXIT_X + 50
                stopping = v.get("stop_x") is not None and (v.get("release_t") is None or t < v["release_t"]) \
                    and st["x"] <= v["stop_x"] + 1e-6
                if stopping:
                    dist = max(v["stop_x"] - st["x"], 0.0)
                    v_t = min(v_t, np.sqrt(2 * brake * dist))
                    limit = min(limit, v["stop_x"])
                if leader is not None:
                    ls = state[leader["name"]]
                    gap = (ls["x"] - leader["length_m"] / 2) - (st["x"] + v["length_m"] / 2) - MIN_GAP
                    v_t = min(v_t, np.sqrt(ls["v"] ** 2 + 2 * brake * max(gap, 0.0)))
                    limit = min(limit, ls["x"] - leader["length_m"] / 2 - MIN_GAP - v["length_m"] / 2)
                v_t = max(v_t, 0.0)
                x_new = min(st["x"] + v_t * dt, limit)
                x_new = max(x_new, st["x"])                       # never reverse
                st["v"] = (x_new - st["x"]) / dt
                st["x"] = x_new
                leader = v
        for v in plan:
            xs[v["name"]][k] = min(state[v["name"]]["x"], EXIT_X + 5)
    return xs


def simplify_keys(x):
    """Frame-by-frame positions -> (frame, x) keys, dropping points on straight segments."""
    keys = [(1, x[0])]
    for f in range(1, len(x) - 1):
        if abs(x[f - 1] - 2 * x[f] + x[f + 1]) > 1e-4:
            keys.append((f + 1, x[f]))
    keys.append((len(x), x[-1]))
    return keys


def vehicle(name, vtype, color, lane_y=0.0, weight=None, label=None, scale=1.0):
    v = dict(VEHICLES[vtype])
    return {"name": name, "type": vtype, "weight_t": weight or v["weight_t"], "length_m": v["length_m"] * scale,
            "axles": [[o * scale, sh] for o, sh in v["axles"]], "color": color, "label": label,
            "scale": scale, "lane_y": lane_y, "keys": []}


def check_no_overlaps(vehicles, n_frames):
    """Assert that no two vehicles in the same lane ever overlap. Returns the smallest gap seen."""
    worst = np.inf
    for f in range(1, n_frames + 1):
        for lane in {v["lane_y"] for v in vehicles}:
            pos = sorted([(x_at(v["keys"], f), v) for v in vehicles if v["lane_y"] == lane
                          and SPAWN_X + 0.5 < x_at(v["keys"], f) < EXIT_X - 0.5], key=lambda p: p[0])
            for (xa, va), (xb, vb) in zip(pos, pos[1:]):
                gap = (xb - vb["length_m"] / 2) - (xa + va["length_m"] / 2)
                worst = min(worst, gap)
                assert gap > 0.3, f"overlap at frame {f}: {va['name']} and {vb['name']} (gap {gap:.2f} m)"
    return worst


def x_at(keys, frame):
    fr = [k[0] for k in keys]
    xs = [k[1] for k in keys]
    return float(np.interp(frame, fr, xs))


def loads_on(bridge, vehicles, frame, which="ml"):
    """Bar forces (kN), utilisation and joint displacements for one frame."""
    vs = [(x_at(v["keys"], frame), v["weight_t"], v["axles"]) for v in vehicles]
    p = axle_loads_to_joints(DECK_ENDS, bridge["top_x"], vs)
    F = bridge["Gf_" + which] @ p
    u = np.abs(F) * 1e3 / (SECTION_A * FY_STEEL)
    u = np.where(F < 0, np.maximum(u, np.abs(F) / bridge["pcr_kN"]), u)
    return F, u, bridge["Gd"] @ p, p


def on_span_weight(vehicles, frame):
    w = 0.0
    for v in vehicles:
        xc = x_at(v["keys"], frame)
        for off, share in v["axles"]:
            if DECK_ENDS[0] < xc + off < DECK_ENDS[1]:
                w += v["weight_t"] * share
    return w


def main():
    metrics = json.loads((PROJECT_DIR / "traffic_metrics.json").read_text(encoding="utf-8"))
    data, Gml, Gfea_all = {}, {}, {}
    for t in TRUSS_TYPES:
        d = dict(np.load(PROCESSED_DIR / f"{t}_p{MAIN_PANELS}.npz", allow_pickle=False))
        te = np.where(np.isin(d["seed"], TEST_SEEDS))[0]
        model = joblib.load(MODELS_DIR / f"{t}_p{MAIN_PANELS}_traffic.joblib")
        P = model.predict(make_features(d)[te])
        B = d["axial"].shape[1]
        T = len(top_joint_ids(d))
        data[t] = (d, te)
        Gml[t] = {(int(d["seed"][i]), int(d["gid"][i])): (i, P[k, :B * T].reshape(B, T), P[k, B * T:].reshape(-1, T))
                  for k, i in enumerate(te)}

    # ---- representative pair: truck capacities near the medians, smooth deck ----
    pairs = sorted(set(Gml["Pratt"]) & set(Gml["Howe"]))
    caps = {t: [] for t in TRUSS_TYPES}
    rough = []
    for key in pairs:
        for t in TRUSS_TYPES:
            d, _ = data[t]
            i, Gf, _ = Gml[t][key]
            xz = all_node_xz({k: d[k][i:i + 1] if k in ("free_xz",) else d[k] for k in d})[0]
            jx = xz[top_joint_ids(d), 0]
            caps[t].append(1 / truck_util_per_tonne(Gf, jx, d["lengths"][i]).max())
            if t == "Pratt":
                z = xz[top_joint_ids(d), 1]
                rough.append(np.std(np.diff(z, 2)))
    caps = {t: np.array(v) for t, v in caps.items()}
    rough = np.array(rough)
    med = {t: np.median(caps[t]) for t in TRUSS_TYPES}
    dist = sum(((caps[t] - med[t]) / med[t]) ** 2 for t in TRUSS_TYPES)
    near = np.argsort(dist)[:60]                      # the 60 most typical pairs ...
    rep = int(near[np.argmin(rough[near])])           # ... and of those, the smoothest deck
    rep_key = pairs[rep]
    print(f"Representative pair: seed {rep_key[0]}, graph {rep_key[1]}  truck capacity "
          f"Pratt {caps['Pratt'][rep]:.1f} t / Howe {caps['Howe'][rep]:.1f} t (medians {med['Pratt']:.1f} / {med['Howe']:.1f})")

    bridges = {}
    for t in TRUSS_TYPES:
        d, _ = data[t]
        i, Gf, Gd_free = Gml[t][rep_key]
        xz = all_node_xz({k: d[k][i:i + 1] if k == "free_xz" else d[k] for k in d})[0]
        tops = top_joint_ids(d)
        Gf_fea, Gd_fea = unit_load_responses(xz[None], d["edges"], d["fixed_ids"], tops)
        n_nodes = len(xz)
        Gd_full = np.zeros((n_nodes, 2, len(tops)))
        Gd_full[d["free_ids"]] = Gd_free.reshape(len(d["free_ids"]), 2, len(tops))
        to_kN = 1000 * G / 1e3                      # unit load = 1 t -> kN
        to_m = 1000 * G / (E_STEEL * SECTION_A)     # unit load = 1 t -> m (dataset uses EA = 1)
        L = d["lengths"][i]
        bridges[t] = {
            "xz": xz, "edges": d["edges"], "kinds": d["kinds"], "lengths": L, "tops": tops,
            "top_x": xz[tops, 0], "fixed": set(int(k) for k in d["fixed_ids"]),
            "Gf_ml": Gf * to_kN, "Gf_fea": Gf_fea[0] * to_kN,
            "Gd": Gd_full.reshape(n_nodes * 2, len(tops)) * to_m,
            "pcr_kN": np.pi ** 2 * E_STEEL * SECTION_I / L ** 2 / 1e3,
        }

    # ---- choose the overloaded truck: fails one design, the other survives ----
    HEAVY_SCALE = 1.12
    heavy_axles = [(o * HEAVY_SCALE, sh) for o, sh in VEHICLES["truck"]["axles"]]

    def cap_curve(b, which):
        u = truck_util_per_tonne(b["Gf_" + which] / to_kN, b["top_x"], b["lengths"], {"axles": heavy_axles})
        with np.errstate(divide="ignore"):
            return 1 / u.max(1)                      # capacity (t) for each truck position
    cc = {t: {w: cap_curve(bridges[t], w) for w in ("ml", "fea")} for t in TRUSS_TYPES}
    best = None
    for weak, strong in (("Pratt", "Howe"), ("Howe", "Pratt")):
        for k, xs in enumerate(TRUCK_POSITIONS):
            if not (-8 <= xs <= 8):
                continue
            # at the stop: the weak bridge must fail under BOTH the ML and the physics check,
            # and on the way there the strong bridge must survive under both
            A = max(cc[weak]["ml"][k], cc[weak]["fea"][k])
            Bv = min(cc[strong]["ml"][:k + 1].min(), cc[strong]["fea"][:k + 1].min())
            worst_here = cc[weak]["ml"][k] <= cc[weak]["ml"][:k + 1].min() * 1.01
            score = Bv / A + (0.05 if worst_here else 0)
            if best is None or score > best[0]:
                best = (score, weak, strong, xs, A, Bv)
    _, weak, strong, x_stop, cap_w, cap_s = best
    margin = cap_s / cap_w
    w_over = round(2 * np.sqrt(cap_w * cap_s)) / 2 if margin > 1.06 else round(2 * 1.05 * cap_w) / 2
    print(f"Overloaded truck: {w_over:.1f} t stopping at x = {x_stop:.2f} m -> {weak} fails "
          f"(capacity there {cap_w:.1f} t), {strong} survives (capacity on the way {cap_s:.1f} t)")

    # ---- the traffic scenario (both bridges get identical traffic) ----
    RED, WHITE, TEAL, YELLOW, BLUE = [0.75, 0.06, 0.05], [0.85, 0.86, 0.88], [0.05, 0.45, 0.55], [0.95, 0.7, 0.05], [0.08, 0.25, 0.7]
    vehicles = [
        vehicle("Bike_1", "bicycle", [0.9, 0.3, 0.1], lane_y=BIKE_LANE_Y),
        vehicle("Bike_2", "bicycle", [0.2, 0.7, 0.3], lane_y=BIKE_LANE_Y),
        vehicle("Car_1", "car", RED),
        vehicle("Car_2", "car", WHITE),
        vehicle("Truck_1", "truck", BLUE, label="12 t"),
        vehicle("Car_3", "car", TEAL),
        vehicle("Truck_2", "truck", [0.1, 0.45, 0.2], label="12 t"),
        vehicle("Van_1", "van", WHITE),
        vehicle("Car_4", "car", YELLOW),
        vehicle("Heavy_Truck", "truck", [0.85, 0.15, 0.05], weight=w_over,
                label=f"OVERLOADED {w_over:.1f} t", scale=HEAVY_SCALE),
    ]
    # Timing is planned by when each vehicle's FRONT reaches the bridge (x = ARRIVE_X), so the
    # action starts straight away; the simulation runs a few seconds before frame 1 (pre-roll).
    #   jam: the teal car stops on the bridge (congestion ahead) - the others queue behind it
    ARRIVE_X = DECK_ENDS[0] - 1.0
    T_JAM_RELEASE, V_HEAVY = 14.0, 7.0
    arrive = {"Bike_1": (0.2, 4.5), "Bike_2": (1.0, 4.5), "Car_1": (0.6, 9.0), "Car_2": (2.0, 9.0),
              "Truck_1": (5.0, 7.0), "Car_3": (9.6, 8.0), "Truck_2": (10.2, 7.0), "Van_1": (11.0, 7.5),
              "Car_4": (11.6, 8.0)}
    stops = {"Car_3": (8.6, T_JAM_RELEASE), "Heavy_Truck": (float(x_stop), None)}
    jam = ["Car_3", "Truck_2", "Van_1", "Car_4"]
    lengths = {v["name"]: v["length_m"] for v in vehicles}

    def run(heavy_arrival):
        arr = dict(arrive, Heavy_Truck=(heavy_arrival, V_HEAVY))
        plan = []
        for v in vehicles:
            t_arr, sp = arr[v["name"]]
            t0 = t_arr - (ARRIVE_X - v["length_m"] / 2 - SPAWN_X) / sp        # may be negative (pre-roll)
            p_ = {"name": v["name"], "type": v["type"], "length_m": v["length_m"], "lane": v["lane_y"],
                  "t_enter": t0, "speed": sp}
            if v["name"] in stops:
                p_["stop_x"], p_["release_t"] = stops[v["name"]]
            plan.append(p_)
        pre_roll = max(0.0, -min(p_["t_enter"] for p_ in plan))
        for p_ in plan:
            p_["t_enter"] += pre_roll
            if p_.get("release_t") is not None:
                p_["release_t"] += pre_roll
        horizon = heavy_arrival if heavy_arrival < 500 else T_JAM_RELEASE + 12.0
        xs_all = simulate(plan, pre_roll + horizon + 15.0)
        k0 = int(round(pre_roll * FPS))
        return {n: x[k0:] for n, x in xs_all.items()}                     # frame 1 = t 0

    # pass 1: no heavy truck -> when has the jam completely left the span?
    xs = run(1e3)
    t_clear = max(int(np.argmax(xs[n] - lengths[n] / 2 >= DECK_ENDS[1] + 0.3)) for n in jam) / FPS
    # pass 2: the overloaded truck reaches the bridge just as the jam has cleared
    xs = run(t_clear + 0.4)
    heavy_x = xs["Heavy_Truck"]
    stop_frame = int(np.argmax(heavy_x >= x_stop - 1e-3)) + 1
    frame_end = stop_frame + 4 * FPS
    for v in vehicles:
        v["keys"] = [[int(f), round(float(x), 4)] for f, x in simplify_keys(xs[v["name"]][:frame_end])]
    min_gap = check_no_overlaps(vehicles, frame_end)
    print(f"Traffic simulation: no overlaps in {frame_end} frames (smallest gap {min_gap:.2f} m); heavy truck stops "
          f"at frame {stop_frame} (x = {heavy_x[stop_frame - 1]:.2f} m)")

    # phase captions follow what the vehicles actually do
    def first_frame(cond):
        return int(np.argmax(cond)) + 1
    t1 = xs["Truck_1"]
    f_truck_near = first_frame(t1 + 2.0 >= DECK_ENDS[0] - 4.0)
    f_truck_off = first_frame(t1 - 2.6 >= DECK_ENDS[1] + 0.5)
    jam = ["Car_3", "Truck_2", "Van_1", "Car_4"]
    jam_len = {v["name"]: v["length_m"] for v in vehicles}
    f_jam_clear = max(first_frame(xs[n] - jam_len[n] / 2 >= DECK_ENDS[1] + 0.5) for n in jam)
    phases = [
        {"start": 1, "end": f_truck_near, "caption": "1/4  Light traffic: bicycles and cars"},
        {"start": f_truck_near, "end": f_truck_off, "caption": "2/4  A 12 t truck crosses"},
        {"start": f_truck_off, "end": f_jam_clear, "caption": "3/4  Traffic jam on the bridge"},
        {"start": f_jam_clear, "end": frame_end + 1,
         "caption": f"4/4  Overloaded {w_over:.1f} t truck"},
    ]
    print("phases (s):", [round(ph["start"] / FPS, 1) for ph in phases], "end", round(frame_end / FPS, 1))

    # ---- per-frame stress with the ML influence lines (and the physics check) ----
    frames = np.arange(1, frame_end + 1)
    series = {t: {"ml": [], "fea": [], "sag": []} for t in TRUSS_TYPES}
    for f in frames:
        for t in TRUSS_TYPES:
            b = bridges[t]
            _, u, dsp, _ = loads_on(b, vehicles, f, "ml")
            _, u_f, _, _ = loads_on(b, vehicles, f, "fea")
            series[t]["ml"].append(u.max())
            series[t]["fea"].append(u_f.max())
            series[t]["sag"].append(-dsp[1::2].min())
    series = {t: {k: np.array(v) for k, v in s.items()} for t, s in series.items()}
    load_series = np.array([on_span_weight(vehicles, f) for f in frames])
    max_sag = max(series[t]["sag"].max() for t in TRUSS_TYPES)
    nice = np.array([2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100], float)
    scale = float(nice[np.argmin(np.abs(nice * max_sag - MAX_SHOWN_SAG_M))])
    for t in TRUSS_TYPES:
        s = series[t]
        pk = [s["ml"][ph["start"] - 1:min(ph["end"], frame_end) - 1].max() * 100 for ph in phases]
        print(f"{t}: peak utilisation light traffic {pk[0]:.0f}%, truck {pk[1]:.0f}%, jam {pk[2]:.0f}%, "
              f"overload (at the end) {s['ml'][-1] * 100:.0f}%  | ML vs physics max difference "
              f"{np.abs(s['ml'] - s['fea']).max() * 100:.1f} percentage points")
    print(f"max load on the span {load_series.max():.1f} t, max sag {max_sag * 1000:.0f} mm, shown x{scale:g}")

    # ---- export for Blender ----
    out = {
        "project": "ML-Driven Structural Stress & Bridge Failure Visualizer - live traffic",
        "fps": FPS, "frame_end": frame_end, "deformation_scale": scale,
        "deck": {"ends_x": list(DECK_ENDS), "width_m": 4.0, "road_start": ROAD_START, "road_end": ROAD_END},
        "steel": {"section": SECTION_NAME, "A_m2": SECTION_A, "fy_MPa": FY_STEEL / 1e6},
        "colour_bands_utilisation": {"safe_below": SAFE_LIMIT, "warning_from": WARNING_LIMIT, "failure_from": 1.0},
        "model": {"name": "Neural network (2 x 512)", "metrics": {
            t.lower(): metrics.get(f"{t}|Neural Network", {}) for t in TRUSS_TYPES}},
        "bridge": {"seed": rep_key[0], "graph_id": rep_key[1], "span_m": 20.0},
        "phases": phases,
        "vehicles": vehicles,
        "test_truck": {"weight_t": 15.0, "axles": [[o, s] for o, s in VEHICLES["truck"]["axles"]],
                       "length_m": VEHICLES["truck"]["length_m"]},
        "overload": {"weight_t": w_over, "x_stop": float(x_stop), "fails": weak, "survives": strong,
                     "stop_frame": stop_frame,
                     "capacity_t": {weak: float(cap_w), strong: float(cap_s)}},
        "bridges": {},
    }
    for t in TRUSS_TYPES:
        b = bridges[t]
        out["bridges"][t.lower()] = {
            "name": f"{t.upper()} TRUSS",
            "nodes": [{"id": k, "x": float(x), "z": float(z), "support": k in b["fixed"]} for k, (x, z) in enumerate(b["xz"])],
            "bars": [{"id": j, "start": int(e[0]), "end": int(e[1]), "length_m": float(b["lengths"][j]),
                      "kind": str(b["kinds"][j]), "pcr_kN": float(b["pcr_kN"][j])} for j, e in enumerate(b["edges"])],
            "top_joints": [int(k) for k in b["tops"]],
            "top_x": [float(x) for x in b["top_x"]],
            "infl_force_kN_per_t": np.round(b["Gf_ml"], 5).tolist(),
            "infl_force_kN_per_t_fea": np.round(b["Gf_fea"], 5).tolist(),
            "infl_disp_m_per_t": np.round(b["Gd"], 8).tolist(),
            "peak_utilisation_timeline": np.round(series[t]["ml"], 4).tolist(),
        }
    (PROJECT_DIR / "results_traffic.json").write_text(json.dumps(out), encoding="utf-8")
    make_chart(frames, series, load_series, phases, w_over)
    print("Saved results_traffic.json and charts/traffic_timeline.png")


def make_chart(frames, series, load_series, phases, w_over):
    tsec = frames / FPS
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
    short = ["Bikes & cars", "12 t truck", "Traffic jam", f"Overloaded {w_over:.0f} t truck"]
    for k, ph in enumerate(phases):
        if k % 2 == 0:
            for a in (ax, ax2):
                a.axvspan(ph["start"] / FPS, ph["end"] / FPS, color="#eeeeee", lw=0)
        ax.text((ph["start"] / FPS + min(ph["end"], frames[-1]) / FPS) / 2, 114, short[k], ha="center",
                fontsize=8, color=TEXT2)
    for t in TRUSS_TYPES:
        ax.plot(tsec, series[t]["fea"] * 100, color=TYPE_COLOR[t], lw=4, alpha=0.25)
        ax.plot(tsec, series[t]["ml"] * 100, color=TYPE_COLOR[t], lw=1.8, label=f"{t} truss (ML)")
    ax.plot([], [], color=TEXT2, lw=4, alpha=0.3, label="physics check (FEA)")
    ax.axhline(100, color="#dc3c3d", lw=1, ls=":")
    ax.text(tsec[0], 102, "100% = failure", fontsize=8, color="#dc3c3d")
    ax.set_ylim(0, 122)
    ax.set_ylabel("Peak bar utilisation (%)")
    ax.set_title("Live ML stress prediction during the traffic scenario (same traffic on both bridges)", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.62), fontsize=8)
    ax2.fill_between(tsec, load_series, color="#6a4ce2", alpha=0.35, lw=0)
    ax2.set_ylabel("Load on span (t)")
    ax2.set_xlabel("Time (s)")
    fig.savefig(CHARTS_DIR / "traffic_timeline.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
