"""
Step 3 - Use the best trained ML model to predict how a Pratt and a Howe bridge
(with exactly the same joint positions) respond to increasing load, and export
everything Blender needs to results.json.

  * picks the most typical bridge pair from the unseen test set
  * the ML model predicts the force in every bar and the displacement of every joint
  * converts to real steel values: force (kN), stress (MPa), buckling, utilisation
  * 4 load stages: unloaded -> half design load -> design load -> overload
  * also compares Pratt vs Howe on ALL test bridge pairs (failure load)

Outputs: results.json, charts/pratt_vs_howe_stress.png, charts/failure_load_comparison.png
Usage:   python predict_scenarios.py
"""
import json
import math

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bridge_common import (PROCESSED_DIR, MODELS_DIR, CHARTS_DIR, PROJECT_DIR, TRUSS_TYPES,
                           MAIN_PANELS, TEST_SEEDS, DESIGN_LOAD_T, SECTION_NAME, SECTION_A,
                           SECTION_I, E_STEEL, FY_STEEL, SAFE_LIMIT, WARNING_LIMIT,
                           bar_check, failure_load_t, status_from_util, real_displacement_m,
                           make_features)
from train_model import TYPE_COLOR, TEXT, TEXT2, GRID

# Animation timeline (frames). Each stage is reached at "start" and held until "end".
TIMELINE = [
    {"stage": 0, "start": 1, "end": 15},
    {"stage": 1, "start": 40, "end": 55},
    {"stage": 2, "start": 80, "end": 95},
    {"stage": 3, "start": 120, "end": 150},
]
MAX_SHOWN_SAG_M = 0.6   # exaggerate deformation so the biggest sag looks ~0.6 m


def nice_round(x):
    for step in (1, 2, 2.5, 5, 10):
        for mag in (1, 10, 100, 1000):
            if step * mag >= x:
                return step * mag
    return x


def full_nodes(d, i):
    """All joint coordinates (X, Z) of bridge i, in node-id order."""
    n_nodes = len(d["free_ids"]) + len(d["fixed_ids"])
    xz = np.zeros((n_nodes, 2))
    xz[d["fixed_ids"]] = d["fixed_xz"]
    xz[d["free_ids"]] = d["free_xz"][i].reshape(-1, 2)
    return xz


def full_disp(d, disp_free):
    n_nodes = len(d["free_ids"]) + len(d["fixed_ids"])
    u = np.zeros((n_nodes, 2))
    u[d["free_ids"]] = np.asarray(disp_free).reshape(-1, 2)
    return u


def main():
    data, preds = {}, {}
    metrics = json.loads((PROJECT_DIR / "metrics.json").read_text(encoding="utf-8"))
    model_names = {t: metrics.get(f"{t}|{MAIN_PANELS}|best", "ML model") for t in TRUSS_TYPES}
    for t in TRUSS_TYPES:
        d = dict(np.load(PROCESSED_DIR / f"{t}_p{MAIN_PANELS}.npz", allow_pickle=False))
        d["X"] = make_features(d)
        model = joblib.load(MODELS_DIR / f"{t}_p{MAIN_PANELS}_best.joblib")
        test = np.where(np.isin(d["seed"], TEST_SEEDS))[0]
        P = model.predict(d["X"][test])
        n_bars = d["axial"].shape[1]
        data[t] = d
        preds[t] = {(int(d["seed"][i]), int(d["gid"][i])): (i, P[k, :n_bars], P[k, n_bars:])
                    for k, i in enumerate(test)}

    # ---- Pratt vs Howe on every test pair with identical geometry ----------
    pairs = sorted(set(preds["Pratt"]) & set(preds["Howe"]))
    print(f"{len(pairs)} Pratt/Howe test pairs with identical geometry")
    fl = {t: {"ml": [], "true": []} for t in TRUSS_TYPES}
    for key in pairs:
        for t in TRUSS_TYPES:
            i, ax_ml, _ = preds[t][key]
            L = data[t]["lengths"][i]
            fl[t]["ml"].append(failure_load_t(ax_ml, L))
            fl[t]["true"].append(failure_load_t(data[t]["axial"][i], L))
    fl = {t: {k: np.array(v) for k, v in fl[t].items()} for t in TRUSS_TYPES}
    pratt_stronger_ml = float(np.mean(fl["Pratt"]["ml"] > fl["Howe"]["ml"]) * 100)
    pratt_stronger_true = float(np.mean(fl["Pratt"]["true"] > fl["Howe"]["true"]) * 100)

    # ---- representative pair: both failure loads closest to their test-set medians ---
    med = {t: np.median(fl[t]["ml"]) for t in TRUSS_TYPES}
    dist = sum(((fl[t]["ml"] - med[t]) / med[t]) ** 2 for t in TRUSS_TYPES)
    rep_key = pairs[int(np.argmin(dist))]
    print(f"Representative bridge: seed {rep_key[0]}, graph {rep_key[1]} "
          f"(failure loads closest to the medians {med['Pratt']:.1f} t / {med['Howe']:.1f} t)")

    fl_rep = {t: failure_load_t(preds[t][rep_key][1], data[t]["lengths"][preds[t][rep_key][0]])
              for t in TRUSS_TYPES}
    lo_fl, hi_fl = min(fl_rep.values()), max(fl_rep.values())
    # overload: between the two failure loads, so the weaker design fails first
    overload = round((lo_fl + hi_fl) / 2) if hi_fl - lo_fl >= 2 else math.ceil(1.05 * lo_fl)
    overload = max(overload, math.ceil(lo_fl * 1.02))
    stage_loads = [0.0, 0.5 * DESIGN_LOAD_T, DESIGN_LOAD_T, float(overload)]
    stage_names = ["Unloaded", "Half design load", "Design load", "Overload"]

    # deformation exaggeration
    max_sag = max(np.abs(real_displacement_m(preds[t][rep_key][2], stage_loads[-1])).max()
                  for t in TRUSS_TYPES)
    deform_scale = nice_round(MAX_SHOWN_SAG_M / max_sag) if max_sag > 0 else 1.0

    bridges = {}
    for t in TRUSS_TYPES:
        d = data[t]
        i, ax_ml, disp_ml = preds[t][rep_key]
        L = d["lengths"][i]
        nodes = full_nodes(d, i)
        support = set(int(s) for s in d["fixed_ids"])
        stages = []
        for s, load in enumerate(stage_loads):
            chk = bar_check(ax_ml, L, load)
            chk_true = bar_check(d["axial"][i], L, load)
            u = full_disp(d, real_displacement_m(disp_ml, load))
            crit = int(chk["utilisation"].argmax()) if load > 0 else None
            peak_u = float(chk["utilisation"].max())
            stages.append({
                "stage": s, "name": stage_names[s], "load_t": load,
                "bar_force_kN": np.round(chk["force_kN"], 3).tolist(),
                "bar_stress_MPa": np.round(chk["stress_MPa"], 2).tolist(),
                "bar_utilisation": np.round(chk["utilisation"], 4).tolist(),
                "bar_mode": chk["mode"].tolist(),
                "node_disp_m": np.round(u, 5).tolist(),
                "peak_stress_MPa": float(np.abs(chk["stress_MPa"]).max()),
                "peak_utilisation": peak_u,
                "equivalent_peak_stress_MPa": peak_u * FY_STEEL / 1e6,
                "max_sag_mm": float(-u[:, 1].min() * 1000),
                "critical_bar": crit,
                "status": status_from_util(peak_u),
                "dataset_peak_utilisation": float(chk_true["utilisation"].max()),
            })
        bridges[t.lower()] = {
            "name": f"{t.upper()} TRUSS",
            "nodes": [{"id": k, "x": float(x), "z": float(z), "support": k in support}
                      for k, (x, z) in enumerate(nodes)],
            "bars": [{"id": b, "start": int(a), "end": int(c), "length_m": float(L[b]),
                      "kind": str(d["kinds"][b])} for b, (a, c) in enumerate(d["edges"])],
            "stages": stages,
            "failure_load_t_ml": float(fl_rep[t]),
            "failure_load_t_dataset": float(failure_load_t(d["axial"][i], L)),
            "ml_force_abs_error_kN_at_design_load": float(np.mean(np.abs(
                bar_check(ax_ml, L, DESIGN_LOAD_T)["force_kN"]
                - bar_check(d["axial"][i], L, DESIGN_LOAD_T)["force_kN"]))),
        }

    results = {
        "project": "ML-Driven Structural Stress & Bridge Failure Visualizer (Pratt vs Howe)",
        "dataset": "TrussGraph (ETH Zurich), Zenodo DOI 10.5281/zenodo.21841194, CC BY 4.0",
        "bridge": {"panels": MAIN_PANELS, "span_m": 20.0, "seed": rep_key[0], "graph_id": rep_key[1],
                   "deck_width_m": 3.0},
        "model": {t.lower(): model_names[t] for t in TRUSS_TYPES},
        "model_test_metrics": {t.lower(): metrics.get(f"{t}|{MAIN_PANELS}|{model_names[t]}", {})
                               for t in TRUSS_TYPES},
        "steel": {"section": SECTION_NAME, "A_m2": SECTION_A, "I_m4": SECTION_I,
                  "E_Pa": E_STEEL, "fy_MPa": FY_STEEL / 1e6},
        "colour_bands_utilisation": {"safe_below": SAFE_LIMIT, "warning_from": WARNING_LIMIT,
                                     "failure_from": 1.0},
        "design_load_t": DESIGN_LOAD_T,
        "stage_loads_t": stage_loads,
        "timeline": TIMELINE,
        "frame_end": TIMELINE[-1]["end"],
        "deformation_scale": deform_scale,
        "test_set_comparison": {
            "pairs": len(pairs),
            "pratt_stronger_pct_ml": pratt_stronger_ml,
            "pratt_stronger_pct_dataset": pratt_stronger_true,
            "median_failure_load_t_ml": {t: float(np.median(fl[t]["ml"])) for t in TRUSS_TYPES},
            "median_failure_load_t_dataset": {t: float(np.median(fl[t]["true"])) for t in TRUSS_TYPES},
        },
        "bridges": bridges,
    }
    out = PROJECT_DIR / "results.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")

    print(f"Stage loads (t): {stage_loads}   deformation shown x{deform_scale:g}")
    for t in TRUSS_TYPES:
        b = bridges[t.lower()]
        print(f"{t}: failure load ML {b['failure_load_t_ml']:.1f} t vs dataset "
              f"{b['failure_load_t_dataset']:.1f} t")
        for s in b["stages"][1:]:
            print(f"   {s['name']:17s} {s['load_t']:5.1f} t  peak stress {s['peak_stress_MPa']:6.1f} MPa  "
                  f"utilisation {s['peak_utilisation']*100:5.1f}%  sag {s['max_sag_mm']:5.1f} mm  {s['status']}")
    tc = results["test_set_comparison"]
    print(f"Across {tc['pairs']} test pairs, Pratt is stronger in {tc['pratt_stronger_pct_ml']:.1f}% "
          f"(ML) / {tc['pratt_stronger_pct_dataset']:.1f}% (dataset)")
    make_charts(results, fl)
    print(f"Saved {out}")


def make_charts(results, fl):
    CHARTS_DIR.mkdir(exist_ok=True)
    loads = np.linspace(0, results["stage_loads_t"][-1] * 1.05, 100)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for lim, lbl in [(100, "100 MPa: safe limit"), (180, "180 MPa: warning"), (250, "250 MPa: failure (yield)")]:
        ax.axhline(lim, color=TEXT2 if lim < 250 else "#dc3c3d", lw=1, ls=":")
        ax.text(loads[0], lim + 4, lbl, fontsize=8, color=TEXT2)
    for t in TRUSS_TYPES:
        b = results["bridges"][t.lower()]
        u_per_t = b["stages"][2]["peak_utilisation"] / results["design_load_t"]
        ax.plot(loads, u_per_t * loads * 250, lw=2, color=TYPE_COLOR[t], label=f"{t} truss (ML)")
        st = b["stages"]
        ax.plot([s["load_t"] for s in st], [s["dataset_peak_utilisation"] * 250 for s in st], "o",
                ms=7, mfc="white", mec=TYPE_COLOR[t], mew=2, label=f"{t} truss (dataset check)")
        ax.annotate(f"{t} fails at {b['failure_load_t_ml']:.1f} t", (b["failure_load_t_ml"], 250),
                    xytext=(-10, 14) if t == "Pratt" else (10, -18), textcoords="offset points",
                    ha="right" if t == "Pratt" else "left", fontsize=8, color=TEXT,
                    arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
        ax.plot([b["failure_load_t_ml"]], [250], marker="x", ms=8, mew=2, color=TYPE_COLOR[t])
    ax.set_xlabel("Total load on the bridge (tonnes)")
    ax.set_ylabel("Peak equivalent stress (MPa)")
    ax.set_title("Same geometry, different diagonals: peak stress as load increases", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(CHARTS_DIR / "pratt_vs_howe_stress.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    hi = max(fl[t]["ml"].max() for t in TRUSS_TYPES)
    lo = min(fl[t]["ml"].min() for t in TRUSS_TYPES)
    bins = np.linspace(lo, hi, 30)
    for t in TRUSS_TYPES:
        axes[0].hist(fl[t]["ml"], bins=bins, color=TYPE_COLOR[t], alpha=0.55, label=f"{t} truss",
                     edgecolor="white", linewidth=0.6)
    top = axes[0].get_ylim()[1] * 1.15
    axes[0].set_ylim(0, top)
    for k, t in enumerate(TRUSS_TYPES):
        med = np.median(fl[t]["ml"])
        axes[0].axvline(med, color=TYPE_COLOR[t], lw=2)
        axes[0].text(med, top * (0.97 - 0.07 * k), f" {t} median {med:.1f} t ", color=TEXT,
                     fontsize=8, ha="left" if t == "Howe" else "right", va="top")
    axes[0].set_xlabel("ML-predicted failure load (tonnes)")
    axes[0].set_ylabel("Number of test bridges")
    axes[0].set_title("Failure load of every unseen test bridge", loc="left")
    axes[0].legend(loc="center left")
    axes[1].scatter(fl["Pratt"]["ml"], fl["Howe"]["ml"], s=8, alpha=0.4, color="#6a4ce2", linewidths=0)
    axes[1].plot([lo, hi], [lo, hi], color=TEXT2, ls="--", lw=1)
    axes[1].text(hi, lo, "Pratt stronger ↘", ha="right", va="bottom", fontsize=8, color=TEXT2)
    axes[1].text(lo, hi, "↖ Howe stronger", ha="left", va="top", fontsize=8, color=TEXT2)
    axes[1].set_xlabel("Pratt failure load (t)")
    axes[1].set_ylabel("Howe failure load (t), same geometry")
    axes[1].set_title("Pair by pair: same joints, diagonals flipped", loc="left")
    fig.savefig(CHARTS_DIR / "failure_load_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
