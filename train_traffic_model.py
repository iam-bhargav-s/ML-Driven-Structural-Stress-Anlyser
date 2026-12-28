"""
Step 4b - Train the neural network for MOVING loads (vehicles).

Input : bridge geometry only (same features as Step 2)
Output: the bridge's influence lines, i.e. for a 1-unit load at each of the 9 deck joints,
        the force in all 37 bars and the displacement of all 18 free joints (657 numbers).

Because the structure is linear, any traffic (bikes, cars, trucks at any positions) is then
just a weighted sum of these influence lines, so the trained network can predict the stress
in every bar for every vehicle position, every frame.

Checks on the unseen test bridges:
  * R2 of the predicted influence lines
  * ML influence lines x dataset load pattern  vs  the dataset's own bar forces
  * a standard 12 t truck rolled across every test bridge: ML vs physics truck capacity

Outputs: models/<Type>_p10_traffic.joblib, traffic_metrics.txt/json, charts/influence_lines.png,
         charts/truck_capacity_comparison.png
Usage:   python train_traffic_model.py
"""
import json
import time

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bridge_common import (PROCESSED_DIR, MODELS_DIR, CHARTS_DIR, PROJECT_DIR, TRUSS_TYPES, MAIN_PANELS,
                           TEST_SEEDS, ScaledTargets, make_features, all_node_xz, top_joint_ids,
                           STANDARD_TRUCK, SECTION_A, FY_STEEL, E_STEEL, SECTION_I, G, TRUSSES_PER_BRIDGE)
from train_model import TYPE_COLOR, TEXT, TEXT2

TRUCK_POSITIONS = np.arange(-14.0, 14.01, 0.25)


def truck_util_per_tonne(G_force, joint_x, lengths, truck=STANDARD_TRUCK):
    """
    Utilisation of every bar for a 1-tonne truck at every position (linear, so it scales).
    G_force: (n_bars, n_joints) bar force per unit downward load at each deck joint.
    Returns (n_positions, n_bars).
    """
    xs = np.concatenate([[-10.0], joint_x, [10.0]])
    P = np.zeros((len(TRUCK_POSITIONS), len(joint_x)))
    for off, share in truck["axles"]:
        for k in range(len(joint_x)):
            hat = np.zeros(len(xs))
            hat[k + 1] = 1.0
            P[:, k] += share * np.interp(TRUCK_POSITIONS + off, xs, hat, left=0, right=0)
    P *= 1000 * G / TRUSSES_PER_BRIDGE                      # newtons on ONE truss per tonne of truck
    F = P @ G_force.T                                       # (positions, bars), + = tension
    p_cr = np.pi ** 2 * E_STEEL * SECTION_I / lengths ** 2
    u = np.abs(F) / (SECTION_A * FY_STEEL)
    return np.where(F < 0, np.maximum(u, np.abs(F) / p_cr), u)


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    CHARTS_DIR.mkdir(exist_ok=True)
    out, examples, capacities = {}, {}, {}
    for t in TRUSS_TYPES:
        d = dict(np.load(PROCESSED_DIR / f"{t}_p{MAIN_PANELS}.npz", allow_pickle=False))
        inf = dict(np.load(PROCESSED_DIR / f"influence_{t}_p{MAIN_PANELS}.npz", allow_pickle=False))
        X = make_features(d)
        N, B, T = inf["G_force"].shape
        Y = np.hstack([inf["G_force"].reshape(N, -1), inf["G_disp"].reshape(N, -1)]).astype(np.float64)
        te = np.isin(d["seed"], TEST_SEEDS)
        tr = ~te
        print(f"\n{t}: {tr.sum()} train / {te.sum()} test bridges, {X.shape[1]} inputs -> {Y.shape[1]} outputs")
        models = {
            "Linear (baseline)": make_pipeline(StandardScaler(), Ridge(alpha=1e-2)),
            "Neural Network": make_pipeline(StandardScaler(), MLPRegressor(
                hidden_layer_sizes=(512, 512), early_stopping=True, max_iter=400, random_state=42)),
        }
        xz = all_node_xz(d)
        jx = xz[:, top_joint_ids(d), 0]
        idx_te = np.where(te)[0]
        Gf_true = inf["G_force"][idx_te].astype(np.float64)
        cap_true = np.array([1 / truck_util_per_tonne(Gf_true[i], jx[n], d["lengths"][n]).max()
                             for i, n in enumerate(idx_te)])
        for name, m in models.items():
            t0 = time.time()
            model = ScaledTargets(m).fit(X[tr], Y[tr])
            P = model.predict(X[te])
            Gf = P[:, :B * T].reshape(-1, B, T)
            Gd = P[:, B * T:]
            w = inf["dataset_load_pattern"][idx_te]
            fit = np.einsum("nbt,nt->nb", Gf, w)
            util = [truck_util_per_tonne(Gf[i], jx[n], d["lengths"][n]) for i, n in enumerate(idx_te)]
            cap = np.array([1 / u.max() for u in util])
            pos_pred = np.array([TRUCK_POSITIONS[u.max(1).argmax()] for u in util])
            pos_true = np.array([TRUCK_POSITIONS[truck_util_per_tonne(Gf_true[i], jx[n], d["lengths"][n])
                                                 .max(1).argmax()] for i, n in enumerate(idx_te)])
            m_ = {
                "influence_force_R2": float(r2_score(Gf_true.reshape(len(idx_te), -1), P[:, :B * T],
                                                     multioutput="variance_weighted")),
                "influence_disp_R2": float(r2_score(Y[te, B * T:], Gd, multioutput="variance_weighted")),
                "dataset_forces_R2": float(r2_score(d["axial"][te], fit, multioutput="variance_weighted")),
                "truck_capacity_MAPE_pct": float(np.mean(np.abs(cap - cap_true) / cap_true) * 100),
                "worst_truck_position_within_1m_pct": float(np.mean(np.abs(pos_pred - pos_true) <= 1.0) * 100),
                "train_s": time.time() - t0,
            }
            out[f"{t}|{name}"] = m_
            print(f"  {name:18s} influence R2 force {m_['influence_force_R2']:.4f} disp {m_['influence_disp_R2']:.4f} | "
                  f"dataset forces R2 {m_['dataset_forces_R2']:.4f} | truck capacity error "
                  f"{m_['truck_capacity_MAPE_pct']:.2f}% | worst position within 1 m "
                  f"{m_['worst_truck_position_within_1m_pct']:.1f}%  ({m_['train_s']:.0f}s)")
            if name == "Neural Network":
                joblib.dump(model, MODELS_DIR / f"{t}_p{MAIN_PANELS}_traffic.joblib")
                capacities[t] = {"ml": cap, "true": cap_true, "key": list(zip(d["seed"][te], d["gid"][te]))}
                examples[t] = (Gf, Gf_true, jx[idx_te], d["lengths"][idx_te], d["kinds"],
                               int(np.argmin(np.abs(cap_true - np.median(cap_true)))))

    # pairwise truck capacity: same geometry, Pratt vs Howe
    kp = {k: i for i, k in enumerate(capacities["Pratt"]["key"])}
    kh = {k: i for i, k in enumerate(capacities["Howe"]["key"])}
    common = sorted(set(kp) & set(kh))
    cp = np.array([capacities["Pratt"]["ml"][kp[k]] for k in common])
    ch = np.array([capacities["Howe"]["ml"][kh[k]] for k in common])
    cp_t = np.array([capacities["Pratt"]["true"][kp[k]] for k in common])
    ch_t = np.array([capacities["Howe"]["true"][kh[k]] for k in common])
    summary = {"pairs": len(common),
               "truck": "2-axle truck, axles 4.6 m apart, 65% / 35% of the weight",
               "median_truck_capacity_t_ml": {"Pratt": float(np.median(cp)), "Howe": float(np.median(ch))},
               "median_truck_capacity_t_physics": {"Pratt": float(np.median(cp_t)), "Howe": float(np.median(ch_t))},
               "pratt_stronger_pct_ml": float(np.mean(cp > ch) * 100),
               "pratt_stronger_pct_physics": float(np.mean(cp_t > ch_t) * 100)}
    out["truck_comparison"] = summary
    (PROJECT_DIR / "traffic_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    lines = ["Moving-load (traffic) model - unseen test bridges", ""]
    for k, v in out.items():
        if "|" in k:
            lines.append(f"{k.replace('|', '  '):30s} influence-line R2 (forces) {v['influence_force_R2']:.4f}, "
                         f"(displacements) {v['influence_disp_R2']:.4f}; reproduces dataset forces R2 "
                         f"{v['dataset_forces_R2']:.4f}; truck capacity error {v['truck_capacity_MAPE_pct']:.2f}%; "
                         f"worst truck position within 1 m: {v['worst_truck_position_within_1m_pct']:.1f}%")
    lines += ["", f"Standard truck ({summary['truck']}) on {summary['pairs']} test pairs with identical geometry:",
              f"  median capacity  Pratt {summary['median_truck_capacity_t_ml']['Pratt']:.1f} t, "
              f"Howe {summary['median_truck_capacity_t_ml']['Howe']:.1f} t (ML)   |   physics: "
              f"Pratt {summary['median_truck_capacity_t_physics']['Pratt']:.1f} t, "
              f"Howe {summary['median_truck_capacity_t_physics']['Howe']:.1f} t",
              f"  Pratt carries the heavier truck in {summary['pratt_stronger_pct_ml']:.1f}% of pairs (ML), "
              f"{summary['pratt_stronger_pct_physics']:.1f}% (physics)"]
    (PROJECT_DIR / "traffic_metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    make_charts(examples, cp, ch)


def make_charts(examples, cp, ch):
    # influence line of the most stressed bar of one test bridge: ML vs physics
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, t in zip(axes, TRUSS_TYPES):
        Gf, Gf_true, jx, L, kinds, i = examples[t]      # the test bridge with the median truck capacity
        u_true = truck_util_per_tonne(Gf_true[i], jx[i], L[i])
        u_ml = truck_util_per_tonne(Gf[i], jx[i], L[i])
        b = int(u_true.max(0).argmax())
        ax.plot(TRUCK_POSITIONS, u_true[:, b] * 12 * 100, color=TEXT2, lw=4, alpha=0.35, label="physics (FEA)")
        ax.plot(TRUCK_POSITIONS, u_ml[:, b] * 12 * 100, color=TYPE_COLOR[t], lw=2, label="neural network")
        ax.axvspan(-10, 10, color="#e6e6e6", alpha=0.35, lw=0)
        ax.text(0, 2, "bridge span", ha="center", fontsize=8, color=TEXT2)
        ax.set_title(f"{t}: {kinds[b].replace('_', ' ')} bar {b}", loc="left")
        ax.set_xlabel("Position of a 12 t truck along the deck (m)")
        ax.legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel("Utilisation of the bar (%)")
    fig.suptitle("Influence line: how the critical bar's stress changes as a 12 t truck drives across "
                 "(typical unseen test bridge)",
                 x=0.01, y=1.03, ha="left", fontweight="bold", color=TEXT)
    fig.savefig(CHARTS_DIR / "influence_lines.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.6))
    lo, hi = min(cp.min(), ch.min()), max(cp.max(), ch.max())
    ax.scatter(cp, ch, s=8, alpha=0.4, color="#6a4ce2", linewidths=0)
    ax.plot([lo, hi], [lo, hi], color=TEXT2, ls="--", lw=1)
    ax.text(hi, lo, "Pratt stronger ↘", ha="right", va="bottom", fontsize=8, color=TEXT2)
    ax.text(lo, hi, "↖ Howe stronger", ha="left", va="top", fontsize=8, color=TEXT2)
    ax.set_xlabel("Heaviest truck the Pratt bridge can carry (t)")
    ax.set_ylabel("Heaviest truck the Howe bridge can carry (t)")
    ax.set_title("Truck capacity, pair by pair (same joints)", loc="left")
    fig.savefig(CHARTS_DIR / "truck_capacity_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
