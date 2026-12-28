"""
Step 2 - Train ML surrogate models that predict, from the bridge geometry alone,
the axial force in every bar and the displacement of every joint.

Models compared (for both Pratt and Howe, for every panel count):
  * Linear regression (Ridge)  - simple baseline
  * Random Forest              - multi-output
  * XGBoost                    - multi-output gradient boosted trees
  * Neural network (MLP)       - 2 hidden layers of 256 neurons
The model with the best R2 on the unseen test bridges is saved as
models/<Type>_p<panels>_best.joblib and drives the Blender animation.

Train / test split: bridges from 8 of the 10 random seeds are used for training,
bridges from the other 2 seeds (TEST_SEEDS, 20%) are only used for testing,
so the test bridges are geometries the models have never seen.

Outputs:
  metrics.txt, metrics.json
  models/<Type>_p<panels>_best.joblib  (used by predict_scenarios.py)
  charts/model_comparison.png, charts/actual_vs_predicted.png,
  charts/accuracy_by_panels.png

Usage:  python train_model.py            (all panel counts)
        python train_model.py --panels 10
"""
import argparse
import json
import time

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bridge_common import (PROCESSED_DIR, MODELS_DIR, CHARTS_DIR, PROJECT_DIR, TRUSS_TYPES,
                           PANEL_COUNTS, MAIN_PANELS, TEST_SEEDS, DESIGN_LOAD_T,
                           tonnes_to_truss_newtons, bar_check, failure_load_t, ScaledTargets,
                           make_features)

try:
    from xgboost import XGBRegressor
    HAVE_XGB = True
except ImportError:
    HAVE_XGB = False

# Chart styling (blue = Pratt, orange = Howe everywhere in the report)
TYPE_COLOR = {"Pratt": "#257de0", "Howe": "#f47230"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def make_models(fast):
    models = {"Linear (baseline)": make_pipeline(StandardScaler(), Ridge(alpha=1e-3))}
    models["Random Forest"] = RandomForestRegressor(
        n_estimators=60 if fast else 120, min_samples_leaf=2, max_features=0.5,
        n_jobs=-1, random_state=42)
    if HAVE_XGB:
        models["XGBoost"] = XGBRegressor(
            n_estimators=300 if fast else 700, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, tree_method="hist",
            multi_strategy="multi_output_tree", random_state=42, n_jobs=-1)
    else:
        print("  (xgboost not installed - using sklearn HistGradientBoosting instead)")
        models["Gradient Boosting"] = MultiOutputRegressor(
            HistGradientBoostingRegressor(max_iter=150 if fast else 300, learning_rate=0.08), n_jobs=-1)
    models["Neural Network"] = make_pipeline(StandardScaler(), MLPRegressor(
        hidden_layer_sizes=(256, 256), early_stopping=True, max_iter=150 if fast else 400,
        random_state=42))
    return {k: ScaledTargets(m) for k, m in models.items()}


def evaluate(d, axial_true, axial_pred, disp_true, disp_pred, idx_test):
    """Metrics in engineering units (forces in kN at the 20 t design load)."""
    kN = tonnes_to_truss_newtons(DESIGN_LOAD_T) / 1e3
    L = d["lengths"][idx_test]
    fl_true = np.array([failure_load_t(a, l) for a, l in zip(axial_true, L)])
    fl_pred = np.array([failure_load_t(a, l) for a, l in zip(axial_pred, L)])
    # critical member found correctly = the bar the model flags is truly within 2% of the
    # most-utilised bar (the bridges are symmetric, so mirror-image bars tie exactly)
    crit_ok = []
    for a_t, a_p, l in zip(axial_true, axial_pred, L):
        u_true = bar_check(a_t, l, 1)["utilisation"]
        k_pred = bar_check(a_p, l, 1)["utilisation"].argmax()
        crit_ok.append(u_true[k_pred] >= 0.98 * u_true.max())
    return {
        "force_R2": float(r2_score(axial_true, axial_pred, multioutput="variance_weighted")),
        "force_RMSE_kN": float(np.sqrt(mean_squared_error(axial_true * kN, axial_pred * kN))),
        "force_MAE_kN": float(mean_absolute_error(axial_true * kN, axial_pred * kN)),
        "disp_R2": float(r2_score(disp_true, disp_pred, multioutput="variance_weighted")),
        "failure_load_MAPE_pct": float(np.mean(np.abs(fl_pred - fl_true) / fl_true) * 100),
        "critical_bar_accuracy_pct": float(np.mean(crit_ok) * 100),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", type=int, nargs="+", default=PANEL_COUNTS)
    ap.add_argument("--fast", action="store_true", help="fewer trees (quick test run)")
    args = ap.parse_args()
    MODELS_DIR.mkdir(exist_ok=True)
    CHARTS_DIR.mkdir(exist_ok=True)

    # keep results of panel counts trained in an earlier run
    results, scatter = {}, {}
    old = PROJECT_DIR / "metrics.json"
    if old.exists():
        prev = json.loads(old.read_text(encoding="utf-8"))
        results = {k: v for k, v in prev.items() if int(k.split("|")[1]) not in args.panels}
    for panels in args.panels:
        for ttype in TRUSS_TYPES:
            f = PROCESSED_DIR / f"{ttype}_p{panels}.npz"
            if not f.exists():
                print(f"skip {f.name} (run prepare_data.py first)")
                continue
            d = dict(np.load(f, allow_pickle=False))
            d["X"] = make_features(d)
            n_bars = d["axial"].shape[1]
            Y = np.hstack([d["axial"], d["disp"]])
            test = np.isin(d["seed"], TEST_SEEDS)
            tr, te = np.where(~test)[0], np.where(test)[0]
            print(f"\n{ttype} p{panels}: {len(tr)} train / {len(te)} test bridges, "
                  f"{d['X'].shape[1]} features -> {Y.shape[1]} outputs")
            best_name, best_r2 = None, -np.inf
            for name, model in make_models(args.fast).items():
                t0 = time.time()
                model.fit(d["X"][tr], Y[tr])
                fit_s = time.time() - t0
                t0 = time.time()
                P = model.predict(d["X"][te])
                pred_ms = (time.time() - t0) / len(te) * 1e3
                m = evaluate(d, Y[te, :n_bars], P[:, :n_bars], Y[te, n_bars:], P[:, n_bars:], te)
                m.update(train_s=fit_s, predict_ms_per_bridge=pred_ms,
                         n_train=int(len(tr)), n_test=int(len(te)))
                results[f"{ttype}|{panels}|{name}"] = m
                print(f"  {name:18s} force R2={m['force_R2']:.4f}  MAE={m['force_MAE_kN']:.2f} kN  "
                      f"disp R2={m['disp_R2']:.4f}  fail-load err={m['failure_load_MAPE_pct']:.2f}%  "
                      f"critical bar={m['critical_bar_accuracy_pct']:.1f}%  ({fit_s:.0f}s)")
                if m["force_R2"] > best_r2:
                    best_name, best_r2 = name, m["force_R2"]
                    joblib.dump(model, MODELS_DIR / f"{ttype}_p{panels}_best.joblib")
                    if panels == MAIN_PANELS:
                        scatter[ttype] = (name, Y[te, :n_bars], P[:, :n_bars])
            results[f"{ttype}|{panels}|best"] = best_name
            print(f"  -> best model: {best_name}")

    results = dict(sorted(results.items(), key=lambda kv: (int(kv[0].split("|")[1]),
                                                           TRUSS_TYPES.index(kv[0].split("|")[0]))))
    # ---- metrics.txt -----------------------------------------------------
    lines = ["ML surrogate model results (test set = bridges from unseen seeds "
             f"{TEST_SEEDS}, about 20%)",
             f"Forces in kN at the {DESIGN_LOAD_T:.0f} t design load. R2 = variance-weighted over all outputs.",
             "", f"{'Truss':6s} {'Panels':>6s}  {'Model':18s} {'Force R2':>9s} {'RMSE kN':>8s} "
             f"{'MAE kN':>7s} {'Disp R2':>8s} {'FailLoad err%':>13s} {'CritBar %':>9s}"]
    for key, m in results.items():
        t, p, name = key.split("|")
        if name == "best":
            continue
        lines.append(f"{t:6s} {p:>6s}  {name:18s} {m['force_R2']:9.4f} {m['force_RMSE_kN']:8.2f} "
                     f"{m['force_MAE_kN']:7.2f} {m['disp_R2']:8.4f} {m['failure_load_MAPE_pct']:13.2f} "
                     f"{m['critical_bar_accuracy_pct']:9.1f}")
    (PROJECT_DIR / "metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (PROJECT_DIR / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines += ["", "Best model per bridge (used for the Blender animation when panels = "
              f"{MAIN_PANELS}):"] + [f"  {k.split('|')[0]} p{k.split('|')[1]}: {v}"
                                     for k, v in results.items() if k.endswith("|best")]
    (PROJECT_DIR / "metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))

    make_charts(results, scatter)


def make_charts(results, scatter):
    model_names = list(dict.fromkeys(k.split("|")[2] for k in results if not k.endswith("|best")))
    main = {k: v for k, v in results.items()
            if k.split("|")[1] == str(MAIN_PANELS) and not k.endswith("|best")}
    if main:
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
        x = np.arange(len(model_names))
        w = 0.36
        for ax, key, title, fmt in [
                (axes[0], "force_R2", "Accuracy: R² of predicted bar forces (higher is better)", "{:.3f}"),
                (axes[1], "force_MAE_kN", "Error: mean absolute error, kN (lower is better)", "{:.1f}")]:
            for i, t in enumerate(TRUSS_TYPES):
                vals = [main.get(f"{t}|{MAIN_PANELS}|{n}", {}).get(key, np.nan) for n in model_names]
                bars = ax.bar(x + (i - 0.5) * w, vals, w - 0.03, color=TYPE_COLOR[t], label=f"{t} truss")
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v),
                            ha="center", va="bottom", fontsize=8, color=TEXT)
            ax.set_xticks(x, [n.replace(" (", "\n(").replace(" ", "\n", 1) if "(" not in n
                              else n.replace(" (", "\n(") for n in model_names])
            ax.set_title(title, loc="left", fontsize=10)
            ax.grid(axis="x", visible=False)
        axes[0].set_ylim(min(0, axes[0].get_ylim()[0]), 1.08)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.06))
        fig.suptitle(f"Model comparison on unseen test bridges ({MAIN_PANELS}-panel trusses)",
                     x=0.01, y=1.04, ha="left", fontweight="bold", color=TEXT)
        fig.savefig(CHARTS_DIR / "model_comparison.png")
        plt.close(fig)

    if scatter:
        kN = tonnes_to_truss_newtons(DESIGN_LOAD_T) / 1e3
        fig, axes = plt.subplots(1, len(scatter), figsize=(5 * len(scatter), 4.6))
        axes = np.atleast_1d(axes)
        rng = np.random.default_rng(0)
        for ax, (t, (mname, yt, yp)) in zip(axes, scatter.items()):
            r2 = r2_score(yt, yp, multioutput="variance_weighted")
            yt, yp = yt.ravel() * kN, yp.ravel() * kN
            k = rng.choice(len(yt), size=min(6000, len(yt)), replace=False)
            ax.scatter(yt[k], yp[k], s=6, alpha=0.35, color=TYPE_COLOR[t], linewidths=0)
            lo, hi = min(yt.min(), yp.min()), max(yt.max(), yp.max())
            ax.plot([lo, hi], [lo, hi], color=TEXT2, lw=1, ls="--", label="perfect prediction")
            ax.set_title(f"{t} truss, {mname}  (R² = {r2:.4f})", loc="left")
            ax.set_xlabel("True bar force from dataset (kN, + tension / − compression)")
            ax.set_ylabel("ML-predicted bar force (kN)")
            ax.legend(loc="upper left")
        fig.suptitle(f"Best model: predicted vs true force in every bar of the test bridges "
                     f"({DESIGN_LOAD_T:.0f} t load)", x=0.01, y=1.03, ha="left", fontweight="bold",
                     color=TEXT)
        fig.savefig(CHARTS_DIR / "actual_vs_predicted.png")
        plt.close(fig)

    panels = sorted({int(k.split("|")[1]) for k in results})
    if len(panels) > 1:
        fig, axes = plt.subplots(1, len(TRUSS_TYPES), figsize=(11, 3.8), sharey=True)
        styles = {"Linear (baseline)": ":", "Random Forest": "-.", "XGBoost": "-",
                  "Gradient Boosting": "-", "Neural Network": "--"}
        markers = {"Linear (baseline)": "o", "Random Forest": "s", "XGBoost": "^",
                   "Gradient Boosting": "^", "Neural Network": "D"}
        for ax, t in zip(axes, TRUSS_TYPES):
            for name in model_names:
                vals = [results.get(f"{t}|{p}|{name}", {}).get("force_R2", np.nan) for p in panels]
                ax.plot(panels, vals, marker=markers.get(name, "o"), ms=7, lw=2,
                        ls=styles.get(name, "-"), color=TYPE_COLOR[t], label=name)
            ax.set_xticks(panels)
            ax.set_xlabel("Number of panels in the truss")
            ax.set_title(f"{t} truss", loc="left")
        axes[0].set_ylabel("R² of predicted bar forces")
        axes[0].legend(loc="lower left", fontsize=8)
        fig.suptitle("Accuracy for different bridge sizes (unseen test bridges)", x=0.01, y=1.03,
                     ha="left", fontweight="bold", color=TEXT)
        fig.savefig(CHARTS_DIR / "accuracy_by_panels.png")
        plt.close(fig)
    print(f"\nCharts saved in {CHARTS_DIR}")


if __name__ == "__main__":
    main()
