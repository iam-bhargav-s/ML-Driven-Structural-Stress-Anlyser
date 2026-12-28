# ML-Driven Structural Stress & Bridge Failure Visualizer (Pratt vs. Howe)

A real-time **Blender 4.x + Machine Learning** visualizer comparing **20 m, 10-panel Pratt and Howe steel truss bridges** (identical joints, reversed diagonals) under moving traffic. Neural networks predict each bar's **influence lines** from bridge geometry alone, and `live_ml.py` computes bar forces, sag, and live **FEA physics cross-checks** on every frame.

## Key Highlights
- **Live ML, Not Pre-Baked:** Every frame, vehicle axle loads are distributed to the 9 deck joints (**lever rule**), multiplied by the ML-predicted influence matrix (`F = G × p`), and checked against **yield (`250 MPa`)** and **Euler buckling (`π²EI / L²`)** for **`SHS 100×100×5` (`IS 2062 E250`)** steel.
- **Instant Visual Encoding:** Solid stress colours (**blue → yellow → orange → red**), **dashed = compression**, **solid = tension**, `5×` exaggerated sag, and **3D roadside display boards** showing live `%`, status, load, physics check, worst bar, and a live influence-line graph.
- **Failure Sequence (`34.1 s` / `1,023` frames @ `30 fps`):** Light traffic → `12 t` truck → `17 t` traffic jam → overloaded `24 t` truck stops → **Pratt hits `107%` and collapses** (slow-mo buckling close-up + split-screen fall) while **Howe holds at `96%`**.
- **Interactive Proof (`TEST_TRUCK`):** Moving the purple `TEST_TRUCK` (`X = 0`, `Y = -7` for Pratt or `Y = 7` for Howe) or editing `weight_t` updates stresses instantly via `depsgraph_update_post`.

## Results (Unseen Test Seeds `[891, 999]`)
- **Stage 1 (10-panel uniform load):** Neural Network (`2×256` MLP) achieves **R² = `0.982`** (Pratt & Howe), MAE **`6.6 / 6.0 kN`**, fail-load error **`~2.2%`**, critical-bar accuracy **`97.6% / 97.9%`**. *(Benchmarked against Linear, Random Forest, and scikit-learn Gradient Boosting.)*
- **Stage 2 (10-panel moving-load influence lines, `40,000` bridges):** Neural Network (`2×512` MLP, `183` geometry features → `657` outputs) achieves force **R² = `0.987 / 0.989`**, truck-capacity error **`1.96% / 1.84%`**, worst truck position within `1 m` **`95.0% / 96.5%`**.
- **Pratt vs. Howe (`3,731` paired unseen bridges):** Median 2-axle truck capacity **`18.5 t` (Pratt) vs. `20.2 t` (Howe)** — Howe carries more in **~64%** of pairs (and **66%** under uniform load). Because all bars are under `2.9 m` (below the `3.54 m` buckling crossover), **top-chord compression yielding governs** (~99% of cases).

## How to Run
- **Demo (Blender 4.x / 5.x):** Open `bridge_traffic.blend` (or run `build_bridges.py` in a new file) and press **Space**. If the bridges don't react after reopening, run `live_ml.py` once from the **Scripting** tab.
- **Render Video:** Close Blender and double-click `render_video.bat` (laptop-safe EEVEE, resumable PNG frames → H.264 MP4; use `render_video.bat fast` for a half-size test).
- **Retrain ML Pipeline (optional):** Download the raw dataset below into `data/` (`Pratt/`, `Howe/`), install Python 3.10+, and run `run_all.bat`.

## Key Assumptions
- Linear-elastic first-bar failure (post-yield collapse animation is illustrative, not nonlinear FEA).
- Top-chord deck, two trusses sharing load equally, uniform `SHS 100×100×5` section, ideal Euler buckling (no IS 800 imperfection factors); self-weight and dynamic impact omitted.

## Dataset
Mirtsopoulos, I. (ETH Zürich). *TrussGraph: A dataset of graph-based trusses for machine learning and structural design applications.* Zenodo, v2, 2026. DOI: `10.5281/zenodo.21841194` (CC BY 4.0).
