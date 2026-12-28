# ML-Driven Structural Stress & Bridge Failure Visualizer (Pratt vs Howe)

Neural networks learn, from the bridge geometry alone, how every bar of a 20 m steel truss
bridge responds to load. In Blender, a Pratt and a Howe bridge (same joints, diagonals flipped)
carry identical traffic - bicycles, cars, a van, trucks, a traffic jam and finally an overloaded
truck - and a live script recomputes the ML-predicted stress in every bar every frame, so the
colours, the sag and the stress readings follow the vehicles' wheels. The scene is a clean
late-morning river crossing (sky, a low sun with long shadows, flowing water, a few trees) with
solid stress colours. **Dashed bars are in compression (pushed), solid bars with a light centre
line are in tension (pulled)**, so the Pratt/Howe difference is visible at a glance.

**The failure (34 s video).** When the 24 t truck stops on the bridges, the Pratt truss reaches
107 % of capacity: its board flashes red and a title card explains what is happening. In slow
motion the camera moves in on the critical top chord, which bows (buckles) while the deck sags
at the kink. The span then breaks at the kink and both halves swing down into the river with a
splash, the truck riding the falling deck. In the rendered video this part is a **split screen:
Pratt collapsing on the left, Howe still standing on the right** (96 %, WARNING). A final card
sums it up: same truck, same joints - only the diagonals differ.

Each bridge has its own **roadside display board** standing on the grass beside its left approach
road, with a blue (Pratt) or orange (Howe) stripe: the lower board in front belongs to the front
bridge (Pratt), the higher board behind it to the back bridge (Howe). The board shows the bridge's name and its live readings: the ML stress as a
bar meter and a percentage of capacity (the white tick is 100 %), the status (SAFE / MODERATE /
WARNING / CRITICAL FAILURE), the weight on the span with the physics (FEA) cross-check, and the
worst bar, and a **live influence-line graph**: the stress in the critical bar for the heaviest
vehicle at every position along the span, with a dot where that vehicle is right now. Because the
boards are real objects in the scene, the readings can be seen from any viewpoint, not only
through the camera. The title, the phase line and the colour legend are small cards in the top
corners of the camera view; short title cards appear at the bottom at the start of each phase.

## Folder

```
arvr proj/
├── data/                        TrussGraph dataset (Pratt/, Howe/) - already downloaded
├── bridge_common.py             shared settings: steel section, vehicles, solver, steel checks
├── prepare_data.py              Step 1: JSON files -> processed/*.npz tables
├── train_model.py               Step 2: 4 models on the dataset's own load case -> metrics.txt
├── predict_scenarios.py         Step 3: Pratt vs Howe under increasing uniform load -> results.json
├── generate_influence_data.py   Step 4: influence lines for every dataset bridge (+ validation)
├── train_traffic_model.py       Step 5: neural network for moving loads -> traffic_metrics.txt
├── predict_traffic.py           Step 6: traffic scenario -> results_traffic.json
├── build_bridges.py             Blender: builds the scene with traffic (main demo)
├── live_ml.py                   Blender: the live ML engine that runs every frame
├── render_stills.py             Blender: one PNG per traffic phase
├── render_video.bat / .py       renders the video safely without the Blender window (resumable)
├── build_bridges_uniform_load.py  Blender: the first, simpler version (uniform load stages)
├── run_all.bat                  runs steps 1-6 on Windows with one double-click
└── requirements.txt
```

## Run it

**Python (steps 1-6).** Double-click `run_all.bat`. It installs the packages (first time only)
and writes `results*.json`, `metrics.txt`, `traffic_metrics.txt` and `charts/`. If Windows says
`python` is not found, install Python 3.10+ from python.org and tick **"Add python.exe to PATH"**.

**Blender (4.x / 5.x).**
1. **File > New > General** (the script clears the scene).
2. **Scripting** tab > **Open** > `build_bridges.py` > **Run Script**.
3. Back in the **Layout** tab press **Space** to play (34 s). The file is saved as `bridge_traffic.blend`.
   The 3D view looks through the camera with *Rendered* shading and Blender's helper overlays
   (relationship lines, floor grid, lamp/empty icons) switched off, so it looks like the final render.
   Press **Shift+Alt+Z** to show the overlays again while editing.
4. Live demo: the purple **TEST_TRUCK** (15 t) is parked out of shot. Click it in the **Outliner**
   (Test_Truck collection), press **N**, and in **Location** type X = `0`, Y = `-7` (onto the Pratt)
   or `7` (onto the Howe). The colours and that bridge's display board update instantly. Change its weight under
   **Object properties > Custom Properties > weight_t**. Do this before frame 708 (for example at
   frame 400): after that the Pratt bridge fails and collapses.
5. Reopening `bridge_traffic.blend` later: if the bridges no longer react, go to **Scripting**,
   pick `live_ml.py` in the text editor and press **Run Script** (Blender blocks auto-running
   scripts unless you allow it in Preferences > Save & Load > Auto Run Python Scripts).

**Renders.** Video: close Blender and double-click **`render_video.bat`** -> `renders/traffic_demo_0001-1023.mp4`
(1023 frames, 34 s). It renders frame by frame in the background with laptop-safe settings, builds the
split screen for the collapse, and can be run again to continue if it stops. `render_video.bat fast`
makes a quick half-size test. Stills: run `render_stills.py` -> `renders/traffic_*.png`.

## Method

1. **Dataset check.** Each TrussGraph file is a 20 m truss, pinned at both ends, with a total
   load of 1 spread over the top (deck) joints, solved with unit stiffness. Our own
   direct-stiffness solver reproduces the dataset's forces and displacements exactly.
2. **Stage 1 model (dataset load case).** Inputs are geometry only (joint coordinates, bar
   lengths/directions, local depth and 1/depth). Outputs are all bar forces and joint
   displacements. Bridges from 2 of the 10 random seeds (20%) are held out as unseen test
   bridges. Best: neural network, R2 0.982.
3. **Stage 2 model (moving loads).** Vehicles are moving point loads, so the network instead
   learns each bridge's *influence lines*: the response to a load at each of the 9 deck joints
   (657 outputs). Training targets come from the dataset's 40,000 geometries; combined with the
   dataset's own load pattern they reproduce the dataset's labels to 1e-12, and the trained
   network reproduces them with R2 0.988-0.990 on unseen bridges. Truck-capacity error: about 2%.
4. **Live in Blender.** Each frame: axle loads -> deck joints (lever rule) -> bar forces = ML
   influence lines x joint loads -> steel check (SHS 100x100x5, IS 2062 E250, yield 250 MPa,
   Euler buckling for compression) -> utilisation -> colour. The physics influence lines are
   evaluated alongside as an on-screen check.

## Assumptions to mention in the viva

- The deck sits on the top joints, where the dataset applies its loads; two trusses share each
  vehicle equally; self-weight and dynamic (impact) effects are ignored.
- Linear-elastic analysis: "failure" means the first bar reaches yield or Euler buckling.
  The collapse after that is an illustrative animation (the span breaks at the failing bar and
  both halves rotate about their bearings), not a nonlinear collapse simulation.
- Every bar uses the same steel section; Euler buckling without imperfection factors (IS 800
  column curves would give lower compression capacity).
- Deformation in Blender is exaggerated (factor shown on screen) so the sag is visible.

## Dataset

Mirtsopoulos, I. (ETH Zurich). *TrussGraph: A dataset of graph-based trusses for machine
learning and structural design applications.* Zenodo, v2, 2026. DOI 10.5281/zenodo.21841194.
Licence CC BY 4.0.
