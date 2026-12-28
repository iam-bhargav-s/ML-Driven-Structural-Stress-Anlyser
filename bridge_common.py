"""
Shared settings and engineering helpers for the
ML-Driven Structural Stress & Bridge Failure Visualizer (Pratt vs Howe).

About the dataset (TrussGraph, ETH Zurich, Zenodo DOI 10.5281/zenodo.21841194):
  * Every JSON file is one planar truss bridge, span 20 m (X from -10 to +10).
  * Both end supports are pinned (they cannot move in X or Z).
  * The total applied load is 1 (downward, spread over the top-chord joints).
  * The solver used axial stiffness EA = 1 and bending stiffness EI = 1.
    (We checked this by re-solving sample trusses: forces and displacements
    match the files exactly.)
  * So every value scales linearly:
        real bar force          = axial_f * W_truss
        real joint displacement = U * W_truss / (E * A)
        Euler buckling load     = pi^2 * E * I / L^2
    where W_truss is the real load (N) carried by one truss.

A Pratt file and a Howe file with the same panels/seed/graph number share the
same joint positions; only the direction of the diagonals is different.
That gives us a fair, like-for-like comparison of the two designs.
"""
from pathlib import Path
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
PROCESSED_DIR = PROJECT_DIR / "processed"
MODELS_DIR = PROJECT_DIR / "models"
CHARTS_DIR = PROJECT_DIR / "charts"

TRUSS_TYPES = ["Pratt", "Howe"]
PANEL_COUNTS = [6, 8, 10, 12]
MAIN_PANELS = 10              # the bridge shown in Blender
TEST_SEEDS = [891, 999]       # 2 of the 10 seeds (20%) are held out for testing

# ---- Steel member (same for every bar of both bridges) ------------------
# Square hollow section SHS 100 x 100 x 5 mm, steel grade IS 2062 E250
SECTION_NAME = "SHS 100x100x5 (IS 2062 E250 steel)"
E_STEEL = 210e9               # Young's modulus, Pa
FY_STEEL = 250e6              # yield strength, Pa (250 MPa)
SECTION_A = 1.900e-3          # cross-section area, m^2  (100^2 - 90^2 mm^2)
SECTION_I = 2.866e-6          # second moment of area, m^4 ((100^4 - 90^4)/12 mm^4)

# ---- Loading --------------------------------------------------------------
G = 9.81
TRUSSES_PER_BRIDGE = 2        # left + right truss share the deck load equally
DESIGN_LOAD_T = 20.0          # total design load on the bridge (tonnes)

# Colour bands (proposal): equivalent stress = utilisation * 250 MPa
#   0-100 MPa safe (blue), 100-180 moderate (green/yellow),
#   180-250 warning (orange), > 250 MPa failure (red)
SAFE_LIMIT = 100 / 250        # utilisation 0.40
WARNING_LIMIT = 180 / 250     # utilisation 0.72


def tonnes_to_truss_newtons(load_t):
    """Total bridge load in tonnes -> load carried by ONE truss, in newtons."""
    return load_t * 1000.0 * G / TRUSSES_PER_BRIDGE


def bar_check(axial_unit, lengths, load_t):
    """
    Steel check for every bar at a given total bridge load.

    axial_unit : bar forces for a total load of 1 (dataset units), + = tension
    lengths    : bar lengths in m
    Returns dict of arrays: force_kN, stress_MPa, utilisation, mode
      utilisation = demand / capacity
        tension     : stress / yield
        compression : max(stress / yield, force / Euler buckling load)
    """
    axial_unit = np.asarray(axial_unit, dtype=float)
    return steel_check_force(axial_unit * tonnes_to_truss_newtons(load_t), lengths)


def steel_check_force(force, lengths):
    """Same steel check, starting from real bar forces in newtons (+ = tension)."""
    force = np.asarray(force, dtype=float)
    lengths = np.asarray(lengths, dtype=float)
    stress = force / SECTION_A                                    # Pa
    p_cr = np.pi ** 2 * E_STEEL * SECTION_I / lengths ** 2         # N
    yield_ratio = np.abs(stress) / FY_STEEL
    buckle_ratio = np.where(force < 0, np.abs(force) / p_cr, 0.0)
    util = np.maximum(yield_ratio, buckle_ratio)
    mode = np.where(force >= 0, "tension",
                    np.where(buckle_ratio > yield_ratio, "compression-buckling",
                             "compression"))
    return {
        "force_kN": force / 1e3,
        "stress_MPa": stress / 1e6,
        "utilisation": util,
        "mode": mode,
    }


# ---- Vehicles ---------------------------------------------------------------
# axles: (offset from vehicle centre in m, share of the weight). Weights in tonnes.
VEHICLES = {
    "bicycle": {"weight_t": 0.10, "length_m": 1.8, "axles": [(-0.55, 0.4), (0.55, 0.6)]},
    "car":     {"weight_t": 1.5,  "length_m": 4.3, "axles": [(-1.3, 0.45), (1.3, 0.55)]},
    "van":     {"weight_t": 3.5,  "length_m": 5.5, "axles": [(-1.8, 0.5), (1.8, 0.5)]},
    "truck":   {"weight_t": 12.0, "length_m": 8.0, "axles": [(-2.6, 0.65), (2.0, 0.35)]},
}
STANDARD_TRUCK = VEHICLES["truck"]


def axle_loads_to_joints(deck_x, joint_x, vehicles):
    """
    Spread vehicle axle loads onto the deck joints (lever rule between neighbouring supports).
    deck_x   : x of the deck ends (abutments), e.g. (-10, 10)
    joint_x  : x of the deck joints (top chord), left to right
    vehicles : list of (x_centre, weight_t, axles)
    Returns the load (tonnes) on each joint of ONE truss (each truss carries half).
    """
    xs = np.concatenate([[deck_x[0]], joint_x, [deck_x[1]]])
    p = np.zeros(len(xs))
    for xc, w, axles in vehicles:
        for off, share in axles:
            x = xc + off
            if x <= xs[0] or x >= xs[-1]:
                continue
            k = int(np.searchsorted(xs, x) - 1)
            f = (x - xs[k]) / (xs[k + 1] - xs[k])
            load = w * share / TRUSSES_PER_BRIDGE
            p[k] += load * (1 - f)
            p[k + 1] += load * f
    return p[1:-1]              # loads on the abutments go straight to the ground


def failure_load_t(axial_unit, lengths):
    """Total bridge load (tonnes) at which the first bar reaches 100% capacity."""
    u1 = bar_check(axial_unit, lengths, 1.0)["utilisation"].max()
    return 1.0 / u1


def status_from_util(u):
    if u >= 1.0:
        return "CRITICAL FAILURE"
    if u >= WARNING_LIMIT:
        return "WARNING"
    if u >= SAFE_LIMIT:
        return "MODERATE"
    return "SAFE"


def real_displacement_m(disp_unit, load_t):
    """Dataset displacement (EA = 1, unit load) -> real displacement in metres."""
    return np.asarray(disp_unit) * tonnes_to_truss_newtons(load_t) / (E_STEEL * SECTION_A)


class ScaledTargets:
    """Wrap a regressor so every output is standardised (so no output dominates)."""
    def __init__(self, model):
        self.model, self.mu, self.sd = model, None, None

    def fit(self, X, Y):
        self.mu, self.sd = Y.mean(0), Y.std(0) + 1e-12
        self.model.fit(X, (Y - self.mu) / self.sd)
        return self

    def predict(self, X):
        return self.model.predict(X) * self.sd + self.mu


def build_features(free_xz, bar_lengths, bar_sin):
    """Basic inputs saved by prepare_data.py: joint coordinates + bar lengths + inclination."""
    return np.hstack([free_xz, bar_lengths, bar_sin]).astype(np.float32)


def all_node_xz(d):
    """(n_bridges, n_nodes, 2) array of every joint's X, Z (supports included)."""
    n_nodes = len(d["free_ids"]) + len(d["fixed_ids"])
    N = len(d["free_xz"])
    xz = np.zeros((N, n_nodes, 2))
    xz[:, d["fixed_ids"]] = d["fixed_xz"]
    xz[:, d["free_ids"]] = d["free_xz"].reshape(N, -1, 2)
    return xz


def top_joint_ids(d):
    """Deck joints (top chord) where the dataset applies its loads, in node-id order (left to right)."""
    n_nodes = len(d["free_ids"]) + len(d["fixed_ids"])
    return np.arange(int(d["n_bottom"]), n_nodes)


def unit_load_responses(xz, edges, fixed_ids, load_ids, chunk=2000):
    """
    Direct stiffness method (EA = 1, same convention as the dataset), batched.
    For every bridge and every deck joint j: apply a unit DOWNWARD load at j and
    return bar forces (N, n_bars, n_loads) and joint displacements (N, 2*n_nodes, n_loads).
    """
    N, n_nodes, _ = xz.shape
    edges = np.asarray(edges)
    ndof = 2 * n_nodes
    fixed = set()
    for k in fixed_ids:
        fixed.update((2 * int(k), 2 * int(k) + 1))
    free = np.array([k for k in range(ndof) if k not in fixed])
    idx4 = np.stack([2 * edges[:, 0], 2 * edges[:, 0] + 1, 2 * edges[:, 1], 2 * edges[:, 1] + 1], 1)
    F = np.zeros((ndof, len(load_ids)))
    for c, j in enumerate(load_ids):
        F[2 * int(j) + 1, c] = -1.0
    forces = np.zeros((N, len(edges), len(load_ids)))
    disps = np.zeros((N, ndof, len(load_ids)))
    for s in range(0, N, chunk):
        x = xz[s:s + chunk]
        n = len(x)
        v = x[:, edges[:, 1]] - x[:, edges[:, 0]]
        L = np.hypot(v[..., 0], v[..., 1])
        cs = v / L[..., None]
        g = np.concatenate([-cs, cs], -1)                                  # (n, B, 4)
        kb = g[..., :, None] * g[..., None, :] / L[..., None, None]         # (n, B, 4, 4)
        K = np.zeros((n, ndof, ndof))
        np.add.at(K, (np.arange(n)[:, None, None, None], idx4[None, :, :, None],
                      idx4[None, :, None, :]), kb)
        U = np.zeros((n, ndof, len(load_ids)))
        U[:, free] = np.linalg.solve(K[:, free][:, :, free], np.broadcast_to(F[free], (n,) + F[free].shape))
        du = U[:, idx4[:, 2:]] - U[:, idx4[:, :2]]                          # (n, B, 2, T)
        forces[s:s + n] = (du * cs[..., None]).sum(2) / L[..., None]
        disps[s:s + n] = U
    return forces, disps


def make_features(d):
    """
    Model inputs used for training (geometry only, no forces):
      * X, Z of every free joint
      * every bar's length and direction (cos, sin)
      * local truss depth h at every joint and 1/h
        (engineering hint: chord force ~ bending moment / depth)
    """
    xz = all_node_xz(d)
    nb = int(d["n_bottom"])
    bot, top = xz[:, :nb], xz[:, nb:]
    N = len(xz)
    top_x = np.concatenate([bot[:, :1, 0], top[:, :, 0], bot[:, -1:, 0]], 1)
    top_z = np.concatenate([bot[:, :1, 1], top[:, :, 1], bot[:, -1:, 1]], 1)
    h_top = np.array([top[i, :, 1] - np.interp(top[i, :, 0], bot[i, :, 0], bot[i, :, 1]) for i in range(N)])
    h_bot = np.array([np.interp(bot[i, 1:-1, 0], top_x[i], top_z[i]) - bot[i, 1:-1, 1] for i in range(N)])
    e = d["edges"]
    v = xz[:, e[:, 1]] - xz[:, e[:, 0]]
    L = np.hypot(v[..., 0], v[..., 1])
    safe = lambda h: np.sign(h) / np.maximum(np.abs(h), 0.05)
    return np.hstack([d["free_xz"], L, v[..., 0] / L, v[..., 1] / L,
                      h_top, h_bot, safe(h_top), safe(h_bot)]).astype(np.float32)
