"""
Step 1 - Turn the TrussGraph JSON files into clean ML tables.

For each truss type (Pratt, Howe) and panel count (6, 8, 10, 12) this reads
the JSON files in data/<Type>/p_<panels>_seed_<seed>/ and saves
processed/<Type>_p<panels>.npz with:
  inputs  : free-joint coordinates (X, Z), bar lengths, bar inclinations
  targets : axial force in every bar + displacement (Ux, Uz) of every free joint
            (all for a total load of 1, as stored in the dataset)

Progress is saved per seed folder in processed/parts/, so if the run is
interrupted, just run the same command again and it continues.

Usage (from the project folder):
    python prepare_data.py                    # 10-panel: 2000 files/folder, others: 800
    python prepare_data.py --panels 10 --max-per-folder 500
"""
import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from bridge_common import DATA_DIR, PROCESSED_DIR, TRUSS_TYPES, PANEL_COUNTS, MAIN_PANELS, build_features

PARTS_DIR = PROCESSED_DIR / "parts"


def find_seed_folders(truss_type, panels):
    """Find data/<Type>/p_<panels>_seed_*/ (also handles a doubled folder like data/Pratt/Pratt/)."""
    root = DATA_DIR / truss_type
    pattern = re.compile(rf"^p_{panels}_seed_(\d+)$")

    def scan(folder):
        out = {}
        for sub in folder.iterdir():
            m = pattern.match(sub.name)
            if m and sub.is_dir():
                out[int(m.group(1))] = sub
        return out

    found = scan(root)
    if not found:  # e.g. data/Pratt/Pratt/p_10_seed_7
        for sub in root.iterdir():
            if sub.is_dir() and not sub.name.startswith("p_"):
                found.update(scan(sub))
    return dict(sorted(found.items()))


def graph_number(path):
    m = re.search(r"graph_(\d+)\.json$", path.name)
    return int(m.group(1)) if m else -1


def load_one(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def classify_bars(nodes_xz, edges, n_bottom, fixed_ids):
    """Name each bar: bottom_chord / top_chord / end_post / vertical / diagonal."""
    kinds = []
    for (i, j) in edges:
        bi, bj = i < n_bottom, j < n_bottom
        dx, dz = nodes_xz[j] - nodes_xz[i]
        length = float(np.hypot(dx, dz))
        if bi and bj:
            kinds.append("bottom_chord")
        elif not bi and not bj:
            kinds.append("top_chord")
        elif i in fixed_ids or j in fixed_ids:
            kinds.append("end_post")
        elif abs(dx) / length < 0.3:
            kinds.append("vertical")
        else:
            kinds.append("diagonal")
    return kinds


def process_seed(folder, panels, seed, max_per_folder, workers):
    """Read one seed folder -> dict of arrays (one row per bridge)."""
    files = sorted(folder.glob("graph_*.json"), key=graph_number)[:max_per_folder]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        docs = list(pool.map(load_one, files))
    ref, skipped = None, 0
    rows = {k: [] for k in ["free_xz", "lengths", "sin", "axial", "disp", "seed", "gid", "mass"]}
    for path, d in zip(files, docs):
        nodes = sorted(d["nodes"], key=lambda n: n["node_id"])
        edges_d = sorted(d["edges"], key=lambda e: e["edge_id"])
        edges = [(e["start_id"], e["end_id"]) for e in edges_d]
        if ref is None:
            xz0 = np.array([[n["X"], n["Z"]] for n in nodes])
            fixed = [n["node_id"] for n in nodes if n["is_free"] == 0]
            ref = {"edges": np.array(edges), "free_ids": np.array([n["node_id"] for n in nodes if n["is_free"] == 1]),
                   "fixed_ids": np.array(fixed), "fixed_xz": xz0[fixed], "n_bottom": panels + 1,
                   "kinds": np.array(classify_bars(xz0, edges, panels + 1, set(fixed)))}
        if len(edges) != len(ref["edges"]) or (np.array(edges) != ref["edges"]).any():
            skipped += 1
            continue
        xz = np.array([[n["X"], n["Z"]] for n in nodes])
        vec = xz[ref["edges"][:, 1]] - xz[ref["edges"][:, 0]]
        L = np.hypot(vec[:, 0], vec[:, 1])
        rows["free_xz"].append(xz[ref["free_ids"]].ravel())
        rows["lengths"].append(L)
        rows["sin"].append(np.abs(vec[:, 1]) / L)
        rows["axial"].append([e["axial_f"] for e in edges_d])
        rows["disp"].append(np.array([[nodes[k]["Ux"], nodes[k]["Uz"]] for k in ref["free_ids"]]).ravel())
        rows["seed"].append(d.get("seed", seed))
        rows["gid"].append(d.get("graph_id", graph_number(path)))
        rows["mass"].append(d.get("Mass", np.nan))
    out = {k: np.asarray(v) for k, v in rows.items()}
    out.update(ref)
    return out, len(files), skipped


def merge(truss_type, panels):
    parts = sorted(PARTS_DIR.glob(f"{truss_type}_p{panels}_seed*.npz"))
    data = [dict(np.load(p, allow_pickle=False)) for p in parts]
    ref = data[0]
    keep = [d for d in data if np.array_equal(d["edges"], ref["edges"])]
    cat = {k: np.concatenate([d[k] for d in keep]) for k in
           ["free_xz", "lengths", "sin", "axial", "disp", "seed", "gid", "mass"]}
    X = build_features(cat["free_xz"], cat["lengths"], cat["sin"])
    # name the bars from the AVERAGE geometry (single bridges have random joint offsets)
    n_nodes = len(ref["free_ids"]) + len(ref["fixed_ids"])
    xz_mean = np.zeros((n_nodes, 2))
    xz_mean[ref["fixed_ids"]] = ref["fixed_xz"]
    xz_mean[ref["free_ids"]] = cat["free_xz"].mean(0).reshape(-1, 2)
    ref["kinds"] = np.array(classify_bars(xz_mean, [tuple(e) for e in ref["edges"]],
                                          int(ref["n_bottom"]), set(ref["fixed_ids"].tolist())))
    out = PROCESSED_DIR / f"{truss_type}_p{panels}.npz"
    np.savez_compressed(out, X=X, **cat, **{k: ref[k] for k in
                        ["edges", "free_ids", "fixed_ids", "fixed_xz", "n_bottom", "kinds"]})
    print(f"  -> {out.name}: {X.shape[0]} bridges from {len(keep)} seed folders, {X.shape[1]} input "
          f"features, {cat['axial'].shape[1]} bars, {cat['disp'].shape[1]} displacement outputs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-folder", type=int, default=None,
                    help=f"files per seed folder (default: 2000 for {MAIN_PANELS}-panel, 800 for others)")
    ap.add_argument("--panels", type=int, nargs="+", default=PANEL_COUNTS)
    ap.add_argument("--types", nargs="+", default=TRUSS_TYPES)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--time-budget", type=float, default=None,
                    help="stop after this many seconds (run again to continue)")
    args = ap.parse_args()
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    finished = True
    for p in args.panels:
        cap = args.max_per_folder or (2000 if p == MAIN_PANELS else 800)
        for t in args.types:
            folders = find_seed_folders(t, p)
            if not folders:
                print(f"  !! no folders found for {t} p{p}")
                continue
            for seed, folder in folders.items():
                part = PARTS_DIR / f"{t}_p{p}_seed{seed}.npz"
                if part.exists():
                    continue
                if args.time_budget and time.time() - t0 > args.time_budget:
                    finished = False
                    break
                arr, n, skipped = process_seed(folder, p, seed, cap, args.workers)
                np.savez_compressed(part, **arr)
                print(f"  {t} p{p} seed {seed}: {n} files" + (f" ({skipped} skipped)" if skipped else "")
                      + f"  [{time.time() - t0:.0f} s]", flush=True)
            if not finished:
                break
            merge(t, p)
        if not finished:
            break
    print("ALL DONE" if finished else "TIME BUDGET REACHED - run the same command again to continue",
          f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
