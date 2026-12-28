"""
Step 4a - Influence lines for moving vehicles.

The dataset gives each bridge's response to ONE load case (a total load of 1 spread
over the top joints). Vehicles are moving point loads, so we need each bridge's
response to a load at EACH deck joint separately ("influence lines").

For every bridge geometry in the dataset this script applies a unit load at each top
joint with the direct stiffness method (the same solver we verified against the dataset)
and saves the bar forces and joint displacements.

Validation against the dataset itself: for each bridge we find the 9 joint loads that,
combined through these influence lines, reproduce the dataset's own bar forces. If the
solver is right, the fit is exact and the loads add up to the dataset's total load of 1.

Output: processed/influence_<Type>_p<panels>.npz
Usage:  python generate_influence_data.py
"""
import time

import numpy as np

from bridge_common import (PROCESSED_DIR, TRUSS_TYPES, MAIN_PANELS, all_node_xz, top_joint_ids,
                           unit_load_responses)


def main():
    for t in TRUSS_TYPES:
        t0 = time.time()
        d = dict(np.load(PROCESSED_DIR / f"{t}_p{MAIN_PANELS}.npz", allow_pickle=False))
        xz = all_node_xz(d)
        loads = top_joint_ids(d)
        Gf, Gd = unit_load_responses(xz, d["edges"], d["fixed_ids"], loads)
        free_dofs = np.stack([2 * d["free_ids"], 2 * d["free_ids"] + 1], 1).ravel()
        Gd_free = Gd[:, free_dofs]                       # same order as the dataset's (Ux, Uz) columns

        # recover the dataset's own load pattern and check it reproduces the labels
        GtG = np.einsum("nbi,nbj->nij", Gf, Gf)
        Gta = np.einsum("nbi,nb->ni", Gf, d["axial"])
        w = np.linalg.solve(GtG, Gta[..., None])[..., 0]
        force_fit = np.einsum("nbt,nt->nb", Gf, w)
        disp_fit = np.einsum("ndt,nt->nd", Gd_free, w)
        f_err = np.abs(force_fit - d["axial"]).max()
        d_err = np.abs(disp_fit - d["disp"]).max() / np.abs(d["disp"]).max()
        print(f"{t}: {len(xz)} bridges x {len(loads)} deck joints in {time.time() - t0:.0f} s")
        print(f"   reproduces the dataset forces: max error {f_err:.1e} (forces are ~1)")
        print(f"   reproduces the dataset displacements: max relative error {d_err:.1e}")
        print(f"   recovered total load: {w.sum(1).mean():.6f} +/- {w.sum(1).std():.1e} "
              f"(dataset uses 1), all loads downward: {bool((w > -1e-9).all())}")
        np.savez_compressed(PROCESSED_DIR / f"influence_{t}_p{MAIN_PANELS}.npz",
                            G_force=Gf.astype(np.float32), G_disp=Gd_free.astype(np.float32),
                            load_ids=loads, dataset_load_pattern=w.astype(np.float32),
                            seed=d["seed"], gid=d["gid"])


if __name__ == "__main__":
    main()
