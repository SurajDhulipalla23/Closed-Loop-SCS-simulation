"""NEURON thresholds for the two fiber populations of nerve_3D.py.

    python -m surrogate.recruitment        # writes surrogate/data/recruitment.npz

Same fibers as `nerve_3D.py --field analytic`: 100 per electrode distance,
diameters N(9, 1) um in 6-12 um, cathodic monopolar 0.1 ms pulse. A fiber is
recruited at amplitude I when its threshold is <= I, so the thresholds give the
whole recruitment curve of each posture.
"""
import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.stats import truncnorm

from surrogate import fields, simulate

DISTANCES_MM = {"far": (4.5, 5.0, 5.5), "near": (3.0, 3.5, 4.0)}
D_MEAN, D_SD, D_MIN, D_MAX = 9.0, 1.0, 6.0, 12.0
Z_FIRST_NODE_TO_ELECTRODE = -25.0    # [mm] nerve_3D: Z_START - Z_STIM
PW_MS = 0.1
DATA_PATH = Path(__file__).parent / "data" / "recruitment.npz"


def population(condition, n_per_site=100, seed=0):
    rng = np.random.default_rng(seed)
    dist = truncnorm((D_MIN - D_MEAN) / D_SD, (D_MAX - D_MEAN) / D_SD, loc=D_MEAN, scale=D_SD)
    cases = []
    for r_mm in DISTANCES_MM[condition]:
        for d_um in dist.rvs(n_per_site, random_state=rng):
            # place the node grid where nerve_3D places it relative to the electrode
            offset = (Z_FIRST_NODE_TO_ELECTRODE / (fields.INL_PER_D * d_um * 1e-3)) % 1.0
            offset -= offset >= 0.5
            phi = fields.point_source_field(fields.node_positions(d_um, offset),
                                            fields.sources_for("monopolar", r_mm))
            cases.append(dict(condition=condition, r_mm=r_mm, d_um=d_um, offset=offset,
                              pw_ms=PW_MS, phi=phi))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    parser.add_argument("--n-per-site", type=int, default=100)
    parser.add_argument("--out", type=Path, default=DATA_PATH)
    args = parser.parse_args()

    cases = population("far", args.n_per_site) + population("near", args.n_per_site)
    amps, _ = simulate.solve_cases(cases, args.workers)
    column = lambda key: np.array([c[key] for c in cases])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        drive=fields.drive(np.stack(column("phi"))).astype(np.float32),
        threshold_ma=amps, condition=column("condition"),
        r_mm=column("r_mm"), d_um=column("d_um"), pw_ms=column("pw_ms"),
    )
    for condition in DISTANCES_MM:
        t = amps[column("condition") == condition]
        print(f"{condition}: {np.mean(t <= 6.0) * 100:.1f} % of fibers recruited at 6 mA")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
