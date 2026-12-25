"""NEURON thresholds of the fiber population in the finite-element field.

    python -m fem.thresholds      # about 3 minutes; needs NEURON

Writes fem/data/thresholds.npz: the threshold of each of the 300 fibers in
three postures (2.0, 3.2 and 4.4 mm of dorsal CSF), for a 0.1 ms cathodic
pulse on one contact. A fiber is recruited at current I when its threshold is
at most I, so these are the recruitment curves of the three postures, and the
reference the surrogate is checked against in fem/surrogate.py.
"""
import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np

from fem import fields, population

DATA_PATH = Path(__file__).parent / "data" / "thresholds.npz"
POSTURES = (2.0, 3.2, 4.4)


def main():
    from surrogate import simulate

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    args = parser.parse_args()

    field = fields.load()
    cases = [case for dcsf in POSTURES for case in population.cases(field, dcsf)]
    thresholds, _ = simulate.solve_cases(cases, args.workers)
    column = lambda key: np.array([case[key] for case in cases])
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA_PATH, threshold_ma=thresholds, dcsf_mm=column("dcsf"),
                        site=column("site"), d_um=column("d_um"))
    for dcsf in POSTURES:
        t = thresholds[column("dcsf") == dcsf]
        print(f"{dcsf:g} mm of dorsal CSF: thresholds {t.min():.1f} to {t.max():.1f} mA, "
              f"10% of fibers recruited at {np.quantile(t, 0.1):.1f} mA")
    print(f"wrote {DATA_PATH}")


if __name__ == "__main__":
    main()
