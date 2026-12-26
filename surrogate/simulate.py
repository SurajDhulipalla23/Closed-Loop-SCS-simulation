"""Ground-truth activation thresholds from NEURON, and the dataset generator.

    python -m surrogate.simulate            # writes surrogate/data/thresholds.npz

Run from the repository root, after `nrnivmodl`.
"""
import argparse
import gc
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from surrogate import fields

AMP_MIN, AMP_MAX = 0.01, 5000.0   # [mA] search range
BISECTIONS = 8                    # brackets the threshold to within 0.3 %
T_AFTER = 2.0                     # [ms] simulated after the pulse ends
DT = 0.001                        # [ms] backward Euler; thresholds are within ~1 % of dt -> 0
CHECK_EVERY = 0.25                # [ms] stop a run early once a spike is detected
PROBE_NODES = (5, fields.N_NODES - 6)
GAP_MS = 0.03                     # [ms] between the two phases of a biphasic pulse, as in the patients' stimulators
DATA_PATH = Path(__file__).parent / "data" / "thresholds.npz"


class ThresholdFiber:
    """One fiber window with spike detectors near both ends."""

    def __init__(self, d_um, offset_frac=0.0, model="sweeney", gap_ms=None):
        """With `gap_ms` the pulse is biphasic: the phase given, a gap of
        that length, then an equal phase of the opposite sign."""
        import fiber_models
        self.gap_ms = gap_ms
        import nerve_3D
        from neuron import h
        self.h, self.v_rest = h, nerve_3D.V_REST
        self.model = fiber_models.get(model)
        z = self.model.node_positions(d_um, offset_frac)
        self.fiber = self.model.fiber(0, d_um, z_start=z[0], n_nodes=fields.N_NODES, record=False)
        self._set_node_field = fiber_models.set_node_field
        self.detectors = []
        for i in PROBE_NODES:
            detector = h.APCount(self.fiber.nodes[i](0.5))
            detector.thresh = nerve_3D.SPIKE_THRESHOLD
            self.detectors.append(detector)

    def _apply(self, phi_mv):
        # a method, not a closure over self: a reference cycle would keep the
        # fiber's sections alive in NEURON, and every later run would integrate them too
        self._set_node_field(self.fiber, phi_mv)

    def _pulse(self, phi_mv, pw_ms, dt, done):
        """Apply one pulse of this field; stop early once done() is true."""
        h = self.h
        h.dt = self.model.dt if dt is None else dt
        dt = h.dt
        self.fiber.initialize() if hasattr(self.fiber, "initialize") else h.finitialize(self.v_rest)
        self._apply(phi_mv)
        h.continuerun(pw_ms)
        self._apply(np.zeros_like(phi_mv))
        end = pw_ms
        if self.gap_ms is not None:
            h.continuerun(pw_ms + self.gap_ms)
            self._apply(-phi_mv)
            end = 2 * pw_ms + self.gap_ms
            h.continuerun(end)
            self._apply(np.zeros_like(phi_mv))
        while h.t < end + T_AFTER - dt / 2:
            h.continuerun(min(h.t + CHECK_EVERY, end + T_AFTER))
            if done():
                return True
        return False

    def fires(self, phi_mv, pw_ms, dt=None):
        """True if a pulse of this field launches a propagating action potential."""
        return self._pulse(phi_mv, pw_ms, dt, lambda: any(d.n > 0 for d in self.detectors))

    def arrival_time(self, phi_mv, pw_ms, dt=None):
        """Time [ms] after pulse onset at which the action potential passes the
        probe node on the +z side, or nan if the fiber does not fire."""
        detector = self.detectors[1]
        fired = self._pulse(phi_mv, pw_ms, dt, lambda: detector.n > 0)
        return detector.time if fired else np.nan

    def threshold(self, phi_per_ma, pw_ms, dt=None):
        """Smallest stimulus amplitude [mA] that fires the fiber, or nan."""
        lo, hi = None, AMP_MIN
        while not self.fires(phi_per_ma * hi, pw_ms, dt):
            lo, hi = hi, hi * 2
            if hi > AMP_MAX:
                return np.nan
        if lo is None:
            return np.nan                      # fires below the search range
        for _ in range(BISECTIONS):
            mid = np.sqrt(lo * hi)
            if self.fires(phi_per_ma * mid, pw_ms, dt):
                hi = mid
            else:
                lo = mid
        return np.sqrt(lo * hi)


def threshold(d_um, offset_frac, phi_per_ma, pw_ms, dt=None, model="sweeney", gap_ms=None):
    return ThresholdFiber(d_um, offset_frac, model, gap_ms).threshold(phi_per_ma, pw_ms, dt)


def _init_worker():
    import nerve_3D
    nerve_3D.load_mechanisms()


def _solve(case):
    start = time.perf_counter()
    amp = threshold(case["d_um"], case["offset"], case["phi"], case["pw_ms"], model=case.get("model", "sweeney"),
                    gap_ms=case.get("gap_ms"))
    seconds = time.perf_counter() - start
    gc.collect()                     # nothing of this fiber may be left in NEURON for the next case
    return amp, seconds


def solve_cases(cases, workers):
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
        results = pool.map(_solve, cases, chunksize=16)
    amps, seconds = map(np.array, zip(*results))
    return amps, seconds


def main():
    parser = argparse.ArgumentParser(description="Generate the threshold dataset with NEURON.")
    parser.add_argument("--n-id", type=int, default=12000)
    parser.add_argument("--n-ood", type=int, default=1500, help="cases per held-out split")
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DATA_PATH)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    cases = []
    for split in fields.SPLITS:
        n = args.n_id if split == "id" else args.n_ood
        cases += [dict(fields.sample_case(rng, split), split=split) for _ in range(n)]

    start = time.perf_counter()
    amps, seconds = solve_cases(cases, args.workers)
    wall = time.perf_counter() - start

    found = np.isfinite(amps)
    print(f"{len(cases)} cases in {wall:.0f} s wall ({seconds.mean():.3f} s of NEURON per case); "
          f"{(~found).sum()} without a threshold in [{AMP_MIN}, {AMP_MAX}] mA were dropped")
    keep = np.flatnonzero(found)
    column = lambda key: np.array([cases[i][key] for i in keep])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        drive=fields.drive(np.stack([cases[i]["phi"] for i in keep])).astype(np.float32),
        threshold_ma=amps[keep], sim_seconds=seconds[keep],
        split=column("split"), family=column("family"), sign=column("sign"),
        d_um=column("d_um"), r_mm=column("r_mm"), pw_ms=column("pw_ms"), sep_mm=column("sep_mm"),
    )
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
