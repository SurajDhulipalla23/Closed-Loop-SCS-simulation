"""Fast ECAP simulator ("plant") for closed-loop experiments.

    python -m control.plant        # builds control/data/plant.npz, ~10 min

The full model in nerve_3D.py takes minutes per stimulus pulse, far too slow to
sit inside a feedback loop. This plant returns the ECAP for any stimulus
current and lead-to-cord distance in well under a millisecond:

1. *Which fibers fire.* A fiber fires when the current exceeds its threshold.
   Thresholds for every fiber on a grid of distances come from the neural
   surrogate (12,300 predictions in seconds; hours in NEURON).
2. *What each firing fiber contributes.* Once a fiber fires, its action
   potential is all-or-none, so its contribution to the recording is a fixed
   waveform that depends only on the recording distance. Those waveforms are
   computed once in NEURON and stored on a grid of distances.
3. *When it fires.* A fiber driven just above threshold fires later than one
   driven hard, and that delay changes how the waveforms add up. The delay of
   each fiber, as a function of distance and of stimulus / threshold, is
   measured in NEURON on a short fiber and applied as a time shift.

The ECAP is the sum of the shifted waveforms of the fibers that fire.
control/simulate.py compares the result with full nerve_3D.py runs.
"""
import argparse
from pathlib import Path

import numpy as np

DATA_PATH = Path(__file__).parent / "data" / "plant.npz"

N_PER_SITE = 100
BASELINE_MM = 5.0                      # lead-to-cord distance of the "far" posture
THRESHOLD_GRID_MM = np.round(np.arange(2.0, 6.0001, 0.1), 3)
TEMPLATE_GRID_MM = np.round(np.arange(2.0, 6.0001, 0.25), 3)
DISTANCE_RANGE_MM = (2.5, 5.5)         # lead distances the plant covers
TEMPLATE_DRIVE = 1.5                   # stimulus / threshold when recording waveforms
TEMPLATE_STIM_MM = 4.0                 # fiber distance when recording waveforms
DRIVE_GRID = np.array([1.02, 1.05, 1.1, 1.2, 1.35, 1.5, 2.0, 3.0, 5.0, 8.0])   # stimulus / threshold
DELAY_GRID_MM = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
TEMPLATE_DT = 0.01                     # [ms]
TEMPLATE_END_MS = 3.8                  # the slowest fiber has passed the electrode by then
PW_MS = 0.1


def _interp_weights(grid, x, uniform=True):
    """Index and fraction for linear interpolation of x on a grid; x outside
    the grid is held at the nearest end."""
    x = np.asarray(x, dtype=float)
    if uniform:
        pos = (x - grid[0]) / (grid[1] - grid[0])
        j = np.clip(np.floor(pos).astype(int), 0, len(grid) - 2)
        return j, np.clip(pos - j, 0.0, 1.0)
    j = np.clip(np.searchsorted(grid, x) - 1, 0, len(grid) - 2)
    return j, np.clip((x - grid[j]) / (grid[j + 1] - grid[j]), 0.0, 1.0)


class EcapPlant:
    """ECAP amplitude as a function of stimulus current and lead distance."""

    def __init__(self, path=DATA_PATH):
        data = np.load(path)
        self.t = data["t_ms"]
        self.thresholds_ma = data["thresholds_ma"]                 # (fibers, threshold grid)
        self.templates_uv = data["templates"].astype(np.float32) * float(data["template_scale_uv"])
        self.delay_ms = data["delay_ms"]                           # (fibers, drive grid, delay distances)
        self.site_offset = data["site_offset_mm"]                  # fiber distance - lead distance
        self._dt = float(self.t[1] - self.t[0])
        self._samples = np.arange(len(self.t))
        self.diameters = data["d_um"]
        self.n_fibers = len(self.diameters)
        self._rows = np.arange(self.n_fibers)
        # The posture coordinate and its grids. A plant built from the
        # finite-element fields (control/plant_fem.py) stores its own: there
        # the coordinate is the dorsal CSF thickness.
        stored = lambda key, default: data[key] if key in data.files else default
        self.threshold_grid = stored("threshold_grid", THRESHOLD_GRID_MM)
        self.template_grid = stored("template_grid", TEMPLATE_GRID_MM)
        self.delay_grid = stored("delay_grid", DELAY_GRID_MM)
        self.posture_range = tuple(float(v) for v in stored("posture_range", DISTANCE_RANGE_MM))
        self.baseline = float(stored("baseline", BASELINE_MM))
        self.max_current = float(stored("max_current", 30.0))
        # How many real fibers each simulated fiber stands for, relative to
        # the others (mean 1). Changing it turns one simulated population into
        # another without new simulations: see with_weights().
        self.weights = np.ones(self.n_fibers)
        self.site = stored("site", None)
        # Finer recruitment (with_cells): thresholds of the sub-fibers of each
        # fiber's cell, shape (fibers, threshold grid, sub-fibers). None =
        # each fiber is recruited all at once when the current passes its
        # threshold.
        self.cells = None
        self._cell_cache = (None, None)
        # Fiber count relative to the one the stored waveforms are scaled to
        # (with_fibers): the ECAP is proportional to it.
        self.gain = float(stored("gain", 1.0))
        if "weights" in data.files:
            self.weights = data["weights"]
        if "cells" in data.files:
            self.cells = data["cells"]
        # Thresholds at other pulse widths (at_pulse_width), shape (pulse
        # widths, fibers, threshold grid), if the file has them.
        self.pulse_width = float(stored("pulse_width_ms", PW_MS))
        self.pulse_widths = stored("pulse_widths_ms", None)
        self._thresholds_by_pw = stored("thresholds_by_pw_ma", None)

    def with_thresholds(self, thresholds_ma):
        """A copy of this plant with other thresholds [mA], shape (fibers,
        threshold grid): for instance the surrogate's thresholds at another
        pulse width. The stored waveforms are kept."""
        import copy
        thresholds_ma = np.asarray(thresholds_ma, float)
        if thresholds_ma.shape != self.thresholds_ma.shape:
            raise ValueError(f"thresholds must have shape {self.thresholds_ma.shape}")
        other = copy.copy(self)
        other.thresholds_ma = thresholds_ma
        return other

    def with_cells(self, cell_thresholds_ma):
        """A copy of this plant with finer recruitment. A simulated fiber
        stands for all fibers of its cell (a patch of the cord and a band of
        diameters). Given the thresholds of many sub-fibers spread over each
        cell, shape (fibers, threshold grid, sub-fibers), the fraction of a
        cell that is recruited is the fraction of its sub-fibers above
        threshold, and the cell contributes that fraction of its fiber's
        waveform. The recruitment curve then has fibers x sub-fibers steps
        instead of n_fibers, which matters when only a few percent of the
        fibers are recruited. Sub-fiber thresholds are cheap: they come from
        the surrogate (validation/calibrate.py)."""
        import copy
        cells = np.asarray(cell_thresholds_ma)
        if cells.ndim != 3 or cells.shape[:2] != self.thresholds_ma.shape:
            raise ValueError(f"cell thresholds must have shape {self.thresholds_ma.shape} + (sub-fibers,)")
        other = copy.copy(self)
        other.cells, other._cell_cache = cells, (None, None)
        return other

    def recruited(self, current_ma, distance_mm, thresholds=None):
        """Fraction of each fiber's cell recruited at this current: 0 or 1,
        or anything between with with_cells()."""
        if self.cells is None:
            thresholds = self.thresholds(distance_mm) if thresholds is None else thresholds
            return (current_ma >= thresholds).astype(float)
        if self._cell_cache[0] != distance_mm:
            j, f = _interp_weights(self.threshold_grid, self._fiber_distances(distance_mm))
            f = f[:, None]
            self._cell_cache = (distance_mm, (1 - f) * self.cells[self._rows, j] + f * self.cells[self._rows, j + 1])
        sub = self._cell_cache[1]
        return (sub <= current_ma).sum(axis=1) / sub.shape[1]

    def with_weights(self, weights):
        """A copy of this plant whose fibers count `weights` times each, in
        the ECAP and in the recruited fraction. Weights are rescaled to a mean
        of 1, so the population still stands for the same number of fibers."""
        import copy
        weights = np.asarray(weights, float)
        if weights.shape != (self.n_fibers,) or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("need one non-negative weight per fiber, not all zero")
        other = copy.copy(self)
        other.weights = weights * (self.n_fibers / weights.sum())
        return other

    def at_pulse_width(self, pw_ms):
        """A copy of this plant at another pulse width [ms]. Thresholds are
        interpolated between the stored pulse widths (log-log); sub-fibers
        scale with their fiber. The stored waveforms are kept: once a fiber
        fires, its action potential does not depend on the pulse."""
        import copy
        if self._thresholds_by_pw is None:
            raise ValueError("this simulator was stored for one pulse width only")
        grid = np.asarray(self.pulse_widths, float)
        if not grid[0] - 1e-9 <= pw_ms <= grid[-1] + 1e-9:
            raise ValueError(f"pulse width must be between {grid[0]} and {grid[-1]} ms")
        j = int(np.clip(np.searchsorted(grid, pw_ms) - 1, 0, len(grid) - 2))
        f = (np.log(pw_ms) - np.log(grid[j])) / (np.log(grid[j + 1]) - np.log(grid[j]))
        table = np.log(self._thresholds_by_pw)
        thresholds = np.exp((1 - f) * table[j] + f * table[j + 1])
        other = copy.copy(self)
        if self.cells is not None:
            other.cells = (self.cells * (thresholds / self.thresholds_ma)[..., None]).astype(np.float32)
            other._cell_cache = (None, None)
        other.thresholds_ma, other.pulse_width = thresholds, float(pw_ms)
        return other

    def with_fibers(self, gain):
        """A copy of this plant standing for `gain` times as many fibers.
        Every fiber's contribution adds, so the ECAP is multiplied by gain."""
        import copy
        other = copy.copy(self)
        other.gain = float(gain)
        return other

    def recruitment_current(self, fraction, distance_mm):
        """Smallest current [mA] that recruits this fraction of the fibers."""
        thresholds = self.thresholds(distance_mm)
        if self.cells is not None:
            lo, hi = 0.0, float(2 * thresholds.max())
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                reached = self.weights @ self.recruited(mid, distance_mm, thresholds) >= fraction * self.weights.sum()
                lo, hi = (lo, mid) if reached else (mid, hi)
            return hi
        if np.all(self.weights == self.weights[0]):
            return float(np.quantile(thresholds, fraction, method="higher"))
        order = np.argsort(thresholds)
        reached = np.cumsum(self.weights[order]) >= fraction * self.weights.sum() - 1e-9
        return float(thresholds[order][np.argmax(reached)])

    def _fiber_distances(self, distance_mm):
        return np.clip(distance_mm, *self.posture_range) + self.site_offset

    def thresholds(self, distance_mm):
        """Threshold of every fiber [mA] at this lead distance."""
        j, f = _interp_weights(self.threshold_grid, self._fiber_distances(distance_mm))
        return (1 - f) * self.thresholds_ma[self._rows, j] + f * self.thresholds_ma[self._rows, j + 1]

    def delays(self, fibers, drive, fiber_distance_mm):
        """Firing delay [ms] of the given fibers relative to their stored
        waveform, at this stimulus / threshold ratio and fiber distance."""
        a, fa = _interp_weights(np.log(DRIVE_GRID), np.log(drive), uniform=False)
        b, fb = _interp_weights(self.delay_grid, fiber_distance_mm)
        table = self.delay_ms
        low = (1 - fb) * table[fibers, a, b] + fb * table[fibers, a, b + 1]
        high = (1 - fb) * table[fibers, a + 1, b] + fb * table[fibers, a + 1, b + 1]
        return (1 - fa) * low + fa * high

    def waveform(self, current_ma, distance_mm):
        """Recorded potential over time [uV] and the fraction of fibers recruited."""
        thresholds = self.thresholds(distance_mm)
        share = self.recruited(current_ma, distance_mm, thresholds) * self.weights
        fired = np.flatnonzero(share > 1e-6)
        if len(fired) == 0:
            return np.zeros_like(self.t), 0.0
        distance = self._fiber_distances(distance_mm)[fired]
        j, f = _interp_weights(self.template_grid, distance)
        waves = (1 - f)[:, None] * self.templates_uv[fired, j] + f[:, None] * self.templates_uv[fired, j + 1]

        # shift each waveform in time by its fiber's firing delay
        drive = np.maximum(current_ma / thresholds[fired], DRIVE_GRID[0])
        shift = self.delays(fired, drive, distance) / self._dt
        whole = np.floor(shift).astype(int)
        part = (shift - whole)[:, None]
        src = np.clip(self._samples[None, :] - whole[:, None], 0, len(self.t) - 1)
        earlier = np.clip(src - 1, 0, len(self.t) - 1)
        waves = (1 - part) * np.take_along_axis(waves, src, axis=1) + part * np.take_along_axis(waves, earlier, axis=1)
        return self.gain * (share[fired] @ waves), float(share[fired].sum()) / self.n_fibers

    def ecap(self, current_ma, distance_mm):
        """N1-P2 amplitude [uV] and the fraction of fibers recruited."""
        wave, fraction = self.waveform(current_ma, distance_mm)
        i_n1 = int(np.argmin(wave))
        return float(wave[i_n1:].max() - wave[i_n1]), fraction

    def current_for(self, target_uv, distance_mm, lo=0.0, hi=None):
        """Smallest current [mA] whose ECAP reaches target_uv at this distance."""
        hi = self.max_current if hi is None else hi
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if self.ecap(mid, distance_mm)[0] >= target_uv:
                hi = mid
            else:
                lo = mid
        return hi


# --- building the plant (needs NEURON and the trained surrogate) -----------

def surrogate_thresholds(d_um, node_offset, distances_mm):
    """Thresholds [mA] of each fiber at each distance, from the surrogate."""
    from surrogate import fields, train
    phi = np.stack([
        fields.point_source_field(fields.node_positions(d, off), fields.sources_for("monopolar", r))
        for d, off in zip(d_um, node_offset) for r in distances_mm])
    shape, scale = fields.normalize(fields.drive(phi))
    case = dict(shape=shape, scale=scale, log_pw=np.full(len(phi), np.log10(PW_MS)))
    log_thr, _ = train.load_ensemble().predict(case)
    return (10 ** log_thr).reshape(len(d_um), len(distances_mm))


def single_fiber_waveforms(d_um, drive_ma, dist_mm):
    """Each fiber's contribution to the recording [mV] at every template
    distance, after one suprathreshold pulse. Returns (t, waveforms)."""
    import nerve_3D as model
    from neuron import h

    fibers = [model.Fiber(i, d) for i, d in enumerate(d_um)]
    stim = [-amp * model.analytic_potential(dist_mm, f.z) for f, amp in zip(fibers, drive_ma)]
    t_vec = h.Vector().record(h._ref_t, model.REC_DT)
    h.dt = model.DT
    h.finitialize(model.V_REST)
    h.continuerun(model.STIM_DELAY)
    for fiber, field in zip(fibers, stim):
        fiber.set_field(field)
    h.continuerun(model.STIM_DELAY + model.STIM_DUR)
    for fiber, field in zip(fibers, stim):
        fiber.set_field(np.zeros_like(field))
    h.continuerun(model.TSTOP)
    if not all(f.fired() for f in fibers):
        raise RuntimeError("a fiber did not fire at 1.5x its surrogate threshold")

    t = np.array(t_vec)
    keep = np.flatnonzero((t > model.STIM_DELAY + model.STIM_DUR + 0.3)  # as model.ecap_amplitude
                          & (t <= TEMPLATE_END_MS))
    keep = keep[::int(round(TEMPLATE_DT / model.REC_DT))]
    waves = np.empty((len(fibers), len(TEMPLATE_GRID_MM), len(keep)))
    for i, fiber in enumerate(fibers):
        currents = fiber.node_currents()
        for j, r in enumerate(TEMPLATE_GRID_MM):
            waves[i, j] = model.tripolar_potential(fiber.z, currents, r)[keep]
    return t[keep], waves


def _delay_task(task):
    """Firing delay of one fiber on the (drive, distance) grid, relative to
    the condition its waveform was recorded in. Runs in a worker process."""
    from surrogate import fields, simulate
    d_um, node_offset, thresholds, reference_ma = task
    fiber = simulate.ThresholdFiber(d_um, node_offset)
    z = fields.node_positions(d_um, node_offset)

    def arrival(dist_mm, amp_ma):
        phi = amp_ma * fields.point_source_field(z, fields.sources_for("monopolar", dist_mm))
        return fiber.arrival_time(phi, PW_MS)

    reference = arrival(TEMPLATE_STIM_MM, reference_ma)
    table = np.array([[arrival(dist, drive * thr) for dist, thr in zip(DELAY_GRID_MM, thresholds)]
                      for drive in DRIVE_GRID]) - reference
    for row in range(len(DRIVE_GRID) - 2, -1, -1):       # no spike just above threshold:
        missing = np.isnan(table[row])                   # use the next stronger drive
        table[row, missing] = table[row + 1, missing]
    return table


def firing_delays(d_um, node_offset, thresholds, workers):
    """Delay table (fibers, drive grid, delay distances) [ms]."""
    import multiprocessing as mp
    from surrogate import simulate
    columns = [int(np.argmin(np.abs(THRESHOLD_GRID_MM - d))) for d in DELAY_GRID_MM]
    reference = int(np.argmin(np.abs(THRESHOLD_GRID_MM - TEMPLATE_STIM_MM)))
    tasks = [(d, off, thr[columns], TEMPLATE_DRIVE * thr[reference])
             for d, off, thr in zip(d_um, node_offset, thresholds)]
    with mp.get_context("spawn").Pool(workers, initializer=simulate._init_worker) as pool:
        return np.stack(pool.map(_delay_task, tasks, chunksize=4))


def build(out=DATA_PATH, n_per_site=N_PER_SITE, workers=8):
    import nerve_3D as model
    from surrogate import recruitment

    model.load_mechanisms()
    cases = recruitment.population("far", n_per_site)       # the README's fiber population
    d_um = np.array([c["d_um"] for c in cases])
    node_offset = np.array([c["offset"] for c in cases])
    site_offset = np.array([c["r_mm"] for c in cases]) - BASELINE_MM

    thresholds = surrogate_thresholds(d_um, node_offset, THRESHOLD_GRID_MM)

    delays = firing_delays(d_um, node_offset, thresholds, workers)
    print(f"firing delays measured: {delays.min():+.3f} to {delays.max():+.3f} ms", flush=True)

    templates = []
    j = int(np.argmin(np.abs(THRESHOLD_GRID_MM - TEMPLATE_STIM_MM)))
    for offset in np.unique(site_offset):
        site = np.flatnonzero(site_offset == offset)
        t, waves = single_fiber_waveforms(d_um[site], TEMPLATE_DRIVE * thresholds[site, j], TEMPLATE_STIM_MM)
        templates.append(waves)
        print(f"waveforms recorded for the {len(site)} fibers at offset {offset:+.1f} mm", flush=True)
    # scale the simulated sample to the full population, mV -> uV
    templates = np.concatenate(templates) * (model.N_FIBERS_REAL / len(d_um)) * 1e3
    scale = np.abs(templates).max() / 1e4                  # keeps float16 well within range

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, t_ms=t, thresholds_ma=thresholds.astype(np.float32),
                        templates=(templates / scale).astype(np.float16), template_scale_uv=scale,
                        delay_ms=delays.astype(np.float32),
                        site_offset_mm=site_offset, d_um=d_um)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the fast ECAP plant.")
    parser.add_argument("--n-per-site", type=int, default=N_PER_SITE)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=DATA_PATH)
    args = parser.parse_args()
    build(args.out, args.n_per_site, args.workers)
