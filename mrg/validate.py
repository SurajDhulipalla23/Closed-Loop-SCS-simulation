"""Checks of the MRG fiber implementation.

    python -m mrg.validate                        # about 3 minutes; writes mrg/results/validation.json
    python -m mrg.validate --fiber mrg_sensory    # the sensory variant: validation_sensory.json

1. Conduction velocity for the nine published diameters, and for the time
   step the pipeline uses against a much smaller one.
2. Shape of the action potential at a node: peak, width, and the depolarizing
   afterpotential that the model was built to reproduce.
3. Threshold against time step.
4. Strength-duration curve of single fibers in the finite-element field.
5. The current a compartment passes to the tissue, computed two ways.

For the sensory variant: its resting state, the same velocity and time-step
checks, and its strength-duration curve beside the MRG fiber's, for the
cathodic phase alone and for the biphasic pulse.
"""
import json
from pathlib import Path

import numpy as np

import fiber_models
from mrg import fiber as mrg

RESULTS = Path(__file__).parent / "results" / "validation.json"
SENSORY_RESULTS = RESULTS.with_name("validation_sensory.json")
MODEL = fiber_models.get("mrg")
SIGMA = 3e-4                    # [S/mm] uniform medium of the propagation tests
SOURCE_Z, SOURCE_R = -15.0, 3.0  # [mm] point source used to start an action potential
T_END = 3.0


def _launch(d_um, dt, amplitude_ma=None, pw_ms=0.1, model=MODEL):
    """A 60 mm fiber, a cathodic point source near one end, detectors at
    z = 0 and z = 20 mm. Returns (threshold [mA], run) where run(amplitude)
    gives (fired, conduction velocity [m/s], t, v at the z = 0 node)."""
    from neuron import h
    fiber = model.fiber(0, d_um, z_start=-30.0, n_nodes=int(60 / mrg.internode_mm(d_um)) + 1, record=False)
    phi = -1.0 / (4 * np.pi * SIGMA * np.hypot(fiber.z - SOURCE_Z, SOURCE_R))      # [mV per mA]
    first, second = (int(np.argmin(np.abs(fiber.node_z - z))) for z in (0.0, 20.0))
    counters = [h.APCount(fiber.nodes[i](0.5)) for i in (first, second)]
    for counter in counters:
        counter.thresh = mrg.SPIKE_THRESHOLD
    v, t = h.Vector().record(fiber.nodes[first](0.5)._ref_v), h.Vector().record(h._ref_t)

    def run(amplitude):
        h.dt = dt
        model.initialize()
        fiber.set_field(amplitude * phi)
        h.continuerun(pw_ms)
        fiber.set_field(0 * phi)
        h.continuerun(pw_ms + T_END)
        fired = counters[1].n > 0
        velocity = (fiber.node_z[second] - fiber.node_z[first]) / (counters[1].time - counters[0].time) if fired else np.nan
        return fired, velocity, np.array(t), np.array(v)

    low, high = 0.0, 0.05
    while not run(high)[0]:
        low, high = high, 2 * high
    for _ in range(12):
        mid = 0.5 * (low + high)
        low, high = (low, mid) if run(mid)[0] else (mid, high)
    return high, run, fiber


def propagation(d_um, dt, model=MODEL):
    threshold, run, _ = _launch(d_um, dt, model=model)
    _, velocity, t, v = run(1.5 * threshold)
    peak, rest = int(np.argmax(v)), float(v[0])
    half = rest + 0.5 * (v[peak] - rest)
    above = t[v > half]
    after = (t > t[peak] + 0.5) & (t < t[peak] + 2.0)
    return dict(threshold_ma=float(threshold), velocity_m_per_s=float(velocity), peak_mv=float(v[peak]),
                half_width_ms=float(above[-1] - above[0]),
                afterpotential_mv=float(v[after].max() - rest))


def resting_state(d_um=10.0, model="mrg_sensory", watch_ms=20.0):
    """Membrane potential of each kind of compartment after initialize(), and
    how far any compartment moves in the next `watch_ms` with no stimulus."""
    from neuron import h
    model = fiber_models.get(model)
    fiber = model.fiber(0, d_um, z_start=-15.0, n_nodes=int(30 / mrg.internode_mm(d_um)) + 1, record=False)
    kinds = (mrg.compartments(d_um)[0] * len(fiber.nodes))[:len(fiber.sections)]
    middle = len(fiber.sections) // 2
    first = {kind: next(i for i in range(middle, len(kinds)) if kinds[i] == kind) for kind in ("node", "mysa", "flut", "stin")}
    h.dt = model.dt
    model.initialize()
    start = np.array([sec(0.5).v for sec in fiber.sections])
    h.continuerun(watch_ms)
    end = np.array([sec(0.5).v for sec in fiber.sections])
    inner = slice(mrg.PER_INTERNODE * 3, -mrg.PER_INTERNODE * 3)             # away from the sealed ends
    return dict(d_um=d_um, rest_mv={kind: float(start[i]) for kind, i in first.items()},
                published_node_rest_mv=mrg.SENSORY_V_REST, watched_ms=watch_ms,
                largest_drift_mv=float(np.abs(end - start)[inner].max()))


def membrane_current_check(d_um=9.0):
    """Current through the myelin of the internodal compartments, from charge
    conservation (Fiber.node_currents) and directly from the myelin's
    conductance and capacitance. Largest difference over the peak current."""
    import nerve_3D as layout
    from neuron import h
    dt, saved = MODEL.dt, layout.REC_DT
    layout.REC_DT = dt                       # sample every step, so both use the same time differences
    try:
        fiber = MODEL.fiber(0, d_um, z_start=-30.0, n_nodes=int(60 / mrg.internode_mm(d_um)) + 1,
                            record_span=(-1e9, 1e9))
    finally:
        layout.REC_DT = saved
    phi = -1.0 / (4 * np.pi * SIGMA * np.hypot(fiber.z - SOURCE_Z, SOURCE_R))
    t = h.Vector().record(h._ref_t, dt)
    h.dt = dt
    h.finitialize(mrg.V_REST)
    fiber.set_field(4.0 * phi)
    h.continuerun(0.1)
    fiber.set_field(0 * phi)
    h.continuerun(2.0)
    t = np.array(t)
    current = fiber.node_currents()
    peri = np.array([np.array(v) for v in fiber._vext])
    after = t > 0.15
    worst = 0.0
    for k in np.flatnonzero(~fiber.is_node):
        seg = fiber.sections[k](0.5)
        area = np.pi * fiber.sections[k].diam * fiber.sections[k].L * 1e-8          # [cm2]
        rate = np.zeros_like(t)
        rate[1:] = np.diff(peri[k]) / dt
        direct = area * (seg.xg[0] * peri[k] + seg.xc[0] * 1e-3 * rate)             # [mA]
        worst = max(worst, float(np.abs(direct - current[k])[after].max() / np.abs(current[k][after]).max()))
    return dict(largest_relative_difference=worst,
                net_current_over_largest=float(np.abs(current.sum(axis=0)).max() / np.abs(current).max()))


def strength_duration(d_um, site, dcsf=3.2, pulse_widths_ms=(0.05, 0.09, 0.15, 0.2, 0.3, 0.5),
                      models=("mrg", "sweeney"), gap_ms=None, contacts=None):
    """Thresholds of one fiber in the finite-element field against pulse
    width, and the Weiss fit: charge = rheobase * (pulse width + chronaxie).
    With `gap_ms` the pulse is biphasic (surrogate/simulate.py)."""
    import gc
    from fem import fields, population
    from surrogate import simulate
    field = fields.load(fields.DORSAL_HALF_PATH)
    out = {}
    for name in models:
        model = fiber_models.get(name)
        offset = model.node_offset(d_um)
        phi = population.stimulus(field, np.array([d_um]), np.array([offset]), np.array([site]), dcsf, contacts,
                                  model=name)[0]
        gc.collect()                                   # no fiber of an earlier model may be left in NEURON
        fiber = simulate.ThresholdFiber(d_um, offset, name, gap_ms=gap_ms)
        thresholds = np.array([fiber.threshold(phi, pw) for pw in pulse_widths_ms])
        pw = np.array(pulse_widths_ms)
        rheobase, charge = np.polyfit(pw, thresholds * pw, 1)
        out[name] = dict(threshold_ma=thresholds.tolist(), rheobase_ma=float(rheobase),
                         chronaxie_us=float(1e3 * charge / rheobase))
        del fiber
    return dict(d_um=d_um, site=site, dcsf_mm=dcsf, pulse_width_ms=list(pulse_widths_ms), **out)


def _strength_duration_task(task):
    from validation.calibrate import PW_GRID
    from validation.population import CONFIGURATIONS
    d_um, dcsf, gap_ms = task
    # the pulse widths, electrodes and postures of the calibration
    return strength_duration(d_um, 0, dcsf, tuple(PW_GRID), ("mrg", "mrg_sensory"), gap_ms,
                             CONFIGURATIONS["clinical"]["contacts"])


def sensory(workers=8):
    """The checks of the sensory variant."""
    import multiprocessing as mp
    from surrogate import simulate
    model = fiber_models.get("mrg_sensory")
    results = {"time_step_ms": model.dt, "rest": resting_state()}
    results["by_diameter"] = {f"{d:g}": propagation(d, model.dt, model) for d in mrg.DIAMETERS}
    results["time_step"] = {f"{dt:g}": {k: v for k, v in propagation(10.0, dt, model).items()
                                        if k in ("threshold_ma", "velocity_m_per_s")}
                            for dt in (0.005, 0.0025, 0.001)}
    fibers = [(d, dcsf) for d in (7.0, 9.0, 11.0, 13.0, 15.0) for dcsf in (2.0, 4.0)]
    shapes = {"cathodic": None, "biphasic": simulate.GAP_MS}
    with mp.get_context("spawn").Pool(workers, initializer=simulate._init_worker) as pool:
        rows = pool.map(_strength_duration_task, [(d, dcsf, gap) for gap in shapes.values() for d, dcsf in fibers],
                        chunksize=1)
    results["strength_duration"] = {shape: rows[k * len(fibers):(k + 1) * len(fibers)] for k, shape in enumerate(shapes)}
    SENSORY_RESULTS.write_text(json.dumps(results, indent=2) + "\n")

    rest = results["rest"]
    print("rest [mV]: " + ", ".join(f"{kind} {v:.3f}" for kind, v in rest["rest_mv"].items())
          + f" (published node: {rest['published_node_rest_mv']}); largest drift in {rest['watched_ms']:g} ms: "
          f"{rest['largest_drift_mv']:.4f} mV")
    print("diameter   velocity   per um   peak    half-width")
    for d, row in results["by_diameter"].items():
        print(f"{d:>6} um {row['velocity_m_per_s']:>7.1f} m/s {row['velocity_m_per_s'] / float(d):>6.2f} "
              f"{row['peak_mv']:>+7.1f} mV {row['half_width_ms']:>8.3f} ms")
    for shape, rows in results["strength_duration"].items():
        median = {name: np.median([row[name]["chronaxie_us"] for row in rows]) for name in ("mrg", "mrg_sensory")}
        print(f"single-fiber chronaxie, {shape} pulse: MRG {median['mrg']:.0f} us, sensory variant "
              f"{median['mrg_sensory']:.0f} us (median of {len(rows)} fibers)")


def main():
    import argparse
    import nerve_3D
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fiber", choices=("mrg", "mrg_sensory"), default="mrg")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    nerve_3D.load_mechanisms()
    if args.fiber == "mrg_sensory":
        return sensory(args.workers)
    results = {"time_step_ms": MODEL.dt}
    results["by_diameter"] = {f"{d:g}": propagation(d, MODEL.dt) for d in mrg.DIAMETERS}
    results["time_step"] = {f"{dt:g}": {k: v for k, v in propagation(10.0, dt).items()
                                        if k in ("threshold_ma", "velocity_m_per_s")}
                            for dt in (0.01, 0.005, 0.0025, 0.001, 0.0005)}
    results["membrane_current"] = membrane_current_check()
    results["strength_duration"] = [strength_duration(9.0, 0), strength_duration(13.0, 0)]
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=2) + "\n")

    print("diameter   velocity   per um   peak    half-width   afterpotential")
    for d, row in results["by_diameter"].items():
        print(f"{d:>6} um {row['velocity_m_per_s']:>7.1f} m/s {row['velocity_m_per_s'] / float(d):>6.2f} "
              f"{row['peak_mv']:>+7.1f} mV {row['half_width_ms']:>8.3f} ms {row['afterpotential_mv']:>+8.1f} mV")
    finest = results["time_step"]["0.0005"]
    for dt, row in results["time_step"].items():
        print(f"dt {dt:>7} ms: threshold {100 * (row['threshold_ma'] / finest['threshold_ma'] - 1):+.1f}%, "
              f"velocity {100 * (row['velocity_m_per_s'] / finest['velocity_m_per_s'] - 1):+.1f}% against dt = 0.0005")
    print("membrane current, two ways:", results["membrane_current"])
    for row in results["strength_duration"]:
        print(f"{row['d_um']} um fiber: chronaxie MRG {row['mrg']['chronaxie_us']:.0f} us, "
              f"Sweeney {row['sweeney']['chronaxie_us']:.0f} us")


if __name__ == "__main__":
    main()
