"""Checks of the MRG fiber implementation.

    python -m mrg.validate        # about 3 minutes; writes mrg/results/validation.json

1. Conduction velocity for the nine published diameters, and for the time
   step the pipeline uses against a much smaller one.
2. Shape of the action potential at a node: peak, width, and the depolarizing
   afterpotential that the model was built to reproduce.
3. Threshold against time step.
4. Strength-duration curve of single fibers in the finite-element field.
5. The current a compartment passes to the tissue, computed two ways.
"""
import json
from pathlib import Path

import numpy as np

import fiber_models
from mrg import fiber as mrg

RESULTS = Path(__file__).parent / "results" / "validation.json"
MODEL = fiber_models.get("mrg")
SIGMA = 3e-4                    # [S/mm] uniform medium of the propagation tests
SOURCE_Z, SOURCE_R = -15.0, 3.0  # [mm] point source used to start an action potential
T_END = 3.0


def _launch(d_um, dt, amplitude_ma=None, pw_ms=0.1):
    """A 60 mm fiber, a cathodic point source near one end, detectors at
    z = 0 and z = 20 mm. Returns (threshold [mA], run) where run(amplitude)
    gives (fired, conduction velocity [m/s], t, v at the z = 0 node)."""
    from neuron import h
    fiber = MODEL.fiber(0, d_um, z_start=-30.0, n_nodes=int(60 / mrg.internode_mm(d_um)) + 1, record=False)
    phi = -1.0 / (4 * np.pi * SIGMA * np.hypot(fiber.z - SOURCE_Z, SOURCE_R))      # [mV per mA]
    first, second = (int(np.argmin(np.abs(fiber.node_z - z))) for z in (0.0, 20.0))
    counters = [h.APCount(fiber.nodes[i](0.5)) for i in (first, second)]
    for counter in counters:
        counter.thresh = mrg.SPIKE_THRESHOLD
    v, t = h.Vector().record(fiber.nodes[first](0.5)._ref_v), h.Vector().record(h._ref_t)

    def run(amplitude):
        h.dt = dt
        h.finitialize(mrg.V_REST)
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


def propagation(d_um, dt):
    threshold, run, _ = _launch(d_um, dt)
    _, velocity, t, v = run(1.5 * threshold)
    peak = int(np.argmax(v))
    half = mrg.V_REST + 0.5 * (v[peak] - mrg.V_REST)
    above = t[v > half]
    after = (t > t[peak] + 0.5) & (t < t[peak] + 2.0)
    return dict(threshold_ma=float(threshold), velocity_m_per_s=float(velocity), peak_mv=float(v[peak]),
                half_width_ms=float(above[-1] - above[0]),
                afterpotential_mv=float(v[after].max() - mrg.V_REST))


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


def strength_duration(d_um, site, dcsf=3.2, pulse_widths_ms=(0.05, 0.09, 0.15, 0.2, 0.3, 0.5)):
    """Thresholds of one fiber in the finite-element field against pulse
    width, and the Weiss fit: charge = rheobase * (pulse width + chronaxie)."""
    from fem import fields, population
    from surrogate import simulate
    field = fields.load(fields.DORSAL_HALF_PATH)
    out = {}
    for name in ("mrg", "sweeney"):
        model = fiber_models.get(name)
        offset = model.node_offset(d_um)
        phi = population.stimulus(field, np.array([d_um]), np.array([offset]), np.array([site]), dcsf, model=name)[0]
        fiber = simulate.ThresholdFiber(d_um, offset, name)
        thresholds = np.array([fiber.threshold(phi, pw) for pw in pulse_widths_ms])
        pw = np.array(pulse_widths_ms)
        rheobase, charge = np.polyfit(pw, thresholds * pw, 1)
        out[name] = dict(threshold_ma=thresholds.tolist(), rheobase_ma=float(rheobase),
                         chronaxie_us=float(1e3 * charge / rheobase))
        del fiber
    return dict(d_um=d_um, site=site, dcsf_mm=dcsf, pulse_width_ms=list(pulse_widths_ms), **out)


def main():
    import nerve_3D
    nerve_3D.load_mechanisms()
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
