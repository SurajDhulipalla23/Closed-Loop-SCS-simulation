"""Does a biphasic pulse change the effect of posture?

    python -m validation.pulse_shape [--workers 8]                      # NEURON, about ten minutes
    python -m validation.pulse_shape --part pulse_width                 # the same against pulse width
    python -m validation.pulse_shape --part surrogate [--model mrg_sensory]   # the surrogate against NEURON

The patients' stimulators and the published model use a biphasic pulse: a
cathodic phase, a 30 us gap, then an anodic phase of the same size. This
repository's fast simulator and surrogates use the cathodic phase alone. This
script measures what that leaves out, with the full fiber model: thresholds of
MRG fibers across the dorsal half of the cord, with the guarded cathode, for
both pulse shapes and the thinnest and thickest CSF of the comparison.

If the second phase raises every fiber's threshold by the same factor in both
postures, it changes neither the drop in ECAP threshold nor the rise in growth
rate between them. The second part asks the same of the pulse width: if the
factor is the same at every pulse width, the second phase does not change the
chronaxie either. Writes validation/results/pulse_shape.json.

The third part checks the pulse-width response the calibration predicts. The
ECAP threshold is set by the few most excitable fibers, and its chronaxie
moves by about 50 us for every 1% that thresholds at 0.1 ms are off against
those at 0.2 ms. So for the most excitable of the fibers no network was
trained on, in the patients' postures, NEURON thresholds for the biphasic
pulse are compared with three routes to them: the network the calibration
uses (trained also on other fibers of this population), the general network
(which never saw the patients' electrode configuration), and the cathodic
network times the factor of part two. Writes
validation/results/pulse_width_check_*.json.
"""
import argparse
import gc
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
out_path = lambda model: HERE / "results" / ("pulse_shape.json" if model == "mrg" else f"pulse_shape_{model}.json")
PW_MS = 0.15                       # the published model's default
GAP_MS = 0.03                      # between the phases, as in the patients' stimulators
DIAMETERS = (7.0, 9.0, 11.0, 13.0, 15.0)
POSTURES = (2.0, 4.4)              # [mm] dorsal CSF
PULSE_WIDTHS = (0.09, 0.10, 0.12, 0.15, 0.20, 0.30)     # [ms] the calibration's grid
PW_POSTURE = 3.2                   # [mm] dorsal CSF for the pulse-width part
PW_SITE_STEP = 4                   # every fourth site


def biphasic_fiber(d_um, offset, model):
    """A ThresholdFiber whose pulse is followed by an equal anodic phase."""
    from surrogate import simulate
    return simulate.ThresholdFiber(d_um, offset, model, gap_ms=GAP_MS)


def _init():
    import nerve_3D
    nerve_3D.load_mechanisms()


def _task(task):
    from surrogate import simulate
    d_um, offset, phi, pw_ms, model = task
    mono = simulate.ThresholdFiber(d_um, offset, model).threshold(phi, pw_ms)
    gc.collect()
    both = biphasic_fiber(d_um, offset, model).threshold(phi, pw_ms)
    gc.collect()
    return mono, both


CHECK_PULSE_WIDTHS = (0.10, 0.15, 0.20)     # [ms] the range the patients' chronaxie was measured over
CHECK_POSTURES = (2.25, 4.5)                # [mm] solved CSF thicknesses nearest the calibrated lying and seated
CHECK_FIBERS = 40                           # the most excitable in each posture
check_path = lambda model: HERE / "results" / f"pulse_width_check_{model}.json"


def weiss_chronaxie_us(thresholds, pulse_widths_ms):
    """Chronaxie [us] along the first axis: charge = rheobase * (pulse width + chronaxie)."""
    pw = np.asarray(pulse_widths_ms)
    shape = thresholds.shape
    slope, intercept = np.polyfit(pw, (thresholds * pw.reshape(-1, *[1] * (len(shape) - 1))).reshape(len(pw), -1), 1)
    return (1e3 * intercept / slope).reshape(shape[1:])


def surrogate_check(model, workers):
    """NEURON against the surrogate for the most excitable fibers that no
    network was trained on."""
    import fiber_models
    from control import plant_fem
    from fem import population
    from mrg.surrogate import population_held_out
    from surrogate import simulate
    from validation import calibrate, population as study
    field, (d_um, offset, site) = study.fiber_model(model)
    contacts = study.CONFIGURATIONS["clinical"]["contacts"]
    columns = [int(np.argmin(np.abs(field.dcsf - c))) for c in CHECK_POSTURES]
    table = lambda **options: np.stack([plant_fem.surrogate_thresholds(
        field, d_um, offset, site, contacts, model, pw, **options)[:, columns] for pw in CHECK_PULSE_WIDTHS])
    direct = table(biphasic=True)                                                      # (pulse width, fiber, posture)
    middle = np.where(population_held_out(len(d_um))[:, None], direct[len(CHECK_PULSE_WIDTHS) // 2], np.inf)
    rows = [np.argsort(middle[:, k])[:CHECK_FIBERS] for k in range(len(columns))]
    cases = [dict(d_um=d_um[i], offset=offset[i], pw_ms=pw, model=model, gap_ms=GAP_MS,
                  phi=population.stimulus(field, d_um[[i]], offset[[i]], site[[i]], field.dcsf[c], contacts, model)[0])
             for pw in CHECK_PULSE_WIDTHS for c, chosen in zip(columns, rows) for i in chosen]
    truth, _ = simulate.solve_cases(cases, workers)
    truth = truth.reshape(len(CHECK_PULSE_WIDTHS), len(columns), CHECK_FIBERS)
    pick = lambda table: np.stack([table[:, chosen, k] for k, chosen in enumerate(rows)], axis=1)
    predicted = {"calibration_network": pick(direct), "general_network": pick(table(biphasic=True, general=True))}
    if fiber_models.get(model).biphasic_surrogate()[1] == 1.0:           # the fiber also has a cathodic surrogate
        factor = calibrate.biphasic_factor(model, d_um)                  # (calibration's pulse widths, fiber)
        at = [int(np.argmin(np.abs(calibrate.PW_GRID - pw))) for pw in CHECK_PULSE_WIDTHS]
        predicted["cathodic_network_times_factor"] = pick(table() * factor[at][:, :, None])

    def describe(thresholds):
        chronaxie = weiss_chronaxie_us(thresholds, CHECK_PULSE_WIDTHS)
        return dict(chronaxie_us=dict(median=float(np.median(chronaxie)),
                                      by_posture={f"{c} mm": float(np.median(row)) for c, row in zip(CHECK_POSTURES, chronaxie)}),
                    threshold_ratio_shortest_over_longest=float(np.median(thresholds[0] / thresholds[-1])))

    out = dict(model=model, postures_mm=list(CHECK_POSTURES), pulse_widths_ms=list(CHECK_PULSE_WIDTHS),
               fibers_per_posture=CHECK_FIBERS,
               diameter_um=dict(min=float(min(d_um[r].min() for r in rows)), max=float(max(d_um[r].max() for r in rows))),
               neuron=describe(truth))
    for name, values in predicted.items():
        error = 100 * (values / truth - 1)
        out[name] = dict(describe(values),
                         signed_error_pct_by_pulse_width=[float(np.median(e)) for e in error],
                         median_abs_error_pct=float(np.median(np.abs(error))), max_abs_error_pct=float(np.abs(error).max()),
                         chronaxie_error_us=float(np.median(weiss_chronaxie_us(values, CHECK_PULSE_WIDTHS)
                                                            - weiss_chronaxie_us(truth, CHECK_PULSE_WIDTHS))))
    check_path(model).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--part", choices=("posture", "pulse_width", "surrogate"), default="posture")
    parser.add_argument("--model", choices=("mrg", "sweeney", "mrg_sensory"), default="mrg")
    args = parser.parse_args()
    if args.part == "surrogate":
        return surrogate_check(args.model, args.workers)
    MODEL, OUT = args.model, out_path(args.model)

    import fiber_models
    from fem import fields, population
    from validation.population import CONFIGURATIONS
    field = fields.load(fields.DORSAL_HALF_PATH)
    contacts = CONFIGURATIONS["clinical"]["contacts"]
    site = np.repeat(np.arange(field.n_sites), len(DIAMETERS))
    d_um = np.tile(DIAMETERS, field.n_sites)
    offset = np.array([fiber_models.get(MODEL).node_offset(d) for d in d_um])
    stats = lambda v: dict(median=float(np.median(v)), p5=float(np.quantile(v, 0.05)),
                           p95=float(np.quantile(v, 0.95)), min=float(v.min()), max=float(v.max()))

    if args.part == "pulse_width":
        keep = np.isin(site, np.arange(0, field.n_sites, PW_SITE_STEP))
        phi = population.stimulus(field, d_um[keep], offset[keep], site[keep], PW_POSTURE, contacts, MODEL)
        tasks = [(d, o, p, pw, MODEL) for pw in PULSE_WIDTHS for d, o, p in zip(d_um[keep], offset[keep], phi)]
        with mp.get_context("spawn").Pool(args.workers, initializer=_init) as pool:
            result = np.array(pool.map(_task, tasks, chunksize=4))
        mono, both = result.reshape(len(PULSE_WIDTHS), keep.sum(), 2).transpose(2, 0, 1)     # (pulse width, fiber)
        ratio = both / mono

        def weiss(thresholds):
            """Chronaxie [us] of each fiber: charge = rheobase * (pulse width + chronaxie)."""
            pw = np.array(PULSE_WIDTHS)
            slope, intercept = np.polyfit(pw, thresholds * pw[:, None], 1)
            return 1e3 * intercept / slope

        part = dict(
            posture_mm=PW_POSTURE, fibers=int(keep.sum()), pulse_widths_ms=list(PULSE_WIDTHS),
            biphasic_over_cathodic=[dict(pulse_width_ms=pw, **stats(r)) for pw, r in zip(PULSE_WIDTHS, ratio)],
            by_diameter=[dict(d_um=d, ratio=[float(np.median(r[d_um[keep] == d])) for r in ratio])
                         for d in DIAMETERS],
            single_fiber_chronaxie_us=dict(cathodic=stats(weiss(mono)), biphasic=stats(weiss(both))),
        )
        out = json.loads(OUT.read_text()) if OUT.exists() else {}
        out["against_pulse_width"] = part
        OUT.write_text(json.dumps(out, indent=2))
        print(json.dumps(part, indent=1))
        return

    tasks = []
    for dcsf in POSTURES:
        phi = population.stimulus(field, d_um, offset, site, dcsf, contacts, MODEL)
        tasks += [(d, o, p, PW_MS, MODEL) for d, o, p in zip(d_um, offset, phi)]
    with mp.get_context("spawn").Pool(args.workers, initializer=_init) as pool:
        result = np.array(pool.map(_task, tasks, chunksize=4))
    mono, both = result.reshape(len(POSTURES), len(d_um), 2).transpose(2, 0, 1)      # (posture, fiber)

    ratio = both / mono                                   # biphasic / cathodic-only threshold
    between = ratio[0] / ratio[1]                         # the same fiber, thin CSF against thick
    # the fibers that set the ECAP threshold and the low end of the growth curve: the most excitable fifth
    low = [np.flatnonzero(m <= np.quantile(m, 0.2)) for m in mono]
    previous = json.loads(OUT.read_text()) if OUT.exists() else {}
    out = dict(
        model=MODEL, pulse_width_ms=PW_MS, gap_ms=GAP_MS, fibers=len(d_um), diameters_um=list(DIAMETERS),
        postures_mm=list(POSTURES),
        biphasic_over_cathodic={f"{p} mm": stats(r) for p, r in zip(POSTURES, ratio)},
        biphasic_over_cathodic_most_excitable_fifth={f"{p} mm": stats(r[i]) for p, r, i in zip(POSTURES, ratio, low)},
        thin_over_thick_of_that_ratio=stats(between),
        threshold_drop_pct=dict(
            cathodic=float(100 * (1 - np.median(mono[0] / mono[1]))),
            biphasic=float(100 * (1 - np.median(both[0] / both[1])))),
        by_diameter=[dict(d_um=d, **{f"{p} mm": float(np.median(r[d_um == d])) for p, r in zip(POSTURES, ratio)})
                     for d in DIAMETERS],
        # how well one factor per diameter stands for every site and posture: each fiber's ratio
        # against the median of its diameter over both postures [%]
        spread_around_diameter_median_pct=stats(100 * np.abs(np.concatenate(
            [ratio[:, d_um == d].ravel() / np.median(ratio[:, d_um == d]) - 1 for d in DIAMETERS]))),
    )
    if "against_pulse_width" in previous:
        out["against_pulse_width"] = previous["against_pulse_width"]
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("by_diameter", "against_pulse_width")}, indent=1))
    for row in out["by_diameter"]:
        print("  ", row)


if __name__ == "__main__":
    main()
