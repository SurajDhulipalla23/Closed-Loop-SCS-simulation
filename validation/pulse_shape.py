"""Does a biphasic pulse change the effect of posture?

    python -m validation.pulse_shape [--workers 8]                      # NEURON, about ten minutes
    python -m validation.pulse_shape --part pulse_width                 # the same against pulse width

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

    class Biphasic(simulate.ThresholdFiber):
        def _pulse(self, phi_mv, pw_ms, dt, done):
            h = self.h
            h.dt = self.model.dt if dt is None else dt
            h.finitialize(self.v_rest)
            self._apply(phi_mv)
            h.continuerun(pw_ms)
            self._apply(np.zeros_like(phi_mv))
            h.continuerun(pw_ms + GAP_MS)
            self._apply(-phi_mv)
            h.continuerun(2 * pw_ms + GAP_MS)
            self._apply(np.zeros_like(phi_mv))
            end = 2 * pw_ms + GAP_MS + simulate.T_AFTER
            while h.t < end - h.dt / 2:
                h.continuerun(min(h.t + simulate.CHECK_EVERY, end))
                if done():
                    return True
            return False

    return Biphasic(d_um, offset, model)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--part", choices=("posture", "pulse_width"), default="posture")
    parser.add_argument("--model", choices=("mrg", "sweeney"), default="mrg")
    args = parser.parse_args()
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
