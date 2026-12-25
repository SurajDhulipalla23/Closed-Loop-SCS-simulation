"""The model behind the MCP tools, as plain functions returning JSON-ready dicts.

Nothing here depends on the MCP SDK, so the functions can be tested and used
directly. ECAP functions use the fast simulator built on the finite-element
fields (numpy and scipy only); fiber_thresholds uses the neural surrogate
retrained on those fields (PyTorch, imported on first use).

Posture is the dorsal CSF thickness: how much fluid lies between the dura
under the lead and the cord. Less fluid means a closer cord.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from control import plant_fem, simulate as loop
from control.plant import PW_MS, EcapPlant
from validation import compare_posture

ROOT = Path(__file__).resolve().parent.parent

MAX_CURRENT_MA = 60.0            # largest stimulus current any tool accepts
MAX_SWEEP_POINTS = 2000
MAX_THRESHOLD_CASES = 500
SCAN_STEP_MA = 0.05
FIBERS_REPRESENTED = 30000       # the simulated fibers stand for this many
PERCEPTION_RECRUITED = 0.10      # "perception" in the model: 10% of fibers recruited (Brucker-Hahn et al. 2023)
CONTROLLERS = ("proportional_step", "fixed_step", "ecap_thresholds", "fixed_current")
DEFAULT_GAIN = {"proportional_step": loop.DEFAULT_GAIN, "fixed_step": 0.15}   # fixed_step: best in control/results/fem
# tool name -> name in fem.surrogate.CONFIGURATIONS
CONFIGURATIONS = {"monopolar": "monopolar", "bipolar": "bipolar, adjacent contact",
                  "bipolar_wide": "bipolar, one contact skipped", "guarded_cathode": "guarded cathode"}

CAVEAT = ("Research simulation only: not a medical device and not for programming a real stimulator. "
          "Against published patient recordings and a published model, this model matches how much the ECAP "
          "threshold falls when the cord moves closer, but its thresholds are about 2-3 times too high, its "
          "ECAPs several times too large, its ECAP growth rate rises too much as the cord approaches, and its "
          "fibers respond too quickly to pulse width. The tissue conductivities were not checked against "
          "their sources.")


class ModelInputError(ValueError):
    """A tool argument is outside what the model supports."""


@lru_cache(maxsize=1)
def plant():
    return EcapPlant(plant_fem.DATA_PATH)


@lru_cache(maxsize=1)
def ensemble():
    try:
        from fem import surrogate as fem_surrogate
        from surrogate import train
    except ImportError as error:      # PyTorch not installed
        raise ModelInputError(f"fiber_thresholds needs PyTorch and scikit-learn: {error}") from error
    return train.load_ensemble(fem_surrogate.MODEL_PATH)


def baseline_csf():
    return plant().baseline


def perception_current(csf_mm=None):
    """Current [mA] that recruits 10% of the fibers: the model's stand-in for
    the perception threshold."""
    p = plant()
    csf_mm = p.baseline if csf_mm is None else csf_mm
    return float(np.quantile(p.thresholds(csf_mm), PERCEPTION_RECRUITED, method="higher"))


def default_programmed_ma():
    return round(loop.FEM_PROGRAMMED_FACTOR * perception_current(), 2)


# --- argument checks ----------------------------------------------------------

def _csf(value, name="csf_thickness_mm"):
    low, high = plant().posture_range
    if not low <= value <= high:
        raise ModelInputError(f"{name} must be between {low} and {high} mm, got {value}")
    return float(value)


def _current(value, name="current_ma"):
    if not 0 <= value <= MAX_CURRENT_MA:
        raise ModelInputError(f"{name} must be between 0 and {MAX_CURRENT_MA} mA, got {value}")
    return float(value)


def _point(current_ma, csf_mm):
    ecap, fraction = plant().ecap(current_ma, csf_mm)
    return dict(current_ma=round(float(current_ma), 4), ecap_uv=round(ecap, 2),
                recruited_pct=round(100 * fraction, 2))


# --- tools ----------------------------------------------------------------------

def model_info():
    """What the model is, the ranges it supports, and how far to trust it."""
    p = plant()
    low, high = p.posture_range
    metrics = json.loads((ROOT / "control" / "results" / "fem" / "metrics.json").read_text())
    comparison = json.loads((ROOT / "validation" / "results" / "comparison.json").read_text())
    surrogate = json.loads((ROOT / "fem" / "results" / "surrogate.json").read_text())["sets"]
    fem, patients = comparison["finite_element"], comparison["patients"]
    error = lambda name: round(surrogate[name]["both_field_types"]["median_pct"], 2)
    return dict(
        summary="Computational model of ECAP-controlled spinal cord stimulation: myelinated dorsal column "
                "fibers (Sweeney node model, simulated in NEURON) in a finite-element model of the spinal "
                "canal (cord, cerebrospinal fluid, dura, epidural tissue, bone) with an epidural lead. "
                "Stimulation and ECAP recording both go through the layered tissue.",
        caveat=CAVEAT,
        posture="Posture is the dorsal CSF thickness in mm: the fluid between the dura under the lead and the "
                "cord. Less fluid means a closer cord, as when lying on the back. The published model this is "
                "compared with uses 3.2 mm as its reference, 2.0 mm for supine and 4.4 mm as its thickest.",
        ecap_tools=dict(
            pulse=f"cathodic monophasic rectangular, {PW_MS} ms, one 3 mm contact with a distant return",
            recording="tripolar: a contact 35 mm along the lead against the mean of its two neighbours",
            current_ma=[0, MAX_CURRENT_MA],
            csf_thickness_mm=[low, high],
            baseline_csf_thickness_mm=p.baseline,
            perception_current_ma_at_baseline=round(perception_current(), 2),
            perception_definition="the current that recruits 10% of the fibers; discomfort is taken as 1.4 "
                                  "times that (Brucker-Hahn et al. 2023)",
            fibers_simulated=p.n_fibers, fibers_represented=FIBERS_REPRESENTED,
            fiber_diameter_um=[round(float(p.diameters.min()), 1), round(float(p.diameters.max()), 1)],
            ecap_measure="N1-P2 amplitude in microvolts",
        ),
        closed_loop_controllers=dict(
            proportional_step="holds a target ECAP; each pulse changes the current by a percentage "
                              "proportional to the error",
            fixed_step="holds a target ECAP; each pulse changes the current by an amount in mA proportional "
                       "to the error",
            ecap_thresholds="Inceptiv-style: lowers the current while the ECAP is above an upper threshold, "
                            "raises it while the ECAP is below a lower one, otherwise holds. The step sizes "
                            "are assumptions: the published descriptions do not give them.",
            fixed_current="no feedback",
        ),
        fiber_threshold_tool=dict(
            trained_range=dict(configuration=["monopolar", "bipolar", "bipolar_wide"], diameter_um=[6, 12],
                               csf_thickness_mm=[low, high], pulse_width_ms=[0.05, 0.5]),
            median_error_vs_neuron_pct=dict(held_out=error("fem_test"), guarded_cathode=error("fem_guarded"),
                                            diameter_12_to_16_um=error("fem_diameter")),
            note="Outside the trained range the tool still answers and flags the result.",
        ),
        accuracy=dict(
            simulator_vs_full_model=[dict(csf_thickness_mm=r["distance_mm"], current_ma=r["current_ma"],
                                          ecap_error_pct=round(r["ecap_error_pct"], 1))
                                     for r in metrics["plant_validation"]],
            vs_published_model_and_patients=dict(
                source="Brucker-Hahn et al., J Neural Eng 2023, doi:10.1088/1741-2552/aceca4",
                csf_4p4_to_2p0_mm=dict(
                    ecap_threshold_lower_pct=dict(
                        model=round(fem["pairs"]["4.4 to 2.0 mm"]["ecap_threshold_lower_pct"], 1),
                        published_model=round(fem["pairs"]["4.4 to 2.0 mm"]["published_ecap_threshold_lower_pct"], 1),
                        patients_seated_to_supine=patients["mixed_model"]["ecap_threshold_lower_pct"]["estimate"]),
                    growth_rate_higher_pct=dict(
                        model=round(fem["pairs"]["4.4 to 2.0 mm"]["growth_rate_higher_pct"], 1),
                        published_model=round(fem["pairs"]["4.4 to 2.0 mm"]["published_growth_rate_higher_pct"], 1),
                        patients_seated_to_supine=patients["mixed_model"]["growth_rate_higher_pct"]["estimate"])),
                ecap_threshold_ma=dict(
                    model={k: round(v["ecap_threshold_ma"], 1) for k, v in fem["postures"].items()},
                    patient_medians={k: v["ecap_threshold_ma"] for k, v in patients["medians"].items()}),
                growth_rate_uv_per_ma=dict(
                    model={k: round(v["growth_rate_uv_per_ma"], 1) for k, v in fem["postures"].items()},
                    patient_medians={k: v["growth_rate_uv_per_ma"] for k, v in patients["medians"].items()}),
                chronaxie_us=dict(model=round(fem["strength_duration"]["chronaxie_us"]),
                                  patients_median=comparison["strength_duration"]["patients"]["chronaxie_us"]["median"]),
            ),
        ),
    )


def simulate_ecap(current_ma, csf_thickness_mm=None, include_waveform=False):
    """One stimulus pulse: ECAP amplitude and the share of fibers recruited."""
    csf = _csf(baseline_csf() if csf_thickness_mm is None else csf_thickness_mm)
    current_ma = _current(current_ma)
    result = dict(_point(current_ma, csf), csf_thickness_mm=csf)
    result["fibers_recruited_of_30000"] = int(round(result["recruited_pct"] / 100 * FIBERS_REPRESENTED))
    if include_waveform:
        p = plant()
        wave, _ = p.waveform(current_ma, csf)
        step = max(1, len(wave) // 120)
        result["waveform"] = dict(time_ms=[round(float(t), 3) for t in p.t[::step]],
                                  potential_uv=[round(float(v), 2) for v in wave[::step]])
    return result


def sweep(csf_thicknesses_mm, current_start_ma=0.0, current_stop_ma=25.0, current_step_ma=0.5):
    """ECAP growth curves: a current sweep at each dorsal CSF thickness."""
    if not csf_thicknesses_mm:
        raise ModelInputError("csf_thicknesses_mm needs at least one value")
    start, stop = _current(current_start_ma, "current_start_ma"), _current(current_stop_ma, "current_stop_ma")
    if current_step_ma <= 0 or stop <= start:
        raise ModelInputError("need current_stop_ma > current_start_ma and current_step_ma > 0")
    currents = np.arange(start, stop + current_step_ma / 2, current_step_ma)
    if len(currents) * len(csf_thicknesses_mm) > MAX_SWEEP_POINTS:
        raise ModelInputError(f"sweep has {len(currents) * len(csf_thicknesses_mm)} points; the limit is "
                              f"{MAX_SWEEP_POINTS}. Use a larger step or fewer thicknesses.")
    curves = []
    for csf in map(_csf, csf_thicknesses_mm):
        features = compare_posture.features(plant(), csf)
        curves.append(dict(
            csf_thickness_mm=csf,
            ecap_threshold_ma=round(features["ecap_threshold_ma"], 3),
            growth_rate_uv_per_ma=round(features["growth_rate_uv_per_ma"], 1),
            perception_current_ma=round(perception_current(csf), 2),
            points=[_point(i, csf) for i in currents],
        ))
    return dict(
        curves=curves,
        definitions="ecap_threshold_ma and growth_rate_uv_per_ma come from a hinge fit to the growth curve up to "
                    "1.4 times perception_current_ma (the current that recruits 10% of fibers), independent of "
                    "the swept range.",
        caveat=CAVEAT,
    )


def _current_for(target, kind, csf_mm, max_current_ma):
    """Smallest current reaching the target at this posture, or None."""
    p = plant()
    if kind == "recruited_pct":
        thresholds = np.sort(p.thresholds(csf_mm))
        needed = int(np.ceil(target / 100 * p.n_fibers - 1e-9))
        if needed <= 0:
            return 0.0
        current = float(thresholds[needed - 1])
        return current if current <= max_current_ma else None
    for current in np.arange(SCAN_STEP_MA, max_current_ma + SCAN_STEP_MA / 2, SCAN_STEP_MA):
        if p.ecap(current, csf_mm)[0] >= target:      # the curve has small dips: scan, do not bisect
            return float(current)
    return None


def propose_settings(target, target_type="ecap_uv", csf_thicknesses_mm=None, max_current_ma=40.0,
                     csf_tolerance_mm=0.5):
    """The stimulus current that produces a target response at each posture,
    and what that fixed current would do if the cord moved."""
    if target_type not in ("ecap_uv", "recruited_pct"):
        raise ModelInputError('target_type must be "ecap_uv" or "recruited_pct"')
    if target <= 0 or (target_type == "recruited_pct" and target > 100):
        raise ModelInputError("target must be positive, and at most 100 for recruited_pct")
    max_current_ma = _current(max_current_ma, "max_current_ma")
    if not 0 <= csf_tolerance_mm <= 1.5:
        raise ModelInputError("csf_tolerance_mm must be between 0 and 1.5 mm")
    if csf_thicknesses_mm is None:
        csf_thicknesses_mm = [baseline_csf()]
    if not len(csf_thicknesses_mm):
        raise ModelInputError("csf_thicknesses_mm needs at least one value")

    low, high = plant().posture_range
    proposals = []
    for csf in map(_csf, csf_thicknesses_mm):
        current = _current_for(target, target_type, csf, max_current_ma)
        if current is None:
            ceiling = _point(max_current_ma, csf)
            proposals.append(dict(csf_thickness_mm=csf, feasible=False,
                                  reason=f"target not reached at or below {max_current_ma} mA",
                                  at_max_current=ceiling))
            continue
        here = _point(current, csf)
        slope = loop.growth_slope(plant(), current, csf, half_width=max(0.1, 0.1 * current))
        closer = _point(current, max(low, csf - csf_tolerance_mm))
        farther = _point(current, min(high, csf + csf_tolerance_mm))
        proposals.append(dict(
            csf_thickness_mm=csf, feasible=True, **here,
            multiple_of_perception_current=round(current / perception_current(csf), 2),
            local_growth_uv_per_ma=round(slope, 1),
            if_cord_moves_with_current_fixed=dict(
                closer=dict(csf_thickness_mm=round(max(low, csf - csf_tolerance_mm), 2),
                            ecap_uv=closer["ecap_uv"], recruited_pct=closer["recruited_pct"]),
                farther=dict(csf_thickness_mm=round(min(high, csf + csf_tolerance_mm), 2),
                             ecap_uv=farther["ecap_uv"], recruited_pct=farther["recruited_pct"]),
            ),
        ))
    return dict(target=target, target_type=target_type, max_current_ma=max_current_ma,
                proposals=proposals,
                note="Each proposal is the smallest current that reaches the target at that posture. "
                     "The same ECAP does not mean the same recruitment in different postures.",
                caveat=CAVEAT)


def _csf_profile(profile, t):
    if profile is None:
        return loop.csf_scenario(t, baseline_csf())
    points = np.asarray(profile, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ModelInputError("csf_profile needs at least two [time_s, csf_thickness_mm] pairs")
    if np.any(np.diff(points[:, 0]) <= 0):
        raise ModelInputError("csf_profile times must increase")
    for csf in points[:, 1]:
        _csf(csf, "csf_profile thickness")
    return np.interp(t, points[:, 0], points[:, 1])


def run_closed_loop(controller="proportional_step", target_ecap_uv=None, gain=None,
                    programmed_ma=None, noise_uv=loop.NOISE_UV, duration_s=loop.DURATION_S,
                    csf_profile=None, seed=0, upper_ecap_uv=None, lower_ecap_uv=None,
                    decrease_pct=loop.DOWN_PCT, increase_pct=loop.UP_PCT, may_exceed_programmed=False):
    """Stimulate through a changing posture and score how well the ECAP is
    held at its target."""
    if controller not in CONTROLLERS:
        raise ModelInputError(f"controller must be one of {CONTROLLERS}")
    programmed_ma = _current(default_programmed_ma() if programmed_ma is None else programmed_ma, "programmed_ma")
    gain = DEFAULT_GAIN.get(controller, loop.DEFAULT_GAIN) if gain is None else gain
    if not (0 < gain <= 2 and 0 <= noise_uv <= 100 and 1 <= duration_s <= 120):
        raise ModelInputError("need 0 < gain <= 2, 0 <= noise_uv <= 100 and 1 <= duration_s <= 120")
    if not (0 < decrease_pct <= 50 and 0 < increase_pct <= 50):
        raise ModelInputError("decrease_pct and increase_pct must be above 0 and at most 50")
    if csf_profile is not None:
        duration_s = min(duration_s, float(csf_profile[-1][0]))

    p = plant()
    t = np.arange(0.0, duration_s, 1.0 / loop.RATE_HZ)
    csf = _csf_profile(csf_profile, t)
    start = float(csf[0])
    max_ma = min(MAX_CURRENT_MA, loop.FEM_MAX_FACTOR * programmed_ma)
    at_programmed = p.ecap(programmed_ma, start)[0]
    target = float(target_ecap_uv) if target_ecap_uv else at_programmed
    thresholds = None
    if controller == "ecap_thresholds":
        upper = float(upper_ecap_uv) if upper_ecap_uv is not None else 1.1 * target
        lower = float(lower_ecap_uv) if lower_ecap_uv is not None else 0.9 * target
        if upper <= 0 or not 0 <= lower <= upper:
            raise ModelInputError("need upper_ecap_uv > 0 and 0 <= lower_ecap_uv <= upper_ecap_uv; give "
                                  "upper_ecap_uv when programmed_ma produces no ECAP")
        thresholds = dict(upper_ecap_uv=round(upper, 1), lower_ecap_uv=round(lower, 1),
                          decrease_pct_per_pulse=decrease_pct, increase_pct_per_pulse=increase_pct,
                          may_exceed_programmed=bool(may_exceed_programmed))
    no_ecap_at_rest = controller == "ecap_thresholds" and target <= 0
    if target <= 0 and not no_ecap_at_rest:
        raise ModelInputError("the target ECAP is zero: raise programmed_ma or give target_ecap_uv")

    made = None
    if controller == "fixed_current":
        made = loop.FixedCurrent(programmed_ma)
    elif controller == "ecap_thresholds":
        made = loop.ThresholdController(upper, lower, programmed_ma, decrease_pct, increase_pct,
                                        ceiling_ma=max_ma if may_exceed_programmed else None)
    else:
        slope = loop.growth_slope(p, programmed_ma, start, half_width=max(0.5, 0.1 * programmed_ma))
        if slope <= 0:
            raise ModelInputError("the ECAP does not grow with current at programmed_ma; choose a current on "
                                  "the rising part of the growth curve")
        made = (loop.FixedStepController(target, slope, gain, programmed_ma, max_ma)
                if controller == "fixed_step" else
                loop.ProportionalStepController(target, slope * programmed_ma, gain, programmed_ma, max_ma))
    trace = loop.run(p, made, csf, noise_uv=noise_uv, seed=seed)
    metrics = {k: round(v, 2) for k, v in loop.summarize(trace, upper if no_ecap_at_rest else target).items()}
    if no_ecap_at_rest:               # nothing to hold at rest, so nothing to score against a target
        for key in ("rms_error_pct", "in_window_pct", "overstimulated_pct", "understimulated_pct"):
            del metrics[key]
    metrics["at_programmed_current_pct"] = round(float(100 * np.mean(np.isclose(trace["current"], programmed_ma))), 2)
    if thresholds:
        metrics["above_upper_threshold_pct"] = round(float(100 * np.mean(trace["ecap"] > upper)), 2)
    step = max(1, len(t) // 150)
    return dict(
        controller=controller, gain=gain if controller in ("proportional_step", "fixed_step") else None,
        thresholds=thresholds, target_ecap_uv=None if no_ecap_at_rest else round(target, 1),
        programmed_ma=programmed_ma,
        programmed_as_multiple_of_perception=round(programmed_ma / perception_current(start), 2),
        max_current_ma=round(max_ma, 2), pulses=len(t), rate_hz=loop.RATE_HZ,
        scenario="built-in: lie down, get up, cough, walk" if csf_profile is None else "custom profile",
        metrics=metrics,
        definitions=dict(in_window_pct=f"pulses within +/-{100 * loop.WINDOW:.0f}% of target",
                         overstimulated_pct=f"pulses above {100 * loop.OVER:.0f}% of target",
                         understimulated_pct=f"pulses below {100 * loop.UNDER:.0f}% of target",
                         above_upper_threshold_pct="ecap_thresholds only: pulses with the ECAP above the upper "
                                                   "threshold",
                         note="The target-based metrics are left out when the programmed current produces no "
                              "ECAP at rest."),
        trace=dict(time_s=[round(float(x), 2) for x in t[::step]],
                   csf_thickness_mm=[round(float(x), 3) for x in csf[::step]],
                   current_ma=[round(float(x), 3) for x in trace["current"][::step]],
                   ecap_uv=[round(float(x), 1) for x in trace["ecap"][::step]],
                   recruited_pct=[round(float(100 * x), 1) for x in trace["recruited"][::step]]),
        caveat=CAVEAT,
    )


def fiber_thresholds(diameters_um=(9.0,), csf_thicknesses_mm=None, pulse_widths_ms=(0.1,),
                     configuration="monopolar", depth_mm=0.2, lateral_mm=0.2, anodic=False):
    """Activation threshold of single fibers from the neural surrogate, for
    every combination of diameter, dorsal CSF thickness and pulse width."""
    from fem import fields as fem_fields, population, surrogate as fem_surrogate
    from surrogate import fields as windows
    if configuration not in CONFIGURATIONS:
        raise ModelInputError(f"configuration must be one of {tuple(CONFIGURATIONS)}")
    if csf_thicknesses_mm is None:
        csf_thicknesses_mm = [baseline_csf()]
    cases = [(d, csf, pw) for d in diameters_um for csf in csf_thicknesses_mm for pw in pulse_widths_ms]
    if not cases:
        raise ModelInputError("give at least one diameter, CSF thickness and pulse width")
    if len(cases) > MAX_THRESHOLD_CASES:
        raise ModelInputError(f"{len(cases)} combinations requested; the limit is {MAX_THRESHOLD_CASES}")
    for d, csf, pw in cases:
        _csf(csf)
        if not (2 <= d <= 20 and 0.01 <= pw <= 2):
            raise ModelInputError("supported inputs: diameter 2-20 um, pulse width 0.01-2 ms")
    field = fem_fields.load()
    if not (0 <= depth_mm <= 2.0 and 0 <= lateral_mm <= 1.2):
        raise ModelInputError("the modelled fibers lie 0.2-1.8 mm below the cord surface and 0.2-1.0 mm from "
                              "the midline: need 0 <= depth_mm <= 2 and 0 <= lateral_mm <= 1.2")
    site = int(np.argmin((field.site_depth - depth_mm) ** 2 + (field.site_x - lateral_mm) ** 2))

    contacts = fem_surrogate.CONFIGURATIONS[CONFIGURATIONS[configuration]]
    sign = -1.0 if (anodic and configuration == "monopolar") else 1.0     # stimulus() is cathodic
    phi = sign * np.concatenate([population.stimulus(field, [d], [0.0], [site], csf, contacts)
                                 for d, csf, _ in cases])
    shape, scale = windows.normalize(windows.drive(phi))
    log_threshold, log_std = ensemble().predict(
        dict(shape=shape, scale=scale, log_pw=np.log10([pw for _, _, pw in cases])))

    trained = fem_surrogate.SPLITS["id"]
    rows = []
    for (d, csf, pw), log_thr, std in zip(cases, log_threshold, log_std):
        outside = [name for name, ok in (
            ("configuration", CONFIGURATIONS[configuration] in trained["families"]),
            ("diameter", trained["d_um"][0] <= d <= trained["d_um"][1]),
            ("pulse width", windows.PW_MS[0] <= pw <= windows.PW_MS[1])) if not ok]
        rows.append(dict(diameter_um=d, csf_thickness_mm=csf, pulse_width_ms=pw,
                         threshold_ma=float(f"{10 ** log_thr:.4g}"),
                         ensemble_spread_pct=round(float(100 * (10 ** std - 1)), 2),
                         outside_trained_range=outside))
    return dict(configuration=configuration,
                fiber_site=dict(depth_below_cord_surface_mm=round(float(field.site_depth[site]), 2),
                                from_midline_mm=round(float(field.site_x[site]), 2),
                                from_lead_axis_mm={str(csf): round(float(field.distance(site, csf)), 2)
                                                   for csf in sorted(set(csf for _, csf, _ in cases))}),
                polarity="anodic" if sign < 0 else "cathodic", thresholds=rows,
                note="ensemble_spread_pct is the disagreement between the five networks, not a calibrated error. "
                     "Median error against NEURON on finite-element fields was 0.12% inside the trained range, "
                     "0.35% for the guarded cathode and 0.13% for diameters of 12-16 um.",
                caveat=CAVEAT)
