"""The model behind the MCP tools, as plain functions returning JSON-ready dicts.

Nothing here depends on the MCP SDK, so the functions can be tested and used
directly. ECAP functions use the fast simulator calibrated to patient
recordings (control/calibrated.py; numpy and scipy only): sensory MRG fibers
in the finite-element fields, the patients' electrodes and pulse.
fiber_thresholds uses the neural surrogates for the MRG fiber and its sensory
variant (PyTorch, imported on first use).

Posture is the dorsal CSF thickness: how much fluid lies between the dura
under the lead and the cord. Less fluid means a closer cord.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from control import calibrated, simulate as loop
from validation import calibrate

ROOT = Path(__file__).resolve().parent.parent

MAX_CURRENT_MA = 60.0            # largest stimulus current any tool accepts
MAX_SWEEP_POINTS = 2000
MAX_THRESHOLD_CASES = 500
SCAN_STEP_MA = 0.05
FIXED_STEP_GAIN = 0.3                                # best fixed-step gain on the calibrated simulator (control/results/calibrated)
DISCOMFORT_UV = calibrated.DISCOMFORT_UV   # patients' median ECAP at discomfort (Brucker-Hahn et al. 2023)
CURVE_POINTS = 300
CONTROLLERS = ("proportional_step", "fixed_step", "ecap_thresholds", "fixed_current")
DEFAULT_GAIN = {"proportional_step": loop.DEFAULT_GAIN, "fixed_step": FIXED_STEP_GAIN}
# tool name -> name in fem.surrogate.CONFIGURATIONS
CONFIGURATIONS = {"monopolar": "monopolar", "bipolar": "bipolar, adjacent contact",
                  "bipolar_wide": "bipolar, one contact skipped", "guarded_cathode": "guarded cathode"}

CAVEAT = ("Research simulation only: not a medical device and not for programming a real stimulator. "
          "The model was calibrated to four published summary statistics from twelve patients of one study "
          "(median ECAP threshold and growth rate when seated, and how each changes on lying down); it stands "
          "for a median patient, not any individual. Its response to pulse width was not fitted and is too "
          "slow (see model_info). The fiber count and diameter mix come from two secondary readings of one "
          "histological study. The tissue conductivities were not checked against their sources.")


class ModelInputError(ValueError):
    """A tool argument is outside what the model supports."""


@lru_cache(maxsize=1)
def plant():
    return calibrated.load()


FIBER_MODELS = {"mrg": "MRG", "mrg_sensory": "MRG, sensory variant (Gaines et al. 2018)"}
PULSES = ("biphasic", "single_phase")


@lru_cache(maxsize=2)
def ensemble(fiber_model):
    """(the fiber's threshold network, the value of its pulse-shape input for a biphasic pulse)."""
    try:
        import fiber_models
        from surrogate import train
    except ImportError as error:      # PyTorch not installed
        raise ModelInputError(f"fiber_thresholds needs PyTorch and scikit-learn: {error}") from error
    path, flag = fiber_models.get(fiber_model).biphasic_surrogate()
    return train.load_ensemble(path), flag


def baseline_csf():
    return plant().baseline


@lru_cache(maxsize=64)
def growth_features(csf_mm):
    """The growth curve read as the clinic reads it, from zero up to the
    current where the ECAP reaches the patients' median ECAP at discomfort:
    ECAP threshold [mA], growth rate [uV/mA], that current [mA], and the
    share of fibers firing there [%]. None where the ECAP never gets there."""
    p = plant()
    top = p.current_for(DISCOMFORT_UV, csf_mm, hi=MAX_CURRENT_MA)
    if p.ecap(top, csf_mm)[0] < DISCOMFORT_UV:
        return None
    current = 1.05 * top * np.arange(1, CURVE_POINTS + 1) / CURVE_POINTS
    ecap, fraction = np.array([p.ecap(i, csf_mm) for i in current]).T
    threshold, growth, recruited = calibrate.read_curve(current, ecap, fraction, DISCOMFORT_UV)
    return dict(ecap_threshold_ma=float(threshold), growth_rate_uv_per_ma=float(growth),
                discomfort_current_ma=float(top), recruited_at_discomfort_pct=float(100 * recruited))


def discomfort_current(csf_mm=None):
    """Current [mA] whose ECAP is the patients' median ECAP at discomfort."""
    p = plant()
    return p.current_for(DISCOMFORT_UV, p.baseline if csf_mm is None else csf_mm, hi=MAX_CURRENT_MA)


def default_programmed_ma():
    return round(calibrated.operating_point(plant(), loop.CALIBRATED_TARGET_FRACTION)[0], 2)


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
                recruited_pct=round(100 * fraction, 3))        # well under 1% below the discomfort level


# --- tools ----------------------------------------------------------------------

def model_info():
    """What the model is, the ranges it supports, and how far to trust it."""
    p = plant()
    low, high = p.posture_range
    metrics = json.loads((ROOT / "control" / "results" / "calibrated" / "metrics.json").read_text())
    from mrg import surrogate as mrg_surrogate
    from validation import population, pulse_shape
    model = calibrated.MODEL
    results = ROOT / "validation" / "results"
    fitted = json.loads((results / f"calibration_{model}.json").read_text())["with_anatomy"]
    others = {name: json.loads((results / f"calibration_{name}.json").read_text())["with_anatomy"]["predictions"]
              for name in ("mrg", "sweeney") if name != model}
    errors = {name: json.loads(path.read_text())["sets"] for name, path in mrg_surrogate.POPULATION_RESULTS_PATHS.items()}
    error = lambda name, fiber: round(errors[fiber][name]["with_population_cases"]["median_pct"], 2)
    pulse_width = json.loads(pulse_shape.check_path(model).read_text())
    check = json.loads(population.reference_path(model, "clinical").read_text())
    from control.plant import EcapPlant
    equal_numbers = EcapPlant(calibrated.BASE_PATH)             # the simulator before the calibration is applied
    seated, lying = growth_features(p.baseline), growth_features(p.lying)
    interval = lambda row: [round(v, 2) for v in row["interval90"]]
    change = lambda key: 100 * (lying[key] / seated[key] - 1)
    simulated = dict(ecap_threshold_seated_ma=seated["ecap_threshold_ma"],
                     growth_rate_seated_uv_per_ma=seated["growth_rate_uv_per_ma"],
                     ecap_threshold_change=change("ecap_threshold_ma"), growth_rate_change=change("growth_rate_uv_per_ma"))
    as_ratio = lambda name, value: 1 + value / 100 if name.endswith("change") else value
    target = calibrate.targets(json.loads(calibrate.REFERENCE.read_text()))
    off = lambda name: (np.log(as_ratio(name, simulated[name])) - target[name][0]) / target[name][1]
    return dict(
        summary="Computational model of ECAP-controlled spinal cord stimulation, calibrated to published "
                "patient recordings: myelinated dorsal column fibers (the sensory variant of the MRG "
                "double-cable model, Gaines et al. 2018, simulated in NEURON) across the dorsal half of the cord, in a finite-element model of the spinal canal "
                "(cord, cerebrospinal fluid, dura, epidural tissue, bone) with an epidural lead. Stimulation "
                "and ECAP recording both go through the layered tissue.",
        caveat=CAVEAT,
        posture="Posture is the dorsal CSF thickness in mm: the fluid between the dura under the lead and the "
                "cord. Less fluid means a closer cord, as when lying on the back. The baseline is the "
                "calibrated seated posture; lying_csf_thickness_mm is the calibrated supine one.",
        ecap_tools=dict(
            pulse=f"biphasic, cathodic phase first, {1e3 * p.pulse_width:.0f} us per phase, guarded cathode "
                  "(one contact against its two neighbours)",
            recording="bipolar, two contacts 35 and 42 mm along the lead",
            current_ma=[0, MAX_CURRENT_MA],
            csf_thickness_mm=[low, high],
            baseline_csf_thickness_mm=p.baseline, lying_csf_thickness_mm=p.lying,
            at_baseline=dict(ecap_threshold_ma=round(seated["ecap_threshold_ma"], 2),
                             growth_rate_uv_per_ma=round(seated["growth_rate_uv_per_ma"], 1),
                             discomfort_current_ma=round(seated["discomfort_current_ma"], 2),
                             default_programmed_ma=default_programmed_ma()),
            discomfort_definition=f"the current where the ECAP reaches {DISCOMFORT_UV} uV, the patients' median "
                                  "ECAP at discomfort (Brucker-Hahn et al. 2023)",
            fibers_simulated=p.n_fibers, fibers_represented=int(round(p.fibers)),
            fiber_diameter_um=[round(float(p.diameters.min()), 1), round(float(p.diameters.max()), 1)],
            fiber_numbers=f"fall by a factor e every {1 / p.steepness:.2f} um of diameter (histology)",
            recruited_pct="share of the represented fibers firing, counted with their numbers",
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
            measurement_noise_uv=f"{loop.CALIBRATED_NOISE_UV} per pulse by default: an assumption",
        ),
        fiber_threshold_tool=dict(
            fiber_models={name: label + (" (the ECAP tools' fiber; default)" if name == model else "")
                          for name, label in FIBER_MODELS.items()},
            pulse="biphasic by default, as the ECAP tools use; single_phase with fiber_model='mrg'",
            trained_range=dict(configuration=list(CONFIGURATIONS), diameter_um=[5.7, 16],
                               csf_thickness_mm=[low, high], pulse_width_ms=[0.05, 0.5],
                               guarded_cathode="biphasic pulse, 0.08 to 0.32 ms, fibers of 6 to 15.9 um"),
            median_error_vs_neuron_pct={
                name: dict(held_out=error("test", name), unseen_fiber_sites=error("unseen_sites", name),
                           guarded_cathode_fibers_never_trained_on=error("population", name))
                for name in FIBER_MODELS},
            note="Outside the trained range the tool still answers and flags the result.",
        ),
        accuracy=dict(
            source="Brucker-Hahn et al., J Neural Eng 2023, doi:10.1088/1741-2552/aceca4",
            fitted_to_patients={name: dict(patients=round(row["patients"], 2), model=round(simulated[name], 2),
                                           standard_errors_off=round(float(off(name)), 2))
                                for name, row in fitted["fit"].items()},
            predicted_not_fitted={name: dict(patients_median=fitted["predictions"][name]["patients_median"],
                                             patients_range=fitted["predictions"][name]["patients_range"],
                                             model=round(fitted["predictions"][name]["median"], 1),
                                             standard_errors_off=round(fitted["predictions"][name]["z"], 1),
                                             other_fiber_models={other: round(row[name]["median"], 1)
                                                                 for other, row in others.items()})
                                  for name in ("chronaxie_us", "rheobase_ma")},
            pulse_width_response="Not fitted. The model's ECAP chronaxie is above the patients' median: it "
                                 "responds to pulse width more slowly than they do. This fiber model is the "
                                 "closest of the three calibrated; treat any pulse-width result as qualitative.",
            threshold_network_vs_neuron_on_pulse_width=dict(
                fibers=f"the {pulse_width['fibers_per_posture']} most excitable fibers never trained on, at "
                       f"each of {pulse_width['postures_mm']} mm, {pulse_width['pulse_widths_ms']} ms",
                chronaxie_us=dict(neuron=round(pulse_width["neuron"]["chronaxie_us"]["median"]),
                                  network=round(pulse_width["calibration_network"]["chronaxie_us"]["median"])),
                median_abs_error_pct=round(pulse_width["calibration_network"]["median_abs_error_pct"], 2)),
            calibrated_parameters=dict(
                csf_seated_mm=interval(fitted["parameters"]["csf_seated_mm"]),
                csf_lying_mm=interval(fitted["parameters"]["csf_lying_mm"]),
                fibers=[round(v, -3) for v in fitted["parameters"]["fibers"]["interval90"]],
                note="90% intervals; the simulator runs at the most probable point"),
            closed_loop_over_the_calibration_uncertainty={
                name: {metric: dict(median=round(row["median"], 1), interval90=[round(v, 1) for v in row["interval90"]])
                       for metric, row in metrics["posterior"][name].items()}
                for name in ("fixed_current", "proportional_step")},
            simulator_vs_full_neuron_model=[
                dict(csf_thickness_mm=row["distance_mm"], current_ma=row["current_ma"],
                     full_model_ecap_uv=round(row["ecap_uv"], 1),
                     simulator_ecap_uv=round(equal_numbers.ecap(row["current_ma"], row["distance_mm"])[0], 1),
                     full_model_fibers_firing=row["fired"],
                     simulator_fibers_firing=int((equal_numbers.thresholds(row["distance_mm"]) <= row["current_ma"]).sum()))
                for row in check],
            simulator_vs_full_neuron_model_note="every fiber in NEURON with the biphasic pulse at 0.1 ms, "
                                                "equal fiber numbers at every diameter; the calibration then "
                                                "sets the pulse width, fiber numbers and posture",
        ),
    )


def simulate_ecap(current_ma, csf_thickness_mm=None, include_waveform=False):
    """One stimulus pulse: ECAP amplitude and the share of fibers recruited."""
    csf = _csf(baseline_csf() if csf_thickness_mm is None else csf_thickness_mm)
    current_ma = _current(current_ma)
    result = dict(_point(current_ma, csf), csf_thickness_mm=csf)
    result["fibers_recruited"] = int(round(plant().ecap(current_ma, csf)[1] * plant().fibers))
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
        features = growth_features(csf) or {}
        curves.append(dict(
            csf_thickness_mm=csf,
            **{key: (round(features[key], 3) if key in features else None)
               for key in ("ecap_threshold_ma", "growth_rate_uv_per_ma", "discomfort_current_ma")},
            points=[_point(i, csf) for i in currents],
        ))
    return dict(
        curves=curves,
        definitions=f"ecap_threshold_ma and growth_rate_uv_per_ma come from a hinge fit to the growth curve from "
                    f"zero up to discomfort_current_ma, the current where the ECAP reaches {DISCOMFORT_UV} uV "
                    f"(the patients' median ECAP at discomfort). They are independent of the swept range.",
        caveat=CAVEAT,
    )


def _current_for(target, kind, csf_mm, max_current_ma):
    """Smallest current reaching the target at this posture, or None."""
    p = plant()
    if kind == "recruited_pct":
        current = float(p.recruitment_current(target / 100, csf_mm))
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
            fraction_of_discomfort_current=round(current / discomfort_current(csf), 2),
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
        return loop.csf_scenario(t, baseline_csf(), plant().lying)
    points = np.asarray(profile, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ModelInputError("csf_profile needs at least two [time_s, csf_thickness_mm] pairs")
    if np.any(np.diff(points[:, 0]) <= 0):
        raise ModelInputError("csf_profile times must increase")
    for csf in points[:, 1]:
        _csf(csf, "csf_profile thickness")
    return np.interp(t, points[:, 0], points[:, 1])


def run_closed_loop(controller="proportional_step", target_ecap_uv=None, gain=None,
                    programmed_ma=None, noise_uv=loop.CALIBRATED_NOISE_UV, duration_s=loop.DURATION_S,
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
        slope = loop.growth_slope(p, programmed_ma, start, half_width=0.1 * programmed_ma)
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
        programmed_as_fraction_of_discomfort=round(programmed_ma / discomfort_current(start), 2),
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
                     configuration="guarded_cathode", depth_mm=0.2, lateral_mm=0.2, anodic=False,
                     fiber_model=None, pulse="biphasic"):
    """Activation threshold of single fibers from the neural surrogate, for
    every combination of diameter, dorsal CSF thickness and pulse width."""
    import fiber_models
    from fem import fields as fem_fields, population, surrogate as fem_surrogate
    from mrg import surrogate as mrg_surrogate
    from surrogate import fields as windows
    fiber_model = calibrated.MODEL if fiber_model is None else fiber_model
    if fiber_model not in FIBER_MODELS:
        raise ModelInputError(f"fiber_model must be one of {tuple(FIBER_MODELS)}")
    if pulse not in PULSES:
        raise ModelInputError(f"pulse must be one of {PULSES}")
    if pulse == "single_phase" and fiber_models.get(fiber_model).pulse == "biphasic":
        raise ModelInputError(f"the {fiber_model} network was trained on biphasic pulses only; "
                              "single_phase is available with fiber_model='mrg'")
    if configuration not in CONFIGURATIONS:
        raise ModelInputError(f"configuration must be one of {tuple(CONFIGURATIONS)}")
    if csf_thicknesses_mm is None:
        csf_thicknesses_mm = [baseline_csf()]
    cases = [(d, csf, pw) for d in diameters_um for csf in csf_thicknesses_mm for pw in pulse_widths_ms]
    if not cases:
        raise ModelInputError("give at least one diameter, CSF thickness and pulse width")
    if len(cases) > MAX_THRESHOLD_CASES:
        raise ModelInputError(f"{len(cases)} combinations requested; the limit is {MAX_THRESHOLD_CASES}")
    model = fiber_models.get(fiber_model)
    for d, csf, pw in cases:
        _csf(csf)
        if not (model.d_range[0] <= d <= model.d_range[1] and 0.01 <= pw <= 2):
            raise ModelInputError(f"supported inputs: diameter {model.d_range[0]}-{model.d_range[1]} um, "
                                  "pulse width 0.01-2 ms")
    field = fem_fields.load(fem_fields.DORSAL_HALF_PATH)
    deepest, widest = float(field.site_depth.max()), float(field.site_x.max())
    if not (0 <= depth_mm <= deepest + 0.2 and 0 <= lateral_mm <= widest + 0.2):
        raise ModelInputError(f"the modelled fibers lie up to {deepest:.1f} mm below the cord surface and "
                              f"{widest:.1f} mm from the midline")
    site = int(np.argmin((field.site_depth - depth_mm) ** 2 + (field.site_x - lateral_mm) ** 2))

    contacts = fem_surrogate.CONFIGURATIONS[CONFIGURATIONS[configuration]]
    sign = -1.0 if (anodic and configuration == "monopolar") else 1.0     # stimulus() is cathodic
    offsets = [model.node_offset(d) for d, _, _ in cases]
    phi = sign * np.concatenate([population.stimulus(field, [d], [o], [site], csf, contacts, fiber_model)
                                 for (d, csf, _), o in zip(cases, offsets)])
    shape, scale = windows.normalize(windows.drive(phi))
    network, flag = ensemble(fiber_model)
    log_threshold, log_std = network.predict(
        dict(shape=shape, scale=scale, d_um=np.array([d for d, _, _ in cases]),
             log_pw=np.log10([pw for _, _, pw in cases]),
             biphasic=np.full(len(cases), flag if pulse == "biphasic" else 0.0)))

    trained = mrg_surrogate.SPLITS["id"]["families"] + (mrg_surrogate.POPULATION_FAMILY,)
    pw_range = mrg_surrogate.POPULATION_PW_MS if configuration == "guarded_cathode" else windows.PW_MS
    rows = []
    for (d, csf, pw), log_thr, std in zip(cases, log_threshold, log_std):
        outside = [name for name, ok in (
            ("configuration", CONFIGURATIONS[configuration] in trained),
            ("pulse shape", pulse == "biphasic" or configuration != "guarded_cathode"),
            ("pulse width", pw_range[0] <= pw <= pw_range[1])) if not ok]
        rows.append(dict(diameter_um=d, csf_thickness_mm=csf, pulse_width_ms=pw,
                         threshold_ma=float(f"{10 ** log_thr:.4g}"),
                         ensemble_spread_pct=round(float(100 * (10 ** std - 1)), 2),
                         outside_trained_range=outside))
    error = json.loads(mrg_surrogate.POPULATION_RESULTS_PATHS[fiber_model].read_text())["sets"]
    median = lambda name: error[name]["with_population_cases"]["median_pct"]
    return dict(configuration=configuration, fiber_model=FIBER_MODELS[fiber_model],
                pulse=("biphasic: the stated phase, a 30 us gap, then an equal phase of the opposite sign"
                       if pulse == "biphasic" else "one phase"),
                fiber_site=dict(depth_below_cord_surface_mm=round(float(field.site_depth[site]), 2),
                                from_midline_mm=round(float(field.site_x[site]), 2),
                                from_lead_axis_mm={str(csf): round(float(field.distance(site, csf)), 2)
                                                   for csf in sorted(set(csf for _, csf, _ in cases))}),
                polarity="anodic first" if sign < 0 else "cathodic first", thresholds=rows,
                note="pulse_width_ms is the width of each phase. ensemble_spread_pct is the disagreement "
                     "between the five networks, not a calibrated error. Median error against NEURON for the "
                     f"biphasic pulse: {median('test'):.2f}% on held-out cases of the three other "
                     f"configurations and {median('population'):.2f}% for the guarded cathode on fibers the "
                     "network never saw.",
                caveat=CAVEAT)
