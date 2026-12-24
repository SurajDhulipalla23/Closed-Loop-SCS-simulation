"""The model behind the MCP tools, as plain functions returning JSON-ready dicts.

Nothing here depends on the MCP SDK, so the functions can be tested and used
directly. ECAP functions use the fast simulator (numpy only); fiber_thresholds
uses the neural surrogate (PyTorch, imported on first use).
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from control import simulate as loop
from control.plant import BASELINE_MM, DISTANCE_RANGE_MM, PW_MS, EcapPlant
from validation import compare_posture

ROOT = Path(__file__).resolve().parent.parent

MAX_CURRENT_MA = 20.0            # largest stimulus current any tool accepts
MAX_SWEEP_POINTS = 2000
MAX_THRESHOLD_CASES = 500
SCAN_STEP_MA = 0.02
FIBERS_REPRESENTED = 30000       # the simulated fibers stand for this many

CAVEAT = ("Research simulation only: not a medical device and not for programming a real stimulator. "
          "Against published patient recordings the model matches the posture-related drop in ECAP threshold, "
          "but its ECAP amplitudes are about 4-10 times too large, too sensitive to distance, and its fibers "
          "respond too quickly to pulse width.")


class ModelInputError(ValueError):
    """A tool argument is outside what the model supports."""


@lru_cache(maxsize=1)
def plant():
    return EcapPlant()


@lru_cache(maxsize=1)
def ensemble():
    try:
        from surrogate import train
    except ImportError as error:      # PyTorch not installed
        raise ModelInputError(f"fiber_thresholds needs PyTorch and scikit-learn: {error}") from error
    return train.load_ensemble()


# --- argument checks ----------------------------------------------------------

def _distance(value):
    low, high = DISTANCE_RANGE_MM
    if not low <= value <= high:
        raise ModelInputError(f"distance_mm must be between {low} and {high} mm, got {value}")
    return float(value)


def _current(value, name="current_ma"):
    if not 0 <= value <= MAX_CURRENT_MA:
        raise ModelInputError(f"{name} must be between 0 and {MAX_CURRENT_MA} mA, got {value}")
    return float(value)


def _point(current_ma, distance_mm):
    ecap, fraction = plant().ecap(current_ma, distance_mm)
    return dict(current_ma=round(float(current_ma), 4), ecap_uv=round(ecap, 2),
                recruited_pct=round(100 * fraction, 2))


# --- tools ----------------------------------------------------------------------

def model_info():
    """What the model is, the ranges it supports, and how far to trust it."""
    p = plant()
    metrics = json.loads((ROOT / "control" / "results" / "metrics.json").read_text())
    comparison = json.loads((ROOT / "validation" / "results" / "comparison.json").read_text())
    patients = comparison["patients"]["mixed_model"]
    return dict(
        summary="Computational model of ECAP-controlled spinal cord stimulation: myelinated dorsal column "
                "fibers (Sweeney node model, simulated in NEURON) stimulated by a point-source electrode in a "
                "homogeneous medium, with the ECAP recorded by a tripolar electrode.",
        caveat=CAVEAT,
        ecap_tools=dict(
            pulse=f"cathodic monophasic rectangular, {PW_MS} ms, monopolar point source",
            current_ma=[0, MAX_CURRENT_MA],
            lead_to_cord_distance_mm=list(DISTANCE_RANGE_MM),
            baseline_distance_mm=BASELINE_MM,
            fibers_simulated=p.n_fibers, fibers_represented=FIBERS_REPRESENTED,
            fiber_diameter_um=[round(float(p.diameters.min()), 1), round(float(p.diameters.max()), 1)],
            ecap_measure="N1-P2 amplitude in microvolts",
        ),
        fiber_threshold_tool=dict(
            trained_range=dict(configuration=["monopolar", "bipolar"], diameter_um=[6, 12],
                               distance_mm=[1, 6], pulse_width_ms=[0.05, 0.5], contact_spacing_mm=[3, 12]),
            note="Outside the trained range the tool still answers and flags the result; "
                 "the reported uncertainty rises there.",
        ),
        accuracy=dict(
            simulator_vs_full_model=[dict(posture=r["posture"], current_ma=r["current_ma"],
                                          ecap_error_pct=round(r["ecap_error_pct"], 1))
                                     for r in metrics["plant_validation"]],
            vs_patients_near_relative_to_far=dict(
                source="Brucker-Hahn et al., J Neural Eng 2023, doi:10.1088/1741-2552/aceca4",
                ecap_threshold_lower_pct=dict(
                    model=round(comparison["model"]["near_vs_far"]["ecap_threshold_lower_pct"], 1),
                    patients=patients["ecap_threshold_lower_pct"]["estimate"]),
                growth_rate_higher_pct=dict(
                    model=round(comparison["model"]["near_vs_far"]["growth_rate_higher_pct"], 1),
                    patients=patients["growth_rate_higher_pct"]["estimate"]),
                chronaxie_us=dict(model=round(comparison["strength_duration"]["model"]["chronaxie_us"]),
                                  patients_median=comparison["strength_duration"]["patients"]["chronaxie_us"]["median"]),
            ),
        ),
    )


def simulate_ecap(current_ma, distance_mm=BASELINE_MM, include_waveform=False):
    """One stimulus pulse: ECAP amplitude and the share of fibers recruited."""
    current_ma, distance_mm = _current(current_ma), _distance(distance_mm)
    result = dict(_point(current_ma, distance_mm), distance_mm=distance_mm)
    result["fibers_recruited_of_30000"] = int(round(result["recruited_pct"] / 100 * FIBERS_REPRESENTED))
    if include_waveform:
        p = plant()
        wave, _ = p.waveform(current_ma, distance_mm)
        step = max(1, len(wave) // 120)
        result["waveform"] = dict(time_ms=[round(float(t), 3) for t in p.t[::step]],
                                  potential_uv=[round(float(v), 2) for v in wave[::step]])
    return result


def sweep(distances_mm, current_start_ma=0.0, current_stop_ma=10.0, current_step_ma=0.25):
    """ECAP growth curves: a current sweep at each lead-to-cord distance."""
    if not distances_mm:
        raise ModelInputError("distances_mm needs at least one distance")
    start, stop = _current(current_start_ma, "current_start_ma"), _current(current_stop_ma, "current_stop_ma")
    if current_step_ma <= 0 or stop <= start:
        raise ModelInputError("need current_stop_ma > current_start_ma and current_step_ma > 0")
    currents = np.arange(start, stop + current_step_ma / 2, current_step_ma)
    if len(currents) * len(distances_mm) > MAX_SWEEP_POINTS:
        raise ModelInputError(f"sweep has {len(currents) * len(distances_mm)} points; the limit is "
                              f"{MAX_SWEEP_POINTS}. Use a larger step or fewer distances.")
    curves = []
    for distance in map(_distance, distances_mm):
        features = compare_posture.features(plant(), distance)
        curves.append(dict(
            distance_mm=distance,
            ecap_threshold_ma=round(features["ecap_threshold_ma"], 3),
            growth_rate_uv_per_ma=round(features["growth_rate_uv_per_ma"], 1),
            points=[_point(i, distance) for i in currents],
        ))
    return dict(
        curves=curves,
        definitions="ecap_threshold_ma and growth_rate_uv_per_ma come from a hinge fit to the growth curve up to "
                    "1.4 times the current that recruits 10% of fibers, independent of the swept range.",
        caveat=CAVEAT,
    )


def _current_for(target, kind, distance_mm, max_current_ma):
    """Smallest current reaching the target at this distance, or None."""
    p = plant()
    if kind == "recruited_pct":
        thresholds = np.sort(p.thresholds(distance_mm))
        needed = int(np.ceil(target / 100 * p.n_fibers - 1e-9))
        if needed <= 0:
            return 0.0
        current = float(thresholds[needed - 1])
        return current if current <= max_current_ma else None
    for current in np.arange(SCAN_STEP_MA, max_current_ma + SCAN_STEP_MA / 2, SCAN_STEP_MA):
        if p.ecap(current, distance_mm)[0] >= target:      # the curve has small dips: scan, do not bisect
            return float(current)
    return None


def propose_settings(target, target_type="ecap_uv", distances_mm=(BASELINE_MM,), max_current_ma=15.0,
                     distance_tolerance_mm=0.5):
    """The stimulus current that produces a target response at each distance,
    and what that fixed current would do if the cord moved."""
    if target_type not in ("ecap_uv", "recruited_pct"):
        raise ModelInputError('target_type must be "ecap_uv" or "recruited_pct"')
    if target <= 0 or (target_type == "recruited_pct" and target > 100):
        raise ModelInputError("target must be positive, and at most 100 for recruited_pct")
    max_current_ma = _current(max_current_ma, "max_current_ma")
    if not 0 <= distance_tolerance_mm <= 1.5:
        raise ModelInputError("distance_tolerance_mm must be between 0 and 1.5 mm")
    if not distances_mm:
        raise ModelInputError("distances_mm needs at least one distance")

    low, high = DISTANCE_RANGE_MM
    proposals = []
    for distance in map(_distance, distances_mm):
        current = _current_for(target, target_type, distance, max_current_ma)
        if current is None:
            ceiling = _point(max_current_ma, distance)
            proposals.append(dict(distance_mm=distance, feasible=False,
                                  reason=f"target not reached at or below {max_current_ma} mA",
                                  at_max_current=ceiling))
            continue
        here = _point(current, distance)
        slope = loop.growth_slope(plant(), current, distance, half_width=max(0.1, 0.1 * current))
        closer = _point(current, max(low, distance - distance_tolerance_mm))
        farther = _point(current, min(high, distance + distance_tolerance_mm))
        proposals.append(dict(
            distance_mm=distance, feasible=True, **here,
            local_growth_uv_per_ma=round(slope, 1),
            if_cord_moves_with_current_fixed=dict(
                closer=dict(distance_mm=round(max(low, distance - distance_tolerance_mm), 2),
                            ecap_uv=closer["ecap_uv"], recruited_pct=closer["recruited_pct"]),
                farther=dict(distance_mm=round(min(high, distance + distance_tolerance_mm), 2),
                             ecap_uv=farther["ecap_uv"], recruited_pct=farther["recruited_pct"]),
            ),
        ))
    return dict(target=target, target_type=target_type, max_current_ma=max_current_ma,
                proposals=proposals,
                note="Each proposal is the smallest current that reaches the target at that distance. "
                     "The same ECAP does not mean the same recruitment at different distances.",
                caveat=CAVEAT)


def _distance_profile(profile, t):
    if profile is None:
        return loop.posture(t)
    points = np.asarray(profile, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ModelInputError("distance_profile needs at least two [time_s, distance_mm] pairs")
    if np.any(np.diff(points[:, 0]) <= 0):
        raise ModelInputError("distance_profile times must increase")
    for distance in points[:, 1]:
        _distance(distance)
    return np.interp(t, points[:, 0], points[:, 1])


def run_closed_loop(controller="proportional_step", target_ecap_uv=None, gain=loop.DEFAULT_GAIN,
                    programmed_ma=loop.PROGRAMMED_MA, noise_uv=loop.NOISE_UV, duration_s=loop.DURATION_S,
                    distance_profile=None, seed=0):
    """Stimulate through a changing lead-to-cord distance and score how well
    the ECAP is held at its target."""
    controllers = ("proportional_step", "fixed_step", "fixed_current")
    if controller not in controllers:
        raise ModelInputError(f"controller must be one of {controllers}")
    programmed_ma = _current(programmed_ma, "programmed_ma")
    if not (0 < gain <= 2 and 0 <= noise_uv <= 100 and 1 <= duration_s <= 120):
        raise ModelInputError("need 0 < gain <= 2, 0 <= noise_uv <= 100 and 1 <= duration_s <= 120")
    if distance_profile is not None:
        duration_s = min(duration_s, float(distance_profile[-1][0]))

    p = plant()
    t = np.arange(0.0, duration_s, 1.0 / loop.RATE_HZ)
    distances = _distance_profile(distance_profile, t)
    start_distance = float(distances[0])
    target = float(target_ecap_uv) if target_ecap_uv else p.ecap(programmed_ma, start_distance)[0]
    if target <= 0:
        raise ModelInputError("the target ECAP is zero: raise programmed_ma or give target_ecap_uv")

    slope = loop.growth_slope(p, programmed_ma, start_distance, half_width=max(0.5, 0.1 * programmed_ma))
    if controller != "fixed_current" and slope <= 0:
        raise ModelInputError("the ECAP does not grow with current at programmed_ma; choose a current on the "
                              "rising part of the growth curve")
    made = {"fixed_current": lambda: loop.FixedCurrent(programmed_ma),
            "fixed_step": lambda: loop.FixedStepController(target, slope, gain, programmed_ma),
            "proportional_step": lambda: loop.ProportionalStepController(target, slope * programmed_ma, gain,
                                                                        programmed_ma)}[controller]()
    trace = loop.run(p, made, distances, noise_uv=noise_uv, seed=seed)
    step = max(1, len(t) // 150)
    return dict(
        controller=controller, gain=None if controller == "fixed_current" else gain,
        target_ecap_uv=round(target, 1), programmed_ma=programmed_ma, pulses=len(t), rate_hz=loop.RATE_HZ,
        scenario="built-in: lie down, get up, cough, walk" if distance_profile is None else "custom profile",
        metrics={k: round(v, 2) for k, v in loop.summarize(trace, target).items()},
        definitions=dict(in_window_pct=f"pulses within +/-{100 * loop.WINDOW:.0f}% of target",
                         overstimulated_pct=f"pulses above {100 * loop.OVER:.0f}% of target",
                         understimulated_pct=f"pulses below {100 * loop.UNDER:.0f}% of target"),
        trace=dict(time_s=[round(float(x), 2) for x in t[::step]],
                   distance_mm=[round(float(x), 3) for x in distances[::step]],
                   current_ma=[round(float(x), 3) for x in trace["current"][::step]],
                   ecap_uv=[round(float(x), 1) for x in trace["ecap"][::step]],
                   recruited_pct=[round(float(100 * x), 1) for x in trace["recruited"][::step]]),
        caveat=CAVEAT,
    )


def fiber_thresholds(diameters_um=(9.0,), distances_mm=(4.0,), pulse_widths_ms=(0.1,), configuration="monopolar",
                     contact_spacing_mm=7.0, anodic=False):
    """Activation threshold of single fibers from the neural surrogate, for
    every combination of diameter, electrode distance and pulse width."""
    from surrogate import fields
    if configuration not in ("monopolar", "bipolar", "tripolar"):
        raise ModelInputError('configuration must be "monopolar", "bipolar" or "tripolar"')
    cases = [(d, r, pw) for d in diameters_um for r in distances_mm for pw in pulse_widths_ms]
    if not cases:
        raise ModelInputError("give at least one diameter, distance and pulse width")
    if len(cases) > MAX_THRESHOLD_CASES:
        raise ModelInputError(f"{len(cases)} combinations requested; the limit is {MAX_THRESHOLD_CASES}")
    for d, r, pw in cases:
        if not (2 <= d <= 20 and 0.5 <= r <= 20 and 0.01 <= pw <= 2):
            raise ModelInputError("supported inputs: diameter 2-20 um, distance 0.5-20 mm, pulse width 0.01-2 ms")
    if configuration != "monopolar" and not 1 <= contact_spacing_mm <= 30:
        raise ModelInputError("contact_spacing_mm must be between 1 and 30 mm")

    sign = 1.0 if (anodic and configuration == "monopolar") else -1.0
    phi = np.stack([fields.point_source_field(fields.node_positions(d),
                                              fields.sources_for(configuration, r, contact_spacing_mm, sign))
                    for d, r, _ in cases])
    shape, scale = fields.normalize(fields.drive(phi))
    log_threshold, log_std = ensemble().predict(
        dict(shape=shape, scale=scale, log_pw=np.log10([pw for _, _, pw in cases])))

    trained = fields.SPLITS["id"]
    rows = []
    for (d, r, pw), log_thr, std in zip(cases, log_threshold, log_std):
        outside = [name for name, ok in (
            ("configuration", configuration in trained["families"]),
            ("diameter", trained["d_um"][0] <= d <= trained["d_um"][1]),
            ("distance", trained["r_mm"][0] <= r <= trained["r_mm"][1]),
            ("pulse width", fields.PW_MS[0] <= pw <= fields.PW_MS[1]),
            ("contact spacing", configuration == "monopolar"
             or fields.SEPARATION_MM[0] <= contact_spacing_mm <= fields.SEPARATION_MM[1])) if not ok]
        rows.append(dict(diameter_um=d, distance_mm=r, pulse_width_ms=pw,
                         threshold_ma=float(f"{10 ** log_thr:.4g}"),
                         ensemble_spread_pct=round(float(100 * (10 ** std - 1)), 2),
                         outside_trained_range=outside))
    return dict(configuration=configuration,
                contact_spacing_mm=None if configuration == "monopolar" else contact_spacing_mm,
                polarity="anodic" if sign > 0 else "cathodic", thresholds=rows,
                note="ensemble_spread_pct is the disagreement between the five networks, not a calibrated error. "
                     "Median error against NEURON was 0.09% inside the trained range, 0.24% for tripolar "
                     "electrodes and 4.5% at 12-16 mm.",
                caveat=CAVEAT)
