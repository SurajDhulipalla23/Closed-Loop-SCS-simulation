"""Checks for the calibrated simulator and what it rests on: the pulse shape,
the histology, and the closed loop run on it. No NEURON needed."""
import json
from pathlib import Path

import numpy as np
import pytest

from control import calibrated, simulate
from control.plant import EcapPlant
from validation import calibrate, pulse_shape

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def plant():
    return calibrated.load()


# --- the simulator's new parts ---------------------------------------------------

def test_fiber_count_scales_the_ecap_and_nothing_else(plant):
    current = 1.1 * calibrated.operating_point(plant)[0]
    ecap, fraction = plant.ecap(current, plant.baseline)
    double = plant.with_fibers(2 * plant.gain)
    assert double.ecap(current, plant.baseline) == pytest.approx((2 * ecap, fraction))
    assert ecap > 0


def test_pulse_width_copy_interpolates_the_stored_thresholds(plant):
    base = calibrated._base()
    grid = base.pulse_widths
    for k in (0, 3, len(grid) - 1):
        copy = base.at_pulse_width(grid[k])
        assert np.allclose(copy.thresholds_ma, base._thresholds_by_pw[k], rtol=1e-6)
        ratio = copy.cells / base.cells                       # sub-fibers scale with their fiber
        assert np.allclose(ratio, (copy.thresholds_ma / base.thresholds_ma)[..., None], rtol=1e-4)
    between = base.at_pulse_width(0.17)
    assert np.all(base.at_pulse_width(0.15).thresholds_ma > between.thresholds_ma)
    assert np.all(between.thresholds_ma > base.at_pulse_width(0.20).thresholds_ma)
    with pytest.raises(ValueError):
        base.at_pulse_width(0.5)
    with pytest.raises(ValueError):
        EcapPlant(calibrated.BASE_PATH).at_pulse_width(0.2)   # stored for one pulse width only


def test_calibrated_simulator_reads_as_the_calibration_scored_it(plant):
    """Its growth-curve features at the seated and lying postures are the
    ones in the calibration's table at the same parameters."""
    stored = np.load(calibrate.HERE / "data" / f"calibration_features_{calibrated.MODEL}.npz")
    at = lambda grid, value: int(np.argmin(np.abs(grid - value)))
    for posture in (plant.baseline, plant.lying):
        top = plant.current_for(calibrated.DISCOMFORT_UV, posture)
        current = 1.05 * top * np.arange(1, 301) / 300
        ecap, fraction = np.array([plant.ecap(i, posture) for i in current]).T
        read = calibrate.read_curve(current, ecap, fraction, calibrated.DISCOMFORT_UV)
        table = stored["features"][at(calibrate.PW_GRID, plant.pulse_width), at(calibrate.STEEPNESS, plant.steepness),
                                   at(calibrate.DCSF_GRID, posture), at(calibrate.N_GRID, plant.fibers)]
        assert read[0] == pytest.approx(table[0], rel=0.01)
        assert read[1] == pytest.approx(table[1], rel=0.02)


def test_stored_parameters_lie_inside_the_histology_range():
    best, draws = calibrated.parameters()
    prior = calibrate.anatomical_prior()
    steep, count = calibrate.STEEPNESS[prior.any(axis=1)], calibrate.N_GRID[prior.any(axis=0)]
    assert len(draws) == calibrated.DRAWS
    for row in [best] + draws:
        assert steep[0] - 1e-9 <= row["steepness_per_um"] <= steep[-1] + 1e-9
        assert count[0] * 0.999 <= row["fibers"] <= count[-1] * 1.001
        assert row["csf_lying_mm"] < row["csf_seated_mm"]
        assert 0.1 - 1e-9 <= row["pulse_width_ms"] <= 0.2 + 1e-9
    assert len({tuple(row.values()) for row in draws}) > 50          # the draws are spread, not one point


# --- pulse shape -------------------------------------------------------------------

def test_second_phase_raises_mrg_thresholds_most_at_short_pulses():
    factor = calibrate.biphasic_factor("mrg", np.array([7.0, 11.0, 15.0]))
    assert factor.shape == (len(calibrate.PW_GRID), 3)
    assert np.all(np.diff(factor, axis=0) < 0)                # less at longer pulses
    assert np.all(np.diff(factor, axis=1) < 0)                # less for larger fibers
    assert 1.03 < factor.min() and factor.max() < 1.3


def test_second_phase_does_not_matter_for_the_sweeney_fiber():
    assert np.abs(calibrate.biphasic_factor("sweeney", np.array([7.0, 11.0, 15.0])) - 1).max() < 0.01


def test_second_phase_leaves_the_posture_effect_alone():
    result = json.loads(pulse_shape.out_path("mrg").read_text())
    between = result["thin_over_thick_of_that_ratio"]
    assert 0.98 < between["min"] and between["max"] < 1.0
    drop = result["threshold_drop_pct"]
    assert abs(drop["biphasic"] - drop["cathodic"]) < 1.0
    assert result["spread_around_diameter_median_pct"]["max"] < 3.0       # one factor per diameter is enough
    chronaxie = result["against_pulse_width"]["single_fiber_chronaxie_us"]
    assert chronaxie["biphasic"]["median"] > 1.4 * chronaxie["cathodic"]["median"]


# --- histology ---------------------------------------------------------------------

def test_two_readings_of_the_histology_bound_the_population():
    readings = calibrate.anatomy()
    assert set(readings) == {"zander_2020", "lee_2011"}
    for row in readings.values():
        assert 0.7 < row["steepness_per_um"] < 1.0
        assert 70_000 < row["fibers"] < 260_000
        assert row["area_mm2"] == pytest.approx(15.04)
    assert readings["zander_2020"]["fibers"] > 2.5 * readings["lee_2011"]["fibers"]     # they disagree, and say so
    prior = calibrate.anatomical_prior()
    assert prior.shape == (len(calibrate.STEEPNESS), len(calibrate.N_GRID)) and 0 < prior.mean() < 0.15
    source = json.loads(calibrate.HISTOLOGY.read_text())
    assert source["primary_source_read"] is False


def test_recordings_fix_the_large_fibers_not_the_total():
    """Along the best fits, a steeper fall of fiber numbers with diameter goes
    with a larger total: the data pin down a combination of the two."""
    result = json.loads((calibrate.RESULTS / "calibration_mrg.json").read_text())
    profile = np.array(result["population_profile"])              # (steepness, fiber count)
    best_count = calibrate.N_GRID[profile.argmax(axis=1)]
    assert np.corrcoef(calibrate.STEEPNESS[1:9], np.log(best_count[1:9]))[0, 1] > 0.9
    assert best_count[2] < 60_000 < 150_000 < best_count[6]
    free, anatomy = result["parameters"]["fibers"]["interval90"], result["with_anatomy"]["parameters"]["fibers"]["interval90"]
    assert free[1] / free[0] > 10 > anatomy[1] / anatomy[0]


def test_calibrated_simulator_is_the_fiber_closest_to_the_patients():
    """Of the fiber models calibrated, the simulator uses the one with the
    most evidence from the posture data and the smallest miss on the
    pulse-width data."""
    results = {name: json.loads((calibrate.RESULTS / f"calibration_{name}.json").read_text())["with_anatomy"]
               for name in ("sweeney", "mrg", "mrg_sensory")}
    assert calibrated.MODEL == max(results, key=lambda name: results[name]["log_evidence"])
    assert calibrated.MODEL == min(results, key=lambda name: abs(results[name]["predictions"]["chronaxie_us"]["z"]))


def test_the_fit_survives_the_histology():
    fitted = json.loads((calibrate.RESULTS / f"calibration_{calibrated.MODEL}.json").read_text())["with_anatomy"]
    assert all(abs(row["z_best"]) < 2 for row in fitted["fit"].values())
    change = fitted["parameters"]["csf_change_mm"]
    assert 1.5 < change["low"] < change["median"] < change["high"] < 2.6


# --- the closed loop on the calibrated simulator -------------------------------------

@pytest.fixture(scope="module")
def metrics():
    return json.loads((ROOT / "control" / "results" / "calibrated" / "metrics.json").read_text())


def test_reported_setup_is_the_calibrated_one(plant, metrics):
    setup = metrics["setup"]
    programmed, target = calibrated.operating_point(plant, simulate.CALIBRATED_TARGET_FRACTION)
    assert setup["programmed_ma"] == pytest.approx(programmed) and setup["target_uv"] == pytest.approx(target, rel=0.01)
    assert setup["baseline_posture_mm"] == plant.baseline and setup["lying_posture_mm"] == plant.lying
    assert setup["noise_uv"] == simulate.CALIBRATED_NOISE_UV


def test_closed_loop_holds_the_ecap_where_fixed_current_cannot(plant, metrics):
    t = np.arange(0.0, 20.0, 1.0 / simulate.RATE_HZ)
    distances = simulate.csf_scenario(t, plant.baseline, plant.lying)
    programmed, target = calibrated.operating_point(plant)
    slope = simulate.growth_slope(plant, programmed, plant.baseline, half_width=0.1 * programmed)
    closed = simulate.run(plant, simulate.ProportionalStepController(target, slope * programmed, simulate.DEFAULT_GAIN,
                                                                     programmed, 3 * programmed),
                          distances, noise_uv=simulate.CALIBRATED_NOISE_UV)
    fixed = simulate.run(plant, simulate.FixedCurrent(programmed), distances, noise_uv=simulate.CALIBRATED_NOISE_UV)
    lying = (t > 13) & (t < 20)
    assert np.median(fixed["ecap"][lying]) > 10 * target             # lying down at a fixed current
    assert np.median(closed["ecap"][lying]) == pytest.approx(target, rel=0.15)
    assert metrics["proportional_step"]["rms_error_pct"] < 0.05 * metrics["fixed_current"]["rms_error_pct"]


def test_conclusion_holds_over_the_calibration_uncertainty(metrics):
    posterior = metrics["posterior"]
    assert posterior["draws"] == calibrated.DRAWS
    closed, fixed = posterior["proportional_step"], posterior["fixed_current"]
    assert closed["rms_error_pct"]["interval90"][1] < 0.2 * fixed["rms_error_pct"]["interval90"][0]
    assert closed["overstimulated_pct"]["interval90"][1] < fixed["overstimulated_pct"]["interval90"][0]
    assert closed["in_window_pct"]["interval90"][0] > fixed["in_window_pct"]["interval90"][1]
    assert closed["above_discomfort_pct"]["interval90"][1] < 1 < 20 < fixed["above_discomfort_pct"]["interval90"][0]


def test_fixed_current_crosses_the_discomfort_level_and_feedback_does_not(metrics):
    assert metrics["setup"]["discomfort_uv"] == calibrated.DISCOMFORT_UV == 2 * round(metrics["setup"]["target_uv"], 1)
    assert metrics["fixed_current"]["above_discomfort_pct"] > 25
    assert metrics["proportional_step"]["above_discomfort_pct"] < 1
    assert metrics["fixed_current"]["ecap_max_uv"] > 10 * calibrated.DISCOMFORT_UV


def test_noise_sets_the_gain_on_the_calibrated_model(metrics):
    """ECAPs are a few microvolts here, so the best gain falls and the error
    rises as the measurement gets noisier."""
    rows = metrics["noise_sweep"]
    assert [row["noise_uv"] for row in rows] == list(simulate.CALIBRATED_NOISE_SWEEP_UV)
    gains = [row["proportional_step_best_gain"] for row in rows]
    errors = [row["proportional_step_rms_error_pct"] for row in rows]
    assert gains == sorted(gains, reverse=True) and gains[0] > 2 * gains[-1]
    assert errors == sorted(errors) and errors[-1] > 1.8 * errors[0]
    assert all(row["fixed_current_rms_error_pct"] > 10 * row["proportional_step_rms_error_pct"] for row in rows)
