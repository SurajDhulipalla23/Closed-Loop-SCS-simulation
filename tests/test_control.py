"""Checks for the fast ECAP plant and the closed-loop controllers.

These use the committed control/data/plant.npz and do not need NEURON.
"""
import numpy as np
import pytest

from control import simulate
from control.plant import BASELINE_MM, DISTANCE_RANGE_MM, EcapPlant


@pytest.fixture(scope="module")
def plant():
    return EcapPlant()


@pytest.fixture(scope="module")
def setup(plant):
    target = plant.ecap(simulate.PROGRAMMED_MA, BASELINE_MM)[0]
    slope = simulate.growth_slope(plant, simulate.PROGRAMMED_MA, BASELINE_MM)
    return target, slope, slope * simulate.PROGRAMMED_MA


# --- plant -----------------------------------------------------------------

def test_plant_matches_the_full_model(plant):
    for row in simulate.validate(plant):
        assert abs(row["plant_fired"] - row["fired"]) <= 2
        assert abs(row["ecap_error_pct"]) < 6.0


def test_no_ecap_below_the_first_threshold(plant):
    weakest = plant.thresholds(BASELINE_MM).min()
    assert plant.ecap(0.9 * weakest, BASELINE_MM) == (0.0, 0.0)


def test_recruitment_never_falls_as_current_rises(plant):
    currents = np.arange(0.5, 12.0, 0.1)
    for distance in (5.0, 3.5):
        recruited = [plant.ecap(i, distance)[1] for i in currents]
        assert np.all(np.diff(recruited) >= 0)
        assert recruited[-1] > 0.99        # the smallest, farthest fiber needs about 12 mA


def test_a_closer_cord_lowers_every_threshold(plant):
    assert np.all(plant.thresholds(3.5) < plant.thresholds(5.0))


def test_distances_outside_the_supported_range_are_held(plant):
    low, high = DISTANCE_RANGE_MM
    assert plant.ecap(4.0, low - 1.0) == plant.ecap(4.0, low)
    assert plant.ecap(4.0, high + 1.0) == plant.ecap(4.0, high)


# --- controllers -----------------------------------------------------------

def test_posture_scenario_stays_inside_the_plant_range():
    t = np.arange(0.0, simulate.DURATION_S, 1.0 / simulate.RATE_HZ)
    d = simulate.posture(t)
    assert DISTANCE_RANGE_MM[0] <= d.min() < 3.6      # reaches the near posture
    assert 5.0 < d.max() <= DISTANCE_RANGE_MM[1]


def test_fixed_current_ignores_the_ecap():
    controller = simulate.FixedCurrent(4.0)
    assert [controller.update(x) for x in (0.0, 500.0)] == [4.0, 4.0]


@pytest.mark.parametrize("distance_mm", [5.0, 4.25, 3.5])
def test_both_controllers_settle_on_the_target_in_any_posture(plant, setup, distance_mm):
    target, slope, log_slope = setup
    held = np.full(300, distance_mm)
    for controller in (simulate.ProportionalStepController(target, log_slope),
                       simulate.FixedStepController(target, slope, gain=0.2)):
        trace = simulate.run(plant, controller, held, noise_uv=0.0)
        assert np.mean(trace["ecap"][-100:]) == pytest.approx(target, rel=0.1)


def test_controllers_respect_the_current_limits(plant, setup):
    target, slope, log_slope = setup
    for controller in (simulate.ProportionalStepController(10 * target, log_slope),
                       simulate.FixedStepController(10 * target, slope, gain=1.0)):
        trace = simulate.run(plant, controller, np.full(300, 5.0))     # unreachable target
        assert trace["current"].max() <= simulate.MAX_MA
    for controller in (simulate.ProportionalStepController(0.0, log_slope),
                       simulate.FixedStepController(0.0, slope, gain=1.0)):
        trace = simulate.run(plant, controller, np.full(300, 5.0))     # target of zero
        assert trace["current"].min() >= simulate.MIN_MA


def test_closed_loop_beats_fixed_current_through_the_scenario(plant, setup):
    target, _, log_slope = setup
    t = np.arange(0.0, simulate.DURATION_S, 1.0 / simulate.RATE_HZ)
    distances = simulate.posture(t)
    fixed = simulate.summarize(simulate.run(plant, simulate.FixedCurrent(), distances), target)
    closed = simulate.summarize(
        simulate.run(plant, simulate.ProportionalStepController(target, log_slope), distances), target)
    assert closed["rms_error_pct"] < 0.5 * fixed["rms_error_pct"]
    assert closed["in_window_pct"] > fixed["in_window_pct"]
    assert closed["overstimulated_pct"] < fixed["overstimulated_pct"]


def test_feedback_holds_the_ecap_in_the_finite_element_model_too():
    import json
    from control import plant_fem

    reported = json.loads((simulate.HERE / "results" / "fem" / "metrics.json").read_text())
    setup = reported["setup"]
    plant = EcapPlant(plant_fem.DATA_PATH)
    t = np.arange(0.0, simulate.DURATION_S, 1.0 / simulate.RATE_HZ)
    csf = plant.baseline + (plant.baseline - simulate.FEM_LYING_DCSF) / 1.5 * (simulate.posture(t) - BASELINE_MM)
    assert csf.min() == pytest.approx(setup["posture_min_mm"]) and csf.max() < plant.posture_range[1]

    fixed = simulate.summarize(simulate.run(plant, simulate.FixedCurrent(setup["programmed_ma"]), csf), setup["target_uv"])
    controller = simulate.ProportionalStepController(setup["target_uv"], setup["baseline_log_slope_uv"],
                                                 simulate.DEFAULT_GAIN, setup["programmed_ma"], setup["max_ma"])
    closed = simulate.summarize(simulate.run(plant, controller, csf), setup["target_uv"])
    assert fixed["in_window_pct"] == pytest.approx(reported["fixed_current"]["in_window_pct"])
    assert closed["in_window_pct"] == pytest.approx(reported["proportional_step"]["in_window_pct"])
    assert closed["in_window_pct"] > 95 > 75 > fixed["in_window_pct"]
    assert closed["current_max_ma"] < setup["max_ma"]
