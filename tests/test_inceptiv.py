"""Checks for the Inceptiv-style threshold controller and its experiment.
No NEURON needed: everything runs on the committed simulator."""
import json

import numpy as np
import pytest

from control import inceptiv, plant_fem, simulate as loop
from control.plant import EcapPlant


@pytest.fixture(scope="module")
def plant():
    return EcapPlant(inceptiv.DATA_PATH)


@pytest.fixture(scope="module")
def reported():
    return json.loads((inceptiv.RESULTS / "metrics.json").read_text())


@pytest.fixture(scope="module")
def rerun(plant):
    return inceptiv.experiment(plant, sweep_steps=False)[0]


# --- the controller -----------------------------------------------------------

def test_threshold_controller_lowers_holds_and_raises():
    c = loop.ThresholdController(upper_uv=20, lower_uv=10, programmed_ma=10.0, down_pct=5, up_pct=1)
    assert c.update(5) == 10.0                         # already at the programmed current: no higher
    assert c.update(25) == pytest.approx(9.5)          # above the upper threshold: down 5% of programmed
    assert c.update(25) == pytest.approx(9.0)
    assert c.update(15) == pytest.approx(9.0)          # between the thresholds: hold
    assert c.update(5) == pytest.approx(9.1)           # below the lower threshold: up 1% of programmed
    for _ in range(20):
        c.update(0)
    assert c.current == 10.0                           # back at the programmed current and no further


def test_threshold_controller_ceiling_and_floor():
    free = loop.ThresholdController(20, 10, 10.0, ceiling_ma=12.0)
    for _ in range(50):
        free.update(0)
    assert free.current == 12.0
    for _ in range(50):
        free.update(100)
    assert free.current == loop.MIN_MA
    with pytest.raises(ValueError):
        loop.ThresholdController(upper_uv=10, lower_uv=20, programmed_ma=5.0)


# --- the simulator for this electrode configuration ----------------------------

def test_guarded_cathode_simulator_is_built_like_the_monopolar_one(plant):
    monopolar = EcapPlant(plant_fem.DATA_PATH)
    assert plant.posture_range == monopolar.posture_range and plant.baseline == monopolar.baseline == 3.2
    assert np.array_equal(plant.diameters, monopolar.diameters)             # the same fibers
    assert not np.allclose(plant.thresholds(3.2), monopolar.thresholds(3.2))
    assert np.all(plant.thresholds(2.0) < plant.thresholds(4.4))


def test_guarded_cathode_simulator_matches_the_full_model(plant):
    for ref in json.loads(inceptiv.REFERENCE_PATH.read_text()):
        ecap, fraction = plant.ecap(ref["current_ma"], ref["distance_mm"])
        assert abs(round(fraction * plant.n_fibers) - ref["fired"]) <= 2
        assert ecap == pytest.approx(ref["ecap_uv"], rel=0.02)


# --- the experiment -------------------------------------------------------------

def test_programming_follows_the_published_ratios(plant):
    setup = inceptiv.programming(plant)
    assert setup["discomfort_ma"] == pytest.approx(1.3 * setup["perception_ma"])
    assert setup["below"]["programmed_ma"] == pytest.approx(0.89 * setup["perception_ma"])
    assert setup["below"]["ecap_at_rest_uv"] == 0                        # no ECAP at rest below perception
    assert 0 < setup["below"]["lower_uv"] < setup["below"]["upper_uv"] < setup["discomfort_ecap_uv"]
    assert setup["below"]["upper_uv"] > 3 * loop.NOISE_UV                # clear of the measurement noise


def test_rerun_reproduces_the_reported_metrics(rerun, reported):
    for scenario in ("above_perception", "below_perception"):
        for controller, metrics in reported[scenario].items():
            for key, value in metrics.items():
                assert rerun[scenario][controller][key] == pytest.approx(value, abs=1e-6), (controller, key)


def test_below_perception_the_loop_removes_overstimulation(reported):
    fixed = reported["below_perception"]["fixed_current"]
    closed = reported["below_perception"]["thresholds_return_to_programmed"]
    assert fixed["above_discomfort_ecap_pct"] > 20 and fixed["above_discomfort_recruitment_pct"] > 20
    assert closed["above_discomfort_ecap_pct"] < 0.5 and closed["above_discomfort_recruitment_pct"] < 0.5
    assert closed["at_programmed_current_pct"] > 60                      # and gives the current back
    assert closed["ecap_max_uv"] < 0.3 * fixed["ecap_max_uv"]


def test_above_perception_a_target_holds_the_ecap_tighter_than_thresholds(reported):
    a = reported["above_perception"]
    assert (a["target_tracking"]["in_window_pct"] > a["thresholds_return_to_programmed"]["in_window_pct"]
            > a["fixed_current"]["in_window_pct"])
    assert a["thresholds_return_to_programmed"]["overstimulated_pct"] < 1 < a["fixed_current"]["overstimulated_pct"]
    assert a["thresholds_return_to_programmed"]["current_max_ma"] == pytest.approx(reported["setup"]["above"]["programmed_ma"])
    assert a["thresholds_may_exceed_programmed"]["current_max_ma"] > reported["setup"]["above"]["programmed_ma"]


def test_conclusion_survives_the_unknown_step_sizes(reported):
    sweep = reported["step_sweep"]
    assert len(sweep) == len(inceptiv.DOWN_STEPS) * len(inceptiv.UP_STEPS)
    assert max(row["below_above_discomfort_ecap_pct"] for row in sweep) < 1      # every step size removes it
    assert min(row["below_at_programmed_current_pct"] for row in sweep) > 60
    spread = [row["above_in_window_pct"] for row in sweep]
    assert max(spread) - min(spread) > 20            # holding a target, by contrast, depends on them
