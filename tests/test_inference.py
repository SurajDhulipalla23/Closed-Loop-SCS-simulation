"""Neural posterior estimation against the grid calibration (validation/inference.py)."""
import json

import numpy as np
import pytest

from control import calibrated
from validation import calibrate, inference

MODEL = calibrated.MODEL          # the fiber the calibrated simulator uses


@pytest.fixture(scope="module")
def simulator():
    return inference.Simulator(MODEL)


def test_simulator_reproduces_the_feature_table_at_grid_points(simulator):
    saved = np.load(calibrate.HERE / "data" / f"calibration_features_{MODEL}.npz")
    table = saved["features"].astype(float)
    i_pw, i_steep, seated, lying, i_n = 3, 8, 26, 4, 30
    theta = np.array([[saved["pw_ms"][i_pw], saved["steepness"][i_steep], saved["dcsf_mm"][seated],
                       saved["dcsf_mm"][lying], saved["fibers"][i_n]]])
    log = np.log(table[i_pw, i_steep, :, i_n, :2])
    expected = np.r_[log[seated], log[lying] - log[seated]]
    assert simulator.features(theta)[0] == pytest.approx(expected, abs=1e-5)


def test_prior_has_lying_thinner_than_seated_and_stays_in_range(simulator):
    theta = simulator.prior(5000, np.random.default_rng(0))
    assert (theta[:, 3] <= theta[:, 2]).all()
    assert (theta[:, 0] >= 0.1).all() and (theta[:, 0] <= 0.2).all()
    assert theta[:, 4].min() >= 3_000 * 0.999 and theta[:, 4].max() <= 1_000_000 * 1.001


def test_map_to_the_real_line_inverts(simulator):
    theta = simulator.prior(2000, np.random.default_rng(1))
    back = simulator.from_unbounded(simulator.to_unbounded(theta))
    assert back == pytest.approx(theta, rel=1e-4)


def test_simulated_observations_are_finite_and_carry_the_measurement_noise(simulator):
    rng = np.random.default_rng(2)
    theta, x = simulator.simulate(4000, rng)
    assert np.isfinite(x).all() and len(theta) == 4000
    residual = x - simulator.features(theta)
    assert residual.std(axis=0) == pytest.approx(simulator.noise, rel=0.1)


def test_importance_sampling_agrees_with_the_grid(simulator):
    grid = json.loads((calibrate.RESULTS / f"calibration_{MODEL}.json").read_text())["parameters"]
    reference = inference.Reference(simulator, 2_000_000)
    draws, ess = reference.sample(simulator.observed, 5000, np.random.default_rng(3))
    assert ess > 2000
    summary = inference.describe(draws)
    assert summary["csf_change_mm"]["median"] == pytest.approx(grid["csf_change_mm"]["median"], abs=0.15)
    assert summary["csf_lying_mm"]["median"] == pytest.approx(grid["csf_lying_mm"]["median"], abs=0.2)


def test_coverage_of_exact_draws_is_nominal():
    rng = np.random.default_rng(4)
    truth = np.abs(rng.normal(3, 1, (4000, 5))) + 0.1
    draws = np.abs(rng.normal(3, 1, (4000, 300, 5))) + 0.1            # the "posterior" is the distribution of the truth
    table = inference.coverage(truth, draws)
    assert inference.worst_coverage_error(table) < 0.035
    narrow = 3 + 0.5 * (draws - 3)                                    # too confident: intervals half as wide
    assert inference.coverage(truth, narrow)["fibers"][-1] < 0.75


def test_a_short_training_run_returns_parameters_inside_the_prior(simulator):
    theta, x = simulator.simulate(3000, np.random.default_rng(5))
    posterior = inference.train(simulator, theta, x, steps=300)
    draws = posterior.sample(simulator.observed, 200)
    assert draws.shape == (200, 5) and np.isfinite(draws).all()
    assert (draws >= np.r_[simulator.low[:4], 3_000] * 0.999).all()
    assert (draws[:, 3] <= draws[:, 2]).all()
    several = posterior.sample(x[:3], 50)
    assert several.shape == (3, 50, 5)


@pytest.fixture(scope="module")
def stored():
    return json.loads((calibrate.RESULTS / f"inference_{MODEL}.json").read_text())


def test_network_matches_the_reference_posterior(stored):
    reference, network = stored["posterior"]["importance_sampling"], stored["posterior"]["network"]
    assert inference.interval_shift(network, reference) < 0.08        # of the width of a 90% interval
    # a classifier still tells the two apart a little better than chance: the
    # marginals agree, the joint shape is not identical
    assert stored["classifier_accuracy_of_two_reference_samples"] < 0.52 < stored["classifier_accuracy"] < 0.65
    assert stored["reference_effective_sample_size"] > 20_000
    for key in ("importance_sampling", "network"):                    # and the held-out prediction is the grid's
        assert stored["chronaxie_us"][key]["median"] == pytest.approx(stored["chronaxie_us"]["grid"]["median"], rel=0.02)


def test_network_intervals_cover_what_they_claim(stored):
    assert inference.worst_coverage_error(stored["coverage"]["network"]) < 0.05
    assert stored["synthetic_patients"] >= 1000


def test_more_simulations_help(stored):
    curve = stored["learning_curve"]
    assert [row["simulations"] for row in curve] == sorted(row["simulations"] for row in curve)
    assert curve[-1]["classifier_accuracy"] < curve[0]["classifier_accuracy"] - 0.1
    by = {row["simulations"]: row for row in curve}
    assert by[10_000]["interval_shift"] > 0.3 > 0.1 > by[30_000]["interval_shift"]      # 10,000 are not enough


def test_one_patient_pins_down_the_posture_change_but_not_the_pulse_width(stored):
    recovery = stored["recovery_per_patient"]
    assert recovery["csf_change_mm"]["correlation"] > 0.95
    assert recovery["pulse_width_ms"]["interval_share_of_prior"] > 0.85


def test_the_network_is_fast(stored):
    assert stored["seconds"]["network_posterior"] < 30
