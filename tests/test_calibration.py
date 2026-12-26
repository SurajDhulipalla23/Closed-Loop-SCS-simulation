"""Checks for the calibration against the published patient statistics."""
import json

import numpy as np
import pytest

from validation import calibrate


@pytest.fixture(scope="module")
def reference():
    return json.loads(calibrate.REFERENCE.read_text())


def test_targets_are_the_published_numbers(reference):
    target = calibrate.targets(reference)
    assert np.exp(target["ecap_threshold_seated_ma"][0]) == pytest.approx(4.5)
    assert np.exp(target["growth_rate_seated_uv_per_ma"][0]) == pytest.approx(18.4)
    assert 100 * (1 - np.exp(target["ecap_threshold_change"][0])) == pytest.approx(65.7)
    assert 100 * (np.exp(target["growth_rate_change"][0]) - 1) == pytest.approx(178.5)
    # the changes are known far better than the medians of twelve very different patients
    assert target["growth_rate_change"][1] < target["ecap_threshold_change"][1] < 0.15
    assert 0.2 < target["ecap_threshold_seated_ma"][1] < target["growth_rate_seated_uv_per_ma"][1] < 0.6


def test_reading_a_growth_curve_recovers_threshold_and_slope():
    current = np.linspace(0.05, 12, 240)
    ecap = 8.0 * np.clip(current - 3.0, 0, None)
    threshold, slope, recruited = calibrate.read_curve(current, ecap, current / 100, ceiling_uv=20.0)
    assert threshold == pytest.approx(3.0, abs=0.06) and slope == pytest.approx(8.0, rel=0.05)
    assert recruited == pytest.approx(0.055, abs=0.001)             # the sweep stops at 5.5 mA
    assert np.all(np.isnan(calibrate.read_curve(current, ecap, current / 100, ceiling_uv=500.0)))


def test_more_fibers_shorten_the_sweep_and_steepen_the_curve():
    current = np.linspace(0.05, 12, 240)
    ecap = np.clip(current - 3.0, 0, None) ** 1.5                   # a curve with a foot
    few = calibrate.read_curve(current, ecap, current / 100, 20.0)
    many = calibrate.read_curve(current, 10 * ecap, current / 100, 20.0)
    assert many[1] > few[1] and many[2] < few[2] and many[0] < few[0]


def _synthetic_features():
    """Features on the calibration grid from a made-up model in which every
    parameter has a clean effect."""
    pw, steep, dcsf, n = np.meshgrid(calibrate.PW_GRID, calibrate.STEEPNESS, calibrate.DCSF_GRID,
                                     calibrate.N_GRID, indexing="ij")
    threshold = 1.5 * dcsf * (0.1 / pw) ** 0.4 * (1 + steep)
    growth = (n / 30_000) * 60 / dcsf ** 1.3 / (1 + 2 * steep)
    return np.stack([threshold, growth, 0.02 * np.ones_like(growth)], axis=-1)


def test_posterior_finds_the_parameters_that_made_the_data(reference):
    features = _synthetic_features()
    truth = dict(pw=2, steep=3, seated=20, lying=6, n=24)           # grid indices
    seated = features[truth["pw"], truth["steep"], truth["seated"], truth["n"]]
    lying = features[truth["pw"], truth["steep"], truth["lying"], truth["n"]]
    target = {
        "ecap_threshold_seated_ma": (np.log(seated[0]), 0.02),
        "growth_rate_seated_uv_per_ma": (np.log(seated[1]), 0.02),
        "ecap_threshold_change": (np.log(lying[0] / seated[0]), 0.02),
        "growth_rate_change": (np.log(lying[1] / seated[1]), 0.02),
    }
    recorded, log_like, prior, _ = calibrate.posterior(features, target)
    assert log_like.max() == pytest.approx(0.0, abs=1e-9)
    best = np.unravel_index(np.argmax(np.where(prior > 0, log_like, -np.inf)), log_like.shape)
    assert log_like[np.flatnonzero(recorded == truth["pw"])[0], truth["steep"], truth["seated"],
                    truth["lying"], truth["n"]] == pytest.approx(0.0, abs=1e-9)
    assert calibrate.DCSF_GRID[best[3]] < calibrate.DCSF_GRID[best[2]]
    # four numbers cannot fix five parameters: the pulse width and the steepness
    # trade against the CSF thickness, and the posterior says so
    result = calibrate.summarize(features, target, reference, draws=200)
    assert result["parameters"]["csf_change_mm"]["median"] == pytest.approx(
        calibrate.DCSF_GRID[truth["seated"]] - calibrate.DCSF_GRID[truth["lying"]], abs=0.35)
    low, high = result["parameters"]["csf_seated_mm"]["interval90"]
    assert high - low > 0.3


def test_lying_down_must_thin_the_csf(reference):
    features = _synthetic_features()
    _, _, prior, _ = calibrate.posterior(features, calibrate.targets(reference))
    seated, lying = np.indices(prior.shape)[2:4]
    assert np.all(prior[lying >= seated] == 0) and prior.sum() == pytest.approx(1.0)


def test_weighted_quantiles():
    values, weights = np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.0, 1.0, 1.0, 2.0])
    assert calibrate.weighted_quantiles(values, weights, q=(0.2, 0.5, 0.9)) == [2.0, 3.0, 4.0]


def test_weiss_fit_on_the_feature_grid():
    features = np.zeros((len(calibrate.PW_GRID), 1, 1, 1, 3))
    features[:, 0, 0, 0, 0] = 2.0 * (1 + 0.3 / calibrate.PW_GRID)   # rheobase 2 mA, chronaxie 300 us
    chronaxie, rheobase = calibrate.strength_duration(features, 0, 0, 0)
    assert chronaxie == pytest.approx(300.0) and rheobase == pytest.approx(2.0)


# --- the reported results --------------------------------------------------------

def _saved(tag):
    return json.loads((calibrate.RESULTS / f"calibration_{tag}.json").read_text())


@pytest.mark.parametrize("tag", ["sweeney", "mrg", "mrg_sensory", "mrg_general", "mrg_factor", "sweeney_monopolar"])
def test_reported_calibration_follows_from_the_stored_features(reference, tag):
    saved = _saved(tag)
    stored = np.load(calibrate.HERE / "data" / f"calibration_features_{tag}.npz")
    assert np.allclose(stored["dcsf_mm"], calibrate.DCSF_GRID) and np.allclose(stored["fibers"], calibrate.N_GRID)
    again = calibrate.summarize(stored["features"].astype(float), calibrate.targets(reference), reference)
    assert again["parameters"]["csf_change_mm"] == saved["parameters"]["csf_change_mm"]
    assert again["log_evidence"] == pytest.approx(saved["log_evidence"], abs=1e-6)
    for key in ("chronaxie_us", "rheobase_ma"):
        assert again["predictions"][key]["median"] == pytest.approx(saved["predictions"][key]["median"], rel=1e-6)


FIBERS = ("sweeney", "mrg", "mrg_sensory")


def test_every_fiber_model_fits_the_posture_data():
    for tag in FIBERS:
        saved = _saved(tag)
        assert saved["pulse"] == "biphasic"
        assert all(abs(row["z_best"]) < 2.0 for row in saved["fit"].values())
        low, mid, high = (saved["parameters"]["csf_change_mm"][k] for k in ("low", "median", "high"))
        assert 1.4 < mid < 2.6 and high - low < 1.0          # the data pin down how far the cord moves
    evidence = [_saved(tag)["log_evidence"] for tag in FIBERS]
    assert max(evidence) - min(evidence) < 1.5               # four numbers barely tell the fibers apart
    assert _saved("mrg")["parameters"]["csf_change_mm"] == pytest.approx(   # the two MRG fibers agree on it
        _saved("mrg_sensory")["parameters"]["csf_change_mm"])


def test_the_mrg_fibers_use_thresholds_of_a_network_trained_on_the_biphasic_pulse():
    assert _saved("mrg")["second_phase"] == _saved("mrg_sensory")["second_phase"] == "surrogate"
    assert _saved("mrg_general")["second_phase"] == "general surrogate"
    assert _saved("mrg_factor")["second_phase"] == "measured factor"
    stored = np.load(calibrate.HERE / "data" / "calibration_features_mrg_sensory.npz")
    assert str(stored["second_phase"]) == "surrogate" and str(stored["pulse"]) == "biphasic"


def test_histology_makes_the_posture_data_reject_the_sweeney_fiber():
    sweeney, mrg, sensory = (_saved(tag)["with_anatomy"] for tag in FIBERS)
    worst = lambda result: max(abs(row["z_best"]) for row in result["fit"].values())
    for result in (mrg, sensory):
        assert result["log_evidence"] - sweeney["log_evidence"] > 2.0             # a Bayes factor above 7
        assert worst(result) < 1.5 < worst(sweeney)
    assert abs(sensory["log_evidence"] - mrg["log_evidence"]) < 1.0               # it does not separate the MRG fibers
    for result in (sweeney, mrg, sensory):                                        # the thinning does not depend on it
        assert 1.5 < result["parameters"]["csf_change_mm"]["median"] < 2.3
        low, high = result["parameters"]["fibers"]["interval90"]
        assert 80_000 < low < high < 280_000                                      # and the fiber count is bounded


def test_no_fiber_predicts_the_pulse_width_response_and_the_sensory_variant_is_closest():
    """With the patients' biphasic pulse the MRG fiber is about twice too
    slow, its sensory variant 1.7 to 1.9 times, and the Sweeney fiber about
    ten times too fast."""
    for key in (None, "with_anatomy"):
        sweeney, mrg, sensory = ((_saved(tag)[key] if key else _saved(tag))["predictions"] for tag in FIBERS)
        low, high = mrg["chronaxie_us"]["patients_range"]
        patients = mrg["chronaxie_us"]["patients_median"]
        assert low < patients < sensory["chronaxie_us"]["median"] < mrg["chronaxie_us"]["median"] < high
        assert sweeney["chronaxie_us"]["median"] < low                           # outside the patients' range
        assert 2.0 < mrg["chronaxie_us"]["median"] / patients < 2.4
        assert 1.6 < sensory["chronaxie_us"]["median"] / patients < 2.0
        assert 9 < patients / sweeney["chronaxie_us"]["median"] < 13
        assert 2.5 < mrg["chronaxie_us"]["z"] < 3.5 and sweeney["chronaxie_us"]["z"] < -8
        assert 1.8 < sensory["chronaxie_us"]["z"] < mrg["chronaxie_us"]["z"]     # closer, and not agreement
        assert mrg["rheobase_ma"]["z"] < sensory["rheobase_ma"]["z"] < -1.5 and sweeney["rheobase_ma"]["z"] > 2.5
    published = json.loads(calibrate.REFERENCE.read_text())["published_model"]["strength_duration"]
    ours = _saved("mrg")["with_anatomy"]["predictions"]
    assert ours["chronaxie_us"]["median"] == pytest.approx(published["chronaxie_us"], rel=0.25)   # like the published model
    assert ours["rheobase_ma"]["median"] == pytest.approx(published["rheobase_ma"], rel=0.4)


def test_how_the_second_phase_is_modelled_moves_the_prediction():
    """A network that never saw the guarded cathode is within 1% on thresholds
    and 90 us off on the calibrated chronaxie; the posture results do not move."""
    used, general, factor = (_saved(tag) for tag in ("mrg", "mrg_general", "mrg_factor"))
    chronaxie = lambda result: result["predictions"]["chronaxie_us"]["median"]
    assert 60 < chronaxie(general) - chronaxie(used) < 120
    assert chronaxie(factor) == pytest.approx(chronaxie(used), abs=15)
    for other in (general, factor):
        assert other["parameters"]["csf_change_mm"]["median"] == pytest.approx(
            used["parameters"]["csf_change_mm"]["median"], abs=0.11)
        assert other["log_evidence"] == pytest.approx(used["log_evidence"], abs=0.2)


def test_electrode_configuration_changes_the_inferred_thinning():
    guarded, one = (_saved(tag)["parameters"]["csf_change_mm"]["median"] for tag in ("sweeney", "sweeney_monopolar"))
    assert guarded < one
