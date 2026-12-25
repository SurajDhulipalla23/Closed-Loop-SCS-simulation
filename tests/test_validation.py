"""Checks for the comparison with published human recordings.

These use the committed simulator and reference numbers; no NEURON needed.
"""
import json

import numpy as np
import pytest

from control.plant import EcapPlant
from validation import compare_posture as cp


@pytest.fixture(scope="module")
def plant():
    return EcapPlant()


def test_hinge_fit_recovers_a_known_threshold_and_slope():
    current = np.arange(0.02, 6.0, 0.02)
    ecap = 40.0 * np.clip(current - 2.5, 0.0, None)
    threshold, growth = cp.fit_hinge(current, ecap)
    assert threshold == pytest.approx(2.5, abs=0.02)
    assert growth == pytest.approx(40.0, rel=0.01)


def test_rescaling_the_current_gives_the_scaling_only_relation(plant):
    # a growth curve squeezed 3x along the current axis: threshold / 3, slope x 3
    current, ecap, _ = cp.growth_curve(plant, cp.FAR_MM)
    far = dict(zip(("ecap_threshold_ma", "growth_rate_uv_per_ma"), cp.fit_hinge(current, ecap)))
    near = dict(zip(("ecap_threshold_ma", "growth_rate_uv_per_ma"), cp.fit_hinge(current / 3, ecap)))
    change = cp.change(near, far)
    assert change["ecap_threshold_lower_pct"] == pytest.approx(100 * 2 / 3, abs=1.0)
    assert change["growth_rate_higher_pct"] == pytest.approx(
        float(cp.scaling_only(change["ecap_threshold_lower_pct"])), rel=0.05)


def test_weiss_fit_recovers_rheobase_and_chronaxie():
    pw = np.array(cp.PULSE_WIDTHS_MS)
    fit = cp.weiss_fit(pw, 2.0 * (1 + 0.25 / pw))
    assert fit["rheobase_ma"] == pytest.approx(2.0)
    assert fit["chronaxie_us"] == pytest.approx(250.0)


def test_closer_cord_lowers_threshold_and_steepens_growth(plant):
    far = cp.features(plant, cp.FAR_MM)
    previous = far
    for distance in (4.5, 4.0, 3.5, 3.0):
        here = cp.features(plant, distance)
        assert here["ecap_threshold_ma"] < previous["ecap_threshold_ma"]
        assert here["growth_rate_uv_per_ma"] > previous["growth_rate_uv_per_ma"]
        previous = here


def test_reported_posture_effect(plant):
    """The numbers in validation/README.md."""
    change = cp.change(cp.features(plant, cp.NEAR_MM), cp.features(plant, cp.FAR_MM))
    assert change["ecap_threshold_lower_pct"] == pytest.approx(64.7, abs=0.5)
    assert change["growth_rate_higher_pct"] == pytest.approx(290, abs=5)
    # more than rescaling the current alone would give: the recording gain rises too
    assert change["growth_rate_higher_pct"] > float(cp.scaling_only(change["ecap_threshold_lower_pct"]))


def test_reference_numbers_are_self_consistent():
    ref = json.loads(cp.REFERENCE.read_text())
    medians = ref["patients"]["median"]
    assert medians["supine"]["ecap_threshold_ma"] < medians["seated"]["ecap_threshold_ma"]
    assert medians["supine"]["growth_rate_uv_per_ma"] > medians["seated"]["growth_rate_uv_per_ma"]
    for quantity in ref["patients"]["mixed_model_supine_vs_seated"].values():
        low, high = quantity["ci95"]
        assert low < quantity["estimate"] < high


def test_saved_strength_duration_thresholds_fall_with_pulse_width():
    saved = json.loads(cp.STRENGTH_DURATION.read_text())
    assert np.all(np.diff(saved["threshold_ma_at_10pct"]) < 0)
    assert cp.weiss_fit(saved["pulse_width_ms"], saved["threshold_ma_at_10pct"])["chronaxie_us"] < 100


# --- the finite-element model ------------------------------------------------

@pytest.fixture(scope="module")
def fem():
    return cp.finite_element(json.loads(cp.REFERENCE.read_text()))


def test_finite_element_comparison_reproduces_the_reported_numbers(fem):
    reported = json.loads((cp.HERE / "results" / "comparison.json").read_text())["finite_element"]
    for label, pair in fem["pairs"].items():
        for key in ("ecap_threshold_lower_pct", "growth_rate_higher_pct"):
            assert pair[key] == pytest.approx(reported["pairs"][label][key])


def test_finite_element_threshold_drop_tracks_the_published_model(fem):
    # same pairs of dorsal CSF thickness as the published model
    for pair in fem["pairs"].values():
        assert pair["ecap_threshold_lower_pct"] == pytest.approx(pair["published_ecap_threshold_lower_pct"], abs=5.0)


def test_finite_element_growth_rate_rise_is_still_overstated(fem):
    # a documented failure: keep it visible until the model is fixed
    for pair in fem["pairs"].values():
        assert pair["growth_rate_higher_pct"] > 1.3 * pair["published_growth_rate_higher_pct"]
        assert pair["growth_rate_higher_pct"] > pair["scaling_only_growth_rate_higher_pct"]


def test_finite_element_growth_rates_fall_inside_the_patient_range(fem):
    patients = json.loads(cp.REFERENCE.read_text())["patients"]["all_datasets"]["growth_rate_uv_per_ma"]["range"]
    for posture in fem["postures"].values():
        assert patients[0] < posture["growth_rate_uv_per_ma"] < patients[1]


def test_layers_do_not_change_the_chronaxie():
    saved = json.loads(cp.STRENGTH_DURATION_FEM.read_text())
    fit = cp.weiss_fit(saved["pulse_width_ms"], saved["threshold_ma_at_10pct"])
    assert 15 < fit["chronaxie_us"] < 40          # a property of the fiber model, as in the uniform medium
