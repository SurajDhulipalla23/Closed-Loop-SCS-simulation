"""Physics checks behind the surrogate's input representation.

Run from the repository root after `nrnivmodl`:  pytest
"""
import numpy as np
import pytest

from surrogate import fields

DT = 0.005   # coarser than the dataset's step: these tests compare like with like


@pytest.fixture(scope="module")
def simulate():
    import nerve_3D
    from surrogate import simulate
    nerve_3D.load_mechanisms()
    return simulate


def monopolar(d_um, r_mm, sign=-1.0):
    return fields.point_source_field(fields.node_positions(d_um), fields.sources_for("monopolar", r_mm, sign=sign))


def test_normalize_separates_shape_and_scale():
    drive = fields.drive(np.stack([monopolar(9.0, 3.0), 4.0 * monopolar(9.0, 3.0)]))
    shape, scale = fields.normalize(drive)
    assert np.allclose(shape[0], shape[1])
    assert np.isclose(scale[1], 4.0 * scale[0])
    assert np.isclose(np.abs(shape).max(), 1.0)


def test_threshold_depends_on_node_potentials_not_diameter(simulate):
    phi = monopolar(9.0, 3.0)
    thresholds = [simulate.threshold(d, 0.0, phi, 0.1, dt=DT) for d in (6.0, 9.0, 16.0)]
    assert np.allclose(thresholds, thresholds[0], rtol=0.005)   # bisection resolution


def test_threshold_scales_inversely_with_field(simulate):
    phi = monopolar(9.0, 3.0)
    base = simulate.threshold(9.0, 0.0, phi, 0.1, dt=DT)
    scaled = simulate.threshold(9.0, 0.0, 3.0 * phi, 0.1, dt=DT)
    assert scaled == pytest.approx(base / 3.0, rel=0.01)   # bisection resolution


def test_cathodic_threshold_is_lower_than_anodic(simulate):
    cathodic = simulate.threshold(9.0, 0.0, monopolar(9.0, 3.0, -1.0), 0.1, dt=DT)
    anodic = simulate.threshold(9.0, 0.0, monopolar(9.0, 3.0, +1.0), 0.1, dt=DT)
    assert 2.0 < anodic / cathodic < 8.0


def test_threshold_rises_with_distance_and_falls_with_pulse_width(simulate):
    near = simulate.threshold(9.0, 0.0, monopolar(9.0, 2.0), 0.1, dt=DT)
    far = simulate.threshold(9.0, 0.0, monopolar(9.0, 5.0), 0.1, dt=DT)
    long_pulse = simulate.threshold(9.0, 0.0, monopolar(9.0, 5.0), 0.4, dt=DT)
    assert near < far
    assert long_pulse < far


# --- the committed model and dataset ---------------------------------------

@pytest.mark.parametrize("model", ["sweeney", "mrg"])
def test_a_threshold_search_leaves_no_fiber_behind(simulate, model):
    """A fiber left alive in NEURON is integrated with every later one, which
    made long runs slow down case by case."""
    from neuron import h
    import fiber_models
    d_um = 10.0
    z = fiber_models.get(model).node_positions(d_um, 0.0)
    phi = fields.point_source_field(z, fields.sources_for("monopolar", 3.0))
    before = len(list(h.allsec()))
    simulate._solve(dict(d_um=d_um, offset=0.0, phi=phi, pw_ms=0.1, model=model))
    assert len(list(h.allsec())) == before


@pytest.fixture(scope="module")
def trained():
    import json
    from surrogate import train
    splits = train.make_splits(train.load(train.HERE / "data" / "thresholds.npz"))
    reported = json.loads((train.HERE / "results" / "metrics.json").read_text())
    return train, train.load_ensemble(), splits, reported


def test_dataset_splits_match_the_write_up(trained):
    _, _, splits, reported = trained
    assert {name: len(d["y"]) for name, d in splits.items()} == reported["n"]
    assert reported["n"] == dict(train=9600, val=1200, id_test=1200,
                                 ood_tripolar=1500, ood_far=1500, ood_diameter=1500)


@pytest.mark.parametrize("split, limit_pct", [
    ("id_test", 0.2), ("ood_tripolar", 0.5), ("ood_diameter", 0.3), ("ood_far", 6.0)])
def test_saved_surrogate_reproduces_reported_error(trained, split, limit_pct):
    train, ensemble, splits, reported = trained
    data = splits[split]
    error = np.median(train.percent_error(ensemble.predict(data)[0], data["log_thr"]))
    assert error == pytest.approx(reported["splits"][split]["cnn"]["median_pct"], abs=0.02)
    assert error < limit_pct


def test_ensemble_is_less_certain_far_outside_training(trained):
    _, ensemble, splits, _ = trained
    spread = lambda name: np.median(ensemble.predict(splits[name])[1])
    assert spread("ood_far") > 20 * spread("id_test")


def test_surrogate_matches_neuron_on_a_fresh_case(trained, simulate):
    """End to end: a new field, a NEURON threshold at the dataset's time step,
    and the surrogate's prediction for it."""
    train, ensemble, _, _ = trained
    d_um, pw_ms = 10.0, 0.2
    phi = fields.point_source_field(fields.node_positions(d_um, 0.2),
                                    fields.sources_for("bipolar", 2.5, sep_mm=7.0))
    neuron_ma = simulate.threshold(d_um, 0.2, phi, pw_ms)
    drive = fields.drive(phi)
    shape, scale = fields.normalize(drive)
    case = dict(shape=shape, scale=scale, log_pw=np.log10([pw_ms]))
    surrogate_ma = 10 ** ensemble.predict(case)[0][0]
    assert surrogate_ma == pytest.approx(neuron_ma, rel=0.01)
