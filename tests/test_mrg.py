"""Checks for the MRG fiber model and the switch between the two fiber models."""
import json

import numpy as np
import pytest

import fiber_models
from mrg import fiber as mrg
from surrogate import fields as windows

neuron = pytest.importorskip("neuron")


@pytest.fixture(scope="module", autouse=True)
def mechanisms():
    import nerve_3D
    nerve_3D.load_mechanisms()


# --- geometry (no NEURON) -----------------------------------------------------

@pytest.mark.parametrize("d_um", [5.7, 8.7, 10.0, 16.0, 9.4, 13.3])
def test_compartments_add_up_to_one_internode(d_um):
    kinds, lengths, centres = mrg.compartments(d_um)
    assert kinds.count("node") == 1 and kinds.count("mysa") == 2 and kinds.count("flut") == 2
    assert kinds.count("stin") == mrg.STIN_PER_INTERNODE and len(kinds) == mrg.PER_INTERNODE
    assert lengths.sum() == pytest.approx(mrg.geometry(d_um)["internode"])
    assert kinds == [kinds[0]] + kinds[:0:-1]                        # mirrored about the middle
    assert np.all(np.diff(centres) > 0) and centres[0] == 0


def test_geometry_is_the_published_table_at_the_published_diameters():
    g = mrg.geometry(10.0)
    assert (g["axon_d"], g["node_d"], g["internode"], g["lamellae"]) == (6.9, 3.3, 1150.0, 120.0)
    between = mrg.geometry(10.75)
    assert 6.9 < between["axon_d"] < 8.1 and 1150 < between["internode"] < 1250
    with pytest.raises(ValueError):
        mrg.geometry(5.0)


def test_compartment_positions_put_nodes_where_they_were_asked_for():
    nodes = fiber_models.get("mrg").node_positions(10.0, 0.2)
    z = mrg.compartment_positions(10.0, nodes)
    assert len(z) == mrg.PER_INTERNODE * (len(nodes) - 1) + 1
    assert np.allclose(z[::mrg.PER_INTERNODE], nodes) and np.all(np.diff(z) > 0)


def test_sweeney_model_keeps_its_node_grid():
    model = fiber_models.get("sweeney")
    assert np.allclose(model.node_positions(9.3, -0.3), windows.node_positions(9.3, -0.3))
    assert model.internode_mm(9.3) == pytest.approx(0.93)
    assert -0.5 <= model.node_offset(9.3) < 0.5 and -0.5 <= fiber_models.get("mrg").node_offset(9.3) < 0.5


# --- the fiber in NEURON -------------------------------------------------------

@pytest.fixture(scope="module")
def launched():
    from mrg import validate
    return validate.propagation(10.0, fiber_models.get("mrg").dt)


def test_action_potential_propagates_at_a_mammalian_velocity(launched):
    # large myelinated fibers conduct at roughly 4.5 to 6 m/s per um of diameter
    assert 45 < launched["velocity_m_per_s"] < 60


def test_action_potential_has_the_models_shape(launched):
    assert 15 < launched["peak_mv"] < 40
    assert 0.2 < launched["half_width_ms"] < 0.45
    assert launched["afterpotential_mv"] > 1.0          # the depolarizing afterpotential


def test_current_leaving_through_the_myelin_agrees_with_charge_conservation():
    from mrg import validate
    check = validate.membrane_current_check(9.0)
    assert check["largest_relative_difference"] < 1e-6
    assert check["net_current_over_largest"] < 1e-9      # a fiber is not a net source of current


def test_mrg_fiber_is_more_excitable_and_has_a_longer_chronaxie():
    from fem import fields, population
    from surrogate import simulate
    field = fields.load(fields.DORSAL_HALF_PATH)
    thresholds = {}
    for name in ("mrg", "sweeney"):
        offset = fiber_models.get(name).node_offset(9.0)
        phi = population.stimulus(field, np.array([9.0]), np.array([offset]), np.array([0]), 3.2, model=name)[0]
        fiber = simulate.ThresholdFiber(9.0, offset, name)
        thresholds[name] = [fiber.threshold(phi, pw) for pw in (0.1, 0.3)]
        del fiber
    assert thresholds["mrg"][0] < 0.7 * thresholds["sweeney"][0]
    # tripling the pulse width helps the MRG fiber far more than the Sweeney fiber
    assert thresholds["mrg"][0] / thresholds["mrg"][1] > 1.8
    assert thresholds["sweeney"][0] / thresholds["sweeney"][1] < 1.3


def test_field_given_at_the_nodes_is_enough():
    """Thresholds are computed from the field at the nodes, interpolated to
    the compartments between them. Against the field evaluated at every
    compartment, the threshold barely moves."""
    from fem import fields
    from neuron import h
    from surrogate import simulate
    field = fields.load(fields.DORSAL_HALF_PATH)
    model = fiber_models.get("mrg")
    fiber = simulate.ThresholdFiber(11.0, 0.3, "mrg")
    at_nodes = -field.potential(fiber.fiber.node_z, 0, 2.0)
    threshold = fiber.threshold(at_nodes, 0.1)
    everywhere = -field.potential(fiber.fiber.z, 0, 2.0)

    def fires(amplitude):
        h.dt = model.dt
        h.finitialize(mrg.V_REST)
        fiber.fiber.set_field(amplitude * everywhere)
        h.continuerun(0.1)
        fiber.fiber.set_field(0 * everywhere)
        h.continuerun(2.1)
        return any(d.n > 0 for d in fiber.detectors)

    assert not fires(0.99 * threshold) and fires(1.01 * threshold)


# --- saved results --------------------------------------------------------------

def test_reported_implementation_checks():
    from pathlib import Path
    saved = json.loads((Path(mrg.__file__).parent / "results" / "validation.json").read_text())
    per_um = [row["velocity_m_per_s"] / float(d) for d, row in saved["by_diameter"].items()]
    assert min(per_um) > 3.8 and max(per_um) < 6.0
    assert np.all(np.diff([row["velocity_m_per_s"] for row in saved["by_diameter"].values()]) > 0)
    used, finest = saved["time_step"][f"{saved['time_step_ms']:g}"], saved["time_step"]["0.0005"]
    assert used["threshold_ma"] == pytest.approx(finest["threshold_ma"], rel=0.012)
    assert used["velocity_m_per_s"] == pytest.approx(finest["velocity_m_per_s"], rel=0.05)
    for row in saved["strength_duration"]:
        assert row["mrg"]["chronaxie_us"] > 5 * row["sweeney"]["chronaxie_us"]


def test_diameter_input_is_what_makes_the_mrg_surrogate_transfer():
    from pathlib import Path
    saved = json.loads((Path(mrg.__file__).parent / "results" / "surrogate.json").read_text())
    sets = saved["sets"]
    assert saved["n"]["train"] >= 2500
    for name in ("test", "unseen_configuration", "unseen_sites"):
        assert sets[name]["with_diameter"]["median_pct"] < 1.5
        assert sets[name]["with_diameter"]["p95_pct"] < 4
        assert sets[name]["without_diameter"]["median_pct"] > 2 * sets[name]["with_diameter"]["median_pct"]
    assert sets["unseen_configuration"]["without_diameter"]["median_pct"] > 20


def test_saved_mrg_surrogate_matches_neuron_on_a_fresh_case():
    """One threshold the ensemble has never seen, guarded cathode, against NEURON."""
    from fem import fields, population
    from surrogate import fields as windows, simulate, train
    from validation.population import CONFIGURATIONS
    model = fiber_models.get("mrg")
    field = fields.load(fields.DORSAL_HALF_PATH)
    d_um, site, dcsf, pw_ms = 11.3, 8, 2.75, 0.15
    offset = model.node_offset(d_um)
    phi = population.stimulus(field, np.array([d_um]), np.array([offset]), np.array([site]), dcsf,
                              CONFIGURATIONS["clinical"]["contacts"], "mrg")
    shape, scale = windows.normalize(windows.drive(phi))
    log_thr, _ = train.load_ensemble(model.surrogate_path).predict(
        dict(shape=shape, scale=scale, d_um=np.array([d_um]), log_pw=np.array([np.log10(pw_ms)])))
    assert 10 ** log_thr[0] == pytest.approx(simulate.threshold(d_um, offset, phi[0], pw_ms, model="mrg"), rel=0.04)
