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


# --- the sensory variant ---------------------------------------------------------

def test_sensory_variant_rests_where_the_published_model_does():
    from mrg import validate
    state = validate.resting_state(10.0, watch_ms=5.0)
    assert state["rest_mv"]["node"] == pytest.approx(mrg.SENSORY_V_REST, abs=0.01)
    assert state["rest_mv"]["stin"] > state["rest_mv"]["node"] + 1.5      # Ih holds the internode above the node
    assert state["largest_drift_mv"] < 0.01


def test_sensory_variant_conducts_and_recovers_faster_than_the_mrg_fiber():
    from mrg import validate
    sensory = validate.propagation(10.0, 0.0025, fiber_models.get("mrg_sensory"))
    motor = validate.propagation(10.0, 0.0025)
    assert 40 < sensory["velocity_m_per_s"] < 60
    assert sensory["half_width_ms"] < motor["half_width_ms"]              # fast potassium channels at the node


def test_sensory_variant_has_the_shorter_chronaxie():
    from mrg import validate
    from surrogate import simulate
    row = validate.strength_duration(11.0, 0, 3.2, (0.1, 0.3), ("mrg", "mrg_sensory"), simulate.GAP_MS)
    ratio = {name: row[name]["threshold_ma"][0] / row[name]["threshold_ma"][1] for name in ("mrg", "mrg_sensory")}
    assert ratio["mrg_sensory"] < 0.98 * ratio["mrg"]                     # gains less from a longer pulse
    assert row["mrg_sensory"]["chronaxie_us"] < 0.9 * row["mrg"]["chronaxie_us"]


def test_second_phase_raises_the_threshold_in_neuron():
    from fem import fields, population
    from surrogate import simulate
    field = fields.load(fields.DORSAL_HALF_PATH)
    offset = fiber_models.get("mrg").node_offset(9.0)
    phi = population.stimulus(field, np.array([9.0]), np.array([offset]), np.array([0]), 3.2, model="mrg")[0]
    one = simulate.threshold(9.0, offset, phi, 0.1, model="mrg")
    two = simulate.threshold(9.0, offset, phi, 0.1, model="mrg", gap_ms=simulate.GAP_MS)
    assert 1.05 < two / one < 1.35


def test_pulse_shape_surrogate_is_as_accurate_for_either_pulse():
    from pathlib import Path
    saved = json.loads((Path(mrg.__file__).parent / "results" / "surrogate_pulse_shape.json").read_text())
    for name in ("test", "unseen_configuration", "unseen_sites"):
        row = saved["sets"][name]
        assert row["cathodic"]["median_pct"] < 1.5 and row["biphasic"]["median_pct"] < 1.5
        assert row["biphasic"]["p95_pct"] < 5
        # a network that has only seen one phase is several times worse on biphasic pulses
        assert row["biphasic_ignoring_second_phase"]["median_pct"] > 4 * row["biphasic"]["median_pct"]
    effect = saved["second_phase_changes_threshold"]["cathodic_first"]
    assert 5 < effect["median_pct"] < 20


def test_sensory_surrogate_is_accurate():
    from pathlib import Path
    saved = json.loads((Path(mrg.__file__).parent / "results" / "surrogate_sensory.json").read_text())
    for name in ("test", "unseen_sites"):
        assert saved["sets"][name]["biphasic"]["median_pct"] < 1.0
        assert saved["sets"][name]["biphasic"]["p95_pct"] < 5
    # an electrode configuration it never saw is where it is weakest, as for the MRG fiber
    unseen = saved["sets"]["unseen_configuration"]["biphasic"]
    assert saved["sets"]["test"]["biphasic"]["median_pct"] < unseen["median_pct"] < 3


def test_more_neuron_runs_remove_the_large_errors_more_than_the_typical_one():
    from pathlib import Path
    saved = json.loads((Path(mrg.__file__).parent / "results" / "learning_curve.json").read_text())
    rows = saved["sizes"]
    assert [row["n_train"] for row in rows] == [90, 180, 360, 720, 1440, 2880]
    for name in ("test", "unseen_configuration", "unseen_sites"):
        median = [row[name]["median_pct"] for row in rows]
        tail = [row[name]["p95_pct"] for row in rows]
        assert median[0] < 1.6 and median[-1] < 1.0            # 90 thresholds are already within 1.6%
        assert median[0] / median[-1] < 2.0 < tail[0] / tail[-1]
        assert max(row[name]["max_pct"] for row in rows[:3]) > 1.5 * rows[-1][name]["max_pct"]


def test_saved_biphasic_surrogates_match_neuron_on_a_fresh_case():
    """One guarded-cathode threshold neither ensemble has seen, biphasic pulse, against NEURON."""
    from control import plant_fem
    from fem import fields, population
    from surrogate import simulate
    from validation.population import CONFIGURATIONS
    field = fields.load(fields.DORSAL_HALF_PATH)
    contacts = CONFIGURATIONS["clinical"]["contacts"]
    d_um, site, pw_ms, posture = 10.4, 11, 0.2, 5                          # posture: index of a solved CSF thickness
    for name in ("mrg", "mrg_sensory"):
        offset = fiber_models.get(name).node_offset(d_um)
        predicted = plant_fem.surrogate_thresholds(field, np.array([d_um]), np.array([offset]), np.array([site]),
                                                   contacts, name, pw_ms, biphasic=True)[0, posture]
        phi = population.stimulus(field, np.array([d_um]), np.array([offset]), np.array([site]),
                                  field.dcsf[posture], contacts, name)[0]
        assert predicted == pytest.approx(
            simulate.threshold(d_um, offset, phi, pw_ms, model=name, gap_ms=simulate.GAP_MS), rel=0.04)


# --- the networks the calibration uses ---------------------------------------------

def test_population_cases_keep_every_fifth_fiber_out_of_training():
    from mrg import surrogate
    cases = surrogate.population_cases("mrg", 80, 40)
    held = surrogate.population_held_out(1410)
    assert held.sum() == 282
    for case in cases:
        assert held[case["fiber_index"]] == (case["split"] == "population_test")
        assert case["family"] == "guarded cathode" and case["sign"] == -1.0 and case["gap_ms"] > 0
        assert surrogate.POPULATION_PW_MS[0] <= case["pw_ms"] <= surrogate.POPULATION_PW_MS[1]
    share = np.mean([case["most_excitable"] for case in cases])
    assert 0.5 <= share < 0.75                       # half drawn from the most excitable fifth, plus chance


@pytest.mark.parametrize("fiber", ["mrg", "mrg_sensory"])
def test_population_cases_fix_the_patients_configuration_and_cost_nothing_elsewhere(fiber):
    from mrg import surrogate
    saved = json.loads(surrogate.POPULATION_RESULTS_PATHS[fiber].read_text())
    assert saved["n"]["population_fibers_never_trained_on"] > 120
    for name in ("population", "population_most_excitable"):
        row = saved["sets"][name]
        assert row["with_population_cases"]["median_pct"] < 0.6
        assert row["with_population_cases"]["median_pct"] < 0.75 * row["general_network"]["median_pct"]
    for name in ("test", "unseen_sites"):
        row = saved["sets"][name]
        assert row["with_population_cases"]["median_pct"] < 1.25 * row["general_network"]["median_pct"]


@pytest.mark.parametrize("fiber", ["mrg", "mrg_sensory"])
def test_calibration_network_reproduces_the_pulse_width_response_of_neuron(fiber):
    from validation import pulse_shape
    saved = json.loads(pulse_shape.check_path(fiber).read_text())
    truth = saved["neuron"]["chronaxie_us"]["median"]
    assert abs(saved["calibration_network"]["chronaxie_us"]["median"] - truth) < 0.06 * truth
    assert abs(saved["calibration_network"]["chronaxie_error_us"]) < abs(saved["general_network"]["chronaxie_error_us"])
    assert saved["calibration_network"]["median_abs_error_pct"] < 0.6
