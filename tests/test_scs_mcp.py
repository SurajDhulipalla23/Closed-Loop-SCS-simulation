"""Checks for the MCP server: the tool functions, then the server itself
through an in-process MCP client. No NEURON needed."""
import asyncio

import mcp
import numpy as np
import pytest

from control import calibrated
from scs_mcp import tools


# --- tool functions -------------------------------------------------------------

SEATED, LYING = tools.plant().baseline, tools.plant().lying


def test_model_info_states_ranges_accuracy_and_the_caveat():
    info = tools.model_info()
    assert info["ecap_tools"]["csf_thickness_mm"] == [1.5, 5.0]
    assert info["ecap_tools"]["baseline_csf_thickness_mm"] == SEATED > info["ecap_tools"]["lying_csf_thickness_mm"]
    assert set(info["accuracy"]["fitted_to_patients"]) == {
        "ecap_threshold_seated_ma", "growth_rate_seated_uv_per_ma", "ecap_threshold_change", "growth_rate_change"}
    assert set(info["accuracy"]["predicted_not_fitted"]) == {"chronaxie_us", "rheobase_ma"}
    assert set(info["closed_loop_controllers"]) == set(tools.CONTROLLERS) | {"measurement_noise_uv"}
    assert "MRG" in info["summary"] and "calibrated" in info["summary"] and "not a medical device" in info["caveat"]


def test_the_tools_run_on_the_calibrated_simulator():
    from control import calibrated
    reference = calibrated.load()
    assert np.array_equal(tools.plant().thresholds_ma, reference.thresholds_ma)
    assert tools.plant().gain == reference.gain > 1 and tools.plant().cells is not None
    assert tools.default_programmed_ma() == pytest.approx(calibrated.operating_point(reference)[0], abs=0.01)


def test_simulate_ecap_matches_the_simulator():
    result = tools.simulate_ecap(4.5, SEATED, include_waveform=True)
    ecap, fraction = tools.plant().ecap(4.5, SEATED)
    assert result["ecap_uv"] == pytest.approx(ecap, abs=0.01)
    assert result["recruited_pct"] == pytest.approx(100 * fraction, abs=0.01)
    assert result["fibers_recruited"] == pytest.approx(fraction * tools.plant().fibers, rel=0.01)
    assert tools.simulate_ecap(4.5) == tools.simulate_ecap(4.5, SEATED)          # baseline by default
    wave = result["waveform"]
    assert len(wave["time_ms"]) == len(wave["potential_uv"]) <= 130


def test_sweep_returns_one_growth_curve_per_posture():
    result = tools.sweep([SEATED, LYING], 0, 6, 1)
    far, near = result["curves"]
    assert [p["current_ma"] for p in far["points"]] == list(np.arange(0, 6.01, 1))
    assert far["points"][0]["ecap_uv"] == 0
    assert near["ecap_threshold_ma"] < far["ecap_threshold_ma"]
    assert near["growth_rate_uv_per_ma"] > far["growth_rate_uv_per_ma"]
    assert near["discomfort_current_ma"] < far["discomfort_current_ma"]
    at_discomfort = tools.simulate_ecap(far["discomfort_current_ma"], SEATED)["ecap_uv"]
    assert at_discomfort == pytest.approx(tools.DISCOMFORT_UV, rel=0.02)


def test_the_growth_curve_reads_as_the_calibration_fitted_it():
    """The seated and lying features of the simulator are the fitted ones."""
    import json
    fitted = json.loads((tools.ROOT / "validation" / "results" / "calibration_mrg.json").read_text())["with_anatomy"]
    seated, lying = tools.growth_features(SEATED), tools.growth_features(LYING)
    patients = {name: row["patients"] for name, row in fitted["fit"].items()}
    assert seated["ecap_threshold_ma"] == pytest.approx(patients["ecap_threshold_seated_ma"], rel=0.35)
    drop = 100 * (lying["ecap_threshold_ma"] / seated["ecap_threshold_ma"] - 1)
    rise = 100 * (lying["growth_rate_uv_per_ma"] / seated["growth_rate_uv_per_ma"] - 1)
    assert drop == pytest.approx(patients["ecap_threshold_change"], abs=5)
    assert rise == pytest.approx(patients["growth_rate_change"], abs=25)


@pytest.mark.parametrize("target_type, target, key", [("ecap_uv", 10.0, "ecap_uv"),
                                                      ("recruited_pct", 1.0, "recruited_pct")])
def test_proposed_current_is_the_smallest_that_reaches_the_target(target_type, target, key):
    proposal = tools.propose_settings(target, target_type, [SEATED, LYING])["proposals"]
    for p in proposal:
        assert p["feasible"] and p[key] >= target - 0.01
        below = tools.simulate_ecap(p["current_ma"] - 0.06, p["csf_thickness_mm"])
        assert below[key] < target
    assert proposal[1]["current_ma"] < proposal[0]["current_ma"]        # closer cord needs less


def test_proposal_reports_what_a_moving_cord_would_do():
    p = tools.propose_settings(10, csf_thicknesses_mm=[3.0], csf_tolerance_mm=0.5)["proposals"][0]
    moved = p["if_cord_moves_with_current_fixed"]
    assert moved["closer"]["csf_thickness_mm"] == 2.5 and moved["farther"]["csf_thickness_mm"] == 3.5
    assert moved["closer"]["ecap_uv"] > p["ecap_uv"] > moved["farther"]["ecap_uv"]
    assert 0 < p["fraction_of_discomfort_current"] < 1


def test_unreachable_target_is_reported_not_guessed():
    p = tools.propose_settings(5000, "ecap_uv", [SEATED], max_current_ma=10)["proposals"][0]
    assert p["feasible"] is False
    assert p["at_max_current"]["current_ma"] == 10


def test_closed_loop_trial_beats_fixed_current():
    closed = tools.run_closed_loop("proportional_step")
    fixed = tools.run_closed_loop("fixed_current")
    assert closed["pulses"] == fixed["pulses"] == 3000
    assert closed["target_ecap_uv"] == pytest.approx(0.5 * tools.DISCOMFORT_UV, abs=0.1)
    assert 0.5 < closed["programmed_as_fraction_of_discomfort"] < 1
    assert closed["metrics"]["in_window_pct"] > 70 > 40 > fixed["metrics"]["in_window_pct"]
    assert closed["metrics"]["overstimulated_pct"] < 3 < 25 < fixed["metrics"]["overstimulated_pct"]
    assert closed["metrics"]["rms_error_pct"] < 0.05 * fixed["metrics"]["rms_error_pct"]
    assert len(closed["trace"]["time_s"]) == len(closed["trace"]["ecap_uv"]) <= 160


def test_closed_loop_accepts_a_custom_posture_profile():
    result = tools.run_closed_loop("proportional_step", target_ecap_uv=10,
                                   csf_profile=[[0, SEATED], [4, LYING], [8, LYING]], noise_uv=0)
    assert result["pulses"] == 400 and result["scenario"] == "custom profile"
    assert result["trace"]["csf_thickness_mm"][-1] == pytest.approx(LYING, abs=0.02)
    assert result["trace"]["ecap_uv"][-1] == pytest.approx(10, rel=0.2)


def test_threshold_controller_only_takes_current_away_unless_allowed():
    capped = tools.run_closed_loop("ecap_thresholds")
    free = tools.run_closed_loop("ecap_thresholds", may_exceed_programmed=True)
    fixed = tools.run_closed_loop("fixed_current")
    assert capped["metrics"]["current_max_ma"] == capped["programmed_ma"] < free["metrics"]["current_max_ma"]
    assert capped["metrics"]["overstimulated_pct"] < 0.5 * fixed["metrics"]["overstimulated_pct"]
    assert capped["thresholds"]["upper_ecap_uv"] == pytest.approx(1.1 * capped["target_ecap_uv"], abs=0.1)


def test_threshold_controller_works_with_no_ecap_at_rest():
    quiet = dict(programmed_ma=2.0, upper_ecap_uv=20, lower_ecap_uv=10)        # below the ECAP threshold at rest
    assert tools.simulate_ecap(2.0)["ecap_uv"] == 0 < tools.simulate_ecap(2.0, LYING)["ecap_uv"]
    result = tools.run_closed_loop("ecap_thresholds", **quiet)
    assert result["target_ecap_uv"] is None and "in_window_pct" not in result["metrics"]
    assert result["metrics"]["above_upper_threshold_pct"] < 10
    assert result["metrics"]["current_min_ma"] < 2.0 == result["metrics"]["current_max_ma"]
    with pytest.raises(tools.ModelInputError):
        tools.run_closed_loop("proportional_step", programmed_ma=2.0)        # nothing to hold


def test_fiber_thresholds_follow_the_physics_and_flag_extrapolation():
    pytest.importorskip("torch")
    result = tools.fiber_thresholds([9.0], [2.0, 4.4], [0.1, 0.3], "monopolar")
    by = {(r["csf_thickness_mm"], r["pulse_width_ms"]): r["threshold_ma"] for r in result["thresholds"]}
    assert by[(2.0, 0.1)] < by[(4.4, 0.1)]            # closer is easier
    assert by[(2.0, 0.3)] < by[(2.0, 0.1)]            # longer pulse is easier
    assert all(r["outside_trained_range"] == [] for r in result["thresholds"])
    assert result["fiber_site"]["from_lead_axis_mm"]["2.0"] < result["fiber_site"]["from_lead_axis_mm"]["4.4"]
    shallow = tools.fiber_thresholds([9.0], configuration="monopolar")["thresholds"][0]["threshold_ma"]
    assert tools.fiber_thresholds([9.0], configuration="monopolar", depth_mm=1.8)["thresholds"][0]["threshold_ma"] > shallow
    assert tools.fiber_thresholds([14.0], configuration="monopolar")["thresholds"][0]["threshold_ma"] < shallow
    guarded = tools.fiber_thresholds([14.0], [3.2], [0.1, 0.45])["thresholds"]       # the default configuration
    assert guarded[0]["outside_trained_range"] == []                                # the calibration's own case
    assert guarded[1]["outside_trained_range"] == ["pulse width"]                   # longer than it was trained on there


def test_fiber_thresholds_cover_both_fibers_and_both_pulse_shapes():
    pytest.importorskip("torch")
    case = ([9.0], [2.0], [0.1], "monopolar")
    one = lambda **options: tools.fiber_thresholds(*case, **options)["thresholds"][0]
    default = tools.fiber_thresholds(*case)
    assert "sensory" in default["fiber_model"] and default["pulse"].startswith("biphasic")
    assert default["thresholds"][0] == one(fiber_model=calibrated.MODEL, pulse="biphasic")
    biphasic, single = one(fiber_model="mrg"), one(fiber_model="mrg", pulse="single_phase")
    assert 1.05 < biphasic["threshold_ma"] / single["threshold_ma"] < 1.3            # the second phase costs
    assert one(fiber_model="mrg", anodic=True)["threshold_ma"] != biphasic["threshold_ma"]
    assert one(fiber_model="mrg", pulse="single_phase", anodic=True)["threshold_ma"] > single["threshold_ma"]
    unseen = tools.fiber_thresholds([9.0], [3.2], [0.1], fiber_model="mrg", pulse="single_phase")["thresholds"][0]
    assert unseen["outside_trained_range"] == ["pulse shape"]        # one phase with the guarded cathode: never trained on
    with pytest.raises(tools.ModelInputError):
        one(fiber_model="mrg_sensory", pulse="single_phase")         # that network knows the biphasic pulse only
    with pytest.raises(tools.ModelInputError):
        one(fiber_model="sweeney")


def test_fiber_thresholds_agree_with_the_simulator_population():
    pytest.importorskip("torch")
    from control.plant import EcapPlant
    p = EcapPlant(calibrated.BASE_PATH)                                    # the same fiber, biphasic pulse, 0.1 ms
    fiber = int(np.argmin(np.abs(p.diameters[:30] - 9.0)))                 # a fiber of the first site
    predicted = tools.fiber_thresholds([float(p.diameters[fiber])], [3.25])["thresholds"][0]["threshold_ma"]
    assert predicted == pytest.approx(float(p.thresholds(3.25)[fiber]), rel=0.01)


@pytest.mark.parametrize("call", [
    lambda: tools.simulate_ecap(5.0, 9.0),
    lambda: tools.simulate_ecap(80.0, 3.2),
    lambda: tools.sweep([3.2], 0, 20, 0.001),
    lambda: tools.sweep([], 0, 5, 1),
    lambda: tools.propose_settings(10, "volts"),
    lambda: tools.propose_settings(150, "recruited_pct"),
    lambda: tools.run_closed_loop("pid"),
    lambda: tools.run_closed_loop(csf_profile=[[0, 3.2], [5, 9.0]]),
    lambda: tools.run_closed_loop("ecap_thresholds", upper_ecap_uv=10, lower_ecap_uv=20),
    lambda: tools.fiber_thresholds(configuration="quadripolar"),
    lambda: tools.fiber_thresholds(depth_mm=9.0),
    lambda: tools.fiber_thresholds([3.0]),
])
def test_unsupported_inputs_are_rejected(call):
    with pytest.raises(tools.ModelInputError):
        call()


# --- the server, through an MCP client --------------------------------------------

def _session(interaction):
    from scs_mcp.server import server

    async def run():
        async with mcp.Client(server) as client:
            return await interaction(client)
    return asyncio.run(run())


def test_server_lists_six_read_only_tools_with_descriptions():
    listed = _session(lambda client: client.list_tools())
    assert sorted(t.name for t in listed.tools) == ["fiber_thresholds", "model_info", "propose_settings",
                                                    "run_closed_loop", "simulate_ecap", "sweep"]
    for tool in listed.tools:
        assert tool.annotations.read_only_hint is True
        assert len(tool.description) > 60
    schema = next(t for t in listed.tools if t.name == "propose_settings").input_schema
    assert schema["required"] == ["target"]


def test_server_returns_structured_results():
    result = _session(lambda client: client.call_tool(
        "propose_settings", {"target": 10, "csf_thicknesses_mm": [3.2]}))
    assert result.is_error is False
    proposal = result.structured_content["proposals"][0]
    assert proposal == tools.propose_settings(10, csf_thicknesses_mm=[3.2])["proposals"][0]


def test_server_reports_a_rejected_argument_as_a_readable_tool_error():
    result = _session(lambda client: client.call_tool("simulate_ecap", {"current_ma": 5, "csf_thickness_mm": 9}))
    assert result.is_error is True
    assert "between 1.5 and 5.0 mm" in result.content[0].text
