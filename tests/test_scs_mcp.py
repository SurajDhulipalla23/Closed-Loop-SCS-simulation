"""Checks for the MCP server: the tool functions, then the server itself
through an in-process MCP client. No NEURON needed."""
import asyncio

import mcp
import numpy as np
import pytest

from scs_mcp import tools


# --- tool functions -------------------------------------------------------------

def test_model_info_states_ranges_accuracy_and_the_caveat():
    info = tools.model_info()
    assert info["ecap_tools"]["csf_thickness_mm"] == [1.5, 5.25]
    assert info["ecap_tools"]["baseline_csf_thickness_mm"] == 3.2
    assert len(info["accuracy"]["simulator_vs_full_model"]) == 6
    assert set(info["closed_loop_controllers"]) == set(tools.CONTROLLERS)
    assert "finite-element" in info["summary"] and "not a medical device" in info["caveat"]


def test_the_tools_run_on_the_finite_element_simulator():
    from control import plant_fem
    from control.plant import EcapPlant
    assert tools.plant().posture_range == EcapPlant(plant_fem.DATA_PATH).posture_range == (1.5, 5.25)
    assert np.array_equal(tools.plant().thresholds_ma, EcapPlant(plant_fem.DATA_PATH).thresholds_ma)


def test_simulate_ecap_matches_the_simulator():
    result = tools.simulate_ecap(13.4, 3.2, include_waveform=True)
    ecap, fraction = tools.plant().ecap(13.4, 3.2)
    assert result["ecap_uv"] == pytest.approx(ecap, abs=0.01)
    assert result["recruited_pct"] == pytest.approx(100 * fraction, abs=0.01)
    assert tools.simulate_ecap(13.4) == tools.simulate_ecap(13.4, 3.2)          # baseline by default
    wave = result["waveform"]
    assert len(wave["time_ms"]) == len(wave["potential_uv"]) <= 130


def test_sweep_returns_one_growth_curve_per_posture():
    result = tools.sweep([4.4, 2.0], 0, 20, 2)
    far, near = result["curves"]
    assert [p["current_ma"] for p in far["points"]] == list(np.arange(0, 20.01, 2))
    assert far["points"][0]["ecap_uv"] == 0
    assert near["ecap_threshold_ma"] < far["ecap_threshold_ma"]
    assert near["growth_rate_uv_per_ma"] > far["growth_rate_uv_per_ma"]
    assert near["perception_current_ma"] < far["perception_current_ma"]


@pytest.mark.parametrize("target_type, target, key", [("ecap_uv", 90.0, "ecap_uv"),
                                                      ("recruited_pct", 20.0, "recruited_pct")])
def test_proposed_current_is_the_smallest_that_reaches_the_target(target_type, target, key):
    proposal = tools.propose_settings(target, target_type, [3.2, 2.0])["proposals"]
    for p in proposal:
        assert p["feasible"] and p[key] >= target
        below = tools.simulate_ecap(p["current_ma"] - 0.06, p["csf_thickness_mm"])
        assert below[key] < target
    assert proposal[1]["current_ma"] < proposal[0]["current_ma"]        # closer cord needs less


def test_proposal_reports_what_a_moving_cord_would_do():
    p = tools.propose_settings(90, csf_thicknesses_mm=[3.0], csf_tolerance_mm=0.5)["proposals"][0]
    moved = p["if_cord_moves_with_current_fixed"]
    assert moved["closer"]["csf_thickness_mm"] == 2.5 and moved["farther"]["csf_thickness_mm"] == 3.5
    assert moved["closer"]["ecap_uv"] > p["ecap_uv"] > moved["farther"]["ecap_uv"]


def test_unreachable_target_is_reported_not_guessed():
    p = tools.propose_settings(5000, "ecap_uv", [3.2], max_current_ma=10)["proposals"][0]
    assert p["feasible"] is False
    assert p["at_max_current"]["current_ma"] == 10


def test_closed_loop_trial_beats_fixed_current():
    closed = tools.run_closed_loop("proportional_step")
    fixed = tools.run_closed_loop("fixed_current")
    assert closed["pulses"] == fixed["pulses"] == 3000
    assert closed["programmed_as_multiple_of_perception"] == pytest.approx(1.2, abs=0.01)
    assert closed["metrics"]["in_window_pct"] > 95 > 75 > fixed["metrics"]["in_window_pct"]
    assert tools.run_closed_loop("fixed_step")["metrics"]["in_window_pct"] > 90
    assert len(closed["trace"]["time_s"]) == len(closed["trace"]["ecap_uv"]) <= 160


def test_closed_loop_accepts_a_custom_posture_profile():
    result = tools.run_closed_loop("proportional_step", target_ecap_uv=90,
                                   csf_profile=[[0, 3.2], [4, 2.0], [8, 2.0]], noise_uv=0)
    assert result["pulses"] == 400 and result["scenario"] == "custom profile"
    assert result["trace"]["csf_thickness_mm"][-1] == pytest.approx(2.0, abs=0.02)
    assert result["trace"]["ecap_uv"][-1] == pytest.approx(90, rel=0.2)


def test_threshold_controller_only_takes_current_away_unless_allowed():
    capped = tools.run_closed_loop("ecap_thresholds")
    free = tools.run_closed_loop("ecap_thresholds", may_exceed_programmed=True)
    fixed = tools.run_closed_loop("fixed_current")
    assert capped["metrics"]["current_max_ma"] == capped["programmed_ma"] < free["metrics"]["current_max_ma"]
    assert capped["metrics"]["overstimulated_pct"] < 1 < fixed["metrics"]["overstimulated_pct"]
    assert capped["thresholds"]["upper_ecap_uv"] == pytest.approx(1.1 * capped["target_ecap_uv"], abs=0.1)


def test_threshold_controller_works_with_no_ecap_at_rest():
    quiet = dict(programmed_ma=6.8, upper_ecap_uv=20, lower_ecap_uv=10)        # below the ECAP threshold at rest
    assert tools.simulate_ecap(6.8)["ecap_uv"] == 0
    result = tools.run_closed_loop("ecap_thresholds", **quiet)
    assert result["target_ecap_uv"] is None and "in_window_pct" not in result["metrics"]
    assert result["metrics"]["above_upper_threshold_pct"] < 5
    assert result["metrics"]["current_min_ma"] < 6.8 == result["metrics"]["current_max_ma"]
    with pytest.raises(tools.ModelInputError):
        tools.run_closed_loop("proportional_step", programmed_ma=6.8)        # nothing to hold


def test_fiber_thresholds_follow_the_physics_and_flag_extrapolation():
    pytest.importorskip("torch")
    result = tools.fiber_thresholds([9.0], [2.0, 4.4], [0.1, 0.3])
    by = {(r["csf_thickness_mm"], r["pulse_width_ms"]): r["threshold_ma"] for r in result["thresholds"]}
    assert by[(2.0, 0.1)] < by[(4.4, 0.1)]            # closer is easier
    assert by[(2.0, 0.3)] < by[(2.0, 0.1)]            # longer pulse is easier
    assert all(r["outside_trained_range"] == [] for r in result["thresholds"])
    assert result["fiber_site"]["from_lead_axis_mm"]["2.0"] < result["fiber_site"]["from_lead_axis_mm"]["4.4"]
    deep = tools.fiber_thresholds([9.0], depth_mm=1.8)["thresholds"][0]["threshold_ma"]
    assert deep > tools.fiber_thresholds([9.0])["thresholds"][0]["threshold_ma"]          # deeper is harder
    assert tools.fiber_thresholds(anodic=True)["thresholds"][0]["threshold_ma"] > by[(2.0, 0.1)]
    far = tools.fiber_thresholds([14.0], [3.2], [0.1], "guarded_cathode")["thresholds"][0]
    assert set(far["outside_trained_range"]) == {"configuration", "diameter"}


def test_fiber_thresholds_agree_with_the_simulator_population():
    pytest.importorskip("torch")
    p = tools.plant()
    fiber = int(np.argmin(np.abs(p.diameters[:20] - 9.0)))                 # a fiber of the first site
    predicted = tools.fiber_thresholds([float(p.diameters[fiber])], [3.25])["thresholds"][0]["threshold_ma"]
    assert predicted == pytest.approx(float(p.thresholds(3.25)[fiber]), rel=0.03)   # differs only in node alignment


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
    lambda: tools.fiber_thresholds(depth_mm=5.0),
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
        "propose_settings", {"target": 90, "csf_thicknesses_mm": [3.2]}))
    assert result.is_error is False
    proposal = result.structured_content["proposals"][0]
    assert proposal == tools.propose_settings(90, csf_thicknesses_mm=[3.2])["proposals"][0]


def test_server_reports_a_rejected_argument_as_a_readable_tool_error():
    result = _session(lambda client: client.call_tool("simulate_ecap", {"current_ma": 5, "csf_thickness_mm": 9}))
    assert result.is_error is True
    assert "between 1.5 and 5.25 mm" in result.content[0].text
