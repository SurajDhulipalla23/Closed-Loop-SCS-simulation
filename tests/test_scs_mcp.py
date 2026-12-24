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
    assert info["ecap_tools"]["lead_to_cord_distance_mm"] == [2.5, 5.5]
    assert len(info["accuracy"]["simulator_vs_full_model"]) == 5
    assert "not a medical device" in info["caveat"]


def test_simulate_ecap_matches_the_simulator():
    result = tools.simulate_ecap(5.5, 5.0, include_waveform=True)
    ecap, fraction = tools.plant().ecap(5.5, 5.0)
    assert result["ecap_uv"] == pytest.approx(ecap, abs=0.01)
    assert result["recruited_pct"] == pytest.approx(100 * fraction, abs=0.01)
    wave = result["waveform"]
    assert len(wave["time_ms"]) == len(wave["potential_uv"]) <= 130


def test_sweep_returns_one_growth_curve_per_distance():
    result = tools.sweep([5.0, 3.5], 0, 8, 0.5)
    far, near = result["curves"]
    assert [p["current_ma"] for p in far["points"]] == list(np.arange(0, 8.01, 0.5))
    assert far["points"][0]["ecap_uv"] == 0
    assert near["ecap_threshold_ma"] < far["ecap_threshold_ma"]
    assert near["growth_rate_uv_per_ma"] > far["growth_rate_uv_per_ma"]


@pytest.mark.parametrize("target_type, target, key", [("ecap_uv", 150.0, "ecap_uv"),
                                                      ("recruited_pct", 40.0, "recruited_pct")])
def test_proposed_current_is_the_smallest_that_reaches_the_target(target_type, target, key):
    proposal = tools.propose_settings(target, target_type, [5.0, 3.5])["proposals"]
    for p in proposal:
        assert p["feasible"] and p[key] >= target
        below = tools.simulate_ecap(p["current_ma"] - 0.03, p["distance_mm"])
        assert below[key] < target
    assert proposal[1]["current_ma"] < proposal[0]["current_ma"]        # closer cord needs less


def test_proposal_reports_what_a_moving_cord_would_do():
    p = tools.propose_settings(150, distances_mm=[4.5], distance_tolerance_mm=0.5)["proposals"][0]
    moved = p["if_cord_moves_with_current_fixed"]
    assert moved["closer"]["distance_mm"] == 4.0 and moved["farther"]["distance_mm"] == 5.0
    assert moved["closer"]["ecap_uv"] > p["ecap_uv"] > moved["farther"]["ecap_uv"]


def test_unreachable_target_is_reported_not_guessed():
    p = tools.propose_settings(5000, "ecap_uv", [5.0], max_current_ma=10)["proposals"][0]
    assert p["feasible"] is False
    assert p["at_max_current"]["current_ma"] == 10


def test_closed_loop_trial_beats_fixed_current():
    closed = tools.run_closed_loop("proportional_step")
    fixed = tools.run_closed_loop("fixed_current")
    assert closed["pulses"] == fixed["pulses"] == 3000
    assert closed["metrics"]["in_window_pct"] > 95 > fixed["metrics"]["in_window_pct"]
    assert len(closed["trace"]["time_s"]) == len(closed["trace"]["ecap_uv"]) <= 160


def test_closed_loop_accepts_a_custom_distance_profile():
    result = tools.run_closed_loop("proportional_step", target_ecap_uv=150,
                                   distance_profile=[[0, 5.0], [4, 3.5], [8, 3.5]], noise_uv=0)
    assert result["pulses"] == 400 and result["scenario"] == "custom profile"
    assert result["trace"]["distance_mm"][-1] == pytest.approx(3.5, abs=0.02)
    assert result["trace"]["ecap_uv"][-1] == pytest.approx(150, rel=0.2)


def test_fiber_thresholds_follow_the_physics_and_flag_extrapolation():
    pytest.importorskip("torch")
    rows = tools.fiber_thresholds([9.0], [3.0, 5.0], [0.1, 0.3])["thresholds"]
    by = {(r["distance_mm"], r["pulse_width_ms"]): r["threshold_ma"] for r in rows}
    assert by[(3.0, 0.1)] < by[(5.0, 0.1)]            # closer is easier
    assert by[(3.0, 0.3)] < by[(3.0, 0.1)]            # longer pulse is easier
    assert all(r["outside_trained_range"] == [] for r in rows)
    far = tools.fiber_thresholds([14.0], [14.0], [0.1], "tripolar")["thresholds"][0]
    assert set(far["outside_trained_range"]) == {"configuration", "diameter", "distance"}


@pytest.mark.parametrize("call", [
    lambda: tools.simulate_ecap(5.0, 9.0),
    lambda: tools.simulate_ecap(50.0, 5.0),
    lambda: tools.sweep([5.0], 0, 20, 0.001),
    lambda: tools.sweep([], 0, 5, 1),
    lambda: tools.propose_settings(10, "volts"),
    lambda: tools.propose_settings(150, "recruited_pct"),
    lambda: tools.run_closed_loop("pid"),
    lambda: tools.run_closed_loop(distance_profile=[[0, 5.0], [5, 9.0]]),
    lambda: tools.fiber_thresholds(configuration="quadripolar"),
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
        "propose_settings", {"target": 150, "distances_mm": [5.0]}))
    assert result.is_error is False
    proposal = result.structured_content["proposals"][0]
    assert proposal == tools.propose_settings(150, distances_mm=[5.0])["proposals"][0]


def test_server_reports_a_rejected_argument_as_a_readable_tool_error():
    result = _session(lambda client: client.call_tool("simulate_ecap", {"current_ma": 5, "distance_mm": 9}))
    assert result.is_error is True
    assert "between 2.5 and 5.5 mm" in result.content[0].text
