"""MCP server exposing the closed-loop SCS model.

    python -m scs_mcp          # serves over stdio

Written for version 2 of the MCP Python SDK (`mcp>=2`).
"""
import functools
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from scs_mcp import tools

INSTRUCTIONS = f"""\
Tools for a computational model of ECAP-controlled spinal cord stimulation.

Start with model_info to learn the supported ranges and how far to trust the
model. Use sweep for growth curves, propose_settings to find the current for a
target ECAP or recruitment, run_closed_loop to test a controller through
posture changes, and fiber_thresholds for single-fiber thresholds across pulse
widths and electrode configurations.

{tools.CAVEAT} Say so whenever you report a setting from these tools.
"""

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                            open_world_hint=False)

server = MCPServer("scs-model", title="Closed-loop SCS model", instructions=INSTRUCTIONS, log_level="WARNING")


def reports_input_errors(fn):
    """Pass a rejected argument back to the model as a readable tool error."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except tools.ModelInputError as error:
            raise ToolError(str(error)) from error
    return wrapper


@server.tool(title="Model information", annotations=READ_ONLY)
@reports_input_errors
def model_info() -> dict[str, Any]:
    """Describe the model: what it simulates, the input ranges each tool
    supports, its measured accuracy, and its limitations. Call this first."""
    return tools.model_info()


@server.tool(title="Simulate one pulse", annotations=READ_ONLY)
@reports_input_errors
def simulate_ecap(current_ma: float, distance_mm: float = tools.BASELINE_MM,
                  include_waveform: bool = False) -> dict[str, Any]:
    """Simulate one stimulus pulse and return the ECAP amplitude (N1-P2, in
    microvolts) and the percentage of fibers recruited.

    Args:
        current_ma: Stimulus current, 0 to 20 mA (0.1 ms cathodic pulse).
        distance_mm: Lead-to-cord distance, 2.5 to 5.5 mm. 5.0 is the baseline
            posture; smaller means the cord is closer (for example lying down).
        include_waveform: Also return the recorded potential over time.
    """
    return tools.simulate_ecap(current_ma, distance_mm, include_waveform)


@server.tool(title="Sweep current and distance", annotations=READ_ONLY)
@reports_input_errors
def sweep(distances_mm: list[float], current_start_ma: float = 0.0, current_stop_ma: float = 10.0,
          current_step_ma: float = 0.25) -> dict[str, Any]:
    """Run a current sweep at each lead-to-cord distance and return the ECAP
    growth curves, with each curve's ECAP threshold and growth rate.

    Args:
        distances_mm: One or more distances, each 2.5 to 5.5 mm.
        current_start_ma: First current of the sweep.
        current_stop_ma: Last current of the sweep, at most 20 mA.
        current_step_ma: Step between currents. At most 2000 points in total.
    """
    return tools.sweep(distances_mm, current_start_ma, current_stop_ma, current_step_ma)


@server.tool(title="Propose stimulation settings", annotations=READ_ONLY)
@reports_input_errors
def propose_settings(target: float, target_type: str = "ecap_uv", distances_mm: list[float] = [tools.BASELINE_MM],
                     max_current_ma: float = 15.0, distance_tolerance_mm: float = 0.5) -> dict[str, Any]:
    """Find the smallest stimulus current that produces a target response at
    each lead-to-cord distance, and report what that fixed current would do if
    the cord moved closer or farther.

    Args:
        target: The response wanted: an ECAP amplitude in microvolts, or a
            percentage of fibers recruited.
        target_type: "ecap_uv" or "recruited_pct".
        distances_mm: Distances to propose a current for, each 2.5 to 5.5 mm.
        max_current_ma: Upper limit on the proposed current, at most 20 mA.
        distance_tolerance_mm: How far the cord might move, for the robustness
            check; 0 to 1.5 mm.
    """
    return tools.propose_settings(target, target_type, distances_mm, max_current_ma, distance_tolerance_mm)


@server.tool(title="Run a closed-loop trial", annotations=READ_ONLY)
@reports_input_errors
def run_closed_loop(controller: str = "proportional_step", target_ecap_uv: float | None = None,
                    gain: float = 0.5, programmed_ma: float = 5.5, noise_uv: float = 5.0,
                    duration_s: float = 60.0, distance_profile: list[list[float]] | None = None,
                    seed: int = 0) -> dict[str, Any]:
    """Stimulate at 50 pulses per second while the lead-to-cord distance
    changes, and score how well the ECAP is held at its target. Returns
    summary metrics and a downsampled trace.

    Args:
        controller: "proportional_step" (changes the current by a percentage
            of the error), "fixed_step" (changes it by a fixed amount per unit
            error) or "fixed_current" (no feedback).
        target_ecap_uv: ECAP to hold. Default: the ECAP that programmed_ma
            produces at the starting distance.
        gain: Loop gain at the starting posture, above 0 and at most 2.
        programmed_ma: Starting current, and the current of "fixed_current".
        noise_uv: Standard deviation of the ECAP measurement noise.
        duration_s: Length of the trial, 1 to 120 s.
        distance_profile: Optional [[time_s, distance_mm], ...] breakpoints,
            linearly interpolated. Default: a built-in 60 s scenario in which
            the patient lies down, gets up, coughs and walks.
        seed: Seed of the measurement noise.
    """
    return tools.run_closed_loop(controller, target_ecap_uv, gain, programmed_ma, noise_uv, duration_s,
                                 distance_profile, seed)


@server.tool(title="Single-fiber thresholds", annotations=READ_ONLY)
@reports_input_errors
def fiber_thresholds(diameters_um: list[float] = [9.0], distances_mm: list[float] = [4.0],
                     pulse_widths_ms: list[float] = [0.1], configuration: str = "monopolar",
                     contact_spacing_mm: float = 7.0, anodic: bool = False) -> dict[str, Any]:
    """Predict the activation threshold of single fibers with the neural
    surrogate, for every combination of diameter, distance and pulse width.
    Use this to explore pulse width and electrode configuration, which the
    ECAP tools hold fixed.

    Args:
        diameters_um: Fiber diameters (trained range 6 to 12 um).
        distances_mm: Electrode-to-fiber distances (trained range 1 to 6 mm).
        pulse_widths_ms: Pulse widths (trained range 0.05 to 0.5 ms).
        configuration: "monopolar", "bipolar", or "tripolar" (guarded cathode;
            not in the training data).
        contact_spacing_mm: Spacing between contacts, for bipolar and tripolar.
        anodic: Monopolar only: stimulate with an anode instead of a cathode.
    """
    return tools.fiber_thresholds(diameters_um, distances_mm, pulse_widths_ms, configuration,
                                  contact_spacing_mm, anodic)


def main():
    server.run()
