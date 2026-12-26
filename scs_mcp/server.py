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

The model is a finite-element model of the spinal canal with an epidural lead
and sensory nerve fibers (a variant of the MRG fiber model), calibrated to
published ECAP recordings from patients.
Posture is given as the dorsal CSF thickness in mm: less fluid between the
lead and the cord means a closer cord.

Start with model_info to learn the supported ranges and how far to trust the
model. Use sweep for growth curves, propose_settings to find the current for a
target ECAP or recruitment, run_closed_loop to test a controller through
posture changes, and fiber_thresholds for single-fiber thresholds across pulse
widths, electrode configurations and fiber types.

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
def simulate_ecap(current_ma: float, csf_thickness_mm: float | None = None,
                  include_waveform: bool = False) -> dict[str, Any]:
    """Simulate one stimulus pulse and return the ECAP amplitude (N1-P2, in
    microvolts) and the percentage of fibers recruited.

    Args:
        current_ma: Stimulus current, 0 to 60 mA (biphasic pulse, guarded
            cathode).
        csf_thickness_mm: Dorsal CSF thickness, 1.5 to 5.0 mm. Default: the
            calibrated seated posture (see model_info); smaller means the
            cord is closer to the lead, as when lying on the back.
        include_waveform: Also return the recorded potential over time.
    """
    return tools.simulate_ecap(current_ma, csf_thickness_mm, include_waveform)


@server.tool(title="Sweep current and posture", annotations=READ_ONLY)
@reports_input_errors
def sweep(csf_thicknesses_mm: list[float], current_start_ma: float = 0.0, current_stop_ma: float = 25.0,
          current_step_ma: float = 0.5) -> dict[str, Any]:
    """Run a current sweep at each dorsal CSF thickness and return the ECAP
    growth curves, with each curve's ECAP threshold, growth rate and the
    current at which the ECAP reaches the patients' median ECAP at discomfort.

    Args:
        csf_thicknesses_mm: One or more thicknesses, each 1.5 to 5.0 mm.
        current_start_ma: First current of the sweep.
        current_stop_ma: Last current of the sweep, at most 60 mA.
        current_step_ma: Step between currents. At most 2000 points in total.
    """
    return tools.sweep(csf_thicknesses_mm, current_start_ma, current_stop_ma, current_step_ma)


@server.tool(title="Propose stimulation settings", annotations=READ_ONLY)
@reports_input_errors
def propose_settings(target: float, target_type: str = "ecap_uv", csf_thicknesses_mm: list[float] | None = None,
                     max_current_ma: float = 40.0, csf_tolerance_mm: float = 0.5) -> dict[str, Any]:
    """Find the smallest stimulus current that produces a target response at
    each dorsal CSF thickness, and report what that fixed current would do if
    the cord moved closer or farther.

    Args:
        target: The response wanted: an ECAP amplitude in microvolts, or a
            percentage of fibers recruited.
        target_type: "ecap_uv" or "recruited_pct".
        csf_thicknesses_mm: Postures to propose a current for, each 1.5 to
            5.0 mm. Default: the calibrated seated posture.
        max_current_ma: Upper limit on the proposed current, at most 60 mA.
        csf_tolerance_mm: How much the CSF thickness might change, for the
            robustness check; 0 to 1.5 mm.
    """
    return tools.propose_settings(target, target_type, csf_thicknesses_mm, max_current_ma, csf_tolerance_mm)


@server.tool(title="Run a closed-loop trial", annotations=READ_ONLY)
@reports_input_errors
def run_closed_loop(controller: str = "proportional_step", target_ecap_uv: float | None = None,
                    gain: float | None = None, programmed_ma: float | None = None, noise_uv: float = 2.0,
                    duration_s: float = 60.0, csf_profile: list[list[float]] | None = None, seed: int = 0,
                    upper_ecap_uv: float | None = None, lower_ecap_uv: float | None = None,
                    decrease_pct: float = 5.0, increase_pct: float = 1.0,
                    may_exceed_programmed: bool = False) -> dict[str, Any]:
    """Stimulate at 50 pulses per second while the posture changes, and score
    how well the ECAP is controlled. Returns summary metrics and a
    downsampled trace.

    Args:
        controller: "proportional_step" (holds a target; changes the current
            by a percentage of the error), "fixed_step" (holds a target;
            changes it by a fixed amount per unit error), "ecap_thresholds"
            (Inceptiv-style: lowers the current while the ECAP is above an
            upper threshold, raises it while below a lower one, otherwise
            holds) or "fixed_current" (no feedback).
        target_ecap_uv: ECAP to hold and to score against. Default: the ECAP
            that programmed_ma produces in the starting posture.
        gain: Loop gain at the starting posture for the two target-holding
            controllers, above 0 and at most 2. Default 0.5 for
            proportional_step and 0.15 for fixed_step.
        programmed_ma: Starting current, and the current of "fixed_current".
            Default: the current whose ECAP, seated, is half the patients'
            median ECAP at discomfort.
        noise_uv: Standard deviation of the ECAP measurement noise per pulse.
            The default of 2 uV is an assumption.
        duration_s: Length of the trial, 1 to 120 s.
        csf_profile: Optional [[time_s, csf_thickness_mm], ...] breakpoints,
            linearly interpolated. Default: a built-in 60 s scenario in which
            the patient lies down (to the calibrated supine posture), gets
            up, coughs and walks.
        seed: Seed of the measurement noise.
        upper_ecap_uv: ecap_thresholds only. Default 110% of the target.
            Required when programmed_ma produces no ECAP at rest.
        lower_ecap_uv: ecap_thresholds only. Default 90% of the target.
        decrease_pct: ecap_thresholds only: step down per pulse, as a
            percentage of programmed_ma. An assumption; the device's value is
            not published.
        increase_pct: ecap_thresholds only: step up per pulse, likewise.
        may_exceed_programmed: ecap_thresholds only: allow the current to rise
            above programmed_ma when the ECAP is below the lower threshold.
            False returns it to programmed_ma and no higher.
    """
    return tools.run_closed_loop(controller, target_ecap_uv, gain, programmed_ma, noise_uv, duration_s,
                                 csf_profile, seed, upper_ecap_uv, lower_ecap_uv, decrease_pct, increase_pct,
                                 may_exceed_programmed)


@server.tool(title="Single-fiber thresholds", annotations=READ_ONLY)
@reports_input_errors
def fiber_thresholds(diameters_um: list[float] = [9.0], csf_thicknesses_mm: list[float] | None = None,
                     pulse_widths_ms: list[float] = [0.1], configuration: str = "guarded_cathode",
                     depth_mm: float = 0.2, lateral_mm: float = 0.2, anodic: bool = False,
                     fiber_model: str | None = None, pulse: str = "biphasic") -> dict[str, Any]:
    """Predict the activation threshold of single fibers with the neural
    surrogate, for every combination of diameter, dorsal CSF thickness and
    pulse width. Use this to explore pulse width, electrode configuration
    and fiber type, which the ECAP tools hold fixed.

    Args:
        diameters_um: Fiber diameters, 5.7 to 16 um.
        csf_thicknesses_mm: Dorsal CSF thicknesses, each 1.5 to 5.0 mm.
            Default: the calibrated seated posture.
        pulse_widths_ms: Width of each phase (trained range 0.05 to 0.5 ms).
        configuration: "guarded_cathode" (half the return on each neighbour,
            as the ECAP tools use), "monopolar", "bipolar" (anode on the next
            contact, 7 mm away) or "bipolar_wide" (anode two contacts away).
        depth_mm: Depth of the fiber below the dorsal surface of the cord;
            the nearest modelled site in the dorsal half of the cord is used.
        lateral_mm: Distance of the fiber from the midline; the nearest
            modelled site is used.
        anodic: Monopolar only: the first phase is anodic instead of cathodic.
        fiber_model: "mrg" (the MRG fiber) or "mrg_sensory" (its sensory
            variant). Default: the fiber the ECAP tools use (see model_info).
        pulse: "biphasic" (default: the clinical pulse, as the ECAP tools
            use) or "single_phase" (the MRG fiber only).
    """
    return tools.fiber_thresholds(diameters_um, csf_thicknesses_mm, pulse_widths_ms, configuration,
                                  depth_mm, lateral_mm, anodic, fiber_model, pulse)


def main():
    server.run()
