# MCP server

Exposes the model as [Model Context Protocol](https://modelcontextprotocol.io)
tools, so an assistant such as Claude can run sweeps, find the stimulus current
for a target response, and test a controller, by calling the model instead of
guessing.

The tools run on the finite-element model of [fem/](../fem/README.md), not the
uniform medium. Posture is given as the **dorsal CSF thickness**: the fluid
between the dura under the lead and the cord. 3.2 mm is the baseline, 2.0 mm
is lying on the back, and the supported range is 1.5 to 5.25 mm.

**Research simulation only.** This is not a medical device and its output must
not be used to program a real stimulator. Every tool result carries that caveat
and the server's instructions tell the assistant to repeat it.

## Tools

| Tool | What it does |
|---|---|
| `model_info` | Supported input ranges, measured accuracy and limitations. The assistant is told to call it first. |
| `simulate_ecap` | One pulse: ECAP amplitude and percentage of fibers recruited, optionally the waveform. |
| `sweep` | Current sweep at each CSF thickness: growth curves, ECAP threshold, growth rate and perception current. |
| `propose_settings` | Smallest current that reaches a target ECAP or recruitment at each CSF thickness, and what that fixed current would do if the cord moved. |
| `run_closed_loop` | A trial through changing posture with a chosen controller: summary metrics and a trace. |
| `fiber_thresholds` | Single-fiber thresholds from the retrained neural surrogate across diameter, CSF thickness, pulse width, electrode configuration and fiber position. |

All six are read-only and deterministic. Arguments outside the supported ranges
are rejected with a message the assistant can read and correct; a target that
cannot be reached is reported as infeasible, with what the maximum current
achieves.

`run_closed_loop` offers four controllers:

| Controller | What it does |
|---|---|
| `proportional_step` | Holds a target ECAP, changing the current by a percentage of the error |
| `fixed_step` | Holds a target ECAP, changing the current by an amount in mA per unit error |
| `ecap_thresholds` | Inceptiv-style: lowers the current while the ECAP is above an upper threshold, raises it while below a lower one, otherwise holds. Works with no ECAP at rest. Its step sizes are assumptions (see [control/README.md](../control/README.md)). |
| `fixed_current` | No feedback |

## Example

Asked for a 90 µV ECAP at baseline and lying down,
`propose_settings(target=90, csf_thicknesses_mm=[3.2, 2.0])` returns:

| CSF thickness | Proposed current | ECAP | Fibers recruited | If the CSF thins by 0.5 mm at that current |
|---|---|---|---|---|
| 3.2 mm | 14.3 mA | 91 µV | 24% | 142 µV, 38% recruited |
| 2.0 mm | 5.9 mA | 90 µV | 9% | 168 µV, 22% recruited |

Prompts that work well once the server is connected:

- "What current gives a 90 µV ECAP at baseline, and how much does that
  overshoot if the patient lies down?"
- "Sweep the gain of the proportional-step controller from 0.2 to 1.5 and tell
  me where it starts to oscillate."
- "Program the current just below the ECAP threshold and compare fixed current
  with the threshold controller through the built-in scenario."
- "How does the threshold of a 9 µm fiber change between 90 and 300 µs pulses,
  for a monopolar and a guarded-cathode configuration?"

## Setup

```bash
pip install -r requirements.txt
```

The ECAP tools need only numpy and scipy; `fiber_thresholds` also needs
PyTorch. NEURON and the finite-element libraries are not needed: the server
runs on the committed simulator, fields and surrogate.

Claude Code, from the repository folder:

```bash
claude mcp add scs-model -- python -m scs_mcp
```

Claude Desktop and other clients, in the MCP configuration file, with absolute
paths to the Python that has the dependencies and to this repository:

```json
{
  "mcpServers": {
    "scs-model": {
      "command": "/path/to/python",
      "args": ["/path/to/Closed-Loop-SCS-simulation/scs_mcp/__main__.py"]
    }
  }
}
```

The server speaks MCP over stdio and is written for version 2 of the MCP Python
SDK (`mcp>=2`).

## Layout

- `tools.py`: the tool logic as plain functions returning JSON-ready
  dictionaries. No MCP dependency; usable and testable directly.
- `server.py`: registers those functions as MCP tools, with the argument
  descriptions the assistant sees.
- `tests/test_scs_mcp.py`: 28 tests, including three that call the server
  through an in-process MCP client.

## Limits

- `simulate_ecap`, `sweep`, `propose_settings` and `run_closed_loop` are fixed
  to a 0.1 ms cathodic pulse on one contact with a distant return, a tripolar
  recording 35 mm along the lead, and CSF thicknesses of 1.5 to 5.25 mm,
  because that is what the fast simulator was built for.
- `fiber_thresholds` covers other pulse widths and configurations but returns
  single-fiber thresholds, not ECAPs. It flags inputs outside the surrogate's
  training range.
- The simulator has 300 fibers standing for 30,000, so near threshold the ECAP
  moves in visible steps.
- The model's known errors against patient recordings (thresholds 2 to 3 times
  too high, ECAPs several times too large, growth rate too sensitive to
  posture, pulse-width response too fast) apply to everything the tools
  return. See [validation/README.md](../validation/README.md).
- The uniform-medium simulator is no longer exposed here; it remains available
  through `python -m control.simulate`.
