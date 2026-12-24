# MCP server

Exposes the model as [Model Context Protocol](https://modelcontextprotocol.io)
tools, so an assistant such as Claude can run sweeps, find the stimulus current
for a target response, and test a controller, by calling the model instead of
guessing.

**Research simulation only.** This is not a medical device and its output must
not be used to program a real stimulator. Every tool result carries that caveat
and the server's instructions tell the assistant to repeat it.

## Tools

| Tool | What it does |
|---|---|
| `model_info` | Supported input ranges, measured accuracy and limitations. The assistant is told to call it first. |
| `simulate_ecap` | One pulse: ECAP amplitude and percentage of fibers recruited, optionally the waveform. |
| `sweep` | Current sweep at each lead-to-cord distance: growth curves, ECAP threshold and growth rate. |
| `propose_settings` | Smallest current that reaches a target ECAP or recruitment at each distance, and what that fixed current would do if the cord moved. |
| `run_closed_loop` | A trial through changing posture with a chosen controller, gain and noise: summary metrics and a trace. |
| `fiber_thresholds` | Single-fiber thresholds from the neural surrogate across diameter, distance, pulse width and electrode configuration. |

All six are read-only and deterministic. Arguments outside the supported ranges
are rejected with a message the assistant can read and correct; a target that
cannot be reached is reported as infeasible, with what the maximum current
achieves.

## Example

Asked for a 150 µV ECAP in the baseline and lying-down postures,
`propose_settings(target=150, distances_mm=[5.0, 3.5])` returns:

| Distance | Proposed current | ECAP | Fibers recruited | If the cord moves 0.5 mm closer at that current |
|---|---|---|---|---|
| 5.0 mm | 4.5 mA | 153 µV | 35% | 262 µV, 67% recruited |
| 3.5 mm | 1.3 mA | 154 µV | 8% | 366 µV, 39% recruited |

Prompts that work well once the server is connected:

- "What current gives a 150 µV ECAP when the patient is seated, and how much
  does that overshoot if they lie down?"
- "Sweep the gain of the proportional-step controller from 0.2 to 1.5 and tell
  me where it starts to oscillate."
- "How does the threshold of a 9 µm fiber change between 90 and 300 µs pulses,
  for monopolar and bipolar stimulation?"

## Setup

```bash
pip install -r requirements.txt
```

The ECAP tools need only numpy; `fiber_thresholds` also needs PyTorch. NEURON is
not needed: the server runs on the committed simulator and surrogate.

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
- `tests/test_scs_mcp.py`: 22 tests, including three that call the server
  through an in-process MCP client.

## Limits

- `simulate_ecap`, `sweep`, `propose_settings` and `run_closed_loop` are fixed
  to a 0.1 ms cathodic monopolar pulse and lead-to-cord distances of 2.5 to
  5.5 mm, because that is what the fast simulator was built for.
- `fiber_thresholds` covers other pulse widths and configurations but returns
  single-fiber thresholds, not ECAPs. It flags inputs outside the surrogate's
  training range.
- The model's known errors against patient recordings (ECAPs several times too
  large, too sensitive to distance, pulse-width response too fast) apply to
  everything the tools return. See [validation/README.md](../validation/README.md).
