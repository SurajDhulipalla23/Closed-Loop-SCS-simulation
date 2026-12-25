# MCP server

Exposes the model as [Model Context Protocol](https://modelcontextprotocol.io)
tools, so an assistant such as Claude can run sweeps, find the stimulus current
for a target response, and test a controller, by calling the model instead of
guessing.

The tools run on the model **calibrated to patient recordings**
([validation/README.md](../validation/README.md#calibration-to-the-patients)):
MRG fibers across the dorsal half of the cord in the finite-element field of
[fem/](../fem/README.md), with the patients' guarded cathode, bipolar
recording and biphasic pulse, and a fiber population inside the range
histology allows. Posture is given as the **dorsal CSF thickness**: the fluid
between the dura under the lead and the cord. The calibration puts a seated
patient at 4.1 mm and one lying on the back at 1.9 mm; the supported range is
1.5 to 5.0 mm.

Currents and ECAPs are therefore on the patients' scale: an ECAP threshold of
3.2 mA seated and 1.0 mA lying down (patients' medians: 4.5 and 2.0), and
ECAPs of a few to a few tens of microvolts.

**Research simulation only.** This is not a medical device and its output must
not be used to program a real stimulator. Every tool result carries that caveat
and the server's instructions tell the assistant to repeat it.

## Tools

| Tool | What it does |
|---|---|
| `model_info` | Supported input ranges, measured accuracy and limitations. The assistant is told to call it first. |
| `simulate_ecap` | One pulse: ECAP amplitude and percentage of fibers recruited, optionally the waveform. |
| `sweep` | Current sweep at each CSF thickness: growth curves, ECAP threshold, growth rate and the current at which the ECAP reaches the patients' median at discomfort (19.4 µV). |
| `propose_settings` | Smallest current that reaches a target ECAP or recruitment at each CSF thickness, how close that is to the discomfort current, and what that fixed current would do if the cord moved. |
| `run_closed_loop` | A trial through changing posture with a chosen controller: summary metrics and a trace. |
| `fiber_thresholds` | Single-fiber thresholds of the MRG fiber from its neural surrogate across diameter, CSF thickness, pulse width, electrode configuration and fiber position, with the measured effect of the second phase of a biphasic pulse. |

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

Asked for a 10 µV ECAP seated and lying down,
`propose_settings(target=10, csf_thicknesses_mm=[4.1, 1.9])` returns:

| CSF thickness | Proposed current | ECAP | Share of the discomfort current | Fibers recruited | If the CSF thins by 0.5 mm at that current |
|---|---|---|---|---|---|
| 4.1 mm (seated) | 4.25 mA | 10.7 µV | 88% | 0.5% | 28 µV, above the discomfort level |
| 1.9 mm (lying) | 1.45 mA | 11.9 µV | 94% | 0.4% | 42 µV |

The seated current, left on while lying down, gives 240 µV.

Prompts that work well once the server is connected:

- "What current gives a 10 µV ECAP when seated, and how much does that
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
runs on the committed simulator, fields and surrogates.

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
- `tests/test_scs_mcp.py`: 30 tests, including three that call the server
  through an in-process MCP client.

## Limits

- **A median patient, from one study.** The simulator is fitted to four
  summary numbers from twelve patients. It is not any one patient, and
  patients' thresholds span 0.6 to 20.7 mA.
- **Fitted up to the discomfort level only.** Above an ECAP of about 19 µV
  the growth curve is an extrapolation.
- **The pulse-width response is too slow:** a chronaxie of about 560 µs
  against 258 µs in patients. The ECAP tools run at one pulse width, 200 µs
  per phase.
- `simulate_ecap`, `sweep`, `propose_settings` and `run_closed_loop` are fixed
  to that pulse, the guarded cathode and the bipolar recording, at CSF
  thicknesses of 1.5 to 5.0 mm.
- `fiber_thresholds` covers other pulse widths and configurations but returns
  single-fiber thresholds, not ECAPs. Its surrogate was trained on the
  cathodic phase; the biphasic figure applies a measured factor and is given
  only for 90 to 300 µs. It flags inputs outside the training range.
- **Measurement noise is an assumption:** 2 µV per pulse by default in
  `run_closed_loop`, and the result depends on it
  ([control/README.md](../control/README.md#on-the-calibrated-model)).
- The earlier simulators (uniform medium, small block of Sweeney fibers) are
  no longer exposed here; they remain available through
  `python -m control.simulate`.
