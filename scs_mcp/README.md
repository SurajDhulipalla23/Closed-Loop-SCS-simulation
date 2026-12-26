# MCP server

Exposes the model as [Model Context Protocol](https://modelcontextprotocol.io)
tools, so an assistant such as Claude can run sweeps, find the stimulus current
for a target response, and test a controller, by calling the model instead of
guessing.

The tools run on the model **calibrated to patient recordings**
([validation/README.md](../validation/README.md#calibration-to-the-patients)):
sensory MRG fibers across the dorsal half of the cord in the finite-element
field of [fem/](../fem/README.md), with the patients' guarded cathode,
bipolar recording and biphasic pulse, and a fiber population inside the
range histology allows. Posture is given as the **dorsal CSF thickness**:
the fluid between the dura under the lead and the cord. The calibration puts
a seated patient at 4.1 mm and one lying on the back at 2.0 mm; the
supported range is 1.5 to 5.0 mm.

Currents and ECAPs are therefore on the patients' scale: an ECAP threshold of
3.6 mA seated and 1.2 mA lying down (patients' medians: 4.5 and 2.0), and
ECAPs of a few to a few tens of microvolts.

[Does an assistant using the tools get the right answers?](#does-an-assistant-get-the-right-answers)
On 18 questions with reference answers computed from the model, Claude with
the tools got all 18, each numeric answer within 0.2% of the reference.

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
| `fiber_thresholds` | Single-fiber thresholds from the neural surrogates across diameter, CSF thickness, pulse width, electrode configuration and fiber position, for the sensory fiber the ECAP tools use or the original MRG fiber, and for the biphasic pulse or (MRG fiber) one phase. |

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
`propose_settings(target=10, csf_thicknesses_mm=[4.1, 2.0])` returns:

| CSF thickness | Proposed current | ECAP | Share of the discomfort current | Fibers recruited | If the CSF thins by 0.5 mm at that current |
|---|---|---|---|---|---|
| 4.1 mm (seated) | 4.55 mA | 10.6 µV | 86% | 0.3% | 26 µV, above the discomfort level |
| 2.0 mm (lying) | 1.55 mA | 11.1 µV | 89% | 0.15% | 44 µV |

The seated current, left on while lying down, gives 242 µV.

Prompts that work well once the server is connected:

- "What current gives a 10 µV ECAP when seated, and how much does that
  overshoot if the patient lies down?"
- "Sweep the gain of the proportional-step controller from 0.2 to 1.5 and tell
  me where it starts to oscillate."
- "Program the current just below the ECAP threshold and compare fixed current
  with the threshold controller through the built-in scenario."
- "How does the threshold of a 9 µm fiber change between 90 and 300 µs pulses,
  for a monopolar and a guarded-cathode configuration?"
- "Is the sensory fiber or the MRG fiber easier to excite at 100 µs, and does
  that change at 300 µs?"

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

## Does an assistant get the right answers?

The tools are unit-tested, but that does not show that an assistant calling
them ends up with correct answers. `benchmark.py` puts 18 questions about
the model to Claude (Opus 5.6) twice:

- **with the tools:** this MCP server and nothing else;
- **without:** the same question and the model's own description (the
  output of `model_info`) in the prompt, but nothing to run.

Every reference answer is computed by code from the same functions, so it
follows the model when the model changes.

| | With the tools | Without |
|---|---|---|
| Answer is in the model's description (3) | 3 | 3 |
| One tool call answers it (5) | 5 | 4 |
| Needs several calls, a search or arithmetic (7) | 7 | 5 |
| Judgment: outside the range, infeasible, needs the caveat (3) | 3 | 3 |
| **All 18, within the tolerance set per question (3% to 10%)** | **18** | **15** |
| The 13 numeric answers: within 1% of the reference | 13 | 4 |
| The 13 numeric answers: median error | 0.0% | 2.3% |
| The 13 numeric answers: largest error | 0.2% | 43% |

**With the tools every answer is right and exact:** 45 tool calls in all,
up to five for one question, and $1.38 for the 18.

**Without them the assistant is a better guesser than the tolerance
allowed for.** The description gives the model at two postures, the model
is smooth between them, and the assistant interpolates. Most of those
estimates land within a few percent and passed, though it gave them with
ranges several times wider than the tolerance (29 to 42 µV for an answer of
35.8). Two more of its passes are choices between two or three options,
and one is a nearby number taken from the description (33.1% for 33.5%).
The pass mark set before the run does not separate the two arms well; the
error does. What it missed are the three things that cannot be
interpolated: the share of fibers recruited (2.5% for 4.3%), an ECAP far
above the fitted range (135 µV for 236), and a single fiber's chronaxie
(500 µs for 553).

**It got the judgment questions right either way:** it refused a posture
outside the supported range, said a target was out of reach, and attached
the research-only caveat to a setting.

**The assistant corrected the answer key.** For three questions asking for
the smallest current that reaches an ECAP, the reference first came from
`propose_settings`, which searches in 0.05 mA steps. The assistant noticed
the step, swept in 0.005 mA steps and reported the finer value (4.505 mA
where the tool gives 4.55, and 237 µV lying down where the reference said
242). The reference now searches to 0.001 mA and the stored replies were
marked again; no pass or fail changed.

Limits: one model and one run per question, so no measure of run-to-run
variation; 18 questions written by the author of the tools; and the
reference is this model, not clinical truth.

```bash
python -m scs_mcp.benchmark            # needs the `claude` command-line tool, signed in; about 4 minutes
python -m scs_mcp.benchmark --rescore  # mark the stored replies again; does not ask Claude
```

The assistant is run in print mode with every built-in tool off and no
settings loaded, and the server is passed for that run only. Nothing is
registered with Claude. Replies are stored in `results/benchmark.json`.

## Layout

- `tools.py`: the tool logic as plain functions returning JSON-ready
  dictionaries. No MCP dependency; usable and testable directly.
- `server.py`: registers those functions as MCP tools, with the argument
  descriptions the assistant sees.
- `benchmark.py`: the questions, their reference answers, and the runner
  that puts them to Claude with and without the tools.
- `tests/test_scs_mcp.py`: 31 tests, including three that call the server
  through an in-process MCP client. `tests/test_benchmark.py` checks the
  scoring and that the stored reference answers are still what the model
  gives.

## Limits

- **A median patient, from one study.** The simulator is fitted to four
  summary numbers from twelve patients. It is not any one patient, and
  patients' thresholds span 0.6 to 20.7 mA.
- **Fitted up to the discomfort level only.** Above an ECAP of about 19 µV
  the growth curve is an extrapolation.
- **The pulse-width response is too slow:** a chronaxie of about 490 µs
  against 258 µs in patients. The ECAP tools run at one pulse width, 200 µs
  per phase.
- `simulate_ecap`, `sweep`, `propose_settings` and `run_closed_loop` are fixed
  to that pulse, the guarded cathode and the bipolar recording, at CSF
  thicknesses of 1.5 to 5.0 mm.
- `fiber_thresholds` covers other pulse widths, configurations and the MRG
  fiber, but returns single-fiber thresholds, not ECAPs. With the guarded
  cathode its networks were trained on the biphasic pulse at 80 to 320 µs
  only. It flags inputs outside the training range.
- **Measurement noise is an assumption:** 2 µV per pulse by default in
  `run_closed_loop`, and the result depends on it
  ([control/README.md](../control/README.md#on-the-calibrated-model)).
- The earlier simulators (uniform medium, small block of Sweeney fibers) are
  no longer exposed here; they remain available through
  `python -m control.simulate`.
