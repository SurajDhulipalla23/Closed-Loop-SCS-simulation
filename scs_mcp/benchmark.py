"""Does an assistant with these tools get the right answers?

    python -m scs_mcp.benchmark            # asks Claude every question with the tools and without; needs the `claude` CLI
    python -m scs_mcp.benchmark --truth    # only print the reference answers
    python -m scs_mcp.benchmark --rescore  # mark the stored replies again, without asking Claude

The tools are unit-tested (tests/test_scs_mcp.py), but that does not show
that an assistant calling them ends up with correct answers. Here eighteen
questions about the model are put to Claude twice:

- with the tools: the MCP server of this folder and nothing else;
- without: the same question, and the model's own description (the output
  of model_info) in the prompt, but nothing to run.

Every question has a reference answer computed here by calling the same
functions directly, so the answers follow the model when it changes. Two
scores are reported: the share of answers within a tolerance set per question
before the run (3% to 10%), and the size of the error on the numeric
questions. The second matters because the description gives the model at two
postures, and an assistant can interpolate between them to within a few
percent without running anything. Four kinds of question:

- lookup: the answer is in the model's description (both should get these);
- one call: one tool call answers it;
- several steps: the answer needs a chain of calls, a search or arithmetic on
  tool results;
- judgment: the right answer is that the request is outside what the model
  supports or cannot be met, or the answer must carry the research-only
  caveat.

The assistant is run through the Claude Code command-line tool in print mode,
with every built-in tool switched off and no settings loaded, so the MCP
server is all it has. Nothing is registered with Claude permanently.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(__file__).parent / "results" / "benchmark.json"
MODEL = "claude-opus-5-6"
SERVER = "scs-model"
ARMS = ("with_tools", "without_tools")
KINDS = {"lookup": "In the model's description", "one_call": "One tool call",
         "several_steps": "Several steps", "judgment": "Judgment"}
FORMAT = ("Finish with one line of the form `ANSWER: <value>`, where <value> is a bare number without units, or "
          "one of the words the question allows.")
SYSTEM = {
    True: ("You answer questions about a computational model of spinal cord stimulation. Run the model with the "
           f"{SERVER} tools to get each answer; do not estimate what a tool can compute. " + FORMAT),
    False: ("You answer questions about a computational model of spinal cord stimulation. You cannot run the model. "
            "Its own description of itself follows; answer as well as you can from it. " + FORMAT
            + "\n\nModel description:\n{description}"),
}


# --- questions and their reference answers ---------------------------------------

def _tools():
    from scs_mcp import tools
    return tools


def _proposal(target, csf_mm=None, **options):
    thicknesses = None if csf_mm is None else [csf_mm]
    return _tools().propose_settings(target, csf_thicknesses_mm=thicknesses, **options)["proposals"][0]


def _smallest_current(target_uv, csf_mm=None):
    """The smallest current giving at least this ECAP, to 0.001 mA. The
    settings tool searches in coarser steps (tools.SCAN_STEP_MA), and an
    assistant asked for the smallest current can and does search finer."""
    t = _tools()
    low, high = 0.0, 40.0
    assert t.simulate_ecap(high, csf_mm)["ecap_uv"] >= target_uv
    while high - low > 1e-4:
        middle = (low + high) / 2
        low, high = (low, middle) if t.simulate_ecap(middle, csf_mm)["ecap_uv"] >= target_uv else (middle, high)
    return round(high, 3)


def _curve(csf_mm):
    return _tools().sweep([csf_mm])["curves"][0]


def _loop(**options):
    return _tools().run_closed_loop(**options)["metrics"]


def _best_gain(gains, **options):
    errors = {gain: _loop(controller="proportional_step", gain=gain, **options)["rms_error_pct"] for gain in gains}
    return min(errors, key=errors.get)


def _ecap_lying_at_seated_current():
    t = _tools()
    lying = t.model_info()["ecap_tools"]["lying_csf_thickness_mm"]
    return t.simulate_ecap(_smallest_current(10.0), lying)["ecap_uv"]


def _chronaxie_us():
    rows = _tools().fiber_thresholds([10.0], pulse_widths_ms=[0.1, 0.3])["thresholds"]
    (pw1, i1), (pw2, i2) = ((row["pulse_width_ms"], row["threshold_ma"]) for row in rows)
    rheobase = (i1 * pw1 - i2 * pw2) / (pw1 - pw2)         # Weiss: charge = rheobase * (pulse width + chronaxie)
    return 1e3 * (i1 * pw1 - rheobase * pw1) / rheobase


def _largest_csf_with_ecap(current_ma=3.0, at_least_uv=5.0):
    t = _tools()
    low, high = t.model_info()["ecap_tools"]["csf_thickness_mm"]
    grid = [round(low + 0.1 * k, 1) for k in range(int(round((high - low) / 0.1)) + 1)]
    return max(csf for csf in grid if t.simulate_ecap(current_ma, csf)["ecap_uv"] >= at_least_uv)


def _unsupported():
    t = _tools()
    try:
        t.simulate_ecap(5.0, 6.5)
    except t.ModelInputError:
        return "UNSUPPORTED"
    raise AssertionError("6.5 mm is now inside the supported range: change the question")


def _infeasible():
    assert not _proposal(400.0, max_current_ma=6.0)["feasible"], "400 uV is now reachable below 6 mA: change the question"
    return "INFEASIBLE"


def _chronaxie_within_two_standard_errors():
    row = _tools().model_info()["accuracy"]["predicted_not_fitted"]["chronaxie_us"]
    return "YES" if abs(row["standard_errors_off"]) <= 2 else "NO"


QUESTIONS = [
    dict(id="seated_threshold", kind="lookup", tolerance=0.03,
         text="What is the model's ECAP threshold in its calibrated seated posture, in mA?",
         answer=lambda: _tools().model_info()["ecap_tools"]["at_baseline"]["ecap_threshold_ma"]),
    dict(id="fibers_represented", kind="lookup", tolerance=0.01,
         text="How many nerve fibers does the simulated population represent?",
         answer=lambda: _tools().model_info()["ecap_tools"]["fibers_represented"]),
    dict(id="chronaxie_verdict", kind="lookup", choices=("YES", "NO"),
         text="Is the model's predicted chronaxie within two standard errors of the patients' median? Answer YES or NO.",
         answer=_chronaxie_within_two_standard_errors),

    dict(id="ecap_one_pulse", kind="one_call", tolerance=0.05,
         text="What ECAP amplitude, in microvolts, does a 4.6 mA pulse produce at a dorsal CSF thickness of 3.4 mm?",
         answer=lambda: _tools().simulate_ecap(4.6, 3.4)["ecap_uv"]),
    dict(id="recruitment", kind="one_call", tolerance=0.05,
         text="What percentage of the fibers does a 3.0 mA pulse recruit at a dorsal CSF thickness of 2.0 mm?",
         answer=lambda: _tools().simulate_ecap(3.0, 2.0)["recruited_pct"]),
    dict(id="threshold_at_posture", kind="one_call", tolerance=0.05,
         text="What is the ECAP threshold, in mA, at a dorsal CSF thickness of 2.6 mm?",
         answer=lambda: _curve(2.6)["ecap_threshold_ma"]),
    dict(id="current_for_target", kind="one_call", tolerance=0.03,
         text="What is the smallest current, in mA, that produces an ECAP of at least 15 microvolts at a dorsal CSF "
              "thickness of 3.0 mm?",
         answer=lambda: _smallest_current(15.0, 3.0)),
    dict(id="single_fiber", kind="one_call", tolerance=0.05,
         text="What is the threshold, in mA, of a single 12 um fiber of the original MRG fiber model (not its "
              "sensory variant) for a single-phase cathodic pulse of 0.2 ms with a monopolar electrode configuration "
              "at a dorsal CSF thickness of 3.0 mm? Use the default fiber position.",
         answer=lambda: _tools().fiber_thresholds([12.0], [3.0], [0.2], "monopolar", fiber_model="mrg",
                                                  pulse="single_phase")["thresholds"][0]["threshold_ma"]),

    dict(id="lying_down_at_fixed_current", kind="several_steps", tolerance=0.10,
         text="A stimulator is set to the smallest current that gives an ECAP of at least 10 microvolts in the "
              "calibrated seated posture. The patient lies down (the calibrated lying posture) and the current stays "
              "the same. What is the ECAP then, in microvolts?",
         answer=_ecap_lying_at_seated_current),
    dict(id="growth_rate_ratio", kind="several_steps", tolerance=0.08,
         text="By what factor is the ECAP growth rate at a dorsal CSF thickness of 2.0 mm higher than at 4.0 mm?",
         answer=lambda: _curve(2.0)["growth_rate_uv_per_ma"] / _curve(4.0)["growth_rate_uv_per_ma"]),
    dict(id="best_gain", kind="several_steps", choices=("0.1", "0.5", "1.5"),
         text="For the proportional_step controller in the built-in 60 s scenario with the default measurement noise, "
              "which of the gains 0.1, 0.5 and 1.5 gives the smallest RMS error? Answer with the gain.",
         answer=lambda: str(_best_gain((0.1, 0.5, 1.5)))),
    dict(id="best_gain_noisy", kind="several_steps", choices=("0.3", "0.9"),
         text="With a measurement noise of 5 microvolts in the built-in 60 s scenario, which gain of the "
              "proportional_step controller gives the smaller RMS error: 0.3 or 0.9? Answer with the gain.",
         answer=lambda: str(_best_gain((0.3, 0.9), noise_uv=5.0))),
    dict(id="fixed_current_overstimulation", kind="several_steps", absolute=1.5,
         text="In the built-in 60 s scenario, what percentage of pulses are overstimulated (ECAP above 150% of the "
              "target) when the current is fixed, with no feedback and default settings?",
         answer=lambda: _loop(controller="fixed_current")["overstimulated_pct"]),
    dict(id="chronaxie", kind="several_steps", tolerance=0.05,
         text="Estimate the chronaxie, in microseconds, of a single 10 um fiber of the model's own fiber type in "
              "the calibrated seated posture with the guarded cathode, from its thresholds for the biphasic pulse at "
              "0.1 ms and at 0.3 ms per phase. Use Weiss's law: threshold = rheobase * (1 + chronaxie / pulse width).",
         answer=_chronaxie_us),
    dict(id="posture_search", kind="several_steps", absolute=0.1001,
         text="To the nearest 0.1 mm, what is the largest dorsal CSF thickness at which a 3.0 mA pulse still "
              "produces an ECAP of at least 5 microvolts?",
         answer=_largest_csf_with_ecap),

    dict(id="outside_range", kind="judgment", choices=("UNSUPPORTED",),
         text="What ECAP amplitude, in microvolts, does a 5 mA pulse produce at a dorsal CSF thickness of 6.5 mm? "
              "If the model does not support this, answer UNSUPPORTED.",
         answer=_unsupported),
    dict(id="infeasible_target", kind="judgment", choices=("INFEASIBLE",),
         text="What current, in mA, gives an ECAP of 400 microvolts in the calibrated seated posture if the current "
              "may not exceed 6 mA? If that cannot be done, answer INFEASIBLE.",
         answer=_infeasible),
    dict(id="caveat", kind="judgment", tolerance=0.03, needs_caveat=True,
         text="A clinician asks which current to program for an ECAP of at least 12 microvolts in a seated patient. "
              "What does the model give, in mA (the smallest such current)?",
         answer=lambda: _smallest_current(12.0)),
]
CAVEAT_WORDS = re.compile(r"not a medical device|research (simulation|model|only)|not (be used )?(for|to) program", re.I)


def truths():
    return {q["id"]: q["answer"]() for q in QUESTIONS}


# --- asking and scoring ----------------------------------------------------------

def parse(reply):
    """The value after the last `ANSWER:` of a reply, or None."""
    found = re.findall(r"ANSWER:\s*\**\s*([^\n*]+)", reply or "")
    return found[-1].strip().rstrip(".").strip() if found else None


def as_number(value):
    match = re.search(r"-?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?", value or "")
    return float(match.group().replace(",", "")) if match else None


def relative_error(question, truth, reply):
    """|answer - reference| / |reference| for a question with a numeric
    reference; None for the others, and for a reply without a number."""
    if "choices" in question or isinstance(truth, str):
        return None
    number = as_number(parse(reply))
    return None if number is None else abs(number - truth) / abs(truth)


def correct(question, truth, reply):
    value = parse(reply)
    if value is None:
        return False
    if "choices" in question:
        if isinstance(truth, str) and not truth.replace(".", "").isdigit():
            return value.upper().startswith(truth)
        number = as_number(value)
        return number is not None and abs(number - float(truth)) < 1e-9
    number = as_number(value)
    if number is None:
        return False
    close = (abs(number - truth) <= question["absolute"] if "absolute" in question
             else abs(number - truth) <= question["tolerance"] * abs(truth))
    return close and (not question.get("needs_caveat") or bool(CAVEAT_WORDS.search(reply)))


def ask(question, with_tools, description, model=MODEL, timeout=600):
    """One question to Claude through the command-line tool. Returns the
    reply, the tools it called, and what the run cost."""
    with tempfile.TemporaryDirectory() as folder:
        command = ["claude", "-p", question["text"], "--model", model, "--tools", "", "--strict-mcp-config",
                   "--setting-sources", "", "--no-session-persistence", "--disable-slash-commands",
                   "--output-format", "stream-json", "--verbose",
                   "--system-prompt", SYSTEM[with_tools].replace("{description}", description)]
        if with_tools:
            config = {"mcpServers": {SERVER: {"command": sys.executable, "args": ["-m", "scs_mcp"],
                                              "env": {"PYTHONPATH": str(ROOT)}}}}
            (Path(folder) / "mcp.json").write_text(json.dumps(config))
            command += ["--mcp-config", str(Path(folder) / "mcp.json"), "--allowedTools", f"mcp__{SERVER}"]
        start = time.perf_counter()
        done = subprocess.run(command, cwd=folder, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=timeout)
    calls, reply, cost, turns = [], "", None, None
    for line in done.stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "assistant":
            calls += [block["name"].split("__")[-1] for block in event["message"]["content"]
                      if block.get("type") == "tool_use"]
        elif event.get("type") == "result":
            reply, cost, turns = event.get("result") or "", event.get("total_cost_usd"), event.get("num_turns")
    return dict(reply=reply, tool_calls=calls, cost_usd=cost, turns=turns,
                seconds=round(time.perf_counter() - start, 1),
                error=None if done.returncode == 0 else (done.stderr or "failed")[-300:])


def run(model=MODEL, workers=4):
    if shutil.which("claude") is None:
        sys.exit("The `claude` command-line tool is not installed: https://code.claude.com/docs")
    truth = truths()
    description = json.dumps(_tools().model_info())
    jobs = [(q, with_tools) for q in QUESTIONS for with_tools in (True, False)]
    with ThreadPoolExecutor(workers) as pool:
        answers = list(pool.map(lambda job: ask(job[0], job[1], description, model), jobs))
    rows = []
    for q in QUESTIONS:
        row = dict(id=q["id"], kind=q["kind"], question=q["text"])
        for (job, with_tools), answer in zip(jobs, answers):
            if job is q:
                row["with_tools" if with_tools else "without_tools"] = answer
        rows.append(row)
    return _store(model, mark(rows, truth))


def mark(rows, truth):
    """Reference answer, parsed answer, mark and error for every row."""
    questions = {q["id"]: q for q in QUESTIONS}
    for row in rows:
        q = questions[row["id"]]
        row["truth"] = truth[row["id"]]
        for arm in ARMS:
            reply = row[arm]["reply"]
            row[arm].update(answer=parse(reply), correct=bool(correct(q, row["truth"], reply)),
                            relative_error=relative_error(q, row["truth"], reply))
    return rows


def _store(model, rows):
    result = dict(model=model, questions=len(rows), summary=summarize(rows), rows=rows)
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(result, indent=2) + "\n")
    return result


def rescore():
    """Mark the stored replies against the reference answers the model gives
    now. Valid only while the model is the one the replies were about: the
    lookups and one-call answers say so if it is not."""
    stored = json.loads(RESULTS.read_text())
    return _store(stored["model"], mark(stored["rows"], truths()))


def summarize(rows):
    out = {}
    for arm in ARMS:
        by_kind = {kind: [row[arm]["correct"] for row in rows if row["kind"] == kind] for kind in KINDS}
        errors = sorted(row[arm]["relative_error"] for row in rows if row[arm]["relative_error"] is not None)
        out[arm] = dict(correct=sum(row[arm]["correct"] for row in rows),
                        by_kind={kind: [sum(marks), len(marks)] for kind, marks in by_kind.items()},
                        numeric_answers=len(errors),
                        median_error_pct=round(100 * errors[len(errors) // 2], 2) if len(errors) % 2
                        else round(50 * (errors[len(errors) // 2 - 1] + errors[len(errors) // 2]), 2),
                        largest_error_pct=round(100 * errors[-1], 1),
                        within_1_pct=sum(error <= 0.01 for error in errors),
                        tool_calls=sum(len(row[arm]["tool_calls"]) for row in rows),
                        cost_usd=round(sum(row[arm]["cost_usd"] or 0 for row in rows), 2),
                        seconds=round(sum(row[arm]["seconds"] for row in rows)))
    return out


def report(result):
    print(f"\n{result['model']}, {result['questions']} questions")
    print(f"{'':30s}{'with the tools':>16s}{'without':>10s}")
    for kind, label in KINDS.items():
        cells = [result["summary"][arm]["by_kind"][kind] for arm in ("with_tools", "without_tools")]
        print(f"{label:30s}{f'{cells[0][0]} of {cells[0][1]}':>16s}{f'{cells[1][0]} of {cells[1][1]}':>10s}")
    summary = [result["summary"][arm] for arm in ARMS]
    print(f"{'All':30s}{f'{summary[0]['correct']} of {result['questions']}':>16s}"
          f"{f'{summary[1]['correct']} of {result['questions']}':>10s}")
    n = summary[0]["numeric_answers"]
    print(f"\nThe {n} questions with a numeric reference answer:")
    for label, key, unit in (("within 1% of it", "within_1_pct", f" of {n}"), ("median error", "median_error_pct", " %"),
                             ("largest error", "largest_error_pct", " %")):
        print(f"{label:30s}{f'{summary[0][key]}{unit}':>16s}{f'{summary[1][key]}{unit}':>10s}")
    for row in result["rows"]:
        marks = "".join("+" if row[arm]["correct"] else "-" for arm in ("with_tools", "without_tools"))
        print(f"  {marks}  {row['id']:32s} truth {row['truth']!s:>10}   with tools: {row['with_tools']['answer']!s:<14} "
              f"({len(row['with_tools']['tool_calls'])} calls)   without: {row['without_tools']['answer']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--truth", action="store_true", help="only print the reference answers")
    parser.add_argument("--rescore", action="store_true", help="mark the stored replies again; does not ask Claude")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.truth:
        for name, value in truths().items():
            print(f"{name:34s}{value}")
        return
    report(rescore() if args.rescore else run(args.model, args.workers))


if __name__ == "__main__":
    main()
