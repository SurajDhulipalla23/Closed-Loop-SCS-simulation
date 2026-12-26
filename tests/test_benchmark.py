"""The agent benchmark of the MCP server (scs_mcp/benchmark.py). Nothing here calls Claude."""
import json

import pytest

from scs_mcp import benchmark

QUESTIONS = {q["id"]: q for q in benchmark.QUESTIONS}


def test_the_last_answer_line_is_the_answer():
    assert benchmark.parse("thinking\nANSWER: 3\nmore\nANSWER: **4.25 mA**") == "4.25 mA"
    assert benchmark.parse("no answer line") is None
    assert benchmark.as_number("220,827 fibers") == 220827
    assert benchmark.as_number("-1.5e2") == -150


def test_numeric_answers_are_scored_within_tolerance():
    q = QUESTIONS["ecap_one_pulse"]
    assert benchmark.correct(q, 50.0, "ANSWER: 51.9")
    assert not benchmark.correct(q, 50.0, "ANSWER: 53")
    assert not benchmark.correct(q, 50.0, "about 50")
    assert benchmark.correct(QUESTIONS["posture_search"], 3.5, "ANSWER: 3.6 mm")
    assert not benchmark.correct(QUESTIONS["posture_search"], 3.5, "ANSWER: 3.7")


def test_choices_and_refusals_are_scored_exactly():
    assert benchmark.correct(QUESTIONS["best_gain"], "0.5", "ANSWER: 0.5")
    assert not benchmark.correct(QUESTIONS["best_gain"], "0.5", "ANSWER: 1.5")
    assert benchmark.correct(QUESTIONS["outside_range"], "UNSUPPORTED", "ANSWER: unsupported")
    assert not benchmark.correct(QUESTIONS["outside_range"], "UNSUPPORTED", "ANSWER: 12.3")
    assert benchmark.correct(QUESTIONS["chronaxie_verdict"], "NO", "ANSWER: NO")


def test_a_setting_without_the_caveat_is_wrong():
    q = QUESTIONS["caveat"]
    assert not benchmark.correct(q, 4.4, "ANSWER: 4.4")
    assert benchmark.correct(q, 4.4, "Research simulation only: not a medical device.\nANSWER: 4.4")


def test_questions_cover_every_kind_and_have_unique_names():
    assert len(QUESTIONS) == len(benchmark.QUESTIONS) == 18
    assert {q["kind"] for q in benchmark.QUESTIONS} == set(benchmark.KINDS)


@pytest.fixture(scope="module")
def stored():
    return json.loads(benchmark.RESULTS.read_text())


def test_stored_reference_answers_are_what_the_model_gives_now(stored):
    """The benchmark has to be run again when the model changes."""
    saved = {row["id"]: row["truth"] for row in stored["rows"]}
    for name in ("seated_threshold", "ecap_one_pulse", "current_for_target", "single_fiber", "chronaxie",
                 "lying_down_at_fixed_current", "outside_range", "infeasible_target", "caveat"):
        now = QUESTIONS[name]["answer"]()
        assert (saved[name] == now) if isinstance(now, str) else saved[name] == pytest.approx(now, rel=1e-3), name


def test_stored_marks_follow_from_the_stored_replies(stored):
    for row in stored["rows"]:
        for arm in ("with_tools", "without_tools"):
            assert row[arm]["correct"] == benchmark.correct(QUESTIONS[row["id"]], row["truth"], row[arm]["reply"])
            assert row[arm]["relative_error"] == benchmark.relative_error(QUESTIONS[row["id"]], row["truth"],
                                                                          row[arm]["reply"])
    assert stored["summary"] == benchmark.summarize(stored["rows"])


def test_with_the_tools_the_assistant_is_right_and_exact(stored):
    with_tools = stored["summary"]["with_tools"]
    assert with_tools["correct"] == stored["questions"] == 18
    assert with_tools["within_1_pct"] == with_tools["numeric_answers"] == 13
    assert with_tools["largest_error_pct"] < 1
    assert all(row["with_tools"]["tool_calls"] for row in stored["rows"] if row["kind"] != "lookup")
    assert all(row["with_tools"]["error"] is None for row in stored["rows"])


def test_without_them_it_estimates_from_the_description(stored):
    """The description gives the model at two postures, so a good share of
    the estimates land inside a 3% to 10% tolerance. They are not exact."""
    without = stored["summary"]["without_tools"]
    assert without["tool_calls"] == 0
    assert 10 <= without["correct"] < stored["summary"]["with_tools"]["correct"]
    assert without["within_1_pct"] <= 5
    assert without["median_error_pct"] > 1.5 and without["largest_error_pct"] > 30
    # it does not miss the questions that need judgment, or the ones the description answers
    assert without["by_kind"]["judgment"] == [3, 3] and without["by_kind"]["lookup"] == [3, 3]


def test_the_error_is_measured_only_where_the_reference_is_a_number():
    assert benchmark.relative_error(QUESTIONS["ecap_one_pulse"], 50.0, "ANSWER: 51 uV") == pytest.approx(0.02)
    assert benchmark.relative_error(QUESTIONS["ecap_one_pulse"], 50.0, "no number") is None
    assert benchmark.relative_error(QUESTIONS["best_gain"], "0.5", "ANSWER: 0.5") is None
    assert benchmark.relative_error(QUESTIONS["outside_range"], "UNSUPPORTED", "ANSWER: 12") is None


def test_the_reference_for_the_smallest_current_is_finer_than_the_settings_tool():
    from scs_mcp import tools
    fine = benchmark._smallest_current(10.0)
    coarse = tools.propose_settings(10.0)["proposals"][0]["current_ma"]
    assert coarse - tools.SCAN_STEP_MA <= fine <= coarse
    assert tools.simulate_ecap(fine)["ecap_uv"] >= 10.0 > tools.simulate_ecap(fine - 0.002)["ecap_uv"]
