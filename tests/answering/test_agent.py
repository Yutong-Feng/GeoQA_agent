"""The Answering Agent's tool loop, run against scripted model replies and in-memory agents."""

import json
from typing import Literal

import pytest

from geoqa.answering.agent import PROMPTS, AnsweringAgent, experiment_parameters, load_prompt
from geoqa.contracts.data import DataRef, TimeWindow
from geoqa.contracts.experiment import ExperimentResult, SpecBase, spec_adapter
from geoqa.contracts.review import EvidenceRequest, Issue, QuestionRecord, ValidationReport
from geoqa.contracts.task import Delivered, Escalated, ModelRun, TaskContext
from geoqa.pipeline import answer_question
from geoqa.store import load_context
from tests.answering.scripted import (
    LLM_CONFIG, TOKENS, FakeExperimentAgent, MeanShiftSpec, ScriptedSessions, call, submit, turn,
)
from tests.fakes import FakeDataAgent
from tests.fakes_scripted import ScriptedValidator

QUESTION = "Did traffic volume change in spring 2024?"
MAX_TURNS = 4

BY_DISTRICT = {"dataset": "traffic", "group_by": ["district"], "aggregate": {"volume": "mean"}}
SHIFT = {"method": "mean_shift", "dataset": "traffic", "field": "volume",
         "before": {"start": "2024-01-01", "end": "2024-03-01"},
         "after": {"start": "2024-03-01", "end": "2024-05-01"}}


def _agent(sessions: ScriptedSessions, **kwargs) -> AnsweringAgent:
    data = FakeDataAgent.from_fixtures()
    return AnsweringAgent(data, FakeExperimentAgent(data), sessions,
                          **{"max_turns": MAX_TURNS, "preview_rows": 20, **kwargs})


def _run(*scripts, verdicts=(True,), tmp_path, **kwargs) -> tuple[Delivered | Escalated, ScriptedSessions]:
    sessions = ScriptedSessions(list(scripts))
    outcome = answer_question(QUESTION, _agent(sessions, **kwargs), ScriptedValidator(list(verdicts)),
                              max_rounds=3, runs_dir=tmp_path)
    return outcome, sessions


def test_full_round_records_steps_previews_and_draft(tmp_path):
    outcome, sessions = _run([
        turn(call("list_datasets"), call("describe_dataset", dataset="stations")),
        turn(call("query_data", **BY_DISTRICT), call("query_data", dataset="stations")),
        turn(call("run_experiment", spec=SHIFT)),
        turn(submit(("D03 has the highest mean volume, 1571.25 vehicles/day.", ["s1"]),
                    ("Mean volume rose by 105.8 vehicles/day.", ["s3"]))),
    ], tmp_path=tmp_path)

    assert isinstance(outcome, Delivered)
    ctx = outcome.context
    assert [type(s.output) for s in ctx.steps] == [DataRef, DataRef, ExperimentResult]
    assert ctx.steps[0].output.spec.group_by == ["district"]
    assert ctx.steps[2].output.estimates[0].value == pytest.approx((7795 - 7160) / 6)  # Mar-Apr minus Jan-Feb means
    assert outcome.answer.claims[1].evidence == ["s3"]
    assert load_context(tmp_path / f"{ctx.task_id}.json") == ctx

    received = sessions.opened[0].received
    catalog, schema = (r.content for r in received[1][1])
    assert "traffic" in catalog and "stations" in catalog
    assert json.loads(schema)["crs"] == "EPSG:4326"
    table, vector = (r.content for r in received[2][1])
    assert table.startswith("Recorded as step s1.\n3 rows x 2 columns") and "1571.25" in table
    assert vector.startswith("Recorded as step s2.") and "geometry Point" in vector and "POINT" not in vector
    (experiment,) = received[3][1]
    assert experiment.content.startswith("Recorded as step s3.") and '"shift"' in experiment.content
    assert not any(r.is_error for _, results in received for r in results)


@pytest.mark.parametrize("bad, error", [
    (call("query_data", "{not json"), "ValidationError"),
    (call("query_data", dataset="nope"), "KeyError: \"unknown dataset 'nope'\""),
    (call("query_data", dataset="traffic", fields=["colour"]), "ValueError: unknown fields"),
    (call("query_data", dataset="traffic", fields=["volume"], aggregate={"volume": "sum"}), "exclusive"),
    (call("describe_dataset", dataset="nope"), "KeyError"),
    (call("describe_dataset", name="traffic"), "ValidationError"),
    (call("run_experiment", spec={**SHIFT, "method": "nope"}), "ValidationError"),
    (call("run_experiment", spec={**SHIFT, "dataset": "nope"}), "KeyError"),
    (call("run_experiment", **SHIFT), "ValidationError"),
    (submit(("Volume fell.", ["s9"])), "unknown step ids: ['s9']"),
    (call("submit_answer", text="no claims field"), "ValidationError"),
    (call("forecast", horizon=3), "unknown tool 'forecast'"),
])
def test_rejected_call_returns_error_and_records_nothing(bad, error, tmp_path):
    outcome, sessions = _run([turn(bad), turn(submit())], tmp_path=tmp_path)
    assert isinstance(outcome, Delivered)
    assert outcome.context.steps == []
    _, (result,) = sessions.opened[0].received[1]
    assert result.is_error and error in result.content


def test_text_only_turn_is_nudged_to_submit(tmp_path):
    outcome, sessions = _run([turn(text="Traffic rose."), turn(submit())], tmp_path=tmp_path)
    assert isinstance(outcome, Delivered)
    assert sessions.opened[0].received[1] == (load_prompt("v2").nudge, [])


@pytest.mark.parametrize("script, reason", [
    ([turn(call("list_datasets"))] * MAX_TURNS, f"no answer was accepted within {MAX_TURNS} model calls"),
    ([turn(stop="refusal")], "refused"),
    ([turn(stop="max_tokens")], "token limit"),
    ([turn(call("submit_answer", '{"text": "Traffic ro'), stop="max_tokens")], "token limit"),
])
def test_round_without_answer_escalates_with_reason(script, reason, tmp_path):
    outcome, sessions = _run(script, tmp_path=tmp_path)
    assert isinstance(outcome, Escalated)
    assert outcome.reason.startswith("round 1 produced no draft:") and reason in outcome.reason
    assert len(sessions.opened[0].received) == len(script)
    saved = load_context(tmp_path / f"{outcome.context.task_id}.json")
    assert saved.escalation == outcome.reason
    assert saved.model_runs[0].turns == len(script)


def test_cut_off_turn_with_accepted_answer_delivers(tmp_path):
    outcome, _ = _run([turn(submit(), stop="max_tokens")], tmp_path=tmp_path)
    assert isinstance(outcome, Delivered)


def test_revision_round_sees_issues_and_cites_earlier_steps(tmp_path):
    outcome, sessions = _run(
        [turn(call("query_data", **BY_DISTRICT)), turn(submit(("D03 leads with 1571 vehicles/day.", ["s1"])))],
        [turn(submit(("D03 leads with 1571.25 vehicles/day.", ["s1"]), text="revised"))],
        verdicts=(False, True), tmp_path=tmp_path,
    )
    assert isinstance(outcome, Delivered)
    assert [d.text for d in outcome.context.drafts] == ["answer", "revised"]
    assert outcome.answer.claims[0].evidence == ["s1"]
    assert len(outcome.context.steps) == 1

    first, second = (s.received[0][0] for s in sessions.opened)
    assert "Steps recorded in earlier rounds\nnone" in first and "did not pass review" not in first
    assert f's1 (round 1): query {{"dataset":"traffic"' in second
    assert "D03 leads with 1571 vehicles/day." in second
    assert "- [data] claim c1: value does not match the source" in second


class _LevelledValidator:
    """Fails round 1 with a knowledge-level issue, a question reading and an evidence request, then passes."""

    def __init__(self):
        self.calls = 0

    def review(self, request):
        self.calls += 1
        if self.calls > 1:
            return ValidationReport(passed=True)
        return ValidationReport(
            passed=False,
            issues=[Issue(claim_id="c1", category="reasoning", level="knowledge", route="inference",
                          detail="the mean is not a total")],
            question=QuestionRecord(purpose="contemporary_inference", measure="total traffic volume"),
            requests=[EvidenceRequest(claim_id="c1", gap="no total per district"),
                      EvidenceRequest(claim_id=None, gap="no 2019 base year", status="unavailable")],
        )


def test_revision_round_sees_levels_reading_and_requests(tmp_path):
    sessions = ScriptedSessions([[turn(call("query_data", **BY_DISTRICT)), turn(submit(("D03 leads.", ["s1"])))],
                                 [turn(submit(("D03 leads.", ["s1"])))]])
    outcome = answer_question(QUESTION, _agent(sessions), _LevelledValidator(), max_rounds=3, runs_dir=tmp_path)
    assert isinstance(outcome, Delivered)
    second = sessions.opened[1].received[0][0]
    assert "- [knowledge/inference/reasoning] claim c1: the mean is not a total" in second
    assert '"measure":"total traffic volume"' in second
    assert "- claim c1: no total per district\n" in second
    assert "- the answer as a whole: no 2019 base year (the reviewer asked the Data Agent, which has none of it)" in second


def test_model_runs_record_profile_model_prompt_and_usage(tmp_path):
    outcome, _ = _run(
        [turn(call("list_datasets")), turn(submit())], [turn(submit())],
        verdicts=(False, True), tmp_path=tmp_path,
    )
    version = load_prompt("v2").version
    assert outcome.context.model_runs == [
        ModelRun(round=1, profile="claude-flagship", model="claude-opus-5-5", prompt_version=version,
                 turns=2, input_tokens=2 * TOKENS[0], output_tokens=2 * TOKENS[1]),
        ModelRun(round=2, profile="claude-flagship", model="claude-opus-5-5", prompt_version=version,
                 turns=1, input_tokens=TOKENS[0], output_tokens=TOKENS[1]),
    ]


def test_switching_the_role_profile_is_recorded():
    sessions = ScriptedSessions([[turn(submit())]], config=LLM_CONFIG.with_roles({"answering": "deepseek-flagship"}))
    ctx = TaskContext(question=QUESTION)
    _agent(sessions).draft(ctx)
    assert sessions.opened[0].role == "answering"
    assert (ctx.model_runs[0].profile, ctx.model_runs[0].model) == ("deepseek-flagship", "deepseek-v4-pro")


def test_tool_schemas_have_object_roots():
    sessions = ScriptedSessions([[turn(submit())]])
    _agent(sessions).draft(TaskContext(question=QUESTION))
    tools = {t.name: t for t in sessions.opened[0].tools}
    assert set(tools) == set(load_prompt("v2").tools)
    assert all(t.parameters["type"] == "object" for t in tools.values())


class CountSpec(SpecBase):
    method: Literal["count"] = "count"
    window: TimeWindow


def test_experiment_parameters_keep_refs_resolvable_for_several_methods():
    schema = spec_adapter([MeanShiftSpec, CountSpec]).json_schema()
    wrapped = experiment_parameters(schema)
    assert wrapped["type"] == "object" and wrapped["required"] == ["spec"]
    assert "oneOf" in wrapped["properties"]["spec"] and "$defs" not in wrapped["properties"]["spec"]
    refs = {r.removeprefix("#/$defs/") for r in _refs(wrapped)}
    assert refs and refs <= set(wrapped["$defs"])


def _refs(node):
    if isinstance(node, dict):
        yield from ([node["$ref"]] if "$ref" in node else [])
        for v in node.values():
            yield from _refs(v)
    elif isinstance(node, list):
        for v in node:
            yield from _refs(v)


@pytest.mark.parametrize("name", sorted(p.stem for p in PROMPTS.glob("*.toml")))
def test_every_prompt_file_builds_an_agent(name):
    sessions = ScriptedSessions([[turn(submit())], [turn(submit())]])
    agent = _agent(sessions, prompt=name)
    ctx = TaskContext(question=QUESTION)
    agent.draft(ctx)
    ctx.add_review(ScriptedValidator([False]).review(ctx.review_request()))
    agent.draft(ctx)  # renders the revision template
    assert all(r.prompt_version.startswith(f"{name}@") for r in ctx.model_runs)
