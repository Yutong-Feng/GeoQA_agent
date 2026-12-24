"""The model-backed interpreter on scripted sessions: retries on problems, freezing, and a full review."""

import json

import pytest

from geoqa.validation.agent import Validator
from geoqa.validation.interpreter import ROLE, ModelInterpreter, ReadingFailed, digest
from geoqa.validation.scoring import record
from tests.answering.scripted import ScriptedSessions, call, turn
from tests.validation.national import COUNTRIES, DATA, GDPPC, answer_reading, gain_cagr, gain_expr_cagr, question_reading, request, steps

QUESTION_READING = question_reading()


def interpreter(*scripts, max_attempts=3, max_turns=6) -> tuple[ModelInterpreter, ScriptedSessions]:
    sessions = ScriptedSessions(list(scripts))
    return ModelInterpreter(DATA, sessions, max_turns=max_turns, max_attempts=max_attempts, max_depth=3,
                            preview_rows=40), sessions


def submit(reading) -> object:
    return call("submit_reading", reading.model_dump_json())


def with_bad_field(reading):
    raw = reading.model_dump()
    raw["measures"][0]["sources"][0]["field"] = "population"
    return call("submit_reading", json.dumps(raw))


def results(session) -> list:
    return [r for _, rs in session.received for r in rs]


def test_the_question_is_read_from_its_text_and_the_catalog_and_retried_on_problems():
    model, sessions = interpreter([
        turn(call("list_datasets"), call("describe_dataset", dataset="wb_gdppc")),
        turn(with_bad_field(QUESTION_READING)),
        turn(submit(QUESTION_READING)),
    ])
    reading = model.read_question("Which country adds more nominal GDP?")
    assert reading == QUESTION_READING
    session = sessions.opened[0]
    assert session.role == ROLE
    assert [t.name for t in session.tools] == ["list_datasets", "describe_dataset", "submit_reading"]
    assert "Which country adds more nominal GDP?" in session.received[0][0]
    listed, described, rejected = results(session)
    assert "wb_pop" in listed.content and "NY.GDP.PCAP.CD" in described.content
    assert rejected.is_error and "field 'population'" in rejected.content
    assert digest(reading) == digest(question_reading())


def test_malformed_json_does_not_spend_an_attempt():
    model, _ = interpreter([turn(call("submit_reading", "{not json")), turn(submit(QUESTION_READING))], max_attempts=1)
    assert model.read_question("q") == QUESTION_READING


def test_a_question_reading_that_keeps_its_problems_is_not_frozen():
    model, _ = interpreter([turn(with_bad_field(QUESTION_READING)), turn(with_bad_field(QUESTION_READING))],
                           max_attempts=2)
    with pytest.raises(ReadingFailed, match="field 'population'"):
        model.read_question("q")


@pytest.mark.parametrize("script, reason", [
    ([turn(stop="refusal")], "refused"),
    ([turn(text="thinking"), turn(text="still thinking")], "within 2 model calls"),
    ([turn(stop="max_tokens")], "token limit"),
])
def test_no_reading_raises(script, reason):
    model, _ = interpreter(script, max_turns=2)
    with pytest.raises(ReadingFailed, match=reason):
        model.read_question("q")


def test_a_turn_without_a_tool_call_is_nudged():
    model, sessions = interpreter([turn(text="let me think"), turn(submit(QUESTION_READING))])
    model.read_question("q")
    assert sessions.opened[0].received[1][0] == model.prompt.nudge


def _case():
    gains = {c: gain_expr_cagr(c) for c in COUNTRIES}
    stated = round(gain_cagr("China", GDPPC) / 1e12, 2)
    return request(steps(), "China", stated), answer_reading("China", stated, gains)


def test_a_full_review_through_the_interpreter():
    req, reading = _case()
    bad = reading.model_dump()
    bad["claims"][1]["tree"]["criterion"]["compute"]["args"][0]["args"][0]["args"][0]["input"] = "s7"
    model, sessions = interpreter([turn(call("submit_reading", json.dumps(bad))), turn(submit(reading))])
    report = Validator(DATA, model.for_question(QUESTION_READING)).review(req)
    assert report.passed, report.issues
    session = sessions.opened[0]
    opening = session.received[0][0]
    assert QUESTION_READING.model_dump_json(indent=1) in opening and "s1: query" in opening and "SP.POP.TOTL" in opening
    assert "step s7, which the claim does not cite" in results(session)[0].content


def test_an_answer_reading_that_keeps_its_problems_leaves_its_claims_unknown():
    req, reading = _case()
    bad = reading.model_dump()
    bad["claims"] = bad["claims"][:1]
    model, _ = interpreter([turn(call("submit_reading", json.dumps(bad)))], max_attempts=1)
    report = Validator(DATA, model.for_question(QUESTION_READING)).review(req)
    assert record(report)["decision"] == "abstain"
    assert {n.node_id: n.status for n in report.graph}["c2:unread"] == "UNKNOWN"
