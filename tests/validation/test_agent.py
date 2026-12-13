"""Validator behaviour on the kindergarten record-count case and on evidence that cannot be obtained."""

from datetime import datetime, timezone

import pytest

from geoqa.contracts.answer import Answer, Claim
from geoqa.contracts.data import DataRef, QuerySpec
from geoqa.contracts.review import ClaimVerdict, Issue, QuestionRecord, ReviewRequest, ValidationReport
from geoqa.contracts.task import Delivered, Escalated, TaskContext
from geoqa.pipeline import answer_question
from geoqa.validation.agent import Check, Interpretation, Validator, combine
from tests.fakes import FakeDataAgent
from tests.validation.scripted import CASES, LABELLED_CHUNKS, QUESTION, KindergartenAnswering, interpret

DATA = FakeDataAgent.from_fixtures()
ANSWERS = {case["id"]: case["answer"] for case in CASES["cases"]}


def _request(answer: dict, evidence: dict | None = None) -> ReviewRequest:
    if evidence is None:
        evidence = {"s1": DATA.query(LABELLED_CHUNKS).ref}
    return ReviewRequest(question=CASES["question"], answer=Answer.model_validate(answer), evidence=evidence)


def test_fixture_replays_the_handoff_query_result():
    frame = DATA.query(LABELLED_CHUNKS).frame
    assert sorted(map(list, frame.itertuples(index=False))) == sorted(CASES["query_result"]["rows"])


@pytest.mark.parametrize("case", CASES["cases"], ids=lambda c: c["id"])
def test_review_matches_the_expected_report(case):
    report = Validator(DATA, interpret).review(_request(case["answer"]))
    expected = case["expected_report"]
    assert report.passed == expected["passed"]
    assert report.question == QUESTION
    # The expected issue is the knowledge-level one. Calling chunks kindergartens also
    # answers a different measure than the question asks, which the information level reports.
    knowledge = [(i.claim_id, i.category, i.detail) for i in report.issues if i.level == "knowledge"]
    assert knowledge == [(i["claim_id"], i["category"], i["detail"]) for i in expected["issues"]]
    assert all(i.route == "inference" for i in report.issues if i.level == "knowledge")
    assert [i.level for i in report.issues] == ([] if expected["passed"] else ["information", "knowledge"])
    assert [v.verdict for v in report.verdicts] == ["TRUE" if expected["passed"] else "FALSE"]
    # The validator replays the cited step itself, so its own ref is recorded.
    assert [r.spec for r in report.verdicts[0].evidence] == [LABELLED_CHUNKS]


def test_revising_the_unit_passes_in_the_second_round(tmp_path):
    answering = KindergartenAnswering(
        DATA, [ANSWERS["confuses_records_with_kindergartens"], ANSWERS["reports_record_counts"]])
    outcome = answer_question(CASES["question"], answering, Validator(DATA, interpret),
                              max_rounds=3, runs_dir=tmp_path)
    assert isinstance(outcome, Delivered)
    assert [r.passed for r in outcome.context.reviews] == [False, True]
    assert {i.level for i in outcome.context.reviews[0].issues} == {"information", "knowledge"}
    assert outcome.answer.claims[0].evidence == ["s1"]


class _UnreplayableAnswering:
    """Cites a ref whose id does not match its spec, which the Data Agent refuses to fetch."""

    def draft(self, ctx: TaskContext) -> None:
        real = DATA.query(LABELLED_CHUNKS).ref
        step = ctx.add_step(real.model_copy(update={"ref_id": "forged"}))
        claim = ANSWERS["reports_record_counts"]["claims"][0] | {"evidence": [step.step_id]}
        ctx.add_draft(Answer(text=ANSWERS["reports_record_counts"]["text"], claims=[Claim.model_validate(claim)]))


def test_unreplayable_evidence_is_unknown_and_escalates(tmp_path):
    outcome = answer_question(CASES["question"], _UnreplayableAnswering(), Validator(DATA, interpret),
                              max_rounds=2, runs_dir=tmp_path)
    assert isinstance(outcome, Escalated)
    assert outcome.reason == "no draft passed review in 2 rounds"
    for report in outcome.context.reviews:
        assert [v.verdict for v in report.verdicts] == ["UNKNOWN"]
        # Evidence that cannot be read fails at the data level, before any knowledge check can run.
        assert [(i.category, i.level, i.route) for i in report.issues] == [("data", "data", None)]
        assert len(report.requests) == 1
        assert report.requests[0].claim_id == "c1" and "cannot be replayed" in report.requests[0].gap


def _one_claim(checks: list[Check], purpose: str = "contemporary_inference") -> ValidationReport:
    answer = {"text": "t", "claims": [{"claim_id": "c1", "statement": "s", "evidence": ["s1"]}]}
    reading = Interpretation(QuestionRecord(purpose=purpose, measure="m"), checks)
    return Validator(DATA, lambda request: reading).review(_request(answer))


def _check(claim_id="c1", inputs=None, test=lambda e: True, level="knowledge", route="condition", detail="d"):
    return Check(claim_id, level, route, "data", detail, inputs or {}, test)


def test_validator_runs_its_own_queries_and_records_them():
    spec = QuerySpec(dataset="urban_chunks", aggregate={"chunk_id": "count"})
    report = _one_claim([_check(inputs={"all": spec}, test=lambda e: len(e["all"].frame) == 1)])
    assert report.passed
    assert [r.spec for r in report.verdicts[0].evidence] == [spec]


def test_a_rejected_query_becomes_an_evidence_request():
    spec = QuerySpec(dataset="preschools")  # not in the fixture catalog
    report = _one_claim([_check(inputs={"entities": spec}, route="target")])
    assert not report.passed
    assert report.verdicts[0].verdict == "UNKNOWN"
    assert report.requests[0].queries == [spec]
    assert "KeyError" in report.requests[0].gap


def test_a_claim_without_checks_is_unknown():
    report = _one_claim([])
    assert report.verdicts[0].verdict == "UNKNOWN"
    assert report.issues[0].detail == "no check ties this claim to evidence"


def test_answer_level_failure_fails_the_report():
    report = _one_claim([_check(),
                         _check(None, level="information", route=None, detail="Tampines is missing",
                                test=lambda e: False)])
    assert report.verdicts[0].verdict == "TRUE"
    assert not report.passed
    assert report.issues[0].claim_id is None


def test_checks_on_unknown_claims_are_rejected():
    with pytest.raises(ValueError, match="c9"):
        _one_claim([_check("c9")])


@pytest.mark.parametrize("purpose, route", [("projection", "target"), ("prediction", "target"),
                                            ("retrojection", "condition")])
def test_routes_the_purpose_leaves_unavailable_are_rejected(purpose, route):
    with pytest.raises(ValueError, match="unavailable"):
        _one_claim([_check(route=route)], purpose=purpose)


def test_other_purpose_leaves_every_route_available():
    for route in ("target", "condition", "inference"):
        assert _one_claim([_check(route=route)], purpose="other").verdicts[0].verdict == "TRUE"


@pytest.mark.parametrize("level, route", [("knowledge", None), ("information", "inference")])
def test_only_knowledge_checks_take_a_route(level, route):
    with pytest.raises(ValueError, match="cannot take route"):
        _one_claim([_check(level=level, route=route)])
    if route is not None:
        with pytest.raises(ValueError, match="only knowledge-level"):
            Issue(claim_id=None, category="other", detail="d", level=level, route=route)


def test_infrastructure_failures_propagate():
    class Broken(FakeDataAgent):
        def fetch(self, ref):
            raise ConnectionError("data lake unreachable")

    request = _request(ANSWERS["reports_record_counts"])
    with pytest.raises(ConnectionError):
        Validator(Broken({}), interpret).review(request)


@pytest.mark.parametrize("verdicts, joined", [
    ([], "UNKNOWN"), (["TRUE"], "TRUE"), (["TRUE", "UNKNOWN"], "UNKNOWN"),
    (["UNKNOWN", "FALSE"], "FALSE"), (["TRUE", "TRUE"], "TRUE"),
])
def test_combine_is_three_valued_and(verdicts, joined):
    assert combine(verdicts) == joined


def test_a_passing_report_cannot_hold_an_unsettled_claim():
    with pytest.raises(ValueError, match="cannot hold"):
        ValidationReport(passed=True, verdicts=[ClaimVerdict(claim_id="c1", verdict="UNKNOWN")])
