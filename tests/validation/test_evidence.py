"""The two loops around a review: asking the evidence service for missing data, and re-checking only what a revision changed."""

import pytest

from geoqa.contracts.answer import Answer
from geoqa.contracts.data import QuerySpec
from geoqa.contracts.review import EvidenceRequest, EvidenceResponse, QuestionRecord, ReviewRequest
from geoqa.validation.agent import Check, Interpretation, Validator
from tests.fakes import FakeDataAgent

DATA = FakeDataAgent.from_fixtures()
HELD = QuerySpec(dataset="urban_chunks", aggregate={"chunk_id": "count"})  # the fixture catalog has it
ELSEWHERE = QuerySpec(dataset="preschools")  # the fixture catalog lacks it


class Counting:
    """Data Agent that counts the queries it answers."""

    def __init__(self, data):
        self.data, self.queries = data, 0

    def query(self, spec):
        self.queries += 1
        return self.data.query(spec)

    def fetch(self, ref):
        return self.data.fetch(ref)


class Service:
    """Evidence service that can find the datasets in `finds`, standing in for one with a wider catalog."""

    def __init__(self, finds: dict[str, QuerySpec]):
        self.finds, self.requests = finds, []

    def resolve(self, request: EvidenceRequest) -> EvidenceResponse:
        self.requests.append(request)
        results = [DATA.query(self.finds[q.dataset]) if q.dataset in self.finds else None for q in request.queries]
        found = sum(r is not None for r in results)
        status = "unavailable" if not found else "complete" if found == len(results) else "partial"
        return EvidenceResponse(status=status, results=results)


def _review(checks, statement="c1", data=DATA, evidence=None, history=(), budget=8):
    answer = Answer(text="t", claims=[{"claim_id": "c1", "statement": statement, "evidence": []}])
    reading = Interpretation(QuestionRecord(purpose="contemporary_inference", measure="m"), checks)
    request = ReviewRequest(question="q", answer=answer, evidence={}, history=list(history))
    return Validator(data, lambda _: reading, evidence, budget).review(request)


def _check(check_id, inputs, holds=lambda e: True):
    return Check("c1", "knowledge", "target", "data", f"{check_id} fails", inputs, holds, check_id=check_id)


def test_a_query_the_data_agent_rejects_is_settled_by_the_evidence_service():
    service = Service({"preschools": HELD})
    report = _review([_check("k1", {"x": ELSEWHERE}, lambda e: len(e["x"].frame) == 1)], evidence=service)
    assert report.passed and report.issues == []
    assert [r.status for r in report.requests] == []  # nothing stays open
    assert service.requests[0].node_id == "k1" and service.requests[0].queries == [ELSEWHERE]


@pytest.mark.parametrize("finds, status", [({}, "unavailable"), ({"preschools": HELD}, "partial")])
def test_evidence_still_missing_leaves_an_open_request_with_the_reply(finds, status):
    other = QuerySpec(dataset="clinics")
    report = _review([_check("k1", {"x": ELSEWHERE, "y": other})], evidence=Service(finds))
    assert not report.passed and report.verdicts[0].verdict == "UNKNOWN"
    assert [(r.node_id, r.status) for r in report.requests] == [("k1", status)]


def test_without_an_evidence_service_the_request_is_never_sent():
    report = _review([_check("k1", {"x": ELSEWHERE})])
    assert [r.status for r in report.requests] == [None]


def test_an_input_is_asked_for_once_and_the_budget_bounds_the_requests():
    service = Service({})
    _review([_check("k1", {"x": ELSEWHERE}), _check("k2", {"x": ELSEWHERE})], evidence=service)
    assert len(service.requests) == 1  # k2 shares k1's input and its reply
    service = Service({})
    report = _review([_check("k1", {"x": ELSEWHERE}), _check("k2", {"x": QuerySpec(dataset="clinics")})],
                     evidence=service, budget=1)
    assert len(service.requests) == 1
    assert [r.status for r in report.requests] == ["unavailable", None]


def test_the_response_status_must_match_its_results():
    with pytest.raises(ValueError, match="does not match"):
        EvidenceResponse(status="complete", results=[None])


def test_a_revision_rechecks_only_the_checks_whose_key_changed():
    checks = [_check("k1", {"x": HELD}), _check("k2", {"x": HELD}, lambda e: False)]
    first = _review(checks)
    data = Counting(DATA)
    # The same claim and checks: both verdicts come back from the first review without a query.
    again = _review(checks, data=data, history=[first])
    assert data.queries == 0
    assert {n.node_id: (n.status, n.reused) for n in again.graph if n.kind == "check"} == {
        "k1": ("TRUE", True), "k2": ("FALSE", True)}
    assert [i.detail for i in again.issues] == ["k2 fails"]  # a reused FALSE still names its root cause
    # A reworded claim changes every key under it, so its checks run again.
    revised = _review(checks, statement="c1, narrowed", data=data, history=[first])
    assert data.queries == 1 and not any(n.reused for n in revised.graph)


def test_an_unknown_check_is_not_reused_since_its_evidence_may_now_exist():
    first = _review([_check("k1", {"x": ELSEWHERE})])
    later = _review([_check("k1", {"x": ELSEWHERE})], evidence=Service({"preschools": HELD}), history=[first])
    assert later.passed and not any(n.reused for n in later.graph)
