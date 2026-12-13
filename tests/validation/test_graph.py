"""Validation graph semantics: three-valued joins, gating, roles, and the graph a review reports."""

import pytest

from geoqa.contracts.answer import Answer
from geoqa.contracts.data import QuerySpec
from geoqa.contracts.review import QuestionRecord, ReviewRequest
from geoqa.validation.agent import Check, Interpretation, Validator
from geoqa.validation.graph import Node, evaluate, kleene_and, kleene_or
from tests.fakes import FakeDataAgent

DATA = FakeDataAgent.from_fixtures()
ANY_DATA = QuerySpec(dataset="urban_chunks", aggregate={"chunk_id": "count"})
VERDICTS = ["TRUE", "FALSE", "UNKNOWN"]


@pytest.mark.parametrize("a", VERDICTS)
@pytest.mark.parametrize("b", VERDICTS)
def test_kleene_joins_match_the_truth_tables(a, b):
    rank = {"FALSE": 0, "UNKNOWN": 1, "TRUE": 2}  # Kleene AND is min and OR is max on this order
    assert kleene_and([a, b]) == min(a, b, key=rank.get)
    assert kleene_or([a, b]) == max(a, b, key=rank.get)


def _eval(nodes, leaves, roles=None):
    called = []

    def leaf(i):
        called.append(i)
        return leaves[i]

    status = evaluate("root", {n.node_id: n for n in nodes}, leaf,
                      {i: "required" for i in [*leaves, *(n.node_id for n in nodes)]} | (roles or {}))
    return status, called


def test_a_failed_requirement_blocks_the_node_without_evaluating_its_children():
    nodes = [Node("root", "obligation", "r", ("claim",)),
             Node("anchor", "obligation", "the anchor is unambiguous", ("k_anchor",)),
             Node("claim", "claim", "next nearest", ("k_rank",), requires=("anchor",))]
    status, called = _eval(nodes, {"k_anchor": "FALSE", "k_rank": "TRUE"})
    assert status["claim"] == "BLOCKED" and status["root"] == "UNKNOWN"
    assert called == ["k_anchor"]


def test_deferred_children_are_skipped_and_diagnostic_ones_do_not_count():
    nodes = [Node("root", "obligation", "r", ("k_now", "k_later", "k_note"))]
    status, called = _eval(nodes, {"k_now": "TRUE", "k_later": "FALSE", "k_note": "FALSE"},
                           {"k_later": "deferred", "k_note": "diagnostic"})
    assert status["root"] == "TRUE"
    assert status["k_later"] == "DEFERRED" and status["k_note"] == "FALSE"
    assert "k_later" not in called


@pytest.mark.parametrize("combine, leaves, expected", [
    ("any", {"a": "FALSE", "b": "TRUE"}, "TRUE"),
    ("any", {"a": "FALSE", "b": "UNKNOWN"}, "UNKNOWN"),
    ("all", {"a": "TRUE", "b": "UNKNOWN"}, "UNKNOWN"),
])
def test_quantifiers(combine, leaves, expected):
    status, _ = _eval([Node("root", "obligation", "r", ("a", "b"), combine=combine)], leaves)
    assert status["root"] == expected


def test_not_negates_one_child_and_cycles_are_rejected():
    status, _ = _eval([Node("root", "obligation", "r", ("a",), combine="not")], {"a": "FALSE"})
    assert status["root"] == "TRUE"
    with pytest.raises(ValueError, match="cycle"):
        _eval([Node("root", "obligation", "r", ("x",)), Node("x", "obligation", "x", ("root",))], {})


def _review(checks, nodes, purpose="contemporary_inference", claims=("c1",)):
    answer = Answer(text="t", claims=[{"claim_id": c, "statement": c, "evidence": []} for c in claims])
    reading = Interpretation(QuestionRecord(purpose=purpose, measure="m"), checks, nodes)
    return Validator(DATA, lambda _: reading).review(ReviewRequest(question="q", answer=answer, evidence={}))


def _check(check_id, holds, claim_id=None, level="knowledge", route="inference", role="required", inputs=None):
    return Check(claim_id, level, route, "data", f"{check_id} fails", inputs or {}, lambda e: holds,
                 check_id=check_id, role=role)


def test_review_reports_the_root_cause_and_marks_dependent_claims_blocked():
    checks = [_check("k_anchor", False, level="information", route=None, inputs={"q": ANY_DATA}),
              _check("k_rank", True, "c1", inputs={"q": ANY_DATA})]
    nodes = [Node("anchor", "obligation", "the anchor is unambiguous", ("k_anchor",), level="information"),
             Node("next", "claim", "next nearest", ("k_rank",), requires=("anchor",), claim_id="c1")]
    report = _review(checks, nodes)
    assert not report.passed
    assert [v.verdict for v in report.verdicts] == ["UNKNOWN"]
    assert [i.detail for i in report.issues] == ["k_anchor fails"]
    status = {n.node_id: n.status for n in report.graph}
    assert status == {"answer": "UNKNOWN", "anchor": "FALSE", "next": "BLOCKED",
                      "k_anchor": "FALSE", "k_rank": "BLOCKED"}
    # The anchor is a precondition of the claim, so it reaches the answer only through it.
    assert report.graph[0].node_id == "answer" and report.graph[0].children == ["next"]
    # The blocked claim fetched nothing of its own.
    assert report.verdicts[0].evidence == []


def test_a_deferred_check_may_name_a_route_the_purpose_cannot_check_yet():
    checks = [_check("k_fit", True, "c1", route="inference"),
              _check("k_target", False, "c1", route="target", role="deferred")]
    report = _review(checks, [], purpose="prediction")
    assert report.passed
    assert {n.node_id: n.status for n in report.graph}["k_target"] == "DEFERRED"
    with pytest.raises(ValueError, match="unavailable"):
        _review([_check("k_target", True, "c1", route="target")], [], purpose="prediction")


def test_malformed_graphs_are_rejected():
    with pytest.raises(ValueError, match="unknown ids"):
        _review([_check("k1", True, "c1")], [Node("n", "obligation", "n", ("k9",))])
    with pytest.raises(ValueError, match="same claim"):
        _review([], [Node("a", "claim", "a", (), claim_id="c1"), Node("b", "claim", "b", (), claim_id="c1")])


def test_a_requirement_only_matters_for_the_nodes_that_require_it():
    identified = Node("identified", "obligation", "pre-trends are parallel", ("k_parallel",))
    checks = [_check("k_parallel", False), _check("k_rise", True, "c1")]
    causal = Node("causal", "claim", "the policy caused the rise", ("k_rise",), requires=("identified",), claim_id="c1")
    report = _review(checks, [identified, causal])
    assert not report.passed and report.graph[0].children == ["causal"]
    # A descriptive claim does not require identification, so the same failing check never runs.
    rise = Node("rise", "claim", "arrivals rose more than elsewhere", ("k_rise",), claim_id="c1")
    report = _review(checks, [identified, rise])
    assert not report.passed  # an unrequired, uncontained obligation still binds the answer
    report = _review([checks[1]], [rise])
    assert report.passed


def test_a_failed_diagnostic_shows_in_the_graph_but_raises_no_issue():
    report = _review([_check("k_fit", True, "c1"), _check("k_units", False, "c1", role="diagnostic")], [])
    assert report.passed and report.issues == []
    assert {n.node_id: n.status for n in report.graph}["k_units"] == "FALSE"


def test_checks_report_their_inputs_and_what_the_evidence_showed():
    check = Check("c1", "knowledge", "target", "data", "count differs", {"all": ANY_DATA},
                  lambda e: True, check_id="k_count", observe=lambda e: f"{len(e['all'].frame)} row")
    node = next(n for n in _review([check], []).graph if n.node_id == "k_count")
    assert node.inputs == ["urban_chunks"] and node.observed == "1 row"
