"""Reports reduced to rows, and rows scored against external labels."""

import pytest

from geoqa.contracts.review import EvidenceRequest, GraphNode, Issue, ValidationReport
from geoqa.validation.scoring import Label, metrics, record


def _report(root, checks, issues=(), requests=()):
    graph = [GraphNode(node_id="answer", kind="answer", statement="a", status=root, combine="all")]
    graph += [GraphNode(node_id=f"k{i}", kind="check", statement="c", status=s, level=lv, role=role)
              for i, (lv, s, role) in enumerate(checks)]
    return ValidationReport(passed=root == "TRUE", graph=graph, issues=list(issues), requests=list(requests))


def test_a_record_keeps_the_three_values_and_the_root_causes():
    report = _report("UNKNOWN",
                     [("data", "TRUE", "required"), ("information", "FALSE", "required"),
                      ("knowledge", "BLOCKED", "required"), ("knowledge", "FALSE", "diagnostic"),
                      ("knowledge", "DEFERRED", "deferred")],
                     issues=[Issue(claim_id=None, category="coverage", detail="d", level="information")],
                     requests=[EvidenceRequest(claim_id=None, gap="g", status="unavailable")])
    row = record(report)
    assert row["decision"] == "abstain"
    # A blocked check was not assessed, so its level is UNKNOWN; diagnostics and deferred checks do not count.
    assert (row["data"], row["information"], row["knowledge"]) == ("TRUE", "FALSE", "UNKNOWN")
    assert row["root_levels"] == ["information"] and row["root_routes"] == []
    assert (row["checks_false"], row["checks_blocked"], row["checks_deferred"]) == (2, 1, 1)
    assert (row["open_requests"], row["unavailable_requests"]) == (1, 1)


def test_a_level_without_required_checks_is_none():
    assert record(_report("TRUE", [("data", "TRUE", "required")]))["knowledge"] is None


def _row(decision, levels=()):
    return {"decision": decision, "root_levels": list(levels)}


def test_metrics_match_a_hand_count():
    rows = [
        (_row("pass"), Label(True)),                        # valid, passed
        (_row("refute", ["data"]), Label(True)),            # valid, false alarm
        (_row("refute", ["knowledge"]), Label(False, "knowledge")),  # caught, refuted, right level
        (_row("abstain", ["data"]), Label(False, "information")),    # caught by abstaining, wrong level
        (_row("pass"), Label(False, "data")),               # missed
    ]
    m = metrics(rows)
    assert (m["n"], m["n_valid"], m["n_invalid"]) == (5, 2, 3)
    assert m["catch_rate"] == pytest.approx(2 / 3)
    assert m["refute_rate"] == pytest.approx(1 / 3)
    assert m["false_alarm_rate"] == pytest.approx(1 / 2)
    assert m["abstain_rate"] == pytest.approx(1 / 5)
    assert m["selective_accuracy"] == pytest.approx(2 / 4)  # right: rows 1 and 3; wrong: rows 2 and 5
    assert m["level_hit_rate"] == pytest.approx(1 / 2)


def test_an_empty_denominator_gives_none():
    m = metrics([(_row("pass"), Label(True))])
    assert m["catch_rate"] is None and m["level_hit_rate"] is None and m["false_alarm_rate"] == 0.0
