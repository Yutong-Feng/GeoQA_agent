"""Turns validation reports into numbers that can be compared with labels the validator never saw.

A report is reduced to one record per answer. The answer-level decision keeps the three
values of the graph's root: `pass` when it is TRUE, `refute` when it is FALSE, and `abstain`
when it is UNKNOWN or BLOCKED, since stopping an answer for want of evidence is not the same
as showing it wrong. Metrics then compare records with external labels, so the validator is
scored, never the scorer.
"""

from dataclasses import dataclass
from typing import Literal

from geoqa.contracts.review import Level, ValidationReport
from geoqa.validation.graph import as_verdict, kleene_and

Decision = Literal["pass", "refute", "abstain"]
LEVELS: tuple[Level, ...] = ("data", "information", "knowledge")
STATUSES = ("TRUE", "FALSE", "UNKNOWN", "BLOCKED", "DEFERRED")


@dataclass(frozen=True)
class Label:
    """What an independent source says about an answer.

    Attributes:
        valid: The answer should pass, as the benchmark's reference answer or a human judge says.
        level: For an invalid answer, the validity level of its fault when known, such as
            the level a rule-based mutation was built to break.
    """

    valid: bool
    level: Level | None = None


def record(report: ValidationReport) -> dict:
    """One flat row per report.

    Returns:
        `decision`; per level the three-valued AND of its required checks that ran or were
        blocked (`None` when the graph has no such check); the levels and routes of the
        root causes; the number of checks in each status; and the open evidence requests,
        in total and those the evidence service could not settle.
    """
    root = report.graph[0].status if report.graph else ("TRUE" if report.passed else "FALSE")
    decision: Decision = {"TRUE": "pass", "FALSE": "refute"}.get(as_verdict(root), "abstain")
    checks = [n for n in report.graph if n.kind == "check"]
    row = {"passed": report.passed, "decision": decision}
    for lv in LEVELS:
        statuses = [as_verdict(n.status) for n in checks if n.level == lv and n.role == "required" and n.status != "DEFERRED"]
        row[lv] = kleene_and(statuses) if statuses else None
    row["root_levels"] = sorted({i.level for i in report.issues if i.level}, key=LEVELS.index)
    row["root_routes"] = sorted({i.route for i in report.issues if i.route})
    row |= {f"checks_{s.lower()}": sum(n.status == s for n in checks) for s in STATUSES}
    row["open_requests"] = len(report.requests)
    row["unavailable_requests"] = sum(r.status == "unavailable" for r in report.requests)
    return row


def _rate(hits: list[bool]) -> float | None:
    return sum(hits) / len(hits) if hits else None


def metrics(rows: list[tuple[dict, Label]]) -> dict:
    """Agreement of the validator's decisions with external labels. Every rate is None when its denominator is empty.

    - `catch_rate` = P(not pass | invalid): invalid answers that do not reach the user.
    - `refute_rate` = P(refute | invalid): invalid answers shown FALSE rather than held for evidence.
    - `false_alarm_rate` = P(not pass | valid): valid answers stopped.
    - `abstain_rate` = P(abstain): answers neither passed nor refuted.
    - `selective_accuracy` = P(decision agrees with label | pass or refute).
    - `level_hit_rate` = P(label level among root-cause levels | invalid, level known, not pass).

    Args:
        rows: `record` output paired with the label of the same answer.
    """
    valid = [r for r, lab in rows if lab.valid]
    invalid = [(r, lab) for r, lab in rows if not lab.valid]
    decided = [(r, lab) for r, lab in rows if r["decision"] != "abstain"]
    located = [(r, lab) for r, lab in invalid if lab.level is not None and r["decision"] != "pass"]
    return {
        "n": len(rows), "n_valid": len(valid), "n_invalid": len(invalid),
        "catch_rate": _rate([r["decision"] != "pass" for r, _ in invalid]),
        "refute_rate": _rate([r["decision"] == "refute" for r, _ in invalid]),
        "false_alarm_rate": _rate([r["decision"] != "pass" for r in valid]),
        "abstain_rate": _rate([r["decision"] == "abstain" for r, _ in rows]),
        "selective_accuracy": _rate([(r["decision"] == "pass") == lab.valid for r, lab in decided]),
        "level_hit_rate": _rate([lab.level in r["root_levels"] for r, lab in located]),
    }
