"""Scripted stand-ins for the Answering and Validate agents, for testing the pipeline without an LLM."""

from datetime import datetime, timezone

from geoqa.contracts.answer import Answer, Claim
from geoqa.contracts.data import DataRef, QuerySpec
from geoqa.contracts.review import Issue, ReviewRequest, ValidationReport
from geoqa.contracts.task import TaskContext


class ScriptedAnswering:
    """Each draft adds one query step and an answer whose single claim cites it."""

    def draft(self, ctx: TaskContext) -> None:
        ref = DataRef(
            ref_id=f"ref-{ctx.round}",
            spec=QuerySpec(dataset="traffic"),
            source="traffic.csv",
            queried_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )
        step = ctx.add_step(ref)
        claim = Claim(claim_id="c1", statement="traffic fell", evidence=[step.step_id])
        ctx.add_draft(Answer(text=f"draft {ctx.round}", claims=[claim]))


class ScriptedValidator:
    """Returns one report per verdict in order and counts calls."""

    def __init__(self, verdicts: list[bool]):
        self.verdicts = verdicts
        self.calls = 0

    def review(self, request: ReviewRequest) -> ValidationReport:
        passed = self.verdicts[self.calls]
        self.calls += 1
        issues = [] if passed else [Issue(claim_id="c1", category="data", detail="value does not match the source")]
        return ValidationReport(passed=passed, issues=issues)
