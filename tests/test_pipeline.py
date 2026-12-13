from datetime import datetime, timezone

import pytest

from geoqa.contracts.data import DataRef, QuerySpec
from geoqa.contracts.review import ReviewRequest, ValidationReport
from geoqa.contracts.task import Delivered, Escalated, TaskContext
from geoqa.pipeline import DraftFailed, answer_question
from geoqa.store import load_context
from tests.fakes_scripted import ScriptedAnswering, ScriptedValidator

MAX_ROUNDS = 3


def _run(validator, runs_dir, answering=None, max_rounds=MAX_ROUNDS):
    return answer_question(
        "Did the congestion charge cut traffic?",
        answering or ScriptedAnswering(),
        validator,
        max_rounds=max_rounds,
        runs_dir=runs_dir,
    )


@pytest.mark.parametrize("k", [1, MAX_ROUNDS])
def test_pass_at_round_k_delivers_after_k_reviews(k, tmp_path):
    outcome = _run(ScriptedValidator([False] * (k - 1) + [True]), tmp_path)
    assert isinstance(outcome, Delivered)
    assert len(outcome.context.reviews) == k
    assert len(outcome.context.drafts) == k
    assert outcome.answer == outcome.context.drafts[-1]
    assert outcome.answer.text == f"draft {k}"
    assert load_context(tmp_path / f"{outcome.context.task_id}.json") == outcome.context


def test_never_passing_escalates_after_max_rounds(tmp_path):
    # One spare verdict, so an extra round would show up in the call count instead of an IndexError.
    validator = ScriptedValidator([False] * (MAX_ROUNDS + 1))
    outcome = _run(validator, tmp_path)
    assert isinstance(outcome, Escalated)
    assert outcome.reason == f"no draft passed review in {MAX_ROUNDS} rounds"
    assert len(outcome.context.reviews) == MAX_ROUNDS
    assert validator.calls == MAX_ROUNDS
    assert load_context(tmp_path / f"{outcome.context.task_id}.json") == outcome.context


class _GivesUpAt(ScriptedAnswering):
    """Drafts rounds before `k`, and at round `k` records a step and then fails."""

    def __init__(self, k: int):
        self.k = k

    def draft(self, ctx: TaskContext) -> None:
        if ctx.round < self.k:
            return super().draft(ctx)
        ctx.add_step(DataRef(ref_id="r", spec=QuerySpec(dataset="traffic"), source="traffic.csv",
                             queried_at=datetime(2024, 1, 1, tzinfo=timezone.utc)))
        raise DraftFailed("the model refused to answer")


@pytest.mark.parametrize("k", [1, 2])
def test_failed_draft_escalates_and_saves_the_partial_round(k, tmp_path):
    validator = ScriptedValidator([False] * MAX_ROUNDS)
    outcome = _run(validator, tmp_path, answering=_GivesUpAt(k))
    assert isinstance(outcome, Escalated)
    assert outcome.reason == f"round {k} produced no draft: the model refused to answer"
    assert validator.calls == k - 1
    saved = load_context(tmp_path / f"{outcome.context.task_id}.json")
    assert saved == outcome.context
    assert (len(saved.steps), len(saved.drafts), saved.steps[-1].round) == (k, k - 1, k)


class _ValidatorDownAt(ScriptedValidator):
    """Fails rounds before `k` and raises at round `k`."""

    def __init__(self, k: int):
        super().__init__([False] * (k - 1))
        self.k = k

    def review(self, request: ReviewRequest) -> ValidationReport:
        if self.calls == self.k - 1:
            raise ConnectionError("validator unavailable")
        return super().review(request)


@pytest.mark.parametrize("k", [2, MAX_ROUNDS])
def test_context_is_saved_every_round(k, tmp_path):
    with pytest.raises(ConnectionError):
        _run(_ValidatorDownAt(k), tmp_path)
    (saved,) = tmp_path.glob("*.json")
    ctx = load_context(saved)
    assert len(ctx.reviews) == k - 1
    assert len(ctx.drafts) == k - 1


class _NoDraft:
    def draft(self, ctx: TaskContext) -> None:
        pass


def test_round_without_draft_raises(tmp_path):
    with pytest.raises(RuntimeError, match="exactly one draft"):
        _run(ScriptedValidator([True]), tmp_path, answering=_NoDraft())


def test_max_rounds_below_one_rejected(tmp_path):
    with pytest.raises(ValueError, match="max_rounds"):
        _run(ScriptedValidator([True]), tmp_path, max_rounds=0)


class _ResubmitsWithoutEvidence(ScriptedAnswering):
    """Records a step in round 1 only, then resubmits the same draft."""

    def draft(self, ctx: TaskContext) -> None:
        if ctx.round == 1:
            return super().draft(ctx)
        ctx.add_draft(ctx.drafts[-1])


def test_a_revision_without_new_evidence_and_same_issues_escalates_early(tmp_path):
    validator = ScriptedValidator([False] * MAX_ROUNDS)
    outcome = _run(validator, tmp_path, answering=_ResubmitsWithoutEvidence())
    assert isinstance(outcome, Escalated)
    assert outcome.reason == "round 2 added no evidence and left the issues of round 1"
    assert validator.calls == 2
