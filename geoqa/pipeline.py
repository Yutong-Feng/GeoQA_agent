"""Online quality gate: draft, review and persist each round, stopping on a pass, a failed draft, a stalled revision or the round limit.

The stopping rules live here in plain code rather than in any agent, so no model output
can extend the loop.
"""

from pathlib import Path
from typing import Protocol

from geoqa.contracts.review import ValidateAgent
from geoqa.contracts.task import Delivered, Escalated, TaskContext
from geoqa.store import save_context


class DraftFailed(Exception):
    """Raised by `Answering.draft` when it cannot produce a draft, with the reason as message."""


class Answering(Protocol):
    """Drafts or revises the answer for the round in progress."""

    def draft(self, ctx: TaskContext) -> None:
        """Adds steps through `ctx.add_step` and exactly one draft through `ctx.add_draft`.

        Raises:
            DraftFailed: No draft can be produced this round, such as when the model refuses.
        """
        ...


def answer_question(
    question: str,
    answering: Answering,
    validator: ValidateAgent,
    *,
    max_rounds: int,
    runs_dir: Path,
) -> Delivered | Escalated:
    """Runs draft and review rounds until a draft passes, a draft fails, a revision stalls, or `max_rounds` drafts have failed review.

    A revision stalls when its round records no new step and its review raises the same
    issues as the round before. Another round would see the same evidence and the same
    feedback, so the task goes to human review instead of spending the remaining rounds.

    The context is saved after every review and on escalation, so a crash loses at most
    the round in progress.

    Args:
        question: The user's question.
        answering: Produces one draft per round.
        validator: Reviews each draft.
        max_rounds: Rounds allowed before escalating to human review, at least 1.
        runs_dir: Directory for the saved context.

    Returns:
        `Delivered` holding the passing draft, or `Escalated` after a `DraftFailed`, a
        stalled revision or `max_rounds` failed reviews, with the reason in its context.

    Raises:
        ValueError: `max_rounds` is below 1.
        RuntimeError: A round returned without adding exactly one draft.
    """
    if max_rounds < 1:
        raise ValueError(f"max_rounds must be at least 1, got {max_rounds}")
    ctx = TaskContext(question=question)
    for _ in range(max_rounds):
        drafts_before = len(ctx.drafts)
        try:
            answering.draft(ctx)
        except DraftFailed as e:
            return _escalate(ctx, f"round {ctx.round} produced no draft: {e}", runs_dir)
        added = len(ctx.drafts) - drafts_before
        if added != 1:
            raise RuntimeError(f"round {ctx.round} must add exactly one draft, added {added}")
        round_ = ctx.round
        report = validator.review(ctx.review_request())
        ctx.add_review(report)
        save_context(ctx, runs_dir)
        if report.passed:
            return Delivered(context=ctx)
        if _stalled(ctx, round_):
            return _escalate(ctx, f"round {round_} added no evidence and left the issues of round {round_ - 1}", runs_dir)
    return _escalate(ctx, f"no draft passed review in {max_rounds} rounds", runs_dir)


def _stalled(ctx: TaskContext, round_: int) -> bool:
    if round_ < 2:
        return False
    new_steps = any(s.round == round_ for s in ctx.steps)
    return not new_steps and set(ctx.reviews[-1].issues) == set(ctx.reviews[-2].issues)


def _escalate(ctx: TaskContext, reason: str, runs_dir: Path) -> Escalated:
    ctx.escalate(reason)
    save_context(ctx, runs_dir)
    return Escalated(context=ctx)
