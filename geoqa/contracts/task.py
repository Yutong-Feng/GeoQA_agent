"""Task context owned by the pipeline, and the two ways a task can end.

Only the Answering side reads `TaskContext`. Other agents receive the narrower
`ReviewRequest`, `QuerySpec` or experiment spec built from it.
"""

from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from geoqa.contracts.answer import Answer
from geoqa.contracts.base import Contract
from geoqa.contracts.data import DataRef
from geoqa.contracts.experiment import ExperimentResult
from geoqa.contracts.review import ReviewRequest, ValidationReport


class Step(Contract):
    """One successful query or experiment, the unit that claims cite as evidence."""

    step_id: str
    round: int  # 1-based round that produced the step
    output: DataRef | ExperimentResult


class ModelRun(Contract):
    """The model calls behind one round of drafting, for cost accounting and ablations."""

    round: int
    profile: str  # profile name in configs/llm.toml that served the role
    model: str  # model ID the profile sends to its vendor
    prompt_version: str
    turns: int  # model calls made in the round
    input_tokens: int
    output_tokens: int


class TaskContext(BaseModel):
    """Full record of one question, from the first draft to delivery or escalation.

    Append-only, and the `add_*` methods and `escalate` are its only writers. Round r owns
    `drafts[r-1]` and, once reviewed, `reviews[r-1]`.
    """

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(default_factory=lambda: uuid4().hex)
    question: str
    steps: list[Step] = []
    drafts: list[Answer] = []
    reviews: list[ValidationReport] = []
    model_runs: list[ModelRun] = []
    escalation: str | None = None  # why the task went to human review, None unless it did

    @property
    def round(self) -> int:
        """The 1-based round in progress."""
        return len(self.reviews) + 1

    def add_step(self, output: DataRef | ExperimentResult) -> Step:
        """Records a query or experiment output and returns the step that claims can cite."""
        step = Step(step_id=f"s{len(self.steps) + 1}", round=self.round, output=output)
        self.steps.append(step)
        return step

    def add_model_run(self, run: ModelRun) -> None:
        """Records the model calls of the round in progress.

        Raises:
            ValueError: `run.round` is not the round in progress.
        """
        if run.round != self.round:
            raise ValueError(f"model run is for round {run.round}, but round {self.round} is in progress")
        self.model_runs.append(run)

    def escalate(self, reason: str) -> None:
        """Records why the task goes to human review, which ends it.

        Raises:
            ValueError: The task has already escalated.
        """
        if self.escalation is not None:
            raise ValueError(f"task already escalated: {self.escalation}")
        self.escalation = reason

    def add_draft(self, answer: Answer) -> None:
        """Records this round's draft.

        Raises:
            ValueError: The previous draft is unreviewed, or a claim cites an unknown step.
        """
        if len(self.drafts) != len(self.reviews):
            raise ValueError(f"round {self.round} already has a draft")
        known = {s.step_id for s in self.steps}
        unknown = sorted({e for c in answer.claims for e in c.evidence} - known)
        if unknown:
            raise ValueError(f"claims cite unknown step ids: {unknown}")
        self.drafts.append(answer)

    def add_review(self, report: ValidationReport) -> None:
        """Records the review of this round's draft, which closes the round."""
        if len(self.drafts) != len(self.reviews) + 1:
            raise ValueError(f"round {self.round} has no draft to review")
        self.reviews.append(report)

    def review_request(self) -> ReviewRequest:
        """Builds the request for reviewing this round's draft.

        Evidence holds only the steps the claims cite, and history holds every earlier report.
        """
        if len(self.drafts) != len(self.reviews) + 1:
            raise ValueError(f"round {self.round} has no draft to review")
        answer = self.drafts[-1]
        cited = {e for c in answer.claims for e in c.evidence}
        evidence = {s.step_id: s.output for s in self.steps if s.step_id in cited}
        return ReviewRequest(
            question=self.question, answer=answer, evidence=evidence, history=list(self.reviews)
        )


class Delivered(Contract):
    """The task passed review, and its latest draft goes to the user."""

    context: TaskContext

    @property
    def answer(self) -> Answer:
        return self.context.drafts[-1]


class Escalated(Contract):
    """The task goes to human review, for the reason its context records."""

    context: TaskContext

    @model_validator(mode="after")
    def _has_reason(self) -> "Escalated":
        if self.context.escalation is None:
            raise ValueError("an escalated context must record why it escalated")
        return self

    @property
    def reason(self) -> str:
        return self.context.escalation
