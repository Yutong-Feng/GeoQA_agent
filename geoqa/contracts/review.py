"""Contract between the Answering Agent and the Validate Agent."""

from typing import Literal, Protocol

from pydantic import model_validator

from geoqa.contracts.answer import Answer
from geoqa.contracts.base import Contract
from geoqa.contracts.data import DataRef
from geoqa.contracts.experiment import ExperimentResult


class Issue(Contract):
    """One reason an answer falls short.

    Categories: `data` for cited data that is missing or does not match the Data Agent,
    `reasoning` for conclusions the data and method do not support, `coverage` for
    missing dimensions or counterexamples.
    """

    claim_id: str | None  # None when the issue concerns the answer as a whole
    category: Literal["data", "reasoning", "coverage", "other"]
    detail: str


class ValidationReport(Contract):
    passed: bool
    score: float | None = None
    issues: list[Issue] = []

    @model_validator(mode="after")
    def _failure_has_issues(self) -> "ValidationReport":
        if not self.passed and not self.issues:
            raise ValueError("a failing report must list at least one issue")
        return self


class ReviewRequest(Contract):
    """Everything one review needs, passed in full on every call."""

    question: str
    answer: Answer
    evidence: dict[str, DataRef | ExperimentResult]  # step_id -> output of every step the claims cite
    history: list[ValidationReport] = []  # earlier reports for this task, oldest first


class ValidateAgent(Protocol):
    """Scores answers. Stateless, and may re-fetch cited data through the Data Agent."""

    def review(self, request: ReviewRequest) -> ValidationReport:
        """Judges `request.answer` and explains every shortfall."""
        ...
