"""Contract between the Answering Agent and the Validate Agent.

Review follows the pragmatic validity levels of Scheider and Verstegen (COSIT 2024). Data
is valid when its symbols can be read and interpreted, information when it answers the
question asked, and knowledge when the answer can be justified by experiment or inference.
"""

from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, model_validator

from geoqa.contracts.answer import Answer
from geoqa.contracts.base import Contract
from geoqa.contracts.data import DataRef, QueryResult, QuerySpec
from geoqa.contracts.experiment import ExperimentResult

Verdict = Literal["TRUE", "FALSE", "UNKNOWN"]
Level = Literal["data", "information", "knowledge"]
# Knowledge-level validation routes: the modeled target experiment (3.1 in the paper), the
# experiment that supplies the conditions (3.2), and the inference connecting them (3.3).
Route = Literal["target", "condition", "inference"]
# `other` is a question that reads as none of the five experiments, such as a yes/no check of one record.
Purpose = Literal["contemporary_inference", "prediction", "retrodiction", "projection", "retrojection", "other"]
# A node's verdict, or BLOCKED when a node it requires is not TRUE, or DEFERRED when it
# cannot be observed at review, such as the target of a prediction.
NodeStatus = Literal["TRUE", "FALSE", "UNKNOWN", "BLOCKED", "DEFERRED"]


class Condition(Contract):
    """An experiment the question conditions on, and whether its outcome is observed or posited."""

    statement: str
    status: Literal["factual", "counterfactual", "projected"]


class QuestionRecord(Contract):
    """The validator's reading of the question as a spatio-temporal experiment.

    `measure`, `controls` and `extent` describe the target experiment the answer stands in
    for. `purpose` follows from when that experiment lies relative to its conditions and
    whether they are observed or posited, and it decides which routes can validate the answer.
    """

    purpose: Purpose
    measure: str  # what the question asks to be measured, such as "number of kindergartens"
    controls: list[str] = []  # what the measure is taken for or from, such as "each planning area"
    extent: str | None = None  # spatial extent, such as "Singapore"
    time: str | None = None  # time of the target experiment, such as "now" or "in 2027"
    conditions: list[Condition] = []


class Issue(Contract):
    """One reason an answer falls short.

    Categories: `data` for cited data that is missing or does not match the Data Agent,
    `reasoning` for conclusions the data and method do not support, `coverage` for
    missing dimensions or counterexamples. `level` and `route` place the issue in the
    validity framework, and `route` is set only for knowledge-level issues.
    """

    claim_id: str | None  # None when the issue concerns the answer as a whole
    category: Literal["data", "reasoning", "coverage", "other"]
    detail: str
    level: Level | None = None
    route: Route | None = None

    @model_validator(mode="after")
    def _route_needs_knowledge(self) -> "Issue":
        if self.route is not None and self.level != "knowledge":
            raise ValueError("only knowledge-level issues have a validation route")
        return self


class ClaimVerdict(Contract):
    """Whether the evidence the validator obtained shows a claim to be true.

    UNKNOWN means some evidence a check needs could not be obtained, so the claim is
    neither confirmed nor refuted.
    """

    claim_id: str
    verdict: Verdict
    role: Literal["required", "diagnostic", "deferred"] = "required"
    evidence: list[DataRef] = []  # every replay and query the validator ran for this claim


# The evidence service's answer to a request: every query answered, some, or none.
ResponseStatus = Literal["complete", "partial", "unavailable"]


class EvidenceRequest(Contract):
    """Evidence that would settle an UNKNOWN check.

    The validator first sends a request for its own queries to the evidence service and
    records the reply in `status`. A request still open in the report goes to the
    Answering Agent, which can cite other data or narrow the claim. `status` is None when
    the request never reached an evidence service, such as a cited step that cannot be
    replayed, which only the Answering Agent can repair.
    """

    claim_id: str | None  # None when the gap concerns the answer as a whole
    gap: str  # what is missing and why the check cannot run without it
    queries: list[QuerySpec] = []  # the queries whose data would close the gap
    node_id: str | None = None  # the check that waits on the evidence
    status: ResponseStatus | None = None


class EvidenceResponse(BaseModel):
    """The evidence service's reply, one result per query of the request, None where it found nothing."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    status: ResponseStatus
    results: list[QueryResult | None]
    note: str = ""  # why some queries stay unanswered, for the report

    @model_validator(mode="after")
    def _status_matches_results(self) -> "EvidenceResponse":
        found = sum(r is not None for r in self.results)
        expected = "unavailable" if found == 0 else "complete" if found == len(self.results) else "partial"
        if self.status != expected:
            raise ValueError(f"status {self.status!r} does not match {found} of {len(self.results)} results")
        return self


class EvidenceService(Protocol):
    """Settles evidence requests, such as a Data Agent that can find, load or recompute what a query names."""

    def resolve(self, request: EvidenceRequest) -> EvidenceResponse:
        """Returns one result per query in `request.queries`, in order."""
        ...


class Predicate(Contract):
    """A check's test written as data: the value a claim states, the value the validator computed, and how they compare."""

    op: Literal["same", "set", "count", "distance", "stated"]
    stated: str
    computed: str | None = None  # None when the check did not run
    tolerance: str  # the comparison rule in words, such as "within 5% or 25 m, whichever is larger"


class GraphNode(Contract):
    """One node of the validation graph behind a report, as `geoqa/validation/graph.py` defines it."""

    node_id: str
    kind: Literal["answer", "obligation", "claim", "check"]
    statement: str
    status: NodeStatus
    level: Level | None = None
    route: Route | None = None
    claim_id: str | None = None
    combine: Literal["all", "any", "not"] | None = None  # None for checks
    children: list[str] = []
    requires: list[str] = []
    role: Literal["required", "diagnostic", "deferred"] = "required"
    inputs: list[str] = []  # for checks: the cited steps and the datasets of the validator's own queries
    observed: str | None = None  # for checks that ran: what the evidence showed, such as a recomputed value
    key: str | None = None  # for checks: what the verdict depends on, so a later review can reuse it
    reused: bool = False  # for checks: the verdict comes from the previous review, whose key was the same
    predicate: Predicate | None = None  # for checks whose test is a comparison: what was compared with what


class ValidationReport(Contract):
    passed: bool
    score: float | None = None
    issues: list[Issue] = []
    question: QuestionRecord | None = None  # the reading of the question the review rests on
    verdicts: list[ClaimVerdict] = []  # empty when the validator does not judge claims one by one
    requests: list[EvidenceRequest] = []
    graph: list[GraphNode] = []  # root first, empty when the validator builds no graph

    @model_validator(mode="after")
    def _failure_has_issues(self) -> "ValidationReport":
        if not self.passed and not self.issues:
            raise ValueError("a failing report must list at least one issue")
        if self.passed and any(v.role == "required" and v.verdict != "TRUE" for v in self.verdicts):
            raise ValueError("a passing report cannot hold a claim that is FALSE or UNKNOWN")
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
