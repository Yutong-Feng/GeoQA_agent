"""Scripted interpreter and answering for the kindergarten record-count case.

The interpreter plays the part a model plays in a deployed validator. It reads the
question as a contemporary inference that measures labelled chunks per planning area, and
each claim as the counts it states and the unit it says it counts, from `READINGS`. Each
claim then gets one check per validity level that applies to it.
"""

import json
from dataclasses import dataclass

from geoqa.contracts.answer import Answer
from geoqa.contracts.data import Filter, QuerySpec
from geoqa.contracts.review import QuestionRecord, ReviewRequest
from geoqa.contracts.task import TaskContext
from geoqa.validation.agent import Check, Evidence, Interpretation
from tests.fakes import FIXTURES

CASES = json.loads((FIXTURES / "kindergarten_review_cases.json").read_text(encoding="utf-8"))
AREAS = ["Jurong West", "Jurong East", "Tampines"]
COUNTS = {"Jurong West": 15, "Jurong East": 12, "Tampines": 29}

# The query the handoff question runs, with its LIKE pattern precomputed as a label field.
LABELLED_CHUNKS = QuerySpec(
    dataset="urban_chunks",
    filters=[Filter(field="has_kindergartens_label", op="==", value=True),
             Filter(field="planning_area", op="in", value=AREAS)],
    group_by=["planning_area"],
    aggregate={"chunk_id": "count"},
)

# The handoff question is the SQL itself, so it asks for chunks, not kindergartens.
QUESTION = QuestionRecord(
    purpose="contemporary_inference",
    measure="number of chunks holding the [Kindergartens] label",
    controls=[f"each planning area in {', '.join(AREAS)}"],
)
QUESTION_UNIT = "chunk"

# What one row of each dataset stands for, as its schema description states.
ROW_UNIT = {"urban_chunks": "chunk"}


@dataclass(frozen=True)
class Reading:
    counts: dict[str, int]  # planning area -> stated count
    unit: str  # what the claim says it counts


READINGS = {
    "The counts of records containing the [Kindergartens] label are 15 in Jurong West, "
    "12 in Jurong East, and 29 in Tampines.": Reading(COUNTS, "chunk"),
    "Jurong West has 15 kindergartens, Jurong East has 12, and Tampines has 29.": Reading(COUNTS, "kindergarten"),
}


def _counts(evidence: Evidence) -> dict[str, int]:
    frame = evidence.frame
    return dict(zip(frame["planning_area"], frame["chunk_id"].astype(int)))


def _counts_rows_of(evidence: Evidence, unit: str) -> bool:
    spec = evidence.ref.spec
    return set(spec.aggregate.values()) == {"count"} and ROW_UNIT.get(spec.dataset) == unit


def interpret(request: ReviewRequest) -> Interpretation:
    """Reads each claim and checks it at the information level and on two knowledge routes."""
    checks = []
    for claim in request.answer.claims:
        r = READINGS[claim.statement]
        inputs = {"counts": claim.evidence[0]}
        checks.append(Check(
            claim.claim_id, "information", None, "coverage",
            f"The question asks for the {QUESTION.measure}, and the claim reports a number of {r.unit}s.",
            {}, lambda e, r=r: r.unit == QUESTION_UNIT,
        ))
        checks.append(Check(
            claim.claim_id, "knowledge", "condition", "data",
            f"The stated counts {r.counts} differ from the cited query.",
            inputs, lambda e, r=r: _counts(e["counts"]) == r.counts,
        ))
        checks.append(Check(
            claim.claim_id, "knowledge", "inference", "reasoning",
            "The query counts matching records. Describe the figures as counts of records "
            "containing the [Kindergartens] label.",
            inputs, lambda e, r=r: _counts_rows_of(e["counts"], r.unit),
        ))
    return Interpretation(QUESTION, checks)


class KindergartenAnswering:
    """Runs the labelled-chunk query once, then drafts `answers` in order, one per round.

    Args:
        data: Answers the query.
        answers: Case answers from the fixture, whose claims cite step `s1`.
    """

    def __init__(self, data, answers: list[dict]):
        self._data = data
        self._answers = answers

    def draft(self, ctx: TaskContext) -> None:
        if not ctx.steps:
            ctx.add_step(self._data.query(LABELLED_CHUNKS).ref)
        ctx.add_draft(Answer.model_validate(self._answers[ctx.round - 1]))
