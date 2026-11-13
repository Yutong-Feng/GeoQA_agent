"""Answer format shared by the Answering Agent and the Validate Agent.

An answer is a set of checkable claims, each pointing at the steps that support it, so
review can rest on verifiable evidence rather than on wording.
"""

from pydantic import model_validator

from geoqa.contracts.base import Contract


class Claim(Contract):
    """One checkable statement and the evidence behind it."""

    claim_id: str
    statement: str
    evidence: list[str]  # step_ids in the TaskContext


class Answer(Contract):
    text: str
    claims: list[Claim]

    @model_validator(mode="after")
    def _unique_claim_ids(self) -> "Answer":
        ids = [c.claim_id for c in self.claims]
        if len(ids) != len(set(ids)):
            raise ValueError("claim_id values must be unique")
        return self
