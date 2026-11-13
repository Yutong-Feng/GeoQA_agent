from pydantic import BaseModel, ConfigDict


class Contract(BaseModel):
    """Base for cross-agent messages.

    Instances are immutable, and unknown fields raise instead of being silently
    dropped, so a misspelled field from another team or from an LLM fails loudly.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
