"""Contract between the Answering Agent and the Experiment Agent.

Specs cross this boundary as JSON. Each method defines a `SpecBase` subclass whose
`method` field is a distinct `Literal`, and the Experiment Agent validates incoming JSON
with `spec_adapter` over its registered subclasses. Adding a method therefore changes
neither this module nor any caller.
"""

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Protocol, Union

from pydantic import Field, TypeAdapter

from geoqa.contracts.base import Contract
from geoqa.contracts.data import DataRef


class SpecBase(Contract):
    """Fields every experiment spec carries. Subclasses narrow `method` to a `Literal`."""

    method: str
    data_refs: list[DataRef] = []  # pinned snapshots to analyse, never raw data


def spec_adapter(specs: Sequence[type[SpecBase]]) -> TypeAdapter:
    """Builds the validator and JSON Schema for a set of method specs, keyed by `method`.

    Args:
        specs: One `SpecBase` subclass per method, with distinct `method` literals.

    Returns:
        A `TypeAdapter` whose `validate_python` rejects unknown methods and whose
        `json_schema` describes every accepted spec.
    """
    if not specs:
        raise ValueError("at least one spec class is required")
    # A discriminator needs a union of two or more members, and one class needs none.
    target = specs[0] if len(specs) == 1 else Annotated[Union[tuple(specs)], Field(discriminator="method")]
    return TypeAdapter(target)


class Estimate(Contract):
    """One estimated quantity, such as the average treatment effect on the treated."""

    name: str
    value: float
    std_err: float | None = None
    ci: tuple[float, float] | None = None  # (low, high) at `ExperimentResult.ci_level`
    p_value: float | None = None


class ExperimentResult(Contract):
    """Outcome of one experiment, with everything needed to audit it."""

    method: str
    spec: dict[str, Any]  # the validated spec as JSON
    estimates: list[Estimate]
    ci_level: float = 0.95
    diagnostics: dict[str, float] = {}  # e.g. parallel-trend pre-test p-value
    methodology: str
    data_refs: list[DataRef]  # every query the result depends on


class ExperimentAgent(Protocol):
    """Runs statistical experiments. Stateless, and fetches its own data from the Data Agent."""

    def spec_schema(self) -> dict[str, Any]:
        """Returns the JSON Schema of every spec `run` accepts."""
        ...

    def run(self, spec: Mapping[str, Any]) -> ExperimentResult:
        """Validates `spec`, fetches the data it needs and runs the method.

        Raises:
            KeyError: The Data Agent does not know a dataset the spec names.
            ValueError: `spec` matches no registered method or is invalid for it
                (`pydantic.ValidationError` is a subclass), or the data cannot support it.
        """
        ...
