"""Dispatch, data loading and provenance of `ExperimentRunner`, independent of any statistical method."""

from typing import Literal

import pandas as pd
import pytest
from pydantic import ValidationError

from geoqa.contracts.data import DataRef, QueryResult, QuerySpec, TimeWindow
from geoqa.contracts.experiment import Estimate, SpecBase
from geoqa.experiment.agent import ExperimentRunner
from geoqa.experiment.methods import METHODS, Estimation, Method
from tests.fakes import FakeDataAgent

DEFAULT_METHODS = {m.spec.model_fields["method"].default for m in METHODS}


class ShiftSpec(SpecBase):
    """Toy method: change in the mean of `field` from window `before` to window `after`."""

    method: Literal["shift"] = "shift"
    dataset: str
    field: str
    before: TimeWindow
    after: TimeWindow


def _shift_queries(spec: ShiftSpec) -> list[QuerySpec]:
    return [QuerySpec(dataset=spec.dataset, aggregate={spec.field: "mean"}, time_window=w)
            for w in (spec.before, spec.after)]


def _shift_estimate(spec: ShiftSpec, frames: list[pd.DataFrame]) -> Estimation:
    before, after = (float(f[spec.field].iloc[0]) for f in frames)
    return Estimation(estimates=[Estimate(name="shift", value=after - before)], methodology="Difference of two means.")


SHIFT = Method(spec=ShiftSpec, queries=_shift_queries, estimate=_shift_estimate)

SHIFT_SPEC = {
    "method": "shift", "dataset": "traffic", "field": "volume",
    "before": {"start": "2024-01-01", "end": "2024-03-01"},
    "after": {"start": "2024-03-01", "end": "2024-05-01"},
}
# Mean volume over the six fixture rows of Mar-Apr minus that of Jan-Feb, (7795 - 7160) / 6.
SHIFT_VALUE = 635 / 6


class SpyDataAgent(FakeDataAgent):
    """`FakeDataAgent` that records which of its methods the runner calls."""

    def __init__(self, datasets):
        super().__init__(datasets)
        self.calls: list[str] = []

    def query(self, spec: QuerySpec) -> QueryResult:
        self.calls.append("query")
        return super().query(spec)

    def fetch(self, ref: DataRef) -> QueryResult:
        self.calls.append("fetch")
        return super().fetch(ref)


@pytest.fixture
def agent() -> SpyDataAgent:
    return SpyDataAgent.from_fixtures()


def test_a_method_registered_in_a_test_is_described_and_runs(agent):
    runner = ExperimentRunner(agent, methods=(*METHODS, SHIFT))
    assert set(runner.spec_schema()["discriminator"]["mapping"]) == DEFAULT_METHODS | {"shift"}
    result = runner.run(SHIFT_SPEC)
    assert result.method == "shift"
    assert result.estimates[0].value == pytest.approx(SHIFT_VALUE)
    assert [r.spec for r in result.data_refs] == _shift_queries(ShiftSpec.model_validate(SHIFT_SPEC))
    assert agent.calls == ["query", "query"]


def test_the_default_registry_describes_did_and_the_spatial_methods(agent):
    assert DEFAULT_METHODS == {"did", "nearest_features", "within_radius", "points_in_polygons"}
    assert set(ExperimentRunner(agent).spec_schema()["discriminator"]["mapping"]) == DEFAULT_METHODS


def test_an_unknown_method_is_rejected(agent):
    with pytest.raises(ValidationError):
        ExperimentRunner(agent, methods=(*METHODS, SHIFT)).run(SHIFT_SPEC | {"method": "regression"})


def test_data_refs_are_fetched_instead_of_queried(agent):
    refs = [agent.query(q).ref for q in _shift_queries(ShiftSpec.model_validate(SHIFT_SPEC))]
    agent.calls.clear()
    pinned = SHIFT_SPEC | {"data_refs": [r.model_dump(mode="json") for r in refs]}
    result = ExperimentRunner(agent, methods=(SHIFT,)).run(pinned)
    assert agent.calls == ["fetch", "fetch"]
    assert result.data_refs == refs
    assert result.estimates[0].value == pytest.approx(SHIFT_VALUE)


def test_data_refs_that_do_not_match_the_queries_are_rejected(agent):
    ref = agent.query(QuerySpec(dataset="traffic")).ref
    pinned = SHIFT_SPEC | {"data_refs": [ref.model_dump(mode="json")]}
    with pytest.raises(ValueError, match="one data_ref per query"):
        ExperimentRunner(agent, methods=(SHIFT,)).run(pinned)
