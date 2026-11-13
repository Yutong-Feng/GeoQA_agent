"""Validation rules of the contract types and the bookkeeping of `TaskContext`."""

from datetime import datetime, timezone
from typing import Literal

import pytest
from pydantic import ValidationError

from geoqa.contracts.answer import Answer, Claim
from geoqa.contracts.data import DataRef, DatasetSchema, Filter, QuerySpec, SpatialFilter, TimeWindow
from geoqa.contracts.experiment import Estimate, ExperimentResult, SpecBase, spec_adapter
from geoqa.contracts.review import Issue, ValidationReport
from geoqa.contracts.task import Escalated, ModelRun, TaskContext


class DidSpec(SpecBase):
    method: Literal["did"] = "did"
    outcome: str


class OlsSpec(SpecBase):
    method: Literal["ols"] = "ols"
    target: str


def _ref(dataset: str = "traffic") -> DataRef:
    return DataRef(ref_id=f"ref-{dataset}", spec=QuerySpec(dataset=dataset), source=f"{dataset}.csv",
                   queried_at=datetime(2024, 1, 1, tzinfo=timezone.utc))


def _result() -> ExperimentResult:
    return ExperimentResult(method="did", spec={"method": "did", "outcome": "volume"},
                            estimates=[Estimate(name="att", value=1.0)], methodology="m", data_refs=[_ref()])


def _answer(*evidence: list[str]) -> Answer:
    return Answer(text="a", claims=[Claim(claim_id=f"c{i}", statement="s", evidence=e) for i, e in enumerate(evidence)])


def _fail() -> ValidationReport:
    return ValidationReport(passed=False, issues=[Issue(claim_id=None, category="coverage", detail="d")])


@pytest.mark.parametrize("end", ["2024-01-01", "2023-12-31"])
def test_time_window_must_end_after_start(end):
    with pytest.raises(ValidationError) as e:
        TimeWindow(start="2024-01-01", end=end)
    assert e.value.errors()[0]["loc"] == ("end",)


def test_time_window_rejects_mixed_timezones():
    with pytest.raises(ValidationError):
        TimeWindow(start="2024-01-01T00:00:00Z", end="2024-02-01T00:00:00")


@pytest.mark.parametrize("specs", [[DidSpec], [DidSpec, OlsSpec]])
def test_spec_adapter_dispatches_and_rejects_unknown_method(specs):
    adapter = spec_adapter(specs)
    assert isinstance(adapter.validate_python({"method": "did", "outcome": "volume"}), DidSpec)
    with pytest.raises(ValidationError) as e:
        adapter.validate_python({"method": "nope", "outcome": "volume"})
    assert "method" in str(e.value)


def test_spec_adapter_needs_a_spec():
    with pytest.raises(ValueError):
        spec_adapter([])


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError) as e:
        QuerySpec(dataset="traffic", colour="red")
    assert e.value.errors()[0]["loc"] == ("colour",)


@pytest.mark.parametrize("op, value", [("in", 3), ("==", [3]), ("not_in", "D01")])
def test_filter_value_must_match_op(op, value):
    with pytest.raises(ValidationError):
        Filter(field="volume", op=op, value=value)


def test_group_by_requires_aggregate():
    with pytest.raises(ValidationError):
        QuerySpec(dataset="traffic", group_by=["district"])
    QuerySpec(dataset="traffic", group_by=["district"], aggregate={"volume": "sum"})


def test_fields_and_aggregate_are_exclusive():
    with pytest.raises(ValidationError):
        QuerySpec(dataset="traffic", fields=["volume"], aggregate={"volume": "sum"})


@pytest.mark.parametrize("geometry", [
    {"type": "Point", "coordinates": [1]},
    {"type": "Point", "coordinates": "x"},
    {"type": "Polygon", "coordinates": [[[0, 0], [1, 0]]]},
    {"type": "Polygon"},
    {"type": "Foo", "coordinates": [0, 0]},
    {"coordinates": [0, 0]},
    {"type": "Polygon", "coordinates": [[[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]]]},  # self-intersecting
])
def test_spatial_filter_rejects_malformed_or_invalid_geometry(geometry):
    with pytest.raises(ValidationError) as e:
        SpatialFilter(predicate="within", geometry=geometry)
    assert e.value.errors()[0]["loc"] == ("geometry",)


def test_failing_report_needs_an_issue():
    with pytest.raises(ValidationError):
        ValidationReport(passed=False)
    ValidationReport(passed=True)


def test_vector_schema_needs_crs():
    with pytest.raises(ValidationError):
        DatasetSchema(name="stations", kind="vector", description="", fields=[])


def test_claim_ids_must_be_unique():
    with pytest.raises(ValidationError):
        Answer(text="a", claims=[Claim(claim_id="c", statement="s", evidence=[])] * 2)


def test_steps_number_sequentially_within_rounds():
    ctx = TaskContext(question="q")
    assert [ctx.add_step(_ref()).step_id, ctx.add_step(_result()).step_id] == ["s1", "s2"]
    ctx.add_draft(_answer(["s1"]))
    ctx.add_review(_fail())
    step = ctx.add_step(_ref("stations"))
    assert (step.step_id, step.round, ctx.round) == ("s3", 2, 2)
    assert [s.round for s in ctx.steps] == [1, 1, 2]


def test_add_draft_rejects_unknown_evidence():
    ctx = TaskContext(question="q")
    ctx.add_step(_ref())
    with pytest.raises(ValueError, match="s9"):
        ctx.add_draft(_answer(["s1", "s9"]))
    assert ctx.drafts == []


def test_one_draft_per_round():
    ctx = TaskContext(question="q")
    ctx.add_draft(_answer())
    with pytest.raises(ValueError):
        ctx.add_draft(_answer())


def test_review_needs_a_draft():
    ctx = TaskContext(question="q")
    with pytest.raises(ValueError):
        ctx.add_review(_fail())
    with pytest.raises(ValueError):
        ctx.review_request()


def _run(round: int) -> ModelRun:
    return ModelRun(round=round, profile="claude-flagship", model="claude-opus-5-5", prompt_version="v1@0",
                    turns=1, input_tokens=1, output_tokens=1)


def test_model_run_must_belong_to_the_round_in_progress():
    ctx = TaskContext(question="q")
    with pytest.raises(ValueError, match="round 2"):
        ctx.add_model_run(_run(2))
    ctx.add_model_run(_run(1))
    ctx.add_draft(_answer())
    ctx.add_review(_fail())
    ctx.add_model_run(_run(2))
    assert [r.round for r in ctx.model_runs] == [1, 2]


def test_escalation_is_recorded_once_and_required_by_escalated():
    ctx = TaskContext(question="q")
    with pytest.raises(ValidationError, match="why it escalated"):
        Escalated(context=ctx)
    ctx.escalate("no draft passed review in 3 rounds")
    with pytest.raises(ValueError, match="already escalated"):
        ctx.escalate("again")
    assert Escalated(context=ctx).reason == "no draft passed review in 3 rounds"


def test_review_request_carries_cited_steps_and_full_history():
    ctx = TaskContext(question="q")
    ctx.add_step(_ref())
    ctx.add_draft(_answer(["s1"]))
    first = _fail()
    ctx.add_review(first)
    ctx.add_step(_ref("stations"))
    ctx.add_step(_result())
    ctx.add_draft(_answer(["s3"], ["s3", "s1"]))

    request = ctx.review_request()
    assert request.question == "q"
    assert request.answer == ctx.drafts[-1]
    assert set(request.evidence) == {"s1", "s3"}
    assert request.evidence["s3"] == ctx.steps[2].output
    assert request.history == [first]
