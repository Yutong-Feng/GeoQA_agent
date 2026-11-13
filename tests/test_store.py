from datetime import datetime, timedelta, timezone

from geoqa.contracts.answer import Answer, Claim
from geoqa.contracts.data import DataRef, Filter, QuerySpec, TimeWindow
from geoqa.contracts.experiment import Estimate, ExperimentResult
from geoqa.contracts.review import Issue, ValidationReport
from geoqa.contracts.task import ModelRun, TaskContext
from geoqa.store import load_context, save_context

CST = timezone(timedelta(hours=8))


def _context() -> TaskContext:
    spec = QuerySpec(
        dataset="traffic",
        fields=["district", "flow"],
        filters=[Filter(field="district", op="in", value=["A", "B"])],
        time_window=TimeWindow(start=datetime(2024, 1, 1, tzinfo=CST), end=datetime(2024, 7, 1, tzinfo=CST)),
    )
    ref = DataRef(ref_id="r1", spec=spec, source="traffic.csv", queried_at=datetime(2024, 8, 1, 9, 30, tzinfo=CST))
    result = ExperimentResult(
        method="did",
        spec={"method": "did", "outcome": "flow"},
        estimates=[Estimate(name="att", value=-12.5, std_err=3.1, ci=(-18.6, -6.4), p_value=0.001)],
        diagnostics={"pretrend_p": 0.42},
        methodology="Two-way fixed effects difference in differences.",
        data_refs=[ref],
    )
    ctx = TaskContext(question="Did the congestion charge cut traffic?")
    s1 = ctx.add_step(ref)
    s2 = ctx.add_step(result)
    ctx.add_draft(Answer(text="Flow fell.", claims=[Claim(claim_id="c1", statement="Flow fell by 12.5.", evidence=[s1.step_id, s2.step_id])]))
    ctx.add_model_run(ModelRun(round=1, profile="claude-flagship", model="claude-opus-5-5", prompt_version="v1@0",
                               turns=3, input_tokens=900, output_tokens=120))
    ctx.add_review(ValidationReport(passed=False, score=0.4, issues=[Issue(claim_id="c1", category="reasoning", detail="no control for weather")]))
    ctx.escalate("round 2 produced no draft: the model refused to answer")
    return ctx


def test_round_trip_keeps_both_step_kinds_and_timezones(tmp_path):
    ctx = _context()
    path = save_context(ctx, tmp_path / "runs")
    assert path == tmp_path / "runs" / f"{ctx.task_id}.json"
    loaded = load_context(path)
    assert loaded == ctx
    assert isinstance(loaded.steps[0].output, DataRef)
    assert isinstance(loaded.steps[1].output, ExperimentResult)
    assert loaded.steps[0].output.queried_at.utcoffset() == timedelta(hours=8)


def test_resave_replaces_file_and_leaves_no_temp_files(tmp_path):
    ctx = _context()
    save_context(ctx, tmp_path)
    ctx.add_draft(Answer(text="Revised.", claims=[]))
    save_context(ctx, tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == [f"{ctx.task_id}.json"]
    assert len(load_context(tmp_path / f"{ctx.task_id}.json").drafts) == 2
