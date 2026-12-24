"""A cited experiment is evidence only as an Experiment Agent reproduces it from its recorded spec."""

from datetime import datetime

from geoqa.contracts.answer import Answer
from geoqa.contracts.data import TimeWindow
from geoqa.contracts.review import QuestionRecord, ReviewRequest
from geoqa.validation.agent import Check, Interpretation, Validator
from geoqa.validation.compare import Comparison
from tests.answering.scripted import FakeExperimentAgent
from tests.fakes import FakeDataAgent

DATA = FakeDataAgent.from_fixtures()
EXPERIMENTS = FakeExperimentAgent(DATA)
SPEC = {"method": "mean_shift", "dataset": "traffic", "field": "volume",
        "before": TimeWindow(start=datetime(2024, 1, 1), end=datetime(2024, 3, 1)).model_dump(mode="json"),
        "after": TimeWindow(start=datetime(2024, 3, 1), end=datetime(2024, 5, 1)).model_dump(mode="json")}
RESULT = EXPERIMENTS.run(SPEC)
SHIFT = RESULT.estimates[0].value
assert SHIFT == SHIFT, "the windows must hold traffic rows"  # NaN would make every comparison fail


def _review(recorded, stated: float, experiments=EXPERIMENTS):
    check = Check("c1", "knowledge", "inference", "reasoning", "the shift differs", {"x": "s1"}, None, check_id="k1",
                  comparison=Comparison("stated", stated, lambda e: e["x"].estimates[0].value, formula="shift"))
    reading = Interpretation(QuestionRecord(purpose="retrodiction", measure="shift"), [check])
    answer = Answer(text="t", claims=[{"claim_id": "c1", "statement": f"shift {stated}", "evidence": ["s1"]}])
    request = ReviewRequest(question="q", answer=answer, evidence={"s1": recorded})
    return Validator(DATA, lambda _: reading, experiments=experiments).review(request)


def test_a_rerun_reproduces_an_honest_record():
    assert _review(RESULT, round(SHIFT, 1)).passed


def test_a_tampered_estimate_is_checked_against_the_rerun():
    tampered = RESULT.model_copy(update={"estimates": [RESULT.estimates[0].model_copy(update={"value": SHIFT + 50})]})
    report = _review(tampered, round(SHIFT + 50, 1))
    assert not report.passed
    assert report.graph[-1].status == "FALSE"


def test_without_an_experiment_agent_the_check_is_held():
    report = _review(RESULT, round(SHIFT, 1), experiments=None)
    assert report.graph[0].status == "UNKNOWN"
    assert "no Experiment Agent" in report.issues[0].detail


def test_a_spec_the_agent_rejects_is_held():
    broken = RESULT.model_copy(update={"spec": {**SPEC, "method": "unknown"}})
    report = _review(broken, round(SHIFT, 1))
    assert report.graph[0].status == "UNKNOWN"
    assert "cannot be rerun" in report.issues[0].detail
