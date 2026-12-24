"""Readings of spatial answers: criteria over experiment steps, the layer, anchor and radius checks, and experiments of the validator's own."""

import geopandas as gpd
import pytest
from shapely.geometry import Point

from geoqa.contracts.answer import Answer
from geoqa.contracts.review import ReviewRequest
from geoqa.experiment.agent import ExperimentRunner
from geoqa.validation.agent import Check, Interpretation, OwnExperiment, Unavailable, Validator
from geoqa.validation.compare import Comparison
from geoqa.validation.criteria import Criterion, evaluate
from geoqa.validation.reading import AnswerReading, QuestionReading, answer_problems, assemble, question_problems
from geoqa.validation.scoring import record
from tests.experiment.test_spatial import ANCHORS, AREAS, EXITS, naive_distances
from tests.fakes import FakeDataAgent, _schema

BUSES = gpd.GeoDataFrame({"stop": ["01012", "01013"]}, geometry=[Point(103.8630, 1.2818), Point(103.8550, 1.2900)],
                         crs="EPSG:4326")
DATA = FakeDataAgent({name: (_schema(name, name, frame, {}), frame, f"{name}.geojson") for name, frame in
                      {"anchors": ANCHORS, "exits": EXITS, "areas": AREAS, "buses": BUSES}.items()})
RUNNER = ExperimentRunner(DATA)
MAX_DEPTH = 3
QUESTION = "Which MRT exit is nearest to Garden, and if it closed, which would be nearest?"


def anchor(name: str = "Garden") -> dict:
    return {"dataset": "anchors", "label": "name", "filters": [{"field": "name", "op": "==", "value": name}]}


EXIT_LAYER = {"dataset": "exits", "label": "exit"}


def question_reading(**parameters) -> QuestionReading:
    return QuestionReading.model_validate({
        "question": {"purpose": "contemporary_inference", "measure": "nearest MRT exit", "controls": ["Garden"]},
        "asks": [{"ask_id": "exit", "statement": "the nearest exit"}],
        "measures": [
            {"measure_id": "anchor", "statement": "Garden", "sources": [{"dataset": "anchors", "field": "name"}],
             "scope": {"name": ["Garden"]}, "reason": "the question names Garden"},
            {"measure_id": "exits", "statement": "MRT exits", "sources": [{"dataset": "exits", "field": "exit"}],
             "reason": "exits are the target layer"}],
        "parameters": parameters})


def request(spec: dict, stated: str) -> ReviewRequest:
    step = RUNNER.run(spec)
    answer = Answer(text=stated, claims=[{"claim_id": "c1", "statement": f"The nearest exit is {stated}.", "evidence": ["s1"]}])
    return ReviewRequest(question=QUESTION, answer=answer, evidence={"s1": step})


def reading(stated: str, compute: dict | None = None, experiments: dict | None = None) -> AnswerReading:
    leaf = {"node": "criterion", "node_id": "exit", "statement": "the nearest exit",
            "criterion": {"op": "same", "stated": stated,
                          "compute": compute or {"op": "estimate", "input": "s1", "index": 0, "part": "name"}}}
    if experiments:
        leaf["experiments"] = experiments
    return AnswerReading.model_validate({"claims": [{"claim_id": "c1", "answers": ["exit"], "tree": leaf}]})


def review(question: QuestionReading, read: AnswerReading, req: ReviewRequest, experiments=RUNNER):
    problems = answer_problems(question, read, req, DATA.describe, MAX_DEPTH, RUNNER.queries)
    report = Validator(DATA, lambda _: assemble(question, read, problems, req), experiments=experiments).review(req)
    return report, problems, {n.node_id: n.status for n in report.graph}


NEAREST = naive_distances("Garden")[0][0]
SPEC = {"method": "nearest_features", "anchor": anchor(), "target": EXIT_LAYER, "k": 1}


def test_the_question_reading_with_parameters_freezes():
    assert question_problems(question_reading(k=1), DATA.describe, MAX_DEPTH) == {}
    assert "is none of" in question_problems(question_reading(depth=3), DATA.describe, MAX_DEPTH)[""][0]


def test_a_nearest_exit_from_the_cited_experiment_passes():
    report, problems, _ = review(question_reading(k=1), reading(NEAREST), request(SPEC, NEAREST))
    assert problems == {} and report.passed, report.issues


def test_a_wrong_exit_fails_at_the_knowledge_level():
    wrong = naive_distances("Garden")[1][0]
    report, _, s = review(question_reading(), reading(wrong), request(SPEC, wrong))
    assert s["c1/exit"] == "FALSE" and record(report)["root_levels"] == ["knowledge"]


def test_bus_stops_for_mrt_exits_fail_at_the_information_level():
    spec = {**SPEC, "target": {"dataset": "buses", "label": "stop"}}
    stop = RUNNER.run(spec).estimates[0].name
    report, _, s = review(question_reading(), reading(stop), request(spec, stop))
    assert s["c1:measure"] == "FALSE" and s["c1:value"] == "BLOCKED"
    assert record(report)["decision"] == "refute" and record(report)["root_levels"] == ["information"]


def test_another_anchor_fails_its_scope():
    spec = {**SPEC, "anchor": anchor("Museum")}
    exit_ = RUNNER.run(spec).estimates[0].name
    report, _, s = review(question_reading(), reading(exit_), request(spec, exit_))
    failed = [n for n in report.graph if n.status == "FALSE" and n.kind == "check"]
    assert [":scope:" in n.node_id for n in failed] == [True] and s["c1:value"] == "BLOCKED"


def test_another_k_than_the_question_fixes_fails():
    spec = {**SPEC, "k": 2}
    report, _, _ = review(question_reading(k=1), reading(NEAREST), request(spec, NEAREST))
    failed = [n.node_id for n in report.graph if n.status == "FALSE"]
    assert any(":parameter:" in i for i in failed) and record(report)["root_levels"] == ["information"]


def counterfactual(removed: str):
    """The answer removes `removed` and names the new nearest; the reading checks that `removed` was the nearest."""
    spec = {**SPEC, "exclude": [{"field": "exit", "op": "==", "value": removed}]}
    step = RUNNER.run(spec)
    new = step.estimates[0].name
    answer = Answer(text=new, claims=[{"claim_id": "c1", "statement": f"Without {removed}, {new} is nearest.",
                                       "evidence": ["s1"]}])
    req = ReviewRequest(question=QUESTION, answer=answer, evidence={"s1": step})
    tree = {"node": "group", "node_id": "both", "statement": "removed the nearest, and the new nearest", "combine": "all",
            "parts": [
                {"node": "criterion", "node_id": "removed", "statement": f"{removed} was the nearest",
                 "experiments": {"before": SPEC},
                 "criterion": {"op": "same", "stated": removed,
                               "compute": {"op": "estimate", "input": "before", "index": 0, "part": "name"}}},
                {"node": "criterion", "node_id": "new", "statement": f"{new} is nearest without it",
                 "criterion": {"op": "same", "stated": new,
                               "compute": {"op": "estimate", "input": "s1", "index": 0, "part": "name"}}}]}
    return req, AnswerReading.model_validate({"claims": [{"claim_id": "c1", "answers": ["exit"], "tree": tree}]})


def test_removing_the_nearest_is_checked_with_an_experiment_of_the_validators_own():
    req, read = counterfactual(NEAREST)
    report, problems, s = review(question_reading(), read, req)
    assert problems == {} and report.passed, report.issues
    assert "experiment nearest_features" in next(n for n in report.graph if n.node_id == "c1/removed").inputs


def test_removing_another_exit_than_the_nearest_fails():
    req, read = counterfactual(naive_distances("Garden")[1][0])
    report, _, s = review(question_reading(), read, req)
    assert s["c1/removed"] == "FALSE" and s["c1/new"] == "TRUE" and record(report)["decision"] == "refute"


def test_without_an_experiment_agent_an_own_experiment_is_held():
    req, read = counterfactual(NEAREST)
    report, _, s = review(question_reading(), read, req, experiments=None)
    # The cited experiment cannot be rerun either, so every check on the claim is UNKNOWN.
    assert s["c1/removed"] == "UNKNOWN" and record(report)["decision"] == "abstain"


@pytest.mark.parametrize("compute, experiments, problem", [
    ({"op": "cell", "input": "s1", "field": "exit", "where": {}}, None, "whose estimates `estimate` reads"),
    ({"op": "estimate", "input": "s9", "index": 0, "part": "name"}, None, "neither a cited experiment"),
    ({"op": "estimate", "input": "x", "index": 0, "part": "name"},
     {"x": {"method": "nearest_features", "anchor": anchor(), "target": {"dataset": "buses", "label": "stop"}}},
     "datasets none of the claim's steps read"),
    ({"op": "estimate", "input": "x", "index": 0, "part": "name"}, {"x": {"method": "teleport"}}, "spec is invalid"),
    ({"op": "estimate", "input": "s1", "index": 0, "part": "name"}, {"s1": SPEC}, "named like a cited step"),
])
def test_answer_problems_for_experiment_reads(compute, experiments, problem):
    req = request(SPEC, NEAREST)
    problems = answer_problems(question_reading(), reading(NEAREST, compute, experiments), req, DATA.describe,
                               MAX_DEPTH, RUNNER.queries)
    assert any(problem in p for p in problems["c1"]), problems


def test_an_own_experiment_needs_an_experiment_agent_to_be_read():
    req, read = counterfactual(NEAREST)
    problems = answer_problems(question_reading(), read, req, DATA.describe, MAX_DEPTH, None)
    assert "no Experiment Agent" in problems["c1"][0]


def test_estimate_reads_by_index_name_and_count():
    step = RUNNER.run({**SPEC, "k": 3})
    names = [e.name for e in step.estimates]

    def value(compute):
        return evaluate(Criterion(op="same", stated="x", compute=compute).compute, {"s1": step})

    assert value({"op": "estimate", "input": "s1", "index": 2, "part": "name"}) == names[2]
    assert value({"op": "estimate", "input": "s1", "name": names[1]}) == step.estimates[1].value
    assert value({"op": "estimate_count", "input": "s1"}) == 3
    with pytest.raises(Unavailable, match="none at index 5"):
        value({"op": "estimate", "input": "s1", "index": 5})
    with pytest.raises(Unavailable, match="0 estimates named"):
        value({"op": "estimate", "input": "s1", "name": "Z"})


def test_an_estimate_is_read_by_exactly_one_key():
    with pytest.raises(ValueError):
        Criterion(op="same", stated="x", compute={"op": "estimate", "input": "s1"})
    with pytest.raises(ValueError):
        Criterion(op="same", stated="x", compute={"op": "estimate", "input": "s1", "index": 0, "name": "A"})


def test_an_own_experiment_input_is_run_by_the_validator():
    check = Check("c1", "knowledge", "target", "data", "d", {"x": OwnExperiment(spec=SPEC)}, None, check_id="k",
                  comparison=Comparison("same", NEAREST, lambda e: e["x"].estimates[0].name, formula="own"))
    answer = Answer(text="t", claims=[{"claim_id": "c1", "statement": "s", "evidence": []}])
    req = ReviewRequest(question="q", answer=answer, evidence={})
    reading_ = Interpretation(question_reading().question, [check])
    assert Validator(DATA, lambda _: reading_, experiments=RUNNER).review(req).passed
    held = Validator(DATA, lambda _: reading_).review(req)
    assert held.graph[-1].status == "UNKNOWN" and "no Experiment Agent" in held.issues[0].detail
