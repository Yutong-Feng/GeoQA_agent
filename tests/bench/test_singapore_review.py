"""Full reviews of Singapore questions on the real snapshots, with the interpreter's model scripted.

Question 001 fits a trend to one SingStat series, and question 070 counts clinics within a
radius of a hawker centre and names the nearest, through a spatial experiment. Skipped when the
snapshots have not been downloaded.
"""

import json

import pytest

from geoqa.contracts.answer import Answer
from geoqa.contracts.data import Filter, QuerySpec
from geoqa.contracts.review import ReviewRequest
from geoqa.experiment.agent import ExperimentRunner
from geoqa.validation.agent import Validator
from geoqa.validation.interpreter import ModelInterpreter
from geoqa.validation.reading import AnswerReading, QuestionReading
from geoqa.validation.scoring import record
from tests.answering.scripted import ScriptedSessions, call, turn
from tests.bench.test_singapore import HAVE_DATA, singapore

pytestmark = pytest.mark.skipif(not HAVE_DATA, reason="Singapore snapshots not downloaded")
MAXWELL = "Maxwell Food Centre (Kim Hua Market)"
NORTH = "Acute Hospitals > Public > North Region"


@pytest.fixture(scope="module")
def data():
    return singapore.SingaporeSnapshots()


def review(data, question: QuestionReading, answer: Answer, evidence: dict, reading: AnswerReading, *, bad_first=None):
    """Reads the question and the answer through scripted sessions and reviews the answer."""
    runner = ExperimentRunner(data)
    first = [turn(call("submit_reading", bad_first))] if bad_first else []
    sessions = ScriptedSessions([[*first, turn(call("submit_reading", question.model_dump_json()))],
                                 [turn(call("submit_reading", reading.model_dump_json()))]])
    interpreter = ModelInterpreter(data, sessions, max_turns=4, max_attempts=3, max_depth=3, preview_rows=20,
                                   experiments=runner)
    frozen = interpreter.read_question("question")
    req = ReviewRequest(question="question", answer=answer, evidence=evidence)
    return Validator(data, interpreter.for_question(frozen), experiments=runner).review(req), sessions


def clinic_question(radius: float = 500) -> QuestionReading:
    return QuestionReading.model_validate({
        "question": {"purpose": "contemporary_inference", "measure": "CHAS clinics within 500 m, and the nearest",
                     "controls": [MAXWELL], "extent": "Singapore", "time": "now"},
        "asks": [{"ask_id": "count", "statement": "clinics within 500 m"},
                 {"ask_id": "nearest", "statement": "the nearest clinic and its distance"}],
        "measures": [
            {"measure_id": "anchor", "statement": "Maxwell Food Centre",
             "sources": [{"dataset": "hawker_centres_geojson", "field": "NAME"}], "scope": {"NAME": [MAXWELL]},
             "reason": "the question names the food centre"},
            {"measure_id": "clinics", "statement": "CHAS clinics", "sources": [{"dataset": "chas_clinics", "field": "HCI_NAME"}],
             "reason": "the layer of CHAS clinics"}],
        "parameters": {"radius_m": radius}})


def clinic_answer(data, radius: float):
    spec = {"method": "within_radius", "radius_m": radius,
            "anchor": {"dataset": "hawker_centres_geojson", "label": "NAME",
                       "filters": [{"field": "NAME", "op": "==", "value": MAXWELL}]},
            "target": {"dataset": "chas_clinics", "label": "HCI_NAME"}}
    step = ExperimentRunner(data).run(spec)
    n, nearest = len(step.estimates), step.estimates[0]
    answer = Answer(text="...", claims=[
        {"claim_id": "c1", "statement": f"{n} CHAS clinics lie within {radius:g} m.", "evidence": ["s1"]},
        {"claim_id": "c2", "statement": f"The nearest is {nearest.name}, about {round(nearest.value, -1):g} m away.",
         "evidence": ["s1"]}])
    reading = AnswerReading.model_validate({"claims": [
        {"claim_id": "c1", "answers": ["count"], "tree": {"node": "criterion", "node_id": "n", "statement": "count",
         "criterion": {"op": "count", "stated": n, "compute": {"op": "estimate_count", "input": "s1"}}}},
        {"claim_id": "c2", "answers": ["nearest"], "tree": {"node": "group", "node_id": "g", "statement": "nearest",
         "combine": "all", "parts": [
             {"node": "criterion", "node_id": "name", "statement": "name", "criterion": {
                 "op": "same", "stated": nearest.name,
                 "compute": {"op": "estimate", "input": "s1", "index": 0, "part": "name"}}},
             {"node": "criterion", "node_id": "m", "statement": "distance", "criterion": {
                 "op": "distance", "stated": round(nearest.value, -1),
                 "compute": {"op": "estimate", "input": "s1", "index": 0}}}]}}]})
    return answer, {"s1": step}, reading


def test_clinics_near_maxwell_pass_as_the_benchmark_answers(data):
    answer, evidence, reading = clinic_answer(data, 500)
    assert answer.claims[0].statement.startswith("8 ") and "Duxton Medical Clinic" in answer.claims[1].statement
    bad = clinic_question().model_dump()
    bad["measures"][0]["sources"][0]["field"] = "name"
    report, sessions = review(data, clinic_question(), answer, evidence, reading, bad_first=json.dumps(bad))
    assert report.passed, report.issues
    retry = sessions.opened[0].received[1][1][0]
    assert retry.is_error and "field 'name'" in retry.content
    assert "within_radius" in sessions.opened[1].received[0][0]  # the answer reading sees the experiment step


def test_another_radius_than_the_question_fixes_fails_at_the_information_level(data):
    answer, evidence, reading = clinic_answer(data, 1000)
    report, _ = review(data, clinic_question(), answer, evidence, reading)
    assert record(report)["decision"] == "refute" and record(report)["root_levels"] == ["information"]
    assert any(":parameter:" in n.node_id and n.status == "FALSE" for n in report.graph)


def test_a_singstat_trend_passes_and_a_misread_series_fails(data):
    years = [2021, 2022, 2023, 2024, 2025]
    question = QuestionReading.model_validate({
        "question": {"purpose": "prediction", "measure": "public acute hospital beds in the North Region in 2026",
                     "time": "2026"},
        "asks": [{"ask_id": "beds", "statement": "beds in 2026"}],
        "measures": [{"measure_id": "beds", "statement": "public acute beds, North Region",
                      "sources": [{"dataset": "hospital_beds_by_facility_and_region", "field": "value"}],
                      "scope": {"series": [NORTH], "year": years}, "reason": "the series and window the question names"}]})

    def case(series: str, stated: float):
        step = data.query(QuerySpec(dataset="hospital_beds_by_facility_and_region",
                                    filters=[Filter(field="series", op="==", value=series),
                                             Filter(field="year", op="in", value=years)])).ref
        answer = Answer(text="...", claims=[{"claim_id": "c1", "statement": f"About {stated} beds in 2026.",
                                             "evidence": ["s1"]}])
        reading = AnswerReading.model_validate({"claims": [{"claim_id": "c1", "answers": ["beds"], "tree": {
            "node": "criterion", "node_id": "fit", "statement": "the 2026 fit", "criterion": {
                "op": "stated", "stated": stated, "compute": {"op": "linfit_at", "input": "s1", "x": "year",
                                                              "y": "value", "where": {"series": series}, "at": 2026}}}}]})
        return review(data, question, answer, {"s1": step}, reading)[0]

    assert case(NORTH, 1551.7).passed  # the benchmark's reference value for question 001
    wrong = case("Acute Hospitals > Public > East Region", 1199.1)
    assert record(wrong)["decision"] == "refute" and record(wrong)["root_levels"] == ["information"]
