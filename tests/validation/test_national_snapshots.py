"""The teaser question WB-04-PROJECTION-05 on the real World Bank and Our World in Data snapshots.

Skipped when `experiments/get_data.py` has not downloaded the national subsets.
"""

import importlib.util
import json
from pathlib import Path

import pytest

from geoqa.contracts.answer import Answer
from geoqa.contracts.data import Filter, QuerySpec
from geoqa.contracts.review import ReviewRequest
from geoqa.validation.agent import Validator
from geoqa.validation.reading import AnswerReading, QuestionReading, answer_problems, assemble, question_problems
from geoqa.validation.scoring import record

REPO = Path(__file__).resolve().parents[2]


def _module(name: str):
    spec = importlib.util.spec_from_file_location(f"bench_{name}", REPO / "experiments" / "bench" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


national, bench = _module("national"), _module("questions")
pytestmark = pytest.mark.skipif(not national.ROOT.exists(), reason="national subsets not downloaded")

POP, WB, OWID = ("worldbank_population_total_2000_2024", "worldbank_gdp_per_capita_current_usd_2000_2024",
                 "owid_gdp-per-capita-worldbank")
FIELD = {WB: "NY.GDP.PCAP.CD", OWID: "GDP per capita"}
COUNTRIES = ["China", "Japan", "Singapore", "United States"]


@pytest.fixture(scope="module")
def data():
    return national.national_agent()


def question_reading() -> QuestionReading:
    return QuestionReading.model_validate({
        "question": {"purpose": "projection", "measure": "gain in nominal GDP from 2024 to 2030", "controls": COUNTRIES},
        "asks": [{"ask_id": "leader", "statement": "the country with the largest gain"},
                 {"ask_id": "gain", "statement": "its gain", "expected_unit": "trillion current US$"}],
        "measures": [
            {"measure_id": "population", "statement": "population", "sources": [{"dataset": POP, "field": "SP.POP.TOTL"}],
             "scope": {"country": COUNTRIES, "year": [2014, 2024]}, "reason": "extended by its 2014-2024 CAGR"},
            {"measure_id": "gdppc", "statement": "GDP per capita in current US$", "sources": [{"dataset": WB, "field": FIELD[WB]}],
             "scope": {"country": COUNTRIES, "year": [2024]}, "reason": "nominal GDP needs current US$"},
        ]})


def gain_expr(c: str, gdppc: str) -> dict:
    def cell(i, f, y):
        return {"op": "cell", "input": i, "field": f, "where": {"country": c, "year": y}}
    p24, p14, g = cell("s1", "SP.POP.TOTL", 2024), cell("s1", "SP.POP.TOTL", 2014), cell("s2", FIELD[gdppc], 2024)
    six = {"op": "const", "value": 0.6}
    grown = {"op": "mul", "args": [p24, {"op": "pow", "args": [{"op": "div", "args": [p24, p14]}, six]}, g,
                                   {"op": "pow", "args": [{"op": "const", "value": 1.02}, {"op": "const", "value": 6}]}]}
    return {"op": "div", "args": [{"op": "sub", "args": [grown, {"op": "mul", "args": [p24, g]}]},
                                  {"op": "const", "value": 1e12}]}


def expected(data, gdppc: str) -> dict[str, float]:
    """The gains in trillion US$, computed directly from the snapshot frames."""
    pop = data._datasets[POP][1].set_index(["country", "year"])["SP.POP.TOTL"]
    g = data._datasets[gdppc][1].set_index(["country", "year"])[FIELD[gdppc]]
    return {c: (pop[c, 2024] * (pop[c, 2024] / pop[c, 2014]) ** 0.6 * g[c, 2024] * 1.02 ** 6
                - pop[c, 2024] * g[c, 2024]) / 1e12 for c in COUNTRIES}


def review(data, gdppc: str):
    s1 = data.query(QuerySpec(dataset=POP, filters=[Filter(field="country", op="in", value=COUNTRIES),
                                                    Filter(field="year", op="in", value=[2014, 2024])])).ref
    s2 = data.query(QuerySpec(dataset=gdppc, filters=[Filter(field="country", op="in", value=COUNTRIES),
                                                      Filter(field="year", op="==", value=2024)])).ref
    gains = expected(data, gdppc)
    leader = max(gains, key=gains.get)
    stated = round(gains[leader], 2)
    answer = Answer(text=f"{leader}, US${stated}T", claims=[
        {"claim_id": "c1", "statement": f"{leader} adds the most", "evidence": ["s1", "s2"]},
        {"claim_id": "c2", "statement": f"about US${stated} trillion", "evidence": ["s1", "s2"]}])
    req = ReviewRequest(question="WB-04-PROJECTION-05", answer=answer, evidence={"s1": s1, "s2": s2})
    reading = AnswerReading.model_validate({"claims": [
        {"claim_id": "c1", "answers": ["leader"], "tree": {"node": "criterion", "node_id": "leader", "statement": "leader",
         "criterion": {"op": "same", "stated": leader,
                       "compute": {"op": "argmax", "items": {c: gain_expr(c, gdppc) for c in COUNTRIES}}}}},
        {"claim_id": "c2", "answers": ["gain"], "stated_unit": "trillion current US$",
         "tree": {"node": "criterion", "node_id": "gain", "statement": "gain",
                  "criterion": {"op": "stated", "stated": stated, "compute": gain_expr(leader, gdppc)}}}]})
    q = question_reading()
    assert question_problems(q, data.describe, 3) == {}
    problems = answer_problems(q, reading, req, data.describe, 3)
    assert problems == {}
    return Validator(data, lambda _: assemble(q, reading, problems, req)).review(req), leader, stated


def test_the_world_bank_answer_passes(data):
    report, leader, stated = review(data, WB)
    assert report.passed, report.issues
    assert (leader, stated) == ("United States", 4.97)  # the figure's value, from the benchmark's reference answer


def test_the_purchasing_power_parity_answer_fails_at_the_information_level(data):
    report, _, _ = review(data, OWID)
    assert record(report)["decision"] == "refute"
    assert record(report)["root_levels"] == ["information"]
    statuses = {n.node_id: n.status for n in report.graph}
    assert statuses["c1:value"] == statuses["c2:value"] == "BLOCKED"


def test_every_question_names_snapshots_the_agent_holds(data):
    held = {d.name for d in data.catalog()}
    items = bench.questions(national.ROOT, national.SUBSETS)
    named = {Path(s.strip()).stem for q in items for s in q["data_source"].split(";")}
    assert named <= held, named - held
    assert len({q["id"] for q in items}) == 120
    halves = bench.split(items, 1, 0.5)
    assert not set(halves["dev"]) & set(halves["test"]) and len(halves["dev"]) + len(halves["test"]) == 120


def test_the_snapshots_parse_with_their_units(data):
    schema = data.describe(OWID)
    assert next(f for f in schema.fields if f.name == FIELD[OWID]).unit == "international-$ in 2021 prices"
    assert "current US$" in next(f for f in data.describe(WB).fields if f.name == FIELD[WB]).description
    assert json.loads(data.describe(POP).model_dump_json())["fields"][2]["dtype"] == "int64"
