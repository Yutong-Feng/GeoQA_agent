"""Question and answer readings: their static checks, and the verdicts the validator reaches on the graph they assemble into."""

import pytest

from geoqa.contracts.answer import Answer
from geoqa.contracts.review import ReviewRequest
from geoqa.validation.agent import Validator
from geoqa.validation.reading import AnswerReading, QuestionReading, answer_problems, assemble, question_problems
from geoqa.validation.scoring import record
from tests.validation.national import (
    COUNTRIES, DATA, GDPPC, PPP, YEARS, answer_reading, gain_cagr, gain_expr_cagr, gain_expr_ols, gain_ols,
    question_reading, request, steps,
)

MAX_DEPTH = 3


def review(question: QuestionReading, reading: AnswerReading, req: ReviewRequest):
    problems = answer_problems(question, reading, req, DATA.describe, MAX_DEPTH)
    interpretation = assemble(question, reading, problems, req)
    return Validator(DATA, lambda _: interpretation).review(req), problems


def statuses(report) -> dict[str, str]:
    return {n.node_id: n.status for n in report.graph}


def cagr_case(dataset: str, gdppc: dict[str, float], **kw):
    gains = {c: gain_expr_cagr(c, dataset) for c in COUNTRIES}
    leader = max(COUNTRIES, key=lambda c: gain_cagr(c, gdppc))
    stated = round(gain_cagr(leader, gdppc) / 1e12, 2)
    req = request(steps(dataset), leader, stated)
    return req, answer_reading(leader, stated, gains, **kw)


def test_the_teaser_reading_freezes_without_problems():
    assert question_problems(question_reading(), DATA.describe, MAX_DEPTH) == {}


def test_an_answer_from_the_right_measure_passes():
    req, reading = cagr_case("wb_gdppc", GDPPC)
    report, problems = review(question_reading(), reading, req)
    assert problems == {}
    assert report.passed, report.issues
    assert record(report)["decision"] == "pass"


def test_an_answer_from_purchasing_power_parity_fails_at_the_information_level():
    req, reading = cagr_case("owid_gdppc", PPP)
    report, problems = review(question_reading(), reading, req)
    assert problems == {}
    s = statuses(report)
    assert s["answer"] == "FALSE"
    assert s["c1:measure"] == s["c2:measure"] == "FALSE"
    # The recomputation itself would agree with the answer, but it never runs on the wrong measure.
    assert s["c1:value"] == s["c2:value"] == "BLOCKED"
    assert record(report)["root_levels"] == ["information"]
    assert any("owid_gdppc.GDP per capita" in (n.predicate.computed or "") for n in report.graph if n.predicate)


def test_a_misstated_gain_fails_at_the_knowledge_level():
    gains = {c: gain_expr_cagr(c) for c in COUNTRIES}
    req = request(steps(), "China", 3.5)
    report, _ = review(question_reading(), answer_reading("China", 3.5, gains), req)
    s = statuses(report)
    assert s["c1"] == "TRUE" and s["c2:measure"] == "TRUE" and s["c2/gain"] == "FALSE"
    assert record(report)["decision"] == "refute"
    assert record(report)["root_levels"] == ["knowledge"]
    route = next(n.route for n in report.graph if n.node_id == "c2/gain")
    assert route == "inference"


@pytest.mark.parametrize("method", ["cagr", "ols"])
def test_two_valid_methods_both_pass(method):
    years = list(range(2015, 2025))
    gains = {c: gain_expr_cagr(c) if method == "cagr" else gain_expr_ols(c, years) for c in COUNTRIES}
    value = {c: gain_cagr(c, GDPPC) if method == "cagr" else gain_ols(c, GDPPC, years) for c in COUNTRIES}
    leader = max(value, key=value.get)
    stated = round(value[leader] / 1e12, 2)
    report, _ = review(question_reading(), answer_reading(leader, stated, gains), request(steps(), leader, stated))
    assert report.passed, report.issues


def test_a_fit_outside_the_years_the_question_fixes_fails_its_scope():
    fixed = list(range(2018, 2023))
    used = list(range(2017, 2023))
    gains = {c: gain_expr_ols(c, used) for c in COUNTRIES}
    value = {c: gain_ols(c, GDPPC, used) for c in COUNTRIES}
    leader = max(value, key=value.get)
    stated = round(value[leader] / 1e12, 2)
    # 2024 is read for the base year, so the question allows it alongside the fit years.
    report, _ = review(question_reading(fit_years=fixed + [2024]), answer_reading(leader, stated, gains),
                       request(steps(), leader, stated))
    s = statuses(report)
    assert s["answer"] == "FALSE" and s["c2:measure"] == "FALSE" and s["c2:value"] == "BLOCKED"
    failed = [n for n in report.graph if n.kind == "check" and n.status == "FALSE"]
    assert failed and all(":scope:" in n.node_id for n in failed)
    assert all("2017" in n.predicate.computed for n in failed)


def test_a_value_the_cited_steps_lack_is_held_for_evidence():
    gains = {c: gain_expr_cagr(c) for c in COUNTRIES}
    leader = "China"
    stated = round(gain_cagr(leader, GDPPC) / 1e12, 2)
    # The population step returned 2024 only, so the 2014 base of the growth rate is not in the evidence.
    req = request(steps(pop_years=[2024]), leader, stated)
    report, problems = review(question_reading(), answer_reading(leader, stated, gains), req)
    assert problems == {}
    assert record(report)["decision"] == "abstain"
    assert "data" in record(report)["root_levels"]
    assert any("0 rows" in i.detail or "no rows" in i.detail for i in report.issues)


def test_a_value_in_another_unit_than_the_question_fixes_fails_at_the_information_level():
    req, reading = cagr_case("wb_gdppc", GDPPC, stated_unit="billion US$")
    report, _ = review(question_reading(expected_unit="trillion US$"), reading, req)
    s = statuses(report)
    assert s["c2:unit:gain"] == "FALSE" and s["c2:value"] == "BLOCKED" and s["answer"] == "FALSE"
    req, reading = cagr_case("wb_gdppc", GDPPC, stated_unit="trillion US$")
    assert review(question_reading(expected_unit="trillion US$"), reading, req)[0].passed


def test_an_unanswered_part_fails_coverage():
    req, reading = cagr_case("wb_gdppc", GDPPC)
    req = ReviewRequest(question=req.question, evidence=req.evidence,
                        answer=Answer(text="China", claims=[req.answer.claims[0]]))
    reading = AnswerReading(claims=[reading.claims[0]])
    report, _ = review(question_reading(), reading, req)
    assert statuses(report)["ask:gain"] == "FALSE"
    assert record(report)["decision"] == "refute"


def test_a_claim_whose_reading_has_problems_is_held_without_a_level():
    req, reading = cagr_case("wb_gdppc", GDPPC)
    bad = reading.model_copy(update={"claims": [reading.claims[0]]})  # no entry for c2
    report, problems = review(question_reading(), bad, req)
    assert problems == {"c2": ["the reading has no entry for this claim"]}
    assert statuses(report)["c2:unread"] == "UNKNOWN"
    # The unread claim may answer the gain, so its coverage is held rather than refuted.
    assert statuses(report)["ask:gain"] == "UNKNOWN"
    assert record(report)["decision"] == "abstain"
    unread = [i for i in report.issues if i.claim_id == "c2"]
    assert unread and all(i.level is None for i in unread)


def test_a_cell_read_takes_a_route_the_purpose_allows():
    """A projection keeps only the inference route, so reading a recorded value must not take the condition route."""
    req, _ = cagr_case("wb_gdppc", GDPPC)
    reading = AnswerReading.model_validate({"claims": [
        {"claim_id": c, "tree": {"node": "criterion", "node_id": "pop", "statement": "China's 2024 population",
                                 "criterion": {"op": "stated", "stated": 0, "compute": {
                                     "op": "cell", "input": "s1", "field": "SP.POP.TOTL",
                                     "where": {"country": "China", "year": 2024}}}}}
        for c in ("c1", "c2")]})
    report, _ = review(question_reading(), reading, req)
    assert {n.route for n in report.graph if n.node_id.endswith("/pop")} == {"inference"}


def test_groups_combine_their_parts():
    req, reading = cagr_case("wb_gdppc", GDPPC)
    leaf = reading.claims[0].tree.model_dump()
    wrong = {**leaf, "node_id": "wrong", "criterion": {**leaf["criterion"], "stated": "Japan"}}
    for combine, parts, expected in [("all", [leaf, wrong], "FALSE"), ("any", [leaf, wrong], "TRUE"),
                                     ("not", [wrong], "TRUE")]:
        tree = {"node": "group", "node_id": "g", "statement": "s", "combine": combine, "parts": parts}
        r = AnswerReading.model_validate({"claims": [{**reading.claims[0].model_dump(), "tree": tree},
                                                     reading.claims[1].model_dump()]})
        report, problems = review(question_reading(), r, req)
        assert problems == {} and statuses(report)["c1/g"] == expected, combine


def _claim(**update):
    req, reading = cagr_case("wb_gdppc", GDPPC)
    first = reading.claims[0].model_dump()
    return req, AnswerReading.model_validate({"claims": [first | update, reading.claims[1].model_dump()]})


@pytest.mark.parametrize("update, problem", [
    ({"answers": ["nowhere"]}, "not leaf asks"),
    ({"tree": {"node": "criterion", "node_id": "x", "statement": "s", "criterion": {
        "op": "count", "stated": 1, "compute": {"op": "cell", "input": "s9", "field": "SP.POP.TOTL", "where": {}}}}},
     "does not cite"),
    ({"tree": {"node": "criterion", "node_id": "x", "statement": "s", "criterion": {
        "op": "count", "stated": 1, "compute": {"op": "cell", "input": "s1", "field": "population", "where": {}}}}},
     "no field 'population'"),
    ({"tree": {"node": "criterion", "node_id": "x", "statement": "s", "criterion": {
        "op": "count", "stated": 1, "compute": {"op": "cell", "input": "s1", "field": "SP.POP.TOTL",
                                                "where": {"year": "2024"}}}}},
     "of dtype int64"),
])
def test_answer_problems_name_what_to_fix(update, problem):
    req, reading = _claim(**update)
    problems = answer_problems(question_reading(), reading, req, DATA.describe, MAX_DEPTH)
    assert list(problems) == ["c1"] and problem in problems["c1"][0]


def test_answer_problems_bound_depth_and_units():
    req, reading = cagr_case("wb_gdppc", GDPPC)
    leaf = reading.claims[0].tree.model_dump()
    deep = leaf
    for i in range(MAX_DEPTH):
        deep = {"node": "group", "node_id": f"g{i}", "statement": "s", "combine": "all", "parts": [deep]}
    r = AnswerReading.model_validate({"claims": [{**reading.claims[0].model_dump(), "tree": deep},
                                                 reading.claims[1].model_dump()]})
    assert "4 levels deep" in answer_problems(question_reading(), r, req, DATA.describe, MAX_DEPTH)["c1"][0]
    assert "stated_unit" in answer_problems(question_reading(expected_unit="trillion US$"), reading, req,
                                            DATA.describe, MAX_DEPTH)["c2"][0]
    extra = AnswerReading(claims=[*reading.claims, reading.claims[0].model_copy(update={"claim_id": "c9"})])
    assert "c9" in answer_problems(question_reading(), extra, req, DATA.describe, MAX_DEPTH)[""][0]


@pytest.mark.parametrize("change, problem", [
    (lambda m: m[0]["sources"][0].update(dataset="wb_people"), "catalog lacks"),
    (lambda m: m[0]["sources"][0].update(field="population"), "lacks"),
    (lambda m: m[0]["scope"].update(month=[1]), "scopes field 'month'"),
    (lambda m: m[0]["scope"].update(year=["2024"]), "of dtype int64"),
    (lambda m: m[1].update(measure_id="population"), "duplicate measure ids"),
])
def test_question_problems_name_what_to_fix(change, problem):
    raw = question_reading().model_dump()
    change(raw["measures"])
    problems = question_problems(QuestionReading.model_validate(raw), DATA.describe, MAX_DEPTH)
    assert any(problem in p for p in problems[""])


def test_a_question_reading_bounds_the_depth_of_its_asks():
    raw = question_reading().model_dump()
    raw["asks"][0]["parts"] = [{"ask_id": "a", "statement": "s", "parts": [{"ask_id": "b", "statement": "s",
                                                                             "parts": [{"ask_id": "c", "statement": "s"}]}]}]
    problems = question_problems(QuestionReading.model_validate(raw), DATA.describe, MAX_DEPTH)
    assert "4 levels deep" in problems[""][0]


def test_nested_asks_need_every_part_answered():
    raw = question_reading().model_dump()
    raw["asks"] = [{"ask_id": "both", "statement": "leader and gain", "parts": raw["asks"]}]
    req, reading = cagr_case("wb_gdppc", GDPPC)
    report, _ = review(QuestionReading.model_validate(raw), reading, req)
    assert report.passed and statuses(report)["asks:both"] == "TRUE"


def test_the_whole_years_scope_covers_every_year():
    assert question_reading().measures[0].scope["year"] == YEARS


def test_counting_rows_by_a_key_field_reads_no_measure():
    """A key field the question scopes, such as country, identifies rows, so reading it needs no measure."""
    req, reading = cagr_case("wb_gdppc", GDPPC)
    counted = {"node": "criterion", "node_id": "n", "statement": "two countries", "criterion": {
        "op": "count", "stated": 2,
        "compute": {"op": "count", "input": "s2", "field": "country", "where": {"year": 2024}}}}
    r = AnswerReading.model_validate({"claims": [{**reading.claims[0].model_dump(), "tree": counted},
                                                 reading.claims[1].model_dump()]})
    report, problems = review(question_reading(), r, req)
    assert problems == {} and report.passed, report.issues
