"""Small national-indicator tables in the layout of the World Bank and Our World in Data snapshots, with readings over them.

The question asks which of two countries adds more nominal GDP by 2030 when GDP per capita
grows 2% a year from 2024 and population follows its recent trend. Nominal GDP needs GDP per
capita in current US$, which `wb_gdppc` reports and `owid_gdppc`, at purchasing power
parity, does not.
"""

import numpy as np
import pandas as pd

from geoqa.contracts.answer import Answer
from geoqa.contracts.data import DataRef, Filter, QuerySpec
from geoqa.contracts.review import ReviewRequest
from geoqa.validation.reading import AnswerReading, QuestionReading
from tests.fakes import FakeDataAgent, _schema

COUNTRIES = ["China", "Japan"]
YEARS = list(range(2014, 2025))
POP0 = {"China": 1.37e9, "Japan": 1.27e8}
POP_GROWTH = {"China": 0.003, "Japan": -0.004}
GDPPC = {"China": 13000.0, "Japan": 32500.0}
PPP = {"China": 24000.0, "Japan": 46000.0}
GROWTH, HORIZON = 0.02, 6


def _table(field: str, values) -> pd.DataFrame:
    return pd.DataFrame([{"country": c, "year": y, field: values(c, y)} for c in COUNTRIES for y in YEARS])


POP = _table("SP.POP.TOTL", lambda c, y: round(POP0[c] * (1 + POP_GROWTH[c]) ** (y - 2014) * (1 + 0.001 * (y % 3))))
WB_GDPPC = _table("NY.GDP.PCAP.CD", lambda c, y: GDPPC[c])
OWID_GDPPC = _table("GDP per capita", lambda c, y: PPP[c])
DATA = FakeDataAgent({
    "wb_pop": (_schema("wb_pop", "World Bank: Population, total", POP, {}), POP, "wb_pop.json"),
    "wb_gdppc": (_schema("wb_gdppc", "World Bank: GDP per capita (current US$)", WB_GDPPC,
                         {"NY.GDP.PCAP.CD": "current US$"}), WB_GDPPC, "wb_gdppc.json"),
    "owid_gdppc": (_schema("owid_gdppc", "Our World in Data: GDP per capita, PPP (constant 2021 international $)",
                           OWID_GDPPC, {"GDP per capita": "international-$ in 2021 prices"}), OWID_GDPPC, "owid.csv"),
})

QUESTION = ("For China and Japan, GDP per capita grows 2% a year from 2024 and population follows its recent trend. "
            "Which country adds more nominal GDP from 2024 to 2030, and by how many trillion US$?")


def pop(c: str, y: int) -> float:
    return float(POP[(POP.country == c) & (POP.year == y)]["SP.POP.TOTL"].iloc[0])


def gain_cagr(c: str, gdppc: dict[str, float], start: int = 2014) -> float:
    """GDP gain in US$ when population extends its `start`-2024 compound annual growth rate."""
    rate = (pop(c, 2024) / pop(c, start)) ** (1 / (2024 - start)) - 1
    gdp0 = pop(c, 2024) * gdppc[c]
    return pop(c, 2024) * (1 + rate) ** HORIZON * gdppc[c] * (1 + GROWTH) ** HORIZON - gdp0


def gain_ols(c: str, gdppc: dict[str, float], years: list[int]) -> float:
    """GDP gain in US$ when population follows an OLS line over `years`, evaluated at 2030."""
    slope, intercept = np.polyfit(years, [pop(c, y) for y in years], 1)
    return (slope * 2030 + intercept) * gdppc[c] * (1 + GROWTH) ** HORIZON - pop(c, 2024) * gdppc[c]


def question_reading(fit_years: list[int] | None = None, expected_unit: str | None = None) -> QuestionReading:
    """The reading of `QUESTION`, or of a variant that fixes the years of the population trend."""
    return QuestionReading.model_validate({
        "question": {"purpose": "projection", "measure": "gain in nominal GDP from 2024 to 2030",
                     "controls": COUNTRIES, "time": "2030",
                     "conditions": [{"statement": "GDP per capita grows 2% a year", "status": "projected"}]},
        "asks": [{"ask_id": "leader", "statement": "the country that adds more nominal GDP"},
                 {"ask_id": "gain", "statement": "its gain", "expected_unit": expected_unit}],
        "measures": [
            {"measure_id": "population", "statement": "population",
             "sources": [{"dataset": "wb_pop", "field": "SP.POP.TOTL"}],
             "scope": {"country": COUNTRIES, "year": fit_years or YEARS}, "reason": "nominal GDP is population times GDP per capita"},
            {"measure_id": "gdppc", "statement": "GDP per capita in current US$",
             "sources": [{"dataset": "wb_gdppc", "field": "NY.GDP.PCAP.CD"}],
             "scope": {"country": COUNTRIES, "year": [2024]},
             "reason": "nominal GDP needs current US$, so PPP series do not report it"},
        ],
    })


def steps(gdppc_dataset: str = "wb_gdppc", pop_years: list[int] = YEARS) -> dict[str, DataRef]:
    """The answer's query steps: population over `pop_years` and GDP per capita in 2024."""
    pop_q = DATA.query(QuerySpec(dataset="wb_pop", filters=[Filter(field="country", op="in", value=COUNTRIES),
                                                            Filter(field="year", op="in", value=pop_years)]))
    gdp_q = DATA.query(QuerySpec(dataset=gdppc_dataset, filters=[Filter(field="year", op="==", value=2024)]))
    return {"s1": pop_q.ref, "s2": gdp_q.ref}


def request(evidence: dict[str, DataRef], leader: str, gain: float, *, cite_gain=("s1", "s2")) -> ReviewRequest:
    answer = Answer(text=f"{leader} adds more, about US${gain}T.", claims=[
        {"claim_id": "c1", "statement": f"{leader} adds more nominal GDP by 2030.", "evidence": ["s1", "s2"]},
        {"claim_id": "c2", "statement": f"{leader}'s gain is about US${gain} trillion.", "evidence": list(cite_gain)},
    ])
    return ReviewRequest(question=QUESTION, answer=answer, evidence=evidence)


def cell(input_: str, field: str, **where) -> dict:
    return {"op": "cell", "input": input_, "field": field, "where": where}


def const(v) -> dict:
    return {"op": "const", "value": v}


def gdppc_field(dataset: str) -> str:
    return {"wb_gdppc": "NY.GDP.PCAP.CD", "owid_gdppc": "GDP per capita"}[dataset]


def gain_expr_cagr(c: str, dataset: str = "wb_gdppc", start: int = 2014) -> dict:
    """The gain as `gain_cagr` computes it, written in the criteria language, in US$."""
    p24, p0 = cell("s1", "SP.POP.TOTL", country=c, year=2024), cell("s1", "SP.POP.TOTL", country=c, year=start)
    g = cell("s2", gdppc_field(dataset), country=c, year=2024)
    factor = {"op": "pow", "args": [{"op": "div", "args": [p24, p0]}, const(HORIZON / (2024 - start))]}
    grown = {"op": "mul", "args": [p24, factor, g, {"op": "pow", "args": [const(1 + GROWTH), const(HORIZON)]}]}
    return {"op": "sub", "args": [grown, {"op": "mul", "args": [p24, g]}]}


def gain_expr_ols(c: str, years: list[int], dataset: str = "wb_gdppc") -> dict:
    fit = {"op": "linfit_at", "input": "s1", "x": "year", "y": "SP.POP.TOTL",
           "where": {"country": c, "year": years}, "at": 2030}
    g = cell("s2", gdppc_field(dataset), country=c, year=2024)
    grown = {"op": "mul", "args": [fit, g, {"op": "pow", "args": [const(1 + GROWTH), const(HORIZON)]}]}
    return {"op": "sub", "args": [grown, {"op": "mul", "args": [cell("s1", "SP.POP.TOTL", country=c, year=2024), g]}]}


def answer_reading(leader: str, gain: float, gains: dict[str, dict], stated_unit: str | None = None) -> AnswerReading:
    """The reading of `request(...)`: c1 is an argmax over the gains, c2 the leader's gain in trillions."""
    return AnswerReading.model_validate({"claims": [
        {"claim_id": "c1", "answers": ["leader"],
         "tree": {"node": "criterion", "node_id": "leader", "statement": "the leader",
                  "criterion": {"op": "same", "stated": leader, "compute": {"op": "argmax", "items": gains}}}},
        {"claim_id": "c2", "answers": ["gain"], "stated_unit": stated_unit,
         "tree": {"node": "criterion", "node_id": "gain", "statement": "the leader's gain",
                  "criterion": {"op": "stated", "stated": gain,
                                "compute": {"op": "div", "args": [gains[leader], const(1e12)]}}}},
    ]})
