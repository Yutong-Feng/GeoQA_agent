"""The expression language of atomic criteria, each operation compared with a naive computation."""

import math

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from geoqa.validation.agent import Uncheckable, Unavailable
from geoqa.validation.criteria import Criterion, evaluate, formula, is_arithmetic, slices
from geoqa.validation.compare import holds


class Step:
    """Stands in for a replayed query result, of which criteria read only the frame."""

    def __init__(self, frame: pd.DataFrame):
        self.frame = frame


YEARS = list(range(2014, 2025))
RNG = np.random.default_rng(0)
FRAME = pd.DataFrame([{"country": c, "year": y, "pop": float(RNG.uniform(1e6, 1e9))}
                      for c in ("China", "Japan") for y in YEARS])
FRAME.loc[(FRAME.country == "Japan") & (FRAME.year == 2014), "pop"] = np.nan
EVIDENCE = {"s1": Step(FRAME)}


def value(compute: dict):
    return evaluate(Criterion(op="stated", stated=0, compute=compute).compute, EVIDENCE)


def cell(country, year, input_="s1"):
    return {"op": "cell", "input": input_, "field": "pop", "where": {"country": country, "year": year}}


def naive(country, year):
    return next(r["pop"] for _, r in FRAME.iterrows() if r["country"] == country and r["year"] == year)


def test_cell_reads_the_one_selected_row():
    assert value(cell("China", 2020)) == naive("China", 2020)


@pytest.mark.parametrize("where, reason", [
    ({"country": "China"}, "11 rows"),
    ({"country": "India", "year": 2020}, "0 rows"),
    ({"country": "China", "month": 3}, "no field"),
])
def test_cell_needs_exactly_one_row(where, reason):
    with pytest.raises(Unavailable, match=reason):
        value({"op": "cell", "input": "s1", "field": "pop", "where": where})


def test_missing_values_and_inputs_are_unavailable():
    with pytest.raises(Unavailable, match="missing"):
        value(cell("Japan", 2014))
    with pytest.raises(Unavailable, match="not among the evidence"):
        value(cell("China", 2020, input_="s2"))


@pytest.mark.parametrize("op", ["sum", "mean", "count"])
def test_reductions_match_a_loop(op):
    years = [2016, 2017, 2018]
    got = value({"op": op, "input": "s1", "field": "pop", "where": {"country": "China", "year": years}})
    picked = [naive("China", y) for y in years]
    assert got == pytest.approx({"sum": sum(picked), "mean": sum(picked) / 3, "count": 3}[op])


def test_a_reduction_over_a_missing_value_is_unavailable():
    with pytest.raises(Unavailable, match="1 missing"):
        value({"op": "mean", "input": "s1", "field": "pop", "where": {"country": "Japan"}})


def test_linear_fit_matches_the_closed_form():
    years = list(range(2018, 2023))
    got = value({"op": "linfit_at", "input": "s1", "x": "year", "y": "pop",
                 "where": {"country": "China", "year": years}, "at": 2017})
    x = np.array(years, float)
    y = np.array([naive("China", t) for t in years])
    slope = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
    assert got == pytest.approx(y.mean() + slope * (2017 - x.mean()))


def test_a_fit_needs_two_years():
    with pytest.raises(Unavailable, match="too few"):
        value({"op": "linfit_at", "input": "s1", "x": "year", "y": "pop",
               "where": {"country": "China", "year": [2018]}, "at": 2017})


def test_compound_growth_written_in_arithmetic():
    cagr = {"op": "sub", "args": [
        {"op": "pow", "args": [{"op": "div", "args": [cell("China", 2024), cell("China", 2014)]},
                               {"op": "const", "value": 0.1}]},
        {"op": "const", "value": 1}]}
    assert value(cagr) == pytest.approx((naive("China", 2024) / naive("China", 2014)) ** 0.1 - 1)


@pytest.mark.parametrize("op, args, expected", [
    ("add", [1, 2, 3], 6), ("mul", [2, 3, 4], 24), ("min", [3, 1, 2], 1), ("max", [3, 1, 2], 3),
    ("sub", [5, 2], 3), ("div", [6, 4], 1.5), ("pow", [2, 10], 1024),
])
def test_arithmetic(op, args, expected):
    assert value({"op": op, "args": [{"op": "const", "value": a} for a in args]}) == expected


@pytest.mark.parametrize("op, args", [("sub", [1, 2, 3]), ("div", [1]), ("add", [1]), ("pow", [1, 2, 3])])
def test_arity_is_checked_when_parsed(op, args):
    with pytest.raises(ValidationError, match="arguments"):
        value({"op": op, "args": [{"op": "const", "value": a} for a in args]})


@pytest.mark.parametrize("compute, reason", [
    ({"op": "div", "args": [{"op": "const", "value": 1}, {"op": "const", "value": 0}]}, "division by zero"),
    ({"op": "pow", "args": [{"op": "const", "value": -8}, {"op": "const", "value": 0.5}]}, "no real value"),
    ({"op": "add", "args": [{"op": "const", "value": "China"}, {"op": "const", "value": 1}]}, "not a number"),
    ({"op": "count_true", "args": [{"op": "const", "value": 1}]}, "not a condition"),
])
def test_arithmetic_without_a_value_is_uncheckable(compute, reason):
    with pytest.raises(Uncheckable, match=reason):
        value(compute)


def test_order_pick_and_labels():
    growth = {c: {"op": "div", "args": [cell(c, 2024), cell(c, 2015)]} for c in ("China", "Japan")}
    naive_growth = {c: naive(c, 2024) / naive(c, 2015) for c in ("China", "Japan")}
    assert value({"op": "argmax", "items": growth}) == max(naive_growth, key=naive_growth.get)
    assert value({"op": "argmin", "items": growth}) == min(naive_growth, key=naive_growth.get)
    above = {c: {"op": "gt", "args": [g, {"op": "const", "value": 1}]} for c, g in growth.items()}
    assert value({"op": "labels_where", "items": above}) == sorted(c for c, g in naive_growth.items() if g > 1)
    assert value({"op": "count_true", "args": list(above.values())}) == sum(g > 1 for g in naive_growth.values())


def test_unknown_operations_and_fields_are_rejected():
    with pytest.raises(ValidationError):
        value({"op": "python", "code": "__import__('os')"})
    with pytest.raises(ValidationError):
        value({"op": "cell", "input": "s1", "field": "pop", "where": {}, "sql": "drop"})


@pytest.mark.parametrize("op, stated", [("set", "China"), ("same", ["China"]), ("count", "3"), ("stated", True)])
def test_stated_must_fit_the_comparison(op, stated):
    with pytest.raises(ValidationError):
        Criterion(op=op, stated=stated, compute={"op": "const", "value": 1})


def test_slices_formula_and_arithmetic():
    c = Criterion(op="stated", stated=1.0, compute={"op": "div", "args": [cell("China", 2024), cell("Japan", 2024)]})
    assert [s.where["country"] for s in slices(c.compute)] == ["China", "Japan"]
    assert is_arithmetic(c.compute) and not is_arithmetic(c.compute.args[0])
    assert formula(c.compute) == formula(Criterion.model_validate_json(c.model_dump_json()).compute)


@pytest.mark.parametrize("stated, computed, expected", [
    (["a", "b"], ["A"], True),
    (["a", "b"], ["a", "c"], False),
    (["a"], [], False),  # an empty read holds nothing
])
def test_subset(stated, computed, expected):
    assert holds("subset", stated, computed) is expected


def test_stated_precision_on_a_recomputed_total():
    total = value({"op": "div", "args": [cell("China", 2024), {"op": "const", "value": 1e6}]})
    assert holds("stated", round(total, 2), total)
    assert not holds("stated", round(total, 2) + 0.02, total)
    assert math.isclose(total, naive("China", 2024) / 1e6)
