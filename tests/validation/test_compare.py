"""Checks whose test is a comparison: the rules, and what the report shows and reuses."""

import pytest

from geoqa.contracts.data import QuerySpec
from geoqa.validation.agent import Check
from geoqa.validation.compare import Comparison, holds
from tests.validation.test_evidence import HELD, _review

ROWS = lambda e: len(e["x"].frame)  # noqa: E731  the fixture query returns one row


@pytest.mark.parametrize("op, stated, computed, expected", [
    ("same", "Exit B", "EXIT_B", True),
    ("same", "Exit B", "Exit C", False),
    ("same", '["103.8435094, 1.2838806", 796.3]', ["103.8435094, 1.2838806", 796.34], True),
    ("same", '["103.8435094, 1.2838806", 796.3]', ["103.8435094, 1.2838806", 812.0], False),
    ("same", '["Exit A", [103.8435, 1.2839]]', ["EXIT_A", [103.84351, 1.28389]], True),
    ("set", ["10141", "10149"], ["10149", "10141"], True),
    ("set", ["10141"], ["10141", "10149"], False),
    ("count", 19, 19.0, True),
    ("count", 18, 19, False),
    ("distance", 450, 436.0, True),    # within the 25 m floor
    ("distance", 1045, 1000.0, True),  # within 5% of 1,000 m
    ("distance", 1060, 1000.0, False),
    ("distance", 470, 436.0, False),
    ("stated", 72.4, 72.44, True),     # equal to one decimal
    ("stated", 72, 72.6, False),
])
def test_each_rule(op, stated, computed, expected):
    assert holds(op, stated, computed) is expected


def test_a_check_needs_exactly_one_test():
    with pytest.raises(ValueError):
        Check("c1", "knowledge", "target", "data", "d", {}, None)
    with pytest.raises(ValueError):
        Check("c1", "knowledge", "target", "data", "d", {}, lambda e: True, comparison=Comparison("count", 1, ROWS))


def _compared(stated):
    return Check("c1", "knowledge", "target", "data", "the count differs", {"x": HELD}, None, check_id="k1",
                 comparison=Comparison("count", stated, ROWS))


def test_the_report_shows_what_was_compared():
    report = _review([_compared(2)])
    node = next(n for n in report.graph if n.node_id == "k1")
    assert not report.passed and node.status == "FALSE"
    assert (node.predicate.op, node.predicate.stated, node.predicate.computed) == ("count", "2", "1")
    assert node.observed == "1"


def test_a_new_stated_value_is_checked_again_and_an_unchanged_one_reused():
    first = _review([_compared(1)])
    same = _review([_compared(1)], history=[first])
    changed = _review([_compared(2)], history=[first])
    k = lambda r: next(n for n in r.graph if n.node_id == "k1")  # noqa: E731
    assert k(same).reused and k(same).predicate.computed == "1"
    assert not k(changed).reused and k(changed).status == "FALSE"


def test_an_unreached_comparison_still_shows_its_stated_value():
    missing = QuerySpec(dataset="nowhere")
    check = Check("c1", "knowledge", "target", "data", "d", {"x": missing}, None, check_id="k1",
                  comparison=Comparison("count", 3, ROWS))
    node = next(n for n in _review([check]).graph if n.node_id == "k1")
    assert node.status == "UNKNOWN" and node.predicate.stated == "3" and node.predicate.computed is None
