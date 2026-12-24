"""Comparisons of a value a claim states with the value the validator computes from the evidence.

A check whose test is a `Comparison` reports what it compared, so a reader sees the stated
value, the computed value and the rule beside the verdict instead of only a yes or no.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

Op = Literal["same", "set", "count", "distance", "stated"]

# The rule each op applies, as the report states it.
TOLERANCE: dict[Op, str] = {
    "same": "the same name or code, ignoring case, spaces and punctuation",
    "set": "the same set of names or codes, in any order",
    "count": "exactly equal",
    "distance": "within 5% or 25 m, whichever is larger",
    "stated": "equal to the precision the value is stated with",
}
DISTANCE_FLOOR_M = 25.0  # the benchmark's absolute tolerance for straight-line distances between map points
DISTANCE_SHARE = 0.05  # and its relative one, which absorbs projection and point placement


def norm(value: Any) -> str:
    """Lowercase letters and digits only, so "Exit B" and "EXIT_B" compare equal."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def holds(op: Op, stated: Any, computed: Any) -> bool:
    """Whether the stated value matches the computed one under `op`'s rule.

    Raises:
        ValueError: `op` is not one of `Op`.
    """
    if op == "same":
        if isinstance(computed, (list, tuple)):
            text = str(stated).strip()
            if text.startswith("["):
                try:
                    parts = json.loads(text)
                except json.JSONDecodeError:
                    parts = None
                if isinstance(parts, list) and len(parts) == len(computed):
                    return all(_same_value(left, right) for left, right in zip(parts, computed, strict=True))
            parts = text.split(";") if ";" in text else text.split(",")
            if len(parts) == len(computed):
                return all(norm(left) == norm(right) for left, right in zip(parts, computed, strict=True))
        return norm(stated) == norm(computed)
    if op == "set":
        return {norm(v) for v in stated} == {norm(v) for v in computed}
    if op == "count":
        return int(float(str(stated).replace(",", "").strip())) == int(float(computed))
    if op == "distance":
        return abs(float(stated) - float(computed)) <= max(DISTANCE_FLOOR_M, DISTANCE_SHARE * abs(float(computed)))
    if op == "stated":
        if isinstance(computed, (list, tuple)):
            text = str(stated).strip()
            parts = text.split(";") if ";" in text else text.split(",")
            if len(parts) != len(computed):
                return False
            return all(_stated_number_matches(part, value) for part, value in zip(parts, computed, strict=True))
        return _stated_number_matches(stated, computed)
    raise ValueError(f"unknown comparison {op!r}")


def _same_value(stated: Any, computed: Any) -> bool:
    """Compare JSON-vector members while retaining numeric precision semantics.

    Text values use the ordinary punctuation-insensitive identity rule. Numeric
    values use the precision present in the JSON value, and nested arrays are
    compared recursively (for example, a coordinate pair beside a distance).
    """
    if isinstance(computed, (list, tuple)):
        return (isinstance(stated, (list, tuple)) and len(stated) == len(computed)
                and all(_same_value(left, right) for left, right in zip(stated, computed, strict=True)))
    if isinstance(computed, bool):
        return isinstance(stated, bool) and stated is computed
    if isinstance(computed, (int, float)):
        if isinstance(stated, bool) or not isinstance(stated, (int, float, str)):
            return False
        try:
            return _stated_number_matches(stated, computed)
        except (TypeError, ValueError):
            return False
    if computed is None:
        return stated is None
    return norm(stated) == norm(computed)


def _stated_number_matches(stated: Any, computed: Any) -> bool:
    text = str(stated).strip()
    normalized = text.replace(",", "")
    decimals = len(normalized.split(".")[1]) if "." in normalized else 0
    stated_value, computed_value = float(normalized), float(computed)
    return abs(stated_value - computed_value) <= 0.5 * 10 ** -decimals + 1e-9 * abs(computed_value)


def show(value: Any) -> str:
    """A value as the report prints it: metres to one decimal, lists joined."""
    if isinstance(value, float):
        return f"{value:,.1f}"
    if isinstance(value, (list, tuple, set)):
        return ", ".join(map(str, value))
    return str(value)


@dataclass(frozen=True)
class Comparison:
    """The test of a check as a comparison of a stated value with one computed from the evidence.

    Attributes:
        op: The rule, see `TOLERANCE`.
        stated: The value the claim states, in the unit `compute` returns (metres for `distance`).
        compute: Maps the obtained evidence, keyed like the check's inputs, to the value to compare with.
    """

    op: Op
    stated: Any
    compute: Callable[[dict], Any]
