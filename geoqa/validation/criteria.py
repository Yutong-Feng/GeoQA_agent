"""Atomic criteria: a yes-or-no test whose basis is a value computed from evidence in a closed expression language.

A model writes the expression as JSON, so it can only combine the operations below and can
never run code of its own. Every value an expression reads comes from a slice of a query
step's rows, which `slices` lists, or from the estimates of an experiment, which
`experiment_reads` lists, so the scope of what a criterion consumed can be checked apart
from its arithmetic.
"""

import math
from typing import Annotated, Any, Literal, Union

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from geoqa.contracts.base import Contract
from geoqa.validation.agent import Evidence, Uncheckable, Unavailable

Scalar = str | int | float | bool
Where = dict[str, Scalar | list[Scalar]]  # field -> one value, or a list of values any of which matches
StatedOp = Literal["same", "set", "count", "distance", "stated"]  # the comparisons a model may choose, see compare.py


class Const(Contract):
    """A literal, such as a growth rate the question posits."""

    op: Literal["const"]
    value: Scalar


class Cell(Contract):
    """The value of `field` in the one row of a cited step that `where` selects."""

    op: Literal["cell"]
    input: str
    field: str
    where: Where = {}


class Reduce(Contract):
    """`field` of the rows `where` selects, summed, averaged or counted."""

    op: Literal["sum", "mean", "count"]
    input: str
    field: str
    where: Where = {}


class LinFit(Contract):
    """Ordinary least squares line of `y` on `x` over the rows `where` selects, evaluated at `x = at`."""

    op: Literal["linfit_at"]
    input: str
    x: str
    y: str
    where: Where = {}
    at: float


class EstimateRead(Contract):
    """One estimate of an experiment, by its position in the method's ranking (from 0) or by its name.

    `part` chooses the estimate's name, such as the label of the nearest feature, or its value,
    such as that feature's distance. A name lookup gives the value.
    """

    op: Literal["estimate"]
    input: str
    index: int | None = Field(None, ge=0)
    name: str | None = None
    part: Literal["name", "value"] = "value"

    @model_validator(mode="after")
    def _one_key(self) -> "EstimateRead":
        if (self.index is None) == (self.name is None):
            raise ValueError("an estimate is read by exactly one of index and name")
        if self.name is not None and self.part == "name":
            raise ValueError("reading the name of an estimate looked up by name gives the name back; read its value")
        return self


class EstimateCount(Contract):
    """How many estimates an experiment reports, such as the features within a radius."""

    op: Literal["estimate_count"]
    input: str


class Arith(Contract):
    """Arithmetic on numbers. `add`, `mul`, `min` and `max` take two or more arguments, the rest exactly two."""

    op: Literal["add", "sub", "mul", "div", "pow", "min", "max"]
    args: list["Expr"]

    @model_validator(mode="after")
    def _arity(self) -> "Arith":
        binary = self.op in ("sub", "div", "pow")
        if (binary and len(self.args) != 2) or len(self.args) < 2:
            raise ValueError(f"{self.op} takes {'exactly' if binary else 'at least'} 2 arguments, got {len(self.args)}")
        return self


class Abs(Contract):
    op: Literal["abs"]
    arg: "Expr"


class Order(Contract):
    """Whether the first argument is greater than, at least, less than or at most the second."""

    op: Literal["gt", "ge", "lt", "le"]
    args: list["Expr"] = Field(min_length=2, max_length=2)


class Pick(Contract):
    """The label whose expression is largest (`argmax`) or smallest (`argmin`), ties going to the first label."""

    op: Literal["argmax", "argmin"]
    items: dict[str, "Expr"] = Field(min_length=1)


class LabelsWhere(Contract):
    """The sorted labels whose condition holds, such as the countries that need to speed up."""

    op: Literal["labels_where"]
    items: dict[str, "Expr"] = Field(min_length=1)


class CountTrue(Contract):
    """How many of the conditions hold."""

    op: Literal["count_true"]
    args: list["Expr"] = Field(min_length=1)


Expr = Annotated[Union[Const, Cell, Reduce, LinFit, EstimateRead, EstimateCount, Arith, Abs, Order, Pick,
                       LabelsWhere, CountTrue], Field(discriminator="op")]
for _model in (Arith, Abs, Order, Pick, LabelsWhere, CountTrue):
    _model.model_rebuild()


class Criterion(Contract):
    """An atomic criterion: does the value `compute` gives agree with `stated` under the rule `op`."""

    op: StatedOp
    stated: Scalar | list[Scalar]
    compute: Expr

    @model_validator(mode="after")
    def _stated_fits_op(self) -> "Criterion":
        if (self.op == "set") != isinstance(self.stated, list):
            raise ValueError(f"op {self.op!r} needs {'a list' if self.op == 'set' else 'one value'} as stated")
        if self.op in ("count", "distance", "stated") and (isinstance(self.stated, (str, bool))):
            raise ValueError(f"op {self.op!r} needs a number as stated, got {self.stated!r}")
        return self


def children(expr: Expr) -> list[Expr]:
    """The sub-expressions of `expr`."""
    if isinstance(expr, (Arith, Order, CountTrue)):
        return list(expr.args)
    if isinstance(expr, Abs):
        return [expr.arg]
    if isinstance(expr, (Pick, LabelsWhere)):
        return list(expr.items.values())
    return []


def walk(expr: Expr) -> list[Expr]:
    """`expr` and every expression below it, parents first."""
    return [expr, *(e for c in children(expr) for e in walk(c))]


Slice = Cell | Reduce | LinFit


def slices(expr: Expr) -> list[Slice]:
    """Every read of cited rows in `expr`."""
    return [e for e in walk(expr) if isinstance(e, (Cell, Reduce, LinFit))]


def experiment_reads(expr: Expr) -> list[str]:
    """The inputs whose estimates `expr` reads, in order of first read."""
    return list(dict.fromkeys(e.input for e in walk(expr) if isinstance(e, (EstimateRead, EstimateCount))))


def measured(s: Slice) -> list[str]:
    """The fields a read takes values of, as opposed to the fields it selects rows by."""
    return [s.y] if isinstance(s, LinFit) else [s.field]


def selected(s: Slice) -> list[str]:
    """The fields a read selects rows by."""
    return [*s.where, s.x] if isinstance(s, LinFit) else list(s.where)


def is_arithmetic(expr: Expr) -> bool:
    """Whether `expr` derives a value rather than reading one recorded value as it stands."""
    return not isinstance(expr, (Cell, Const, EstimateRead, EstimateCount))


def rows(frame: pd.DataFrame, where: Where, input_name: str) -> pd.DataFrame:
    """The rows of `frame` that `where` selects.

    Raises:
        Unavailable: `where` names a field the step did not return.
    """
    missing = sorted(set(where) - set(frame.columns))
    if missing:
        raise Unavailable(f"step {input_name} returned no field {missing}")
    mask = pd.Series(True, index=frame.index)
    for name, value in where.items():
        mask &= frame[name].isin(value) if isinstance(value, list) else frame[name] == value
    return frame.loc[mask]


def _column(frame: pd.DataFrame, name: str, input_name: str) -> pd.Series:
    if name not in frame.columns:
        raise Unavailable(f"step {input_name} returned no field {name!r}")
    return frame[name]


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise Uncheckable(f"{what} is {value!r}, not a number")
    if not math.isfinite(float(value)):
        raise Unavailable(f"{what} is missing ({value})")
    return float(value)


def evaluate(expr: Expr, evidence: dict[str, Evidence]) -> Any:
    """The value of `expr` on the evidence, keyed by cited step id.

    Raises:
        Unavailable: The evidence lacks a row, field or value that `expr` reads.
        Uncheckable: The arithmetic has no value, such as a division by zero.
    """
    def frame(name: str) -> pd.DataFrame:
        if name not in evidence:
            raise Unavailable(f"step {name} is not among the evidence of this check")
        e = evidence[name]
        if not hasattr(e, "frame"):
            raise Uncheckable(f"{name} is an experiment, whose estimates `estimate` reads")
        return e.frame

    def estimates(name: str) -> list:
        if name not in evidence:
            raise Unavailable(f"{name} is not among the evidence of this check")
        e = evidence[name]
        if not hasattr(e, "estimates"):
            raise Uncheckable(f"{name} is a query, whose rows `cell` and the reductions read")
        return e.estimates

    def number(e: Expr) -> float:
        return _number(ev(e), f"the value of {e.op}")

    def ev(e: Expr) -> Any:
        if isinstance(e, Const):
            return e.value
        if isinstance(e, Cell):
            hit = rows(frame(e.input), e.where, e.input)
            if len(hit) != 1:
                raise Unavailable(f"step {e.input} has {len(hit)} rows where {e.where}, expected exactly one")
            value = _column(hit, e.field, e.input).iloc[0]
            if isinstance(value, (str, bool, np.bool_)):
                return value.item() if isinstance(value, np.bool_) else value
            return _number(value, f"{e.field} where {e.where} in step {e.input}")
        if isinstance(e, Reduce):
            values = _column(rows(frame(e.input), e.where, e.input), e.field, e.input)
            if e.op == "count":
                return int(values.notna().sum())
            if values.isna().any() or values.empty:
                raise Unavailable(f"step {e.input} has {values.isna().sum()} missing of {len(values)} "
                                  f"values of {e.field} where {e.where}")
            return float(values.sum() if e.op == "sum" else values.mean())
        if isinstance(e, LinFit):
            hit = rows(frame(e.input), e.where, e.input)
            x = _column(hit, e.x, e.input).astype(float).to_numpy()
            y = _column(hit, e.y, e.input).astype(float).to_numpy()
            if np.isnan(y).any() or len(np.unique(x)) < 2:
                raise Unavailable(f"step {e.input} has {len(np.unique(x))} distinct {e.x} values and "
                                  f"{int(np.isnan(y).sum())} missing {e.y} values where {e.where}, too few for a line")
            slope, intercept = np.polyfit(x, y, 1)
            return float(slope * e.at + intercept)
        if isinstance(e, EstimateCount):
            return len(estimates(e.input))
        if isinstance(e, EstimateRead):
            found = estimates(e.input)
            if e.index is not None:
                if e.index >= len(found):
                    raise Unavailable(f"{e.input} reports {len(found)} estimates, so it has none at index {e.index}")
                hit = found[e.index]
                return hit.name if e.part == "name" else hit.value
            named = [x for x in found if x.name == e.name]
            if len(named) != 1:
                raise Unavailable(f"{e.input} reports {len(named)} estimates named {e.name!r}, expected exactly one")
            return named[0].value
        if isinstance(e, Arith):
            xs = [number(a) for a in e.args]
            if e.op == "add":
                return math.fsum(xs)
            if e.op == "mul":
                return math.prod(xs)
            if e.op == "min":
                return min(xs)
            if e.op == "max":
                return max(xs)
            a, b = xs
            if e.op == "sub":
                return a - b
            if e.op == "div":
                if b == 0:
                    raise Uncheckable("division by zero")
                return a / b
            try:
                return math.pow(a, b)
            except (ValueError, OverflowError) as err:  # math.pow signals a domain or range error, never a complex result
                raise Uncheckable(f"{a} to the power {b} has no real value ({err})") from err
        if isinstance(e, Abs):
            return abs(number(e.arg))
        if isinstance(e, Order):
            a, b = (number(x) for x in e.args)
            return {"gt": a > b, "ge": a >= b, "lt": a < b, "le": a <= b}[e.op]
        if isinstance(e, Pick):
            values = {label: number(x) for label, x in e.items.items()}
            pick = max if e.op == "argmax" else min
            return pick(values, key=values.__getitem__)
        if isinstance(e, LabelsWhere):
            return sorted(label for label, x in e.items.items() if _truth(ev(x), label))
        if isinstance(e, CountTrue):
            return sum(_truth(ev(x), "a condition") for x in e.args)
        raise TypeError(f"unhandled expression {type(e).__name__}")  # every member of Expr is handled above

    return ev(expr)


def _truth(value: Any, what: str) -> bool:
    if not isinstance(value, bool):
        raise Uncheckable(f"{what} is {value!r}, not a condition")
    return value


def formula(expr: Expr) -> str:
    """`expr` as compact canonical JSON, which identifies a criterion in check keys and reports."""
    return expr.model_dump_json(exclude_defaults=True) if isinstance(expr, Contract) else str(expr)
