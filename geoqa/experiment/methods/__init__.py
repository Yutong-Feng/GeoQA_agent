"""Registry of experiment methods.

A method is a spec type plus two pure functions. `queries` says which data a spec needs,
and `estimate` turns that data into estimates. Fetching data and attaching provenance
belong to `geoqa/experiment/agent.py:ExperimentRunner`, so a method never sees the
Data Agent.
"""

import operator
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from geoqa.contracts.data import Filter, QuerySpec
from geoqa.contracts.experiment import Estimate, SpecBase

_OPS = {
    "==": operator.eq, "!=": operator.ne,
    "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
    "in": lambda s, v: s.isin(v), "not_in": lambda s, v: ~s.isin(v),
}


def matching(frame: pd.DataFrame, filters: list[Filter]) -> np.ndarray:
    """Whether each row satisfies every filter, as a boolean array. All rows match an empty list."""
    mask = np.ones(len(frame), dtype=bool)
    for f in filters:
        mask &= np.asarray(_OPS[f.op](frame[f.field], f.value), dtype=bool)
    return mask


@dataclass(frozen=True)
class Estimation:
    """What a method computes from its data, before the runner adds the spec and provenance."""

    estimates: list[Estimate]
    methodology: str
    diagnostics: dict[str, float] = field(default_factory=dict)
    ci_level: float = 0.95  # level of every `Estimate.ci` in `estimates`


@dataclass(frozen=True)
class Method:
    """One experiment method.

    Attributes:
        spec: `SpecBase` subclass whose `method` literal names the method.
        queries: Maps a spec to the queries whose results `estimate` needs, in order.
        estimate: Maps a spec and one frame per query, in the same order, to estimates.
            Pure and deterministic, and raises `ValueError` when the data cannot support
            the spec.
    """

    spec: type[SpecBase]
    queries: Callable[[SpecBase], list[QuerySpec]]
    estimate: Callable[[SpecBase, list[pd.DataFrame]], Estimation]


# Imported after the definitions above because method modules import them from this package.
from geoqa.experiment.methods import did, spatial  # noqa: E402

METHODS: tuple[Method, ...] = (did.METHOD, *spatial.METHODS)
