"""Difference in differences with one treatment date, estimated by two-way fixed effects OLS.

For unit i and period t the model is

    y_it = a_i + l_t + att * D_i * P_t + g' x_it + e_it

where D_i marks treated units, P_t marks periods in the post window and x_it holds the
covariates. Standard errors are clustered by unit. Every treated unit starts treatment
when `post` starts, so staggered adoption is out of scope.
"""

import operator
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pydantic import Field, model_validator
from statsmodels.regression.linear_model import RegressionResultsWrapper

from geoqa.contracts.data import Filter, QuerySpec, TimeWindow
from geoqa.contracts.experiment import Estimate, SpecBase
from geoqa.experiment.methods import Estimation, Method

CI_LEVEL = 0.95

_OPS = {
    "==": operator.eq, "!=": operator.ne,
    "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
    "in": lambda s, v: s.isin(v), "not_in": lambda s, v: ~s.isin(v),
}


class DidSpec(SpecBase):
    """Difference in differences on one panel dataset with a single treatment date.

    Units matching every `treated` filter are treated and all other units are controls.
    Each filter tests a field of the same dataset and must hold on all or none of a unit's
    rows. Treatment starts when `post` starts for every treated unit. The pre and post
    windows reach the Data Agent as a time window on the dataset's time field, so
    `time_field` must name that field. `outcome` and `covariates` are numeric fields.
    """

    method: Literal["did"] = "did"
    dataset: str
    outcome: str
    unit_field: str
    time_field: str
    treated: list[Filter] = Field(min_length=1)
    pre: TimeWindow
    post: TimeWindow
    covariates: list[str] = []

    @model_validator(mode="after")
    def _consistent(self) -> "DidSpec":
        if (self.pre.start.tzinfo is None) != (self.post.start.tzinfo is None):
            raise ValueError("pre and post must both carry a timezone or both omit it")
        if self.pre.end > self.post.start:
            raise ValueError("pre must end no later than post starts")
        roles = [self.outcome, self.unit_field, self.time_field, *self.covariates]
        if len(set(roles)) != len(roles):
            raise ValueError("outcome, unit_field, time_field and covariates must be distinct fields")
        return self


def queries(spec: DidSpec) -> list[QuerySpec]:
    """Asks for the panel fields from the start of `pre` to the end of `post`."""
    window = TimeWindow(start=spec.pre.start, end=spec.post.end)
    return [QuerySpec(dataset=spec.dataset, fields=_fields(spec), time_window=window)]


def estimate(spec: DidSpec, frames: list[pd.DataFrame]) -> Estimation:
    """Estimates the ATT and tests the pre period for a differential linear trend.

    Rows outside both windows or with a missing value in the model fields are dropped.

    Args:
        spec: The experiment.
        frames: One panel frame with at least the fields `queries` asks for, one row per
            unit and period.

    Returns:
        An `att` estimate with its clustered std error, CI and p-value. Diagnostics hold
        the sample counts and, with two or more pre periods, `pretrend_slope` in outcome
        units per period and its p-value `pretrend_p_value`.

    Raises:
        ValueError: A field is missing, a treated filter holds on only part of a unit's
            rows, or the treated or control group lacks pre or post rows.
    """
    (frame,) = frames
    missing = sorted(set(_fields(spec)) - set(frame.columns))
    if missing:
        raise ValueError(f"panel lacks fields {missing}")

    model_fields = [spec.unit_field, spec.time_field, spec.outcome, *spec.covariates]
    t = frame[spec.time_field]
    try:
        is_post = (t >= spec.post.start) & (t < spec.post.end)
        is_pre = (t >= spec.pre.start) & (t < spec.pre.end)
        hit = np.logical_and.reduce([_OPS[f.op](frame[f.field], f.value) for f in spec.treated])
    except TypeError as e:  # a spec value of another type than its field is a bad request
        raise ValueError(f"a window or treated filter does not match its field's type: {e}") from e
    rows = (is_pre | is_post) & frame[model_fields].notna().all(axis=1)
    treated = pd.Series(hit, index=frame.index)[rows]
    is_post = is_post[rows]
    panel = frame.loc[rows, model_fields]
    unit = panel[spec.unit_field]

    split = treated.groupby(unit).nunique() > 1
    if split.any():
        raise ValueError(f"treated filters hold on only part of the rows of units {split.index[split].tolist()[:5]}")
    cells = pd.crosstab(treated, is_post)  # rows per (treated, post) pair
    if cells.shape != (2, 2) or (cells.to_numpy() == 0).any():
        raise ValueError("treated and control units both need rows in the pre and post windows")

    fit = _twfe(panel, spec, (treated & is_post).astype(float))
    low, high = fit.conf_int(alpha=1 - CI_LEVEL)[0]
    att = Estimate(name="att", value=float(fit.params[0]), std_err=float(fit.bse[0]),
                   ci=(float(low), float(high)), p_value=float(fit.pvalues[0]))

    diagnostics = {
        "n_obs": len(panel), "n_units": unit.nunique(), "n_treated_units": unit[treated].nunique(),
        "n_pre_periods": panel[spec.time_field][~is_post].nunique(),
        "n_post_periods": panel[spec.time_field][is_post].nunique(),
    }
    if diagnostics["n_pre_periods"] >= 2:
        pre = panel[~is_post]
        period = pre[spec.time_field].rank(method="dense") - 1  # 0 for the first pre period
        trend = _twfe(pre, spec, treated[~is_post] * period)
        diagnostics |= {"pretrend_slope": float(trend.params[0]), "pretrend_p_value": float(trend.pvalues[0])}
    return Estimation(estimates=[att], methodology=_methodology(spec, diagnostics),
                      diagnostics={k: float(v) for k, v in diagnostics.items()}, ci_level=CI_LEVEL)


def _fields(spec: DidSpec) -> list[str]:
    # dict.fromkeys drops repeats in order, since a treated filter may test the unit field.
    names = [spec.unit_field, spec.time_field, spec.outcome, *spec.covariates, *(f.field for f in spec.treated)]
    return list(dict.fromkeys(names))


def _twfe(panel: pd.DataFrame, spec: DidSpec, x: pd.Series) -> RegressionResultsWrapper:
    """OLS of the outcome on `x`, the covariates and unit and period fixed effects.

    Unit effects are absorbed by demeaning within each unit, which by the Frisch-Waugh-Lovell
    theorem gives the same coefficients as unit dummies, also on unbalanced panels. Period
    effects enter as dummies. Standard errors are clustered by unit, and inference uses a
    t distribution with (units - 1) degrees of freedom. Coefficient 0 belongs to `x`.
    """
    # shortcut: dense period dummies need rows * periods floats; absorb periods by alternating projections for thousands of periods
    periods = pd.get_dummies(panel[spec.time_field], drop_first=True, dtype=float)
    # (rows, 2 + covariates + periods - 1): outcome, x, covariates, period dummies
    data = pd.DataFrame(np.column_stack([panel[spec.outcome], x, panel[spec.covariates], periods]),
                        index=panel.index, dtype=float)
    unit = panel[spec.unit_field]
    # Demeaning keeps the absorbed unit effects out of the small-sample correction, which is right
    # because they are nested in the clusters, while unit dummies would inflate the std errors.
    within = (data - data.groupby(unit).transform("mean")).to_numpy()
    return sm.OLS(within[:, 0], within[:, 1:]).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(unit)[0]}, use_t=True)


def _methodology(spec: DidSpec, d: dict[str, float]) -> str:
    alpha = 1 - CI_LEVEL
    rule = " and ".join(f"`{f.field}` {f.op} {f.value!r}" for f in spec.treated)
    controls = f", the covariates {', '.join(f'`{c}`' for c in spec.covariates)}" if spec.covariates else ""
    text = (
        f"Difference in differences on dataset `{spec.dataset}`. The outcome `{spec.outcome}` is regressed by OLS "
        f"on a treated-and-after indicator{controls}, and fixed effects for each `{spec.unit_field}` and each "
        f"`{spec.time_field}` period. Treated units are those where {rule}, and all other units are controls. "
        f"The sample has {d['n_obs']} rows from {d['n_units']} units, {d['n_treated_units']} of them treated, over "
        f"{d['n_pre_periods']} pre periods in [{spec.pre.start.isoformat()}, {spec.pre.end.isoformat()}) and "
        f"{d['n_post_periods']} post periods in [{spec.post.start.isoformat()}, {spec.post.end.isoformat()}), after "
        f"dropping rows with missing values. The ATT is the coefficient on the indicator. Standard errors are "
        f"clustered by `{spec.unit_field}`, and the {CI_LEVEL:.0%} CI and p-value use a t distribution with "
        f"{d['n_units'] - 1} degrees of freedom. The estimate assumes that treated and control outcomes would have "
        f"followed parallel trends without treatment, and that every treated unit was treated from "
        f"{spec.post.start.isoformat()} on. "
    )
    if "pretrend_p_value" not in d:
        return text + "With a single pre period, parallel pre-trends cannot be tested."
    verdict = "rejected, so the ATT is likely biased" if d["pretrend_p_value"] < alpha else "not rejected"
    return text + (
        f"The same regression on the pre period with a treated-times-period-index term in place of the indicator "
        f"gives a differential trend of {d['pretrend_slope']:.4g} per period (p = {d['pretrend_p_value']:.3g}), "
        f"so parallel pre-trends are {verdict} at the {alpha:.0%} level."
    )


METHOD = Method(spec=DidSpec, queries=queries, estimate=estimate)
