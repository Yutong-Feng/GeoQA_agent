"""Difference in differences on seeded synthetic panels whose effect and trends are known."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from pydantic import ValidationError

from geoqa.contracts.data import DatasetSchema, FieldInfo, QuerySpec
from geoqa.experiment.agent import ExperimentRunner
from geoqa.experiment.methods import did
from tests.fakes import FakeDataAgent

TRUE_ATT = 2.0
N_PRE, N_POST = 6, 4


def _panel(seed: int, *, n_units: int = 40, pre_slope: float = 0.0) -> pd.DataFrame:
    """Monthly panel from 2023-01, treatment from 2023-07, half the units treated.

    y_it = a_i + l_t + pre_slope * D_i * t + TRUE_ATT * D_i * P_t + 0.5 * rain_it + e_it, with
    a_i ~ N(0, 2), l_t ~ N(0, 1), rain_it ~ N(0, 1), e_it ~ N(0, 1) and t the month index.
    """
    rng = np.random.default_rng(seed)
    n_t = N_PRE + N_POST
    treated = (np.arange(n_units) < n_units // 2)[:, None]  # (units, 1)
    month = np.arange(n_t)[None, :]  # (1, periods)
    rain = rng.normal(0, 1, (n_units, n_t))
    flow = (rng.normal(0, 2, (n_units, 1)) + rng.normal(0, 1, (1, n_t)) + pre_slope * treated * month
            + TRUE_ATT * treated * (month >= N_PRE) + 0.5 * rain + rng.normal(0, 1, (n_units, n_t)))
    return pd.DataFrame({
        "unit": np.repeat([f"U{i:02d}" for i in range(n_units)], n_t),
        "month": np.tile(pd.date_range("2023-01-01", periods=n_t, freq="MS"), n_units),
        "zone": np.repeat(np.where(treated[:, 0], "new_line", "none"), n_t),
        "flow": flow.ravel(),
        "rain": rain.ravel(),
    })


def _spec(**overrides) -> dict:
    """DID spec as the Answering Agent sends it, with JSON values."""
    spec = {
        "method": "did", "dataset": "flows", "outcome": "flow", "unit_field": "unit", "time_field": "month",
        "treated": [{"field": "zone", "op": "==", "value": "new_line"}],
        "pre": {"start": "2023-01-01", "end": "2023-07-01"},
        "post": {"start": "2023-07-01", "end": "2023-11-01"},
        "covariates": ["rain"],
    }
    return spec | overrides


def _agent(frame: pd.DataFrame) -> FakeDataAgent:
    schema = DatasetSchema(name="flows", kind="table", description="Synthetic monthly flows", time_field="month",
                           fields=[FieldInfo(name=c, dtype=str(t)) for c, t in frame.dtypes.items()])
    return FakeDataAgent({"flows": (schema, frame, "flows.csv")})


def _runner(frame: pd.DataFrame) -> ExperimentRunner:
    return ExperimentRunner(_agent(frame))


def test_known_effect_is_recovered():
    result = _runner(_panel(0)).run(_spec())
    (att,) = result.estimates
    assert att.ci[0] < TRUE_ATT < att.ci[1]
    assert abs(att.value - TRUE_ATT) < 0.4  # about two std errors, which are near 0.19 for this panel
    counts = {"n_obs": 400, "n_units": 40, "n_treated_units": 20, "n_pre_periods": N_PRE, "n_post_periods": N_POST}
    assert counts.items() <= result.diagnostics.items()


def test_a_pinned_snapshot_wider_than_the_query_gives_the_same_estimate():
    agent = _agent(_panel(0))
    runner = ExperimentRunner(agent)
    whole = agent.query(QuerySpec(dataset="flows")).ref  # every field and month
    pinned = runner.run(_spec(data_refs=[whole.model_dump(mode="json")]))
    assert pinned.data_refs == [whole]
    assert pinned.estimates == runner.run(_spec()).estimates


def test_ci_covers_the_true_att_at_about_the_nominal_rate():
    spec = did.DidSpec.model_validate(_spec())
    cis = [did.estimate(spec, [_panel(seed)]).estimates[0].ci for seed in range(200)]
    coverage = np.mean([low < TRUE_ATT < high for low, high in cis])
    assert 0.90 <= coverage <= 0.99  # 0.95 +- about three binomial std errors of 0.015


def test_within_estimate_matches_explicit_unit_dummies_on_an_unbalanced_panel():
    frame = _panel(0).sample(frac=0.8, random_state=0)
    att = did.estimate(did.DidSpec.model_validate(_spec()), [frame]).estimates[0].value
    treated_after = ((frame["zone"] == "new_line") & (frame["month"] >= "2023-07-01")).astype(float)
    reference = smf.ols("flow ~ d + rain + C(unit) + C(month)", frame.assign(d=treated_after)).fit()
    assert att == pytest.approx(reference.params["d"], rel=1e-9)


@pytest.mark.parametrize("pre_slope, diverging", [(0.0, False), (0.5, True)])
def test_pretrend_diagnostic_flags_only_diverging_trends(pre_slope, diverging):
    result = _runner(_panel(0, pre_slope=pre_slope)).run(_spec())
    assert (result.diagnostics["pretrend_p_value"] < 0.05) == diverging
    assert ("parallel pre-trends are rejected" in result.methodology) == diverging


def test_a_single_pre_period_skips_the_pretrend_test():
    result = _runner(_panel(0)).run(_spec(pre={"start": "2023-06-01", "end": "2023-07-01"}))
    assert result.diagnostics["n_pre_periods"] == 1
    assert "pretrend_p_value" not in result.diagnostics


def test_spec_rejects_a_pre_window_that_overlaps_post():
    with pytest.raises(ValidationError):
        did.DidSpec.model_validate(_spec(pre={"start": "2023-01-01", "end": "2023-08-01"}))


@pytest.mark.parametrize("treated, message", [
    ([{"field": "flow", "op": ">", "value": 0.0}], "part of the rows"),  # varies within units
    ([{"field": "zone", "op": "!=", "value": "nowhere"}], "both need rows"),  # leaves no controls
    ([{"field": "flow", "op": ">", "value": "high"}], "type"),  # compares a number with text
])
def test_specs_the_data_cannot_support_are_rejected(treated, message):
    with pytest.raises(ValueError, match=message):
        _runner(_panel(0)).run(_spec(treated=treated))
