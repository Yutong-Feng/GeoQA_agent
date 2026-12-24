# Experiment Agent

The Experiment Agent runs statistical and spatial experiments on data it fetches from the Data Agent. It uses no language model and no unseeded randomness, so replaying a spec on the same data reproduces its result, which the architecture requires of every stateless agent.

## Data flow

spec JSON → `spec_adapter` over the registered specs → `Method.queries` → `DataAgent.query` per query, or `DataAgent.fetch` per pinned `data_refs` entry → `Method.estimate` → `ExperimentResult` with every `DataRef` used

`geoqa/experiment/agent.py:ExperimentRunner` satisfies `geoqa/contracts/experiment.py:ExperimentAgent`. It takes the Data Agent and the method registry as arguments, does all data access and attaches provenance, so methods stay pure functions of the spec and the frames.

## Methods and the registry

`geoqa/experiment/methods/__init__.py:Method` bundles a `SpecBase` subclass with two functions. `queries(spec)` lists the queries the method needs, and `estimate(spec, frames)` maps one frame per query, in the same order, to an `Estimation` with estimates, diagnostics, methodology text and the CI level. `METHODS` in the same module is the registry that `ExperimentRunner` uses by default.

To add a method

1. Write `geoqa/experiment/methods/<name>.py` with a spec class whose `method` field is `Literal["<name>"]`, its `queries` and `estimate`, and `METHOD = Method(...)`, or `METHODS` for several.
2. Add them to `METHODS`.

`ExperimentRunner.queries(spec)` returns the queries `run` would issue without running them, which the Validate Agent's interpreter uses to check a spec before a review runs it.

The spec then appears in `spec_schema()` and `run` accepts it, with no change to the contracts, the runner or any caller. A method must follow three rules.

- `estimate` is deterministic. Any resampling takes its seed from the spec.
- `estimate` accepts frames with more rows or fields than its queries ask for, because a pinned snapshot can be wider than the query.
- `estimate` raises `ValueError` when the data cannot support the spec.

## Pinned snapshots

A spec with `data_refs` analyses those snapshots instead of fresh query results. The runner maps them to the method's queries by position and requires one ref per query on the same dataset, and the result's `data_refs` are the pinned refs.

## Errors

| Exception | Cause |
|---|---|
| `pydantic.ValidationError` | The spec names no registered method or breaks a rule of its spec class |
| `ValueError` | `data_refs` do not line up with the queries, the Data Agent rejects a query, or the data cannot support the spec |
| `KeyError` | The Data Agent does not know a dataset |

## Spatial methods

`geoqa/experiment/methods/spatial.py` measures straight-line metres between representative points in SVY21 (EPSG:3414), so a polygon or line is measured at a point inside it. A layer is a vector dataset, the `label` field that names its features and optional filters. Each method returns its result as estimates named by the label of the measured layer, in its ranking order.

| Method | Spec | Estimates |
|---|---|---|
| `nearest_features` | `anchor` (one feature), `target`, `k`, `exclude` (filters, all of which a removed target feature matches) | the `k` nearest target features, value the distance in metres |
| `within_radius` | `anchor`, `target`, `radius_m`, `exclude` | every target feature within the radius, nearest first, and `count` in the diagnostics |
| `points_in_polygons` | `points`, `polygons` | each polygon label with the number of points inside, most first. Parts sharing a label count as one polygon |

`experiments/real/check_spatial.py` compares the methods with the new200 benchmark's reference results, which measure haversine distance between points. Distances agree well within the benchmark's tolerance of 5% or 25 m. Two near-ties, where the two conventions differ by under a metre, rank or count one feature differently.

## Difference in differences

`geoqa/experiment/methods/did.py` estimates, by OLS on one panel dataset,

$y_{it} = a_i + l_t + \text{att} \cdot D_i P_t + g^\top x_{it} + e_{it}$

| Symbol | Meaning |
|---|---|
| $i$, $t$ | Unit, and period, which is one distinct value of `time_field` |
| $a_i$, $l_t$ | Unit and period fixed effects |
| $D_i$ | 1 for treated units |
| $P_t$ | 1 for periods in the post window |
| $x_{it}$, $g$ | Covariates and their coefficients |
| $k_t$ | 0-based index of a pre period |
| $G$ | Number of units, which are the clusters |

### Spec fields

| Field | Meaning |
|---|---|
| `dataset` | Panel dataset with one row per unit and period |
| `outcome` | Numeric outcome field |
| `unit_field` | Field that identifies a unit |
| `time_field` | The dataset's time field, as `DatasetSchema.time_field` names it |
| `treated` | Filters on the same dataset, combined with AND, that select treated units. Each must hold on all or none of a unit's rows |
| `pre`, `post` | Half-open windows before and after treatment. `pre` ends no later than `post` starts |
| `covariates` | Numeric controls, none by default |
| `data_refs` | Optional single pinned snapshot of the panel |

### Results

| Name | Meaning |
|---|---|
| `att` | Estimate of att with std error clustered by unit, and CI and p-value from a t distribution with $G - 1$ degrees of freedom |
| `n_obs`, `n_units`, `n_treated_units`, `n_pre_periods`, `n_post_periods` | Sample after dropping rows outside both windows or with missing model fields |
| `pretrend_slope` | Coefficient of $D_i k_t$ in the same regression on the pre period with $D_i k_t$ in place of $D_i P_t$, in outcome units per period |
| `pretrend_p_value` | p-value of `pretrend_slope`. Below 0.05 the methodology text reports parallel pre-trends as rejected |

The pre-trend test needs two or more pre periods and is left out with one.

### Design decisions

**Unit effects are absorbed by demeaning within units.** By the Frisch-Waugh-Lovell theorem this gives the coefficients of explicit unit dummies, also on unbalanced panels. Dummies would also enter the small-sample correction $(N-1)/(N-K)$ of the clustered std errors although they are nested in the clusters, which inflates the std errors by about 6% on a panel of 40 units and 10 periods.

**Inference uses $t_{G-1}$.** Clustered std errors are biased downward with few clusters, and the t distribution with $G - 1$ degrees of freedom partly offsets this by widening the CI.

**The pre-trend test fits one linear differential trend.** A single coefficient has more power against steady divergence than a joint test of one lead per pre period, at the cost of missing divergence that is not linear.

**Treatment is a rule on the panel's own fields.** The method applies `treated` to the rows it estimates from, so a pinned snapshot needs no second query to define the groups.

### Assumptions and limits

- Identification rests on parallel trends, no anticipation before `post` starts and no spillover onto control units.
- Every treated unit starts treatment when `post` starts. Staggered adoption is out of scope, because two-way fixed effects with staggered timing can give some cohort effects negative weight when effects vary over time, so it needs a method of its own.
- Rows between the end of `pre` and the start of `post` are dropped.
- Covariates that treatment itself can change bias the ATT, so they should be measured before treatment or be unaffected by it.
- With fewer than about 30 units, or very few treated units, clustered std errors are unreliable even with $t_{G-1}$.
- Period dummies are dense, so memory grows with rows times periods.
- The Data Agent applies the windows to the dataset's time field, so a `time_field` naming another field gives inconsistent windows.
