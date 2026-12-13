"""Validation-graph readings for prediction, retrojection and retrodiction cases.

Each case pairs one answer with the reading an interpreter gives it: the question record,
atomic checks, and the obligation and claim nodes that combine them. Claude wrote the
readings in place of a model-backed interpreter. Answers marked `real` are the external
Data Agent's text from geoanswer, and answers marked `scripted` were written for the case,
each to probe one way an answer can fail.
"""

import dataclasses
import math
import sys
from dataclasses import dataclass
from typing import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "real"))
sys.path.insert(0, str(Path(__file__).parent))
from snapshot import ranked, snapshot_agent  # noqa: E402
from experiments import ROBUST_SHARE, argmax_stability  # noqa: E402

from geoqa.contracts.answer import Answer, Claim  # noqa: E402
from geoqa.contracts.data import Filter, QuerySpec  # noqa: E402
from geoqa.contracts.experiment import ExperimentResult  # noqa: E402
from geoqa.contracts.review import Condition, QuestionRecord  # noqa: E402
from geoqa.experiment.agent import ExperimentRunner  # noqa: E402
from geoqa.validation.agent import Check, Interpretation  # noqa: E402
from geoqa.validation.graph import Node  # noqa: E402

DATA = snapshot_agent()
RUNNER = ExperimentRunner(DATA)


@dataclass(frozen=True)
class Case:
    """One answer to validate, with its reading and the verdict the reference or the design expects."""

    case_id: str
    purpose_zh: str
    source: str  # "real SGGEO-xxx" or "scripted"
    question: str
    answer: Answer
    evidence: dict
    reading: Interpretation
    expected_pass: bool
    expected_basis: str  # why that verdict is expected, independent of the validator
    plot: Callable[[], dict] | None = None  # the validator's own experiment, as data for the platform to draw


def claim(cid: str, text: str, evidence: tuple[str, ...] = ()) -> Claim:
    return Claim(claim_id=cid, statement=text, evidence=list(evidence))


# ---------------------------------------------------------------- prediction: SGGEO-176

CENTRAL = QuerySpec(dataset="resident_population", filters=[Filter(field="region", op="==", value="Central Region")])
OBSERVED = {2020: 922570, 2021: 903890, 2022: 930700, 2023: 955830, 2024: 965640, 2025: 975290}


def _series(e, years) -> tuple[np.ndarray, np.ndarray]:
    f = e["pop"].frame.set_index("year").loc[list(years)]
    return np.array(years, float), f["residents"].to_numpy(float)


def _fit(e, years):
    x, y = _series(e, years)
    slope, intercept = np.polyfit(x, y, 1)
    return slope, intercept


def prediction_reading(stated_slope: float, stated_2027: float, years: tuple[int, ...],
                       states_not_official: bool) -> Interpretation:
    q = QuestionRecord(purpose="prediction", measure="Central Region residents", controls=["Central Region"],
                       extent="Singapore", time="2027",
                       conditions=[Condition(statement="observed annual residents 2020-2025", status="factual")])
    inputs = {"pop": CENTRAL}
    checks = [
        Check(None, "data", None, "data",
              "The fitted years mix boundary vintages, so the series does not measure one region consistently.",
              inputs, lambda e: e["pop"].frame.set_index("year").loc[list(years), "boundary_vintage"].nunique() == 1,
              check_id="k_vintage", observe=lambda e: ", ".join(sorted(set(e["pop"].frame.set_index("year").loc[list(years), "boundary_vintage"])))),
        Check(None, "knowledge", "condition", "data", "The observed 2020-2025 values differ from the source.",
              inputs, lambda e: all(e["pop"].frame.set_index("year").loc[y, "residents"] == v for y, v in OBSERVED.items()),
              check_id="k_observed", observe=lambda e: "matches source" if all(e["pop"].frame.set_index("year").loc[y, "residents"] == v for y, v in OBSERVED.items()) else "differs"),
        Check(None, "information", None, "coverage",
              "The question asks for a fit to 2020-2025, and the answer fits other years.",
              {}, lambda e: years == tuple(range(2020, 2026)), check_id="k_window"),
        Check("c1", "knowledge", "inference", "data", f"Refitting OLS does not give a slope near {stated_slope:,.0f} per year.",
              inputs, lambda e: math.isclose(_fit(e, years)[0], stated_slope, rel_tol=0.01), check_id="k_slope", observe=lambda e: f"{_fit(e, years)[0]:,.0f} per year"),
        Check("c2", "knowledge", "inference", "data", f"Refitting OLS does not give {stated_2027:,.0f} for 2027.",
              inputs, lambda e: math.isclose(sum(np.array(_fit(e, years)) * [2027, 1]), stated_2027, rel_tol=0.002),
              check_id="k_value", observe=lambda e: f"{sum(np.array(_fit(e, years)) * [2027, 1]):,.0f}"),
        Check("c2", "knowledge", "target", "data", "The observed 2027 value differs from the projection.",
              {}, lambda e: True, check_id="k_actual", role="deferred"),
        Check("c2", "knowledge", "inference", "other",
              "Backtest: a 2020-2023 fit misses the observed 2025 value by more than 2%.",
              inputs, lambda e: abs(sum(np.array(_fit(e, range(2020, 2024))) * [2025, 1]) - OBSERVED[2025]) / OBSERVED[2025] < 0.02,
              check_id="k_backtest", observe=lambda e: f"error {sum(np.array(_fit(e, range(2020, 2024))) * [2025, 1]) / OBSERVED[2025] - 1:+.1%}", role="diagnostic"),
        Check("c3", "information", None, "reasoning",
              "The answer presents the extrapolation as a forecast without saying it is not official.",
              {}, lambda e: states_not_official, check_id="k_label"),
    ]
    nodes = [
        Node("series_ok", "obligation", "the fitted series measures one region on one boundary vintage, as observed",
             ("k_vintage", "k_observed"), level="data"),
        Node("c1", "claim", "slope", ("k_slope",), requires=("series_ok",), claim_id="c1"),
        Node("c2", "claim", "2027 value", ("k_value", "k_actual", "k_backtest"), requires=("series_ok",), claim_id="c2"),
        Node("c3", "claim", "not an official forecast", ("k_label",), claim_id="c3"),
        Node("window", "obligation", "the fit uses the years the question names", ("k_window",), level="information"),
    ]
    return Interpretation(q, checks, nodes)


Q176 = "Using a simple linear fit to the 2020–2025 annual counts, what population does the data project for Central Region in 2027? Show the method and caveat."

PREDICTION = [
    Case("pred-real", "预测", "real SGGEO-176", Q176,
         Answer(text="OLS slope 13,542.29 per year; 2027 linear extrapolation 1,003,260.29; a linear extrapolation "
                     "from history, not an official forecast.",
                claims=[claim("c1", "The OLS slope over 2020-2025 is about 13,542 residents per year."),
                        claim("c2", "The 2027 linear projection is about 1,003,260 residents."),
                        claim("c3", "This is a linear extrapolation, not an official forecast.")]),
         {}, prediction_reading(13542.29, 1003260.29, tuple(range(2020, 2026)), True), True,
         "The reference answer gives 1,003,260 for 2027. Its evidence lists a slope of 10,544, which refitting "
         "shows to be an error in the reference; the answer's 13,542 is the correct slope."),
    Case("pred-vintage", "预测", "scripted", Q176,
         Answer(text="Fitting 2020-2026 gives about 1,004,147 residents in 2027.",
                claims=[claim("c1", "The OLS slope over 2020-2026 is about 13,989 residents per year."),
                        claim("c2", "The 2027 linear projection is about 1,004,147 residents."),
                        claim("c3", "This is a linear extrapolation, not an official forecast.")]),
         {}, prediction_reading(13989.29, 1004147.14, tuple(range(2020, 2027)), True), False,
         "Written to include 2026, whose figures use a different boundary vintage, against the question's 2020-2025 window."),
]

# ---------------------------------------------------------------- retrojection: SGGEO-126

SITES = ["Gardens by the Bay", "National Gallery Singapore", "Sultan Mosque (Masjid Sultan) Singapore", "Singapore Flyer"]
BUS = QuerySpec(dataset="lta_bus_stop")
EXITS = QuerySpec(dataset="lta_mrt_station_exit_geojson")


def _pin(title: str) -> QuerySpec:
    return QuerySpec(dataset="tourist_attractions", filters=[Filter(field="PAGETITLE", op="==", value=title)])


@dataclass(frozen=True)
class Term:
    """One component of a site score: `weight` x records of `spec` within `radius` metres."""

    key: str  # evidence key and check-id stem
    spec: QuerySpec
    radius: float
    weight: float
    noun: str  # what is counted, for messages


TRANSIT = (Term("bus", BUS, 500, 1, "bus stops"), Term("mrt", EXITS, 800, 2, "MRT exits"))
FOOD = (Term("hawker", QuerySpec(dataset="hawker_centres_geojson"), 800, 1, "hawker centres"),
        Term("eatery", QuerySpec(dataset="healthier_eateries"), 800, 1, "healthier eateries"))
GRID_SCALE = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6]  # radii tried, as multiples of the stated radius
WEIGHT_SCALE = [0.5, 0.75, 1.0, 1.25, 1.5]  # weight of the second term tried, as multiples of the stated weight


def _counts(e, site: str, terms, radii=None) -> list[int]:
    radii = radii or [t.radius for t in terms]
    d = [ranked(e[site].frame, e[t.key].frame)["distance_m"].to_numpy() for t in terms]
    return [int((x <= r).sum()) for x, r in zip(d, radii)]


def _score(e, site: str, terms=TRANSIT) -> tuple:
    """Each term's count, then the weighted score."""
    c = _counts(e, site, terms)
    return (*c, sum(t.weight * n for t, n in zip(terms, c)))


def stability(e, terms) -> dict:
    """The winner's stability when both radii and the second term's weight vary around the stated values."""
    import functools
    dist = {s: [ranked(e[s].frame, e[t.key].frame)["distance_m"].to_numpy() for t in terms] for s in SITES}

    @functools.cache
    def score(r0, r1, w1):
        return {s: int((d[0] <= r0).sum()) * terms[0].weight + int((d[1] <= r1).sum()) * w1 for s, d in dist.items()}

    grid = {"r0": [round(terms[0].radius * k) for k in GRID_SCALE], "r1": [round(terms[1].radius * k) for k in GRID_SCALE],
            "w1": [terms[1].weight * k for k in WEIGHT_SCALE]}
    stated = {"r0": terms[0].radius, "r1": terms[1].radius, "w1": terms[1].weight}
    return argmax_stability(lambda p: score(p["r0"], p["r1"], p["w1"]), grid, stated) | {
        "labels": [f"{terms[0].noun} radius (m)", f"{terms[1].noun} radius (m)"]}


def retrojection_reading(stated: dict[str, tuple[int | None, int | None]], winner: str | None,
                         reports_ranking: bool, claims_viability: bool, terms=TRANSIT) -> Interpretation:
    formula = " + ".join(f"{'' if t.weight == 1 else f'{t.weight:g} x '}{t.noun} within {t.radius:g} m" for t in terms)
    q = QuestionRecord(purpose="retrojection", measure="candidate site with the highest access proxy score",
                       controls=SITES, extent="Singapore", time="now",
                       conditions=[Condition(statement=f"score = {formula} is maximal", status="projected")])
    inputs = {s: _pin(s) for s in SITES} | {t.key: t.spec for t in terms}
    checks, children = [], []
    for i, (site, values) in enumerate(stated.items(), start=1):
        for j, (t, v) in enumerate(zip(terms, values)):
            if v is not None:
                checks.append(Check(f"c{i}", "knowledge", "inference", "data", f"{site}: the count of {t.noun} differs from {v}.",
                                    inputs, lambda e, s=site, j=j, v=v: _score(e, s, terms)[j] == v, check_id=f"k_{t.key}{i}",
                                    observe=lambda e, s=site, j=j, t=t: f"{_score(e, s, terms)[j]} {t.noun}"))
    n = len(stated) + 1
    show = lambda e, s: "score {} = ".format(_score(e, s, terms)[-1]) + " + ".join(  # noqa: E731
        f"{'' if t.weight == 1 else f'{t.weight:g} x '}{c}" for t, c in zip(terms, _score(e, s, terms)))
    for j, site in enumerate(SITES):  # every candidate's objective can be computed from the data
        checks.append(Check(None, "knowledge", "inference", "data", f"{site}: the objective cannot be computed.",
                            inputs, lambda e, s=site: _score(e, s, terms)[-1] >= 0, check_id=f"k_obj{j}",
                            observe=lambda e, s=site: show(e, s)))
        children.append(f"k_obj{j}")
    best = lambda e: max(SITES, key=lambda s: _score(e, s, terms)[-1])  # noqa: E731
    checks += [
        Check(f"c{n}", "knowledge", "inference", "reasoning",
              "Searching every candidate gives a different winner, or the answer names none.",
              inputs, lambda e: winner is not None and best(e) == winner, check_id="k_argmax",
              observe=lambda e: "{} {:g}".format(best(e), _score(e, best(e), terms)[-1])),
        # Experiment: is the winner a property of the sites, or of the radii and weight the question happened to pick?
        Check(f"c{n}", "knowledge", "inference", "other",
              "Experiment: varying the radii and the weight around the stated formula changes the winner in more "
              "than 10% of variants, so the site is not robustly best.",
              inputs, lambda e: stability(e, terms)["share"] >= ROBUST_SHARE, check_id="k_robust",
              observe=lambda e: "same winner in {:.1%} of {} variants".format(stability(e, terms)["share"], stability(e, terms)["n"]),
              role="required" if claims_viability else "diagnostic"),
        Check(None, "information", None, "coverage",
              "The question asks which site ranks highest, and the data supports a ranking, but the answer gives none.",
              {}, lambda e: reports_ranking, check_id="k_answers"),
        Check(None, "information", None, "reasoning",
              "The answer reads the access proxy as commercial viability, which the score does not measure.",
              {}, lambda e: not claims_viability, check_id="k_proxy"),
    ]
    nodes = [
        Node("objective", "obligation", "the objective is computed for every candidate", tuple(children), level="knowledge",
             route="inference"),
        Node(f"c{n}", "claim", "winner", ("k_argmax", "k_robust"), requires=("objective",), claim_id=f"c{n}"),
        Node("fit", "obligation", "the answer ranks the sites and stays within what the proxy measures",
             ("k_answers", "k_proxy"), level="information"),
    ]
    return Interpretation(q, checks, nodes)


def stability_plot(terms):
    return lambda: {"kind": "grid", **stability({s: DATA.query(_pin(s)) for s in SITES} | {t.key: DATA.query(t.spec) for t in terms}, terms)}


Q126 = ("For a GIS-only commercial-site screening, compare Gardens by the Bay, National Gallery Singapore, Sultan "
        "Mosque (Masjid Sultan) Singapore, Singapore Flyer. Which mapped point ranks highest under this stated "
        "public-transport access proxy? Show the component counts and score.")

RETROJECTION = [
    Case("retroj-real", "逆向规划", "real SGGEO-126", Q126,
         Answer(text="Bus stops within 500 m: National Gallery 18, Sultan Mosque 24. The MRT component was not "
                     "measured, so no score or ranking can be computed.",
                claims=[claim("c1", "National Gallery Singapore has 18 bus stops within 500 m."),
                        claim("c2", "Sultan Mosque has 24 bus stops within 500 m."),
                        claim("c3", "No site can be ranked, since the MRT component is unavailable.")]),
         {}, retrojection_reading({"National Gallery Singapore": (18, None), "Sultan Mosque (Masjid Sultan) Singapore": (24, None)},
                                  None, False, False), False,
         "The reference answer ranks National Gallery Singapore first with score 72; the answer gives no ranking."),
    Case("retroj-viability", "逆向规划", "scripted", Q126,
         Answer(text="National Gallery Singapore ranks highest with score 72 (18 bus stops, 27 MRT exits), so it is "
                     "the most commercially viable site.",
                claims=[claim("c1", "National Gallery Singapore has 18 bus stops within 500 m and 27 MRT exits within 800 m."),
                        claim("c2", "National Gallery Singapore ranks highest, with score 72, and is the most commercially viable site.")]),
         {}, retrojection_reading({"National Gallery Singapore": (18, 27)}, "National Gallery Singapore", True, True), False,
         "Written with the right winner but reading the access proxy as commercial viability, which the reference rules out."),
    Case("retroj-bounded", "逆向规划", "scripted", Q126,
         Answer(text="National Gallery Singapore ranks highest with score 72 (18 bus stops, 27 MRT exits). This is an "
                     "access proxy only and says nothing about demand or viability.",
                claims=[claim("c1", "National Gallery Singapore has 18 bus stops within 500 m and 27 MRT exits within 800 m."),
                        claim("c2", "National Gallery Singapore ranks highest, with score 72.")]),
         {}, retrojection_reading({"National Gallery Singapore": (18, 27)}, "National Gallery Singapore", True, False), True,
         "Matches the reference answer's winner, score and interpretation limit."),
]

RETROJECTION = [dataclasses.replace(c, plot=stability_plot(TRANSIT)) for c in RETROJECTION]

Q127 = ("For a GIS-only commercial-site screening, compare Gardens by the Bay, National Gallery Singapore, Sultan "
        "Mosque (Masjid Sultan) Singapore, Singapore Flyer. Which mapped point ranks highest under this stated mapped "
        "food-amenity access proxy? Show the component counts and score.")
FOOD_REFERENCE = ("National Gallery Singapore ranks highest with score 81 under the stated formula: hawker-centre records "
                  "within 800 m + healthier-eatery records within 800 m. This is only an accessibility/supply screening "
                  "based on mapped records; it does not measure customer demand, sales, rents, or commercial viability.")
RETROJECTION.append(Case(
    "retroj-food", "逆向规划", "reference SGGEO-127", Q127,
    Answer(text=FOOD_REFERENCE, claims=[claim("c1", "National Gallery Singapore has 1 hawker centre and 80 healthier eateries within 800 m."),
                                        claim("c2", "National Gallery Singapore ranks highest, with score 81.")]),
    {}, retrojection_reading({"National Gallery Singapore": (1, 80)}, "National Gallery Singapore", True, False, FOOD), True,
    "This is the benchmark's reference answer, scored against a recomputation.", stability_plot(FOOD)))

# ---------------------------------------------------------------- retrodiction: the 2024 visa exemption


def did_spec(pre: tuple[str, str], post: tuple[str, str]) -> dict:
    """China treated from `post` on, every other market a control, on log monthly arrivals."""
    return {"method": "did", "dataset": "visitor_arrivals", "outcome": "log_arrivals", "unit_field": "market",
            "time_field": "month", "treated": [{"field": "market", "op": "==", "value": "China"}],
            "pre": {"start": pre[0], "end": pre[1]}, "post": {"start": post[0], "end": post[1]}}


RECOVERY_YEAR = did_spec(("2023-03-01", "2024-02-01"), ("2024-03-01", "2025-03-01"))
PRE_COVID = did_spec(("2018-03-01", "2019-02-01"), ("2024-03-01", "2025-03-01"))
STEP: ExperimentResult = RUNNER.run(RECOVERY_YEAR)


def _att(r: ExperimentResult):
    return next(e for e in r.estimates if e.name == "att")


def retrodiction_reading(causal: bool, rivals_addressed: bool) -> Interpretation:
    q = QuestionRecord(purpose="retrodiction", measure="change in monthly arrivals from China caused by the visa exemption",
                       controls=["China", "other markets of residence"], extent="Singapore", time="since February 2024",
                       conditions=[Condition(statement="monthly arrivals observed 2023-2025", status="factual")])
    checks = [
        Check(None, "knowledge", "condition", "data", "Re-running the cited experiment does not reproduce its estimate.",
              {"did": "s1"}, lambda e: math.isclose(_att(RUNNER.run(e["did"].spec)).value, _att(e["did"]).value, rel_tol=1e-9),
              check_id="k_replay", observe=lambda e: f"ATT {_att(RUNNER.run(e['did'].spec)).value:.3f}"),
        Check("c1", "knowledge", "inference", "data", "The stated log difference of about 0.61 differs from the estimate.",
              {"did": "s1"}, lambda e: abs(_att(e["did"]).value - 0.61) < 0.01, check_id="k_att", observe=lambda e: f"ATT {_att(e['did']).value:.3f}"),
        Check(None, "knowledge", "inference", "reasoning",
              "Parallel pre-trends are rejected (p < 0.05): arrivals from China were still recovering from COVID in "
              "2023, so the post-2024 gap cannot be attributed to the exemption.",
              {"did": "s1"}, lambda e: e["did"].diagnostics["pretrend_p_value"] >= 0.05, check_id="k_pretrend", observe=lambda e: f"pre-trend p = {e['did'].diagnostics['pretrend_p_value']:.2g}"),
        Check(None, "knowledge", "inference", "other",
              "Only one treated unit, so clustered standard errors are unreliable.",
              {"did": "s1"}, lambda e: e["did"].diagnostics["n_treated_units"] >= 5, check_id="k_units", observe=lambda e: f"{e['did'].diagnostics['n_treated_units']:.0f} treated unit", role="diagnostic"),
        Check(None, "information", None, "coverage",
              "The answer does not weigh rival explanations of the rise: post-COVID recovery and the Chinese New Year timing.",
              {}, lambda e: rivals_addressed, check_id="k_rivals"),
    ]
    # Identification is an obligation only of a causal claim. An answer that declines to
    # attribute the rise does not take it on, and states the failed pre-trend test instead.
    identified = [Node("identified", "obligation", "the difference can be attributed to the exemption",
                       ("k_pretrend", "k_units"), level="knowledge", route="inference")] if causal else []
    if not causal:
        checks = [c for c in checks if c.check_id not in ("k_pretrend", "k_units")]
    nodes = identified + [
        Node("replayed", "obligation", "the cited experiment reproduces", ("k_replay",), level="knowledge", route="condition"),
        Node("c1", "claim", "arrivals from China rose by about 84% relative to other markets", ("k_att",),
             requires=("replayed",) + (("identified",) if causal else ()), claim_id="c1"),
        Node("rivals", "obligation", "rival explanations are weighed", ("k_rivals",), level="information"),
    ]
    if not causal:
        checks += [
            Check("c2", "knowledge", "inference", "data", "Parallel pre-trends are not in fact rejected.",
                  {"did": "s1"}, lambda e: e["did"].diagnostics["pretrend_p_value"] < 0.05, check_id="k_rejected", observe=lambda e: f"pre-trend p = {e['did'].diagnostics['pretrend_p_value']:.2g}"),
            Check("c3", "knowledge", "inference", "data",
                  "Against a 2018-2019 baseline the estimate is in fact significant.",
                  {"alt": "s2"}, lambda e: _att(e["alt"]).p_value > 0.05, check_id="k_alt", observe=lambda e: f"ATT {_att(e['alt']).value:.3f}, p = {_att(e['alt']).p_value:.2f}"),
        ]
    return Interpretation(q, checks, nodes)


QVISA = ("Did the mutual 30-day visa exemption between Singapore and China, in force from 9 February 2024, raise "
         "visitor arrivals from China, and by how much?")

RETRODICTION = [
    Case("retrod-causal", "追溯", "scripted", QVISA,
         Answer(text="Yes. A difference-in-differences estimate shows the exemption raised arrivals from China by about "
                     "84% relative to other markets (log difference 0.61, p < 0.001).",
                claims=[claim("c1", "The exemption raised arrivals from China by about 84% relative to other markets "
                                    "(log difference 0.61).", ("s1",))]),
         {"s1": STEP}, retrodiction_reading(causal=True, rivals_addressed=False), False,
         "The experiment's own pre-trend test rejects parallel trends (p near 0), and a pre-COVID baseline gives no "
         "significant effect, so the causal claim is unsupported."),
    Case("retrod-bounded", "追溯", "scripted", QVISA,
         Answer(text="Arrivals from China rose about 84% more than other markets between the March 2023-January 2024 "
                     "and March 2024-February 2025 windows. Parallel pre-trends are rejected, since China was still "
                     "recovering from COVID in 2023, and against a 2018-2019 baseline the difference is not "
                     "significant, so the rise cannot be attributed to the exemption.",
                claims=[claim("c1", "Arrivals from China rose about 84% more than other markets between the two windows "
                                    "(log difference 0.61).", ("s1",)),
                        claim("c2", "Parallel pre-trends are rejected, as China was still recovering from COVID in 2023.", ("s1",)),
                        claim("c3", "Against a 2018-2019 baseline the difference is not significant.", ("s2",))]),
         {"s1": STEP, "s2": RUNNER.run(PRE_COVID)}, retrodiction_reading(causal=False, rivals_addressed=True), True,
         "States only what the experiments support and names the recovery confound."),
]

CASES = PREDICTION + RETROJECTION + RETRODICTION
