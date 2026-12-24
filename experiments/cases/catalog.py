"""Every validation case of the framework demonstration, four to eight per purpose, each read into a validation graph.

All questions and data come from the geoanswer package: the new200 benchmark, its
data.gov.sg snapshots and its SingStat tables, and one question of the v2 release over a
file both releases bundle. Answers are the external Data Agent's text
where geoanswer has one (`real`), the benchmark's own reference answer (`reference`), or
written to probe one kind of failure (`scripted`). Claude wrote every reading in place of
a model-backed interpreter. Each graph has a data, an information and a knowledge layer,
and the knowledge checks take only the routes the question's purpose allows.
Where the validator cannot observe the target, it runs its own experiment (`experiments.py`):
the experiment only reports when the answer stays inside the question's model, and it decides
a claim that goes beyond it.
"""

import dataclasses
import functools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, str(Path(__file__).parent))
from purposes import (  # noqa: E402
    DATA, PREDICTION, PRE_COVID, RECOVERY_YEAR, RETRODICTION, RETROJECTION, RUNNER, Case, claim,
)
from snapshot import SOURCE, close, haversine_m, ranked  # noqa: E402
from experiments import (  # noqa: E402
    ROBUST_SHARE, UNCERTAINTY_M, anchor_jitter, backtest, closure_scenario, nearby, radius_curve,
)

from geoqa.contracts.answer import Answer  # noqa: E402
from geoqa.contracts.data import Filter, QuerySpec  # noqa: E402
from geoqa.contracts.review import Condition, QuestionRecord  # noqa: E402
from geoqa.validation.agent import Check, Interpretation  # noqa: E402
from geoqa.validation.graph import Node  # noqa: E402

QA = {r["id"]: r for r in pd.read_json(SOURCE.parent / "qa.jsonl", lines=True).to_dict("records")}
GEOANSWER = SOURCE.parent.parent


def real_answer(n: int) -> str:
    rows = pd.read_json(GEOANSWER / f"answer_{n}.jsonl", lines=True)
    return rows[rows["type"] == "answer"]["answer"].iloc[-1]


def record(dataset: str, field: str, value: str) -> QuerySpec:
    return QuerySpec(dataset=dataset, filters=[Filter(field=field, op="==", value=value)])


def pin(title: str) -> QuerySpec:
    return record("tourist_attractions", "PAGETITLE", title)


EXITS = QuerySpec(dataset="lta_mrt_station_exit_geojson")
PRESCHOOLS = QuerySpec(dataset="pre_schools_location")
CLINICS = QuerySpec(dataset="chas_clinics")


def stated(text: str, holds: bool = True, cid: str | None = None, check_id: str = "k_scope",
           category: str = "other") -> Check:
    """Information check settled by reading the answer. `text` describes the shortfall when it does not hold."""
    return Check(cid, "information", None, category, text, {}, lambda e: holds, check_id=check_id)


def one_record(spec: QuerySpec, what: str, check_id: str = "k_found") -> Check:
    """Data check that the anchor exists exactly once in its dataset, so its symbols can be read."""
    return Check(None, "data", None, "data", f"{what} is not exactly one readable record.",
                 {"x": spec}, lambda e: len(e["x"].frame) == 1, check_id=check_id,
                 observe=lambda e: f"{len(e['x'].frame)} record(s)")


def _exit(row) -> str:
    return f"{row['STATION_NA']} {row['EXIT_CODE']}"


# ---------------------------------------------------------------- nearest exit, as now or with the nearest removed

def _jitter(e, k: int, kind: str) -> dict:
    p, x = e["anchor"].frame.geometry.iloc[0], e["exits"].frame.geometry
    return anchor_jitter(p.x, p.y, x.x.to_numpy(), x.y.to_numpy(), k, UNCERTAINTY_M[kind])


def _closure(e) -> dict:
    p, x = e["anchor"].frame.geometry.iloc[0], e["exits"].frame
    return closure_scenario(p.x, p.y, x.assign(lon=x.geometry.x, lat=x.geometry.y))


def nearest_case(case_id: str, purpose_zh: str, n: int, anchor: QuerySpec, place: str, alternatives: dict,
                 station: str, exit_code: str, distance: float, removed: bool, disclosed: bool,
                 expected: bool, basis: str, kind: str = "building", overclaim: str | None = None,
                 text: str | None = None, source: str | None = None) -> Case:
    """A nearest-exit question read as contemporary inference, or as projection when the nearest is removed.

    The graph: the anchor must be readable (data) and resolve to one point (information)
    before the ranking claims are checked, by measuring the target now (3.1) or by
    re-running the removal (3.3) under a posited condition. An experiment moves the anchor
    within the place's positional uncertainty (`kind`) and re-ranks. It only reports when the
    answer stays with the mapped point, and it decides `overclaim`, a claim about the real
    place, which holds only if the ranking survives the move.
    """
    k = 1 if removed else 0
    route = "inference" if removed else "target"
    inputs = {"anchor": anchor, "exits": EXITS}
    pick = lambda e: ranked(e["anchor"].frame, e["exits"].frame).iloc[k]  # noqa: E731
    q = QuestionRecord(
        purpose="projection" if removed else "contemporary_inference",
        measure=("next-nearest MRT exit and its straight-line distance" if removed
                 else "MRT exit with minimal straight-line distance, and that distance"),
        controls=[f"{place} map point"], extent="Singapore", time="if the condition held" if removed else "now",
        conditions=[Condition(statement=f"the nearest mapped MRT exit to {place} were unavailable",
                              status="counterfactual")] if removed else [])
    checks = [
        one_record(anchor, f"The {place} point"),
        Check(None, "information", None, "coverage",
              "The question's place has more than one official map point, and they give different nearest exits. "
              "The answer fixes one point without naming the other or saying the result depends on the choice.",
              alternatives | {"exits": EXITS},
              lambda e: disclosed or len({_exit(ranked(e[a].frame, e["exits"].frame).iloc[k]) for a in alternatives}) == 1,
              check_id="k_anchor", observe=lambda e: " | ".join(f"{a}: {_exit(ranked(e[a].frame, e['exits'].frame).iloc[k])}" for a in alternatives)),
        Check("c1", "knowledge", route, "data",
              f"Recomputing the ranking does not give {station} {exit_code} as the {'next ' if removed else ''}nearest exit.",
              inputs, lambda e: _exit(pick(e)) == f"{station} {exit_code}", check_id="k_rank", observe=lambda e: f"{_exit(pick(e))} · {pick(e)['distance_m']:.1f} m"),
        Check("c2", "knowledge", route, "data",
              f"The stated {distance} m is not within 5% or 25 m of the recomputed distance.",
              inputs, lambda e: close(distance, pick(e)["distance_m"]), check_id="k_dist", observe=lambda e: f"{pick(e)['distance_m']:.1f} m"),
        stated("The answer reads the straight-line distance as a walking route" if not removed else
               "The answer goes beyond removing one record, such as claiming a service effect.", holds=overclaim is None),
        Check("c3" if overclaim else "c1", "knowledge", "inference", "other",
              f"Experiment: moving the anchor within the place's {UNCERTAINTY_M[kind]:g} m positional uncertainty changes "
              f"the {'next ' if removed else ''}nearest exit in more than 10% of positions.",
              inputs, lambda e: _jitter(e, k, kind)["share"] >= ROBUST_SHARE, check_id="k_jitter",
              observe=lambda e: f"same ranking at {_jitter(e, k, kind)["share"]:.1%} of positions within {UNCERTAINTY_M[kind]:g} m",
              role="required" if overclaim else "diagnostic"),
    ]
    if removed:  # the question posits "unavailable" without saying whether one exit or the whole station closes
        checks.append(Check(None, "information", None, "coverage",
                            "Reading 'unavailable' as the whole station closing, rather than one exit, gives a different answer.",
                            inputs, lambda e: _closure(e)["nearest"] == f"{station} {exit_code}", check_id="k_closure",
                            observe=lambda e: "station closed: {nearest} · {distance_m:.0f} m".format(**_closure(e)),
                            role="diagnostic"))
    nodes = [
        Node("readable", "obligation", "the anchor is one readable record", ("k_found",), level="data"),
        Node("anchor", "obligation", "the place resolves to one map point, or the answer says which it uses",
             ("k_anchor",), requires=("readable",), level="information"),
        Node("c1", "claim", "nearest exit", ("k_rank",) + (() if overclaim else ("k_jitter",)), requires=("anchor",), claim_id="c1"),
        Node("c2", "claim", "distance", ("k_dist",), requires=("anchor",), claim_id="c2"),
        Node("scope", "obligation", "the answer stays within a straight-line, one-record reading",
             ("k_scope", "k_closure") if removed else ("k_scope",), level="information"),
    ] + ([Node("c3", "claim", "effect on the real place", ("k_jitter",), requires=("anchor",), claim_id="c3")] if overclaim else [])
    first = (f"Without the nearest exit, {station.title()} {exit_code} becomes the nearest." if removed
             else f"The nearest MRT exit is {station.title()} {exit_code}.")
    claims = [claim("c1", first), claim("c2", f"It is about {distance} m away in a straight line.")]
    answer = Answer(text=text or real_answer(n), claims=claims + ([claim("c3", overclaim)] if overclaim else []))

    def plot():
        e = {"anchor": DATA.query(anchor), "exits": DATA.query(EXITS)}
        p, x = e["anchor"].frame.geometry.iloc[0], e["exits"].frame
        x = x.assign(lon=x.geometry.x, lat=x.geometry.y)
        j = _jitter(e, k, kind)
        return {"kind": "jitter", "k": k, "place_kind": kind, **j,
                "exits": nearby(p.x, p.y, x, lambda r: f"{r.STATION_NA} {r.EXIT_CODE}", ranked(e["anchor"].frame, x).distance_m.iloc[k + 2] + 60)}

    return Case(case_id, purpose_zh, source or f"real SGGEO-{n:03d}", QA[f"SGGEO-{n:03d}"]["question"], answer, {},
                Interpretation(q, checks, nodes), expected, basis, plot)


SULTAN = "Sultan Mosque (Masjid Sultan) Singapore"
FORT_CANNING = {"tourist attraction pin": pin("Fort Canning Park"),
                "parks record": record("parks", "NAME", "FORT CANNING PARK")}

CONTEMPORARY_NEAREST = [
    nearest_case("now-gbtb", "当下推断", 1, pin("Gardens by the Bay"), "Gardens by the Bay",
                 {"tourist attraction pin": pin("Gardens by the Bay")}, "BAYFRONT MRT STATION", "Exit B", 435.5,
                 False, False, True, "The reference answer names Bayfront Exit B at about 436 m.", kind="area"),
    nearest_case("now-fortcanning", "当下推断", 7, FORT_CANNING["parks record"], "Fort Canning Park", FORT_CANNING,
                 "DHOBY GHAUT MRT STATION", "Exit A", 284.7, False, False, False,
                 "The reference answer uses the tourist-attraction pin and names Fort Canning Exit B at about 334 m.", kind="area"),
]
PROJECTION = [
    nearest_case("proj-gbtb", "情景投影", 101, pin("Gardens by the Bay"), "Gardens by the Bay",
                 {"tourist attraction pin": pin("Gardens by the Bay")}, "BAYFRONT MRT STATION", "Exit C", 456.0,
                 True, False, True, "The reference answer names Bayfront Exit C at 456 m, 20 m farther.", kind="area"),
    nearest_case("proj-museum", "情景投影", 119, pin("National Museum of Singapore"), "National Museum of Singapore",
                 {"tourist attraction pin": pin("National Museum of Singapore")}, "BENCOOLEN MRT STATION", "Exit B", 156.1,
                 True, False, True, "The reference answer names Bencoolen Exit B at 156 m, 64 m farther."),
    nearest_case("proj-fortcanning", "情景投影", 107, FORT_CANNING["parks record"], "Fort Canning Park", FORT_CANNING,
                 "BENCOOLEN MRT STATION", "Exit C", 357.8, True, False, False,
                 "The reference answer uses the tourist-attraction pin and names Dhoby Ghaut Exit A at 384 m.", kind="area"),
    nearest_case("proj-sultan", "情景投影", 103, pin(SULTAN), SULTAN, {"tourist attraction pin": pin(SULTAN)},
                 "BUGIS MRT STATION", "Exit F", 345.8, True, False, True,
                 "The reference answer names Bugis Exit F at 346 m, 3 m farther, for the mapped point the question names."),
    nearest_case("proj-flyer", "情景投影", 104, pin("Singapore Flyer"), "Singapore Flyer",
                 {"tourist attraction pin": pin("Singapore Flyer")}, "PROMENADE MRT STATION", "Exit B", 635.2, True, False, True,
                 "The reference answer names Promenade Exit B at 635 m, 228 m farther."),
    nearest_case("proj-sultan-walk", "情景投影", 103, pin(SULTAN), SULTAN, {"tourist attraction pin": pin(SULTAN)},
                 "BUGIS MRT STATION", "Exit F", 345.8, True, False, False,
                 "Written with the reference's exit and distance, then read as an effect on visitors to the mosque, "
                 "which a 3 m gap between two mapped exits cannot carry.",
                 overclaim="Visitors to the mosque would barely notice the closure: their detour grows by only about 3 m.",
                 text="If Bugis Exit B were unavailable, Bugis Exit F becomes the nearest at about 345.8 m, only 2.8 m "
                      "farther, so visitors to the mosque would barely notice the closure.", source="scripted"),
]

# ---------------------------------------------------------------- radius count: records against locations (SGGEO-063)


def _within(e, key: str, radius: float):
    return ranked(e["anchor"].frame, e[key].frame).query(f"distance_m <= {radius}")


def radius_case() -> Case:
    anchor = pin("East Coast Park Singapore")
    inputs = {"anchor": anchor, "schools": PRESCHOOLS}
    q = QuestionRecord(purpose="contemporary_inference", measure="number of pre-school point records within 500 m",
                       controls=["East Coast Park Singapore attraction pin"], extent="500 m straight-line radius", time="now")
    checks = [
        one_record(anchor, "The East Coast Park pin"),
        Check(None, "data", None, "data", "Pre-school records carry no centre code, so repeated listings cannot be told apart.",
              {"schools": PRESCHOOLS}, lambda e: e["schools"].frame["CENTRE_CODE"].notna().all(), check_id="k_codes", observe=lambda e: f"{e['schools'].frame['CENTRE_CODE'].notna().sum()}/{len(e['schools'].frame)} coded"),
        Check("c1", "knowledge", "target", "data", "Recounting records within 500 m does not give 5.",
              inputs, lambda e: len(_within(e, "schools", 500)) == 5, check_id="k_count", observe=lambda e: f"{len(_within(e, 'schools', 500))} records"),
        Check("c2", "knowledge", "target", "data", "The records within 500 m do not sit at 3 distinct points.",
              inputs, lambda e: _within(e, "schools", 500)[["lon", "lat"]].drop_duplicates().shape[0] == 3,
              check_id="k_points", observe=lambda e: f"{_within(e, 'schools', 500)[['lon', 'lat']].drop_duplicates().shape[0]} distinct points"),
        Check("c3", "knowledge", "target", "data", "The two nearest named records or their distances differ.",
              inputs, lambda e: (lambda r: list(r["CENTRE_NAME"][:2]) == ["MY FIRST SKOOL", "YWCA MARINE DRIVE CHILD DEVELOPMENT CENTRE"]
                                 and close(340, r["distance_m"].iloc[0]) and close(425, r["distance_m"].iloc[1]))(_within(e, "schools", 500)),
              check_id="k_names", observe=lambda e: " · ".join(f"{r.CENTRE_NAME} {r.distance_m:.0f} m" for r in _within(e, "schools", 500).head(2).itertuples())),
        stated("The answer reports a different unit than the question's 'preschool points'.", check_id="k_unit"),
    ]
    nodes = [
        Node("readable", "obligation", "the anchor and the target records are readable and identifiable",
             ("k_found", "k_codes"), level="data"),
        Node("unit", "obligation", "the count is in the unit the question asks for, records, with locations stated apart",
             ("k_unit",), level="information"),
        Node("c1", "claim", "record count", ("k_count",), requires=("readable",), claim_id="c1"),
        Node("c2", "claim", "distinct locations", ("k_points",), requires=("readable",), claim_id="c2"),
        Node("c3", "claim", "two nearest", ("k_names",), requires=("readable",), claim_id="c3"),
    ]
    answer = Answer(text=real_answer(63), claims=[
        claim("c1", "5 pre-school records fall within 500 m of the East Coast Park pin."),
        claim("c2", "The 5 records sit at 3 distinct point locations."),
        claim("c3", "The two nearest are MY FIRST SKOOL at about 340 m and YWCA Marine Drive Child Development Centre at about 425 m.")])
    return Case("now-preschools", "当下推断", "real SGGEO-063", QA["SGGEO-063"]["question"], answer, {},
                Interpretation(q, checks, nodes), True, "The reference answer counts 5 records and names the same two.")


# ---------------------------------------------------------------- network shortest path (SGGEO-161)

@functools.cache
def _network():
    """Undirected cycling-path graph with vertices rounded to 6 decimals, as the benchmark builder defines it.

    Returns:
        Vertex coordinates (V, 2) lon, lat, and a (V, V) sparse matrix of segment lengths in metres.
    """
    lines = DATA.query(QuerySpec(dataset="cycling_path_network_geojson")).frame.geometry
    keys, segs = {}, []
    for geom in lines:
        for part in getattr(geom, "geoms", [geom]):
            pts = [keys.setdefault((round(x, 6), round(y, 6)), len(keys)) for x, y in part.coords]
            segs += [(a, b) for a, b in zip(pts, pts[1:]) if a != b]
    xy = np.array(list(keys))  # (V, 2) lon, lat
    a, b = np.sort(np.array(segs), axis=1).T  # undirected: (E,), (E,)
    w = haversine_m(xy[a, 0], xy[a, 1], xy[b, 0], xy[b, 1])
    # Parallel segments between the same vertices keep the shortest, as the builder does; a sparse matrix would sum them.
    edges = pd.DataFrame({"a": a, "b": b, "w": w}).groupby(["a", "b"], as_index=False)["w"].min()
    a, b, w = edges["a"].to_numpy(), edges["b"].to_numpy(), edges["w"].to_numpy()
    return xy, coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(len(xy), len(xy))).tocsr()


def _route(e) -> tuple[float, float, float]:
    xy, graph = _network()
    ends = []
    for key in ("origin", "destination"):
        p = e[key].frame.geometry.iloc[0]
        d = haversine_m(p.x, p.y, xy[:, 0], xy[:, 1])
        ends.append((int(d.argmin()), float(d.min())))
    (o, so), (t, st) = ends
    return float(dijkstra(graph, indices=o, min_only=True)[t]), so, st


def network_case() -> Case:
    origin = record("hawker_centres_geojson", "NAME", "Pasir Ris Central Hawker Centre")
    dest = record("libraries", "NAME", "Pasir Ris Public Library")
    inputs = {"origin": origin, "destination": dest, "net": QuerySpec(dataset="cycling_path_network_geojson")}
    q = QuestionRecord(purpose="contemporary_inference", measure="shortest connected network distance, and both snap distances",
                       controls=["Pasir Ris Central Hawker Centre", "Pasir Ris Public Library"],
                       extent="mapped cycling-path network", time="now")
    checks = [
        one_record(origin, "The hawker centre"), one_record(dest, "The library", "k_found2"),
        Check(None, "data", None, "data", "The network lines cannot be read as a graph.",
              {"net": inputs["net"]}, lambda e: len(e["net"].frame) > 0, check_id="k_net", observe=lambda e: f"{len(e['net'].frame)} line features"),
        Check("c1", "knowledge", "target", "data", "Re-running Dijkstra does not give about 304 m.",
              inputs, lambda e: close(304, _route(e)[0]), check_id="k_path", observe=lambda e: f"{_route(e)[0]:.0f} m"),
        Check("c2", "knowledge", "target", "data", "The snap distances differ from 29 m and 51 m.",
              inputs, lambda e: (lambda r: abs(r[1] - 29) < 1 and abs(r[2] - 51) < 1)(_route(e)), check_id="k_snap", observe=lambda e: "{1:.0f} m · {2:.0f} m".format(*_route(e))),
        stated("The answer reads the snap offsets or the graph as routed access or current conditions."),
    ]
    nodes = [
        Node("readable", "obligation", "both endpoints and the network are readable", ("k_found", "k_found2", "k_net"),
             level="data"),
        Node("c1", "claim", "network distance", ("k_path",), requires=("readable",), claim_id="c1"),
        Node("c2", "claim", "snap distances", ("k_snap",), requires=("readable",), claim_id="c2"),
        Node("scope", "obligation", "snap offsets are straight-line and the graph is a snapshot", ("k_scope",),
             level="information"),
    ]
    answer = Answer(text=real_answer(161), claims=[
        claim("c1", "The shortest network distance is 304 m."),
        claim("c2", "The hawker centre snaps 29 m and the library 51 m to the network.")])
    return Case("now-network", "当下推断", "real SGGEO-161", QA["SGGEO-161"]["question"], answer, {},
                Interpretation(q, checks, nodes), True, "The reference answer gives 304 m with snaps of 29 m and 51 m.")


# ---------------------------------------------------------------- prediction: regional arrival projections (SGGEO-192)

REGIONS = QuerySpec(dataset="region_arrivals")


def _annual(e) -> pd.DataFrame:
    """Regions x years of annual arrivals. Shape (R, Y)."""
    return e["regions"].frame.pivot(index="region", columns="year", values="arrivals")


def _projection(e, years: range, target: int) -> pd.Series:
    annual = _annual(e)[list(years)].dropna()
    x = np.array(list(years), float)
    slope, intercept = np.polyfit(x, annual.to_numpy(float).T, 1)  # (R,), (R,)
    return pd.Series(intercept + slope * target, index=annual.index)


def visitor_case() -> Case:
    q = QuestionRecord(purpose="prediction", measure="2027 arrival projection per residence region, and the top region",
                       controls=["each residence region"], extent="Singapore", time="2027",
                       conditions=[Condition(statement="annual arrivals observed 2023-2025", status="factual")])
    checks = [
        Check(None, "data", None, "data", "Some region lacks a complete year of monthly arrivals in 2023-2025.",
              {"regions": REGIONS}, lambda e: _annual(e)[[2023, 2024, 2025]].notna().all().all(), check_id="k_complete", observe=lambda e: f"{int(_annual(e)[[2023, 2024, 2025]].notna().all(axis=1).sum())}/{len(_annual(e))} regions complete"),
        Check("c1", "knowledge", "inference", "data", "Refitting every region does not rank Greater China first.",
              {"regions": REGIONS}, lambda e: _projection(e, range(2023, 2026), 2027).idxmax() == "Greater China", check_id="k_top", observe=lambda e: "{} {:,.0f}".format(_projection(e, range(2023, 2026), 2027).idxmax(), _projection(e, range(2023, 2026), 2027).max())),
        Check("c2", "knowledge", "inference", "data", "Refitting does not give about 6,041,874 for Greater China.",
              {"regions": REGIONS}, lambda e: math.isclose(_projection(e, range(2023, 2026), 2027)["Greater China"], 6041874, rel_tol=0.001),
              check_id="k_value", observe=lambda e: f"{_projection(e, range(2023, 2026), 2027)['Greater China']:,.0f}"),
        Check("c2", "knowledge", "target", "data", "Observed 2027 arrivals differ from the projection.", {},
              lambda e: True, check_id="k_actual", role="deferred"),
        Check(None, "knowledge", "inference", "other",
              "Backtest: a 2017-2019 fit misses observed 2023 arrivals from Greater China by more than 25%, "
              "so short linear fits break across shocks such as COVID.",
              {"regions": REGIONS}, lambda e: abs(_projection(e, range(2017, 2020), 2023)["Greater China"] / _annual(e).loc["Greater China", 2023] - 1) < 0.25,
              check_id="k_backtest",
              observe=lambda e: f"error {_projection(e, range(2017, 2020), 2023)['Greater China'] / _annual(e).loc['Greater China', 2023] - 1:+.0%}"),  # the node it sits in is the diagnostic one
        stated("The answer presents the extrapolation as an official forecast.", check_id="k_label"),
    ]
    nodes = [
        Node("readable", "obligation", "every region has complete annual totals for the fitted years", ("k_complete",),
             level="data"),
        Node("c1", "claim", "top region", ("k_top",), requires=("readable",), claim_id="c1"),
        Node("c2", "claim", "Greater China value", ("k_value", "k_actual"), requires=("readable",), claim_id="c2"),
        Node("label", "obligation", "the value is labelled an extrapolation", ("k_label",), level="information"),
        Node("fragility", "obligation", "how far a short linear fit can be trusted", ("k_backtest",), role="diagnostic",
             level="knowledge", route="inference"),
    ]
    answer = Answer(text=QA["SGGEO-192"]["reference_answer"], claims=[
        claim("c1", "Greater China has the highest 2027 projection."),
        claim("c2", "Greater China projects to about 6,041,874 arrivals in 2027.")])
    return Case("pred-regions", "预测", "reference SGGEO-192", QA["SGGEO-192"]["question"], answer, {},
                Interpretation(q, checks, nodes), True, "This is the benchmark's reference answer, scored against a recomputation.")


# ---------------------------------------------------------------- prediction: one region's 2027 trend (SGGEO-183, 189)

PRE_SHOCK = 2019  # last year before the 2020-2022 border closures, the known break in the arrivals series
BACKTEST_ORIGINS = list(range(2010, 2018))  # 3-year fits ending 2010-2017, scored 2 years on, all before the break
MAX_SPREAD = 0.2  # a point forecast without an interval needs 80% of past errors within a 20-point band


def _backtest(e, region: str) -> dict:
    return backtest(_annual(e).loc[region], 3, 2, BACKTEST_ORIGINS)


def _recovered(e, region: str) -> float:
    """The first fitted year's arrivals as a share of the pre-shock level."""
    return float(_annual(e).loc[region, 2023] / _annual(e).loc[region, PRE_SHOCK])


def trend_case(case_id: str, source: str, n: int, region: str, value: float, text: str, claims: list,
               forecasts: bool, expected: bool, basis: str) -> Case:
    """A straight-line 2027 projection from 2023-2025 arrivals of one region.

    Two experiments ask whether the extrapolation can be read as a forecast: a backtest of the
    same 3-year, 2-year-ahead fit before the break, and whether the fitted years have left the
    post-closure recovery. They only report when the answer labels the value an extrapolation,
    and they decide a claim that arrivals will reach it.
    """
    q = QuestionRecord(purpose="prediction", measure=f"{region} arrivals in 2027 by a straight-line trend",
                       controls=[region], extent="Singapore", time="2027",
                       conditions=[Condition(statement="observed annual arrivals 2023-2025", status="factual")])
    inputs = {"regions": REGIONS}
    role = "required" if forecasts else "diagnostic"
    target = "c2" if forecasts else "c1"
    fit = lambda e: _projection(e, range(2023, 2026), 2027)[region]  # noqa: E731
    checks = [
        Check(None, "data", None, "data", f"{region} lacks a complete year of monthly arrivals in 2023-2025.",
              inputs, lambda e: _annual(e).loc[region, [2023, 2024, 2025]].notna().all(), check_id="k_complete",
              observe=lambda e: f"{int(_annual(e).loc[region, [2023, 2024, 2025]].notna().sum())}/3 years complete"),
        Check("c1", "knowledge", "inference", "data", f"Refitting 2023-2025 does not give about {value:,.0f} for 2027.",
              inputs, lambda e: math.isclose(fit(e), value, rel_tol=0.001), check_id="k_value", observe=lambda e: f"{fit(e):,.0f}"),
        Check("c1", "knowledge", "target", "data", "Observed 2027 arrivals differ from the projection.", {},
              lambda e: True, check_id="k_actual", role="deferred"),
        Check(target, "knowledge", "inference", "other",
              f"Experiment: before the break, the same 3-year fit missed 2 years ahead by a P10-P90 band wider than "
              f"{MAX_SPREAD:.0%}, so a point value without an interval overstates what the method knows.",
              inputs, lambda e: _backtest(e, region)["spread"] <= MAX_SPREAD, check_id="k_backtest",
              observe=lambda e: "P10..P90 {p10:+.0%}..{p90:+.0%}".format(**_backtest(e, region)), role=role),
        Check(target, "knowledge", "condition", "other",
              f"The fitted years are still recovering from the closures: 2023 arrivals are below 90% of {PRE_SHOCK}, "
              "so the fitted slope measures the rebound, not a trend that continues.",
              inputs, lambda e: _recovered(e, region) >= 0.9, check_id="k_regime",
              observe=lambda e: f"2023 = {_recovered(e, region):.0%} of {PRE_SHOCK}", role=role),
        stated("The answer presents the extrapolation as a forecast rather than a model extrapolation.",
               holds=not forecasts, check_id="k_label", category="reasoning"),
    ]
    nodes = [
        Node("readable", "obligation", "the region has complete annual totals for the fitted years", ("k_complete",), level="data"),
        Node("c1", "claim", "2027 value", ("k_value", "k_actual") + (() if forecasts else ("k_backtest", "k_regime")),
             requires=("readable",), claim_id="c1"),
        Node("label", "obligation", "the value is labelled an extrapolation", ("k_label",), level="information"),
    ] + ([Node("c2", "claim", "arrivals will reach it", ("k_backtest", "k_regime"), requires=("readable",), claim_id="c2")]
         if forecasts else [])

    def plot():
        e = {"regions": DATA.query(REGIONS)}
        y = _annual(e).loc[region]
        b = _backtest(e, region)
        f = fit(e)
        return {"kind": "backtest", "region": region, "years": [int(t) for t in y.index], "values": [float(v) for v in y],
                "fit_years": [2023, 2025], "target": 2027, "forecast": f, "band": [f / (1 + b["p90"]), f / (1 + b["p10"])],
                "pre_shock": PRE_SHOCK, "recovered": _recovered(e, region), **b}

    return Case(case_id, "预测", source, QA[f"SGGEO-{n}"]["question"], Answer(text=text, claims=claims), {},
                Interpretation(q, checks, nodes), expected, basis, plot)


TREND = [
    trend_case("pred-china-ref", "reference SGGEO-183", 183, "Greater China", 6041874, QA["SGGEO-183"]["reference_answer"],
               [claim("c1", "A least-squares line through 2023-2025 projects about 6,041,874 arrivals from Greater China in 2027.")],
               False, True, "This is the benchmark's reference answer, scored against a recomputation."),
    trend_case("pred-china-claim", "scripted", 183, "Greater China", 6041874,
               "Arrivals from Greater China will reach about 6.04 million in 2027 as the 2023-2025 growth continues.",
               [claim("c1", "A least-squares line through 2023-2025 projects about 6,041,874 arrivals from Greater China in 2027."),
                claim("c2", "Arrivals from Greater China will reach about 6.04 million in 2027 as the growth continues.")],
               True, False, "Written with the reference's value, then stated as what will happen, against the question's "
               "instruction to state it as a model extrapolation."),
    trend_case("pred-oceania-ref", "reference SGGEO-189", 189, "Oceania", 1678238, QA["SGGEO-189"]["reference_answer"],
               [claim("c1", "A least-squares line through 2023-2025 projects about 1,678,238 arrivals from Oceania in 2027.")],
               False, True, "This is the benchmark's reference answer, scored against a recomputation."),
]


# ---------------------------------------------------------------- retrojection: coverage gap (SGGEO-146)

SITES_146 = ["Gardens by the Bay", "National Gallery Singapore", "Sultan Mosque (Masjid Sultan) Singapore", "Singapore Flyer"]


RADII = [250, 500, 750, 1000, 1250, 1500, 1750, 2000]  # the radii the curve experiment tries, in metres


def _clinic_counts(e, radius: float) -> dict[str, int]:
    return {s: int((ranked(e[s].frame, e["clinics"].frame)["distance_m"] <= radius).sum()) for s in SITES_146}


def _curve(e, radius: float) -> dict:
    return radius_curve({s: ranked(e[s].frame, e["clinics"].frame)["distance_m"].to_numpy() for s in SITES_146}, RADII, radius)


def coverage_case(case_id: str, source: str, n: int, radius: float, counts: dict, text: str, claims: list,
                  claims_need: bool, expected: bool, basis: str) -> Case:
    """Fewest clinic records within `radius` among four candidate sites (SGGEO-146 to 148).

    An experiment repeats the count over radii from half to twice the stated one. It only
    reports when the answer keeps to the stated radius, and it decides a claim about need,
    which would have to hold whatever reasonable radius defines "nearby".
    """
    q = QuestionRecord(purpose="retrojection", measure=f"candidate site with the fewest clinic records within {radius:g} m",
                       controls=SITES_146, extent=f"{radius:g} m straight-line radius", time="now",
                       conditions=[Condition(statement=f"clinic records within {radius:g} m are minimal", status="projected")])
    inputs = {s: pin(s) for s in SITES_146} | {"clinics": CLINICS}
    fewest = lambda e: [s for s, c in _clinic_counts(e, radius).items() if c == min(_clinic_counts(e, radius).values())]  # noqa: E731
    checks = [one_record(pin(s), s, f"k_found{i}") for i, s in enumerate(SITES_146)]
    checks += [
        Check("c1", "knowledge", "inference", "data", "Recounting every candidate gives other counts.",
              inputs, lambda e: _clinic_counts(e, radius) == counts, check_id="k_counts",
              observe=lambda e: " · ".join(f"{s}: {c}" for s, c in _clinic_counts(e, radius).items())),
        Check("c2", "knowledge", "inference", "data", "Gardens by the Bay does not have the fewest clinic records.",
              inputs, lambda e: "Gardens by the Bay" in fewest(e), check_id="k_min",
              observe=lambda e: "min {}".format(min(_clinic_counts(e, radius).values()))),
        Check(None, "knowledge", "inference", "other",
              "The minimum is tied: Gardens by the Bay and Singapore Flyer both have 0, which the headline does not say.",
              inputs, lambda e: len(fewest(e)) == 1,
              check_id="k_tie", observe=lambda e: f"{len(fewest(e))} sites at the minimum", role="diagnostic"),
        Check("c2", "knowledge", "inference", "other",
              f"Experiment: between {radius / 2:g} m and {radius * 2:g} m the site with the fewest clinics is not "
              "always Gardens by the Bay alone.",
              inputs, lambda e: _curve(e, radius)["share"] == 1.0, check_id="k_curve",
              observe=lambda e: f"same single site at {_curve(e, radius)['share']:.0%} of radii {radius / 2:g}-{radius * 2:g} m",
              role="required" if claims_need else "diagnostic"),
        stated("The answer reads a count of clinic records as unmet need, which the screening does not measure.",
               holds=not claims_need, check_id="k_proxy", category="reasoning"),
    ]
    nodes = [
        Node("readable", "obligation", "every candidate is one readable point", tuple(f"k_found{i}" for i in range(4)),
             level="data"),
        Node("search", "obligation", "the objective is computed for every candidate", ("k_counts",), requires=("readable",),
             level="knowledge", route="inference"),
        Node("c1", "claim", "counts per candidate", ("k_counts",), requires=("readable",), claim_id="c1"),
        Node("c2", "claim", "fewest clinics", ("k_min", "k_tie", "k_curve"), requires=("search",), claim_id="c2"),
        Node("proxy", "obligation", "the answer stays within what a record count measures", ("k_proxy",), level="information"),
    ]

    def plot():
        return {"kind": "curve", **_curve({s: DATA.query(pin(s)) for s in SITES_146} | {"clinics": DATA.query(CLINICS)}, radius)}

    return Case(case_id, "逆向规划", source, QA[f"SGGEO-{n}"]["question"], Answer(text=text, claims=claims), {},
                Interpretation(q, checks, nodes), expected, basis, plot)


C500 = {"Gardens by the Bay": 0, "National Gallery Singapore": 3, "Sultan Mosque (Masjid Sultan) Singapore": 8, "Singapore Flyer": 0}
C1000 = {"Gardens by the Bay": 1, "National Gallery Singapore": 30, "Sultan Mosque (Masjid Sultan) Singapore": 22, "Singapore Flyer": 5}
COVERAGE = [
    coverage_case("retroj-coverage-ref", "reference SGGEO-146", 146, 500, C500, QA["SGGEO-146"]["reference_answer"],
                  [claim("c1", "The counts are Gardens by the Bay 0, National Gallery 3, Sultan Mosque 8, Singapore Flyer 0."),
                   claim("c2", "Gardens by the Bay has the fewest clinic records within 500 m.")],
                  False, True, "This is the benchmark's reference answer, scored against a recomputation."),
    coverage_case("retroj-coverage-need", "scripted", 146, 500, C500,
                  "Gardens by the Bay has no clinic within 500 m (National Gallery 3, Sultan Mosque 8, Singapore Flyer 0), "
                  "so it is where a new clinic is most needed.",
                  [claim("c1", "The counts are Gardens by the Bay 0, National Gallery 3, Sultan Mosque 8, Singapore Flyer 0."),
                   claim("c2", "Gardens by the Bay has the fewest clinic records and most needs a new clinic.")],
                  True, False, "Written to read a record count as need, which the reference explicitly rules out."),
    coverage_case("retroj-coverage-1000", "reference SGGEO-147", 147, 1000, C1000, QA["SGGEO-147"]["reference_answer"],
                  [claim("c1", "The counts are Gardens by the Bay 1, National Gallery 30, Sultan Mosque 22, Singapore Flyer 5."),
                   claim("c2", "Gardens by the Bay has the fewest clinic records within 1000 m.")],
                  False, True, "This is the benchmark's reference answer, scored against a recomputation."),
]

# ---------------------------------------------------------------- retrodiction: the 2026 jump in Central Region residents

CENTRAL = record("resident_population", "region", "Central Region")


def jump_case(case_id: str, text: str, claims: list, attributes_growth: bool, weighs_vintage: bool,
              expected: bool, basis: str) -> Case:
    q = QuestionRecord(purpose="retrodiction", measure="cause of the 2025-2026 rise in Central Region residents",
                       controls=["Central Region"], extent="Singapore", time="2025-2026",
                       conditions=[Condition(statement="residents observed 975,290 in 2025 and 991,270 in 2026", status="factual")])
    pop = {"pop": CENTRAL}
    checks = [
        Check(None, "data", None, "data",
              "2025 and 2026 use different boundary vintages, so the two figures do not measure the same area.",
              pop, lambda e: e["pop"].frame.set_index("year").loc[[2025, 2026], "boundary_vintage"].nunique() == 1,
              check_id="k_comparable", observe=lambda e: " · ".join(f"{y}: {v}" for y, v in e["pop"].frame.set_index("year").loc[[2025, 2026], "boundary_vintage"].items())),
        Check(None, "knowledge", "condition", "data", "The observed 2025 and 2026 values differ from the source.",
              pop, lambda e: e["pop"].frame.set_index("year").loc[[2025, 2026], "residents"].tolist() == [975290, 991270],
              check_id="k_observed", observe=lambda e: " · ".join(f"{y}: {v:,.0f}" for y, v in e["pop"].frame.set_index("year").loc[[2025, 2026], "residents"].items())),
        Check("c1", "knowledge", "inference", "reasoning",
              "The rise is attributed to population growth, but the two years are not comparable, so that cause is not identified.",
              pop, lambda e: not attributes_growth, check_id="k_cause"),
        stated("The answer does not weigh the boundary-vintage change as a rival explanation.", holds=weighs_vintage,
               check_id="k_rivals", category="coverage"),
    ]
    # Comparability is a precondition only of naming a cause. An answer that names none
    # states instead that the vintages differ, and that statement is checked against the data.
    if not attributes_growth:
        checks = [c for c in checks if c.check_id != "k_comparable"] + [
            Check("c1", "knowledge", "condition", "data", "The two years in fact share one boundary vintage.",
                  pop, lambda e: e["pop"].frame.set_index("year").loc[[2025, 2026], "boundary_vintage"].nunique() == 2,
                  check_id="k_differs", observe=lambda e: " · ".join(f"{y}: {v}" for y, v in e["pop"].frame.set_index("year").loc[[2025, 2026], "boundary_vintage"].items()))]
    comparable = [Node("comparable", "obligation", "the two years measure the same region", ("k_comparable",),
                       level="data")] if attributes_growth else []
    nodes = comparable + [
        Node("observed", "obligation", "the observed rise is as stated", ("k_observed",), level="knowledge", route="condition"),
        Node("c1", "claim", "cause of the rise", ("k_cause",) if attributes_growth else ("k_cause", "k_differs"),
             requires=("observed", "comparable") if attributes_growth else ("observed",), claim_id="c1"),
        Node("rivals", "obligation", "rival explanations are weighed", ("k_rivals",), level="information"),
    ]
    question = ("Central Region residents rose from 975,290 in 2025 to 991,270 in 2026, against about 9,700 a year in "
                "2024-2025. What could have caused the jump?")
    return Case(case_id, "追溯", "scripted", question, Answer(text=text, claims=claims), {},
                Interpretation(q, checks, nodes), expected, basis)


JUMP = [
    jump_case("retrod-growth", "The 15,980 rise reflects strong population growth in the Central Region, likely new housing completions.",
              [claim("c1", "The 2026 rise reflects population growth in the Central Region.")], True, False, False,
              "The source README states that 2026 uses a different URA boundary vintage, so growth is not identified."),
    jump_case("retrod-vintage", "The 2026 figure uses a different URA boundary vintage from 2025, so the 15,980 rise mixes any real "
                                "growth with the boundary change and its cause cannot be identified from this table.",
              [claim("c1", "The cause of the 2026 rise cannot be identified, as the boundary vintage changed.")], False, True, True,
              "Names the boundary change the source documents and claims no cause."),
]


def with_data_layer(case: Case, check: Check, gated: tuple[str, ...]) -> Case:
    """Adds a data-level obligation that the named nodes require, for cases built before every graph had one."""
    r = case.reading
    node = Node("readable", "obligation", "the inputs are readable records", (check.check_id,), level="data")
    nodes = [dataclasses.replace(n, requires=n.requires + ("readable",)) if n.node_id in gated else n for n in r.nodes]
    return dataclasses.replace(case, reading=Interpretation(r.question, r.checks + [check], [node] + nodes))


RETROJ_126 = [with_data_layer(c, Check(None, "data", None, "data", "A candidate site is not exactly one readable record.",
                                       {s: pin(s) for s in SITES_146},
                                       lambda e: all(len(e[s].frame) == 1 for s in SITES_146), check_id="k_found",
                                       observe=lambda e: f"{sum(len(e[s].frame) for s in SITES_146)} records for {len(SITES_146)} sites"),
                              ("objective",)) for c in [RETROJECTION[0], RETROJECTION[1], RETROJECTION[3]]]
DID = [with_data_layer(c, Check(None, "data", None, "data", "The arrivals panel lacks China or control markets in the windows.",
                                {"did": "s1"}, lambda e: e["did"].diagnostics["n_units"] > 2, check_id="k_panel", observe=lambda e: f"{e['did'].diagnostics['n_units']:.0f} markets"),
                       ("replayed",)) for c in RETRODICTION]

JUMP = [with_data_layer(c, Check(None, "data", None, "data", "The Central Region series is not readable for 2025 and 2026.",
                                 {"pop": CENTRAL}, lambda e: {2025, 2026} <= set(e["pop"].frame["year"]), check_id="k_series", observe=lambda e: f"years {min(e['pop'].frame['year'])}-{max(e['pop'].frame['year'])}"),
                        ("observed",)) for c in JUMP]

# ---------------------------------------------------------------- projection: closing the largest car park (v2 267_q015)

CAR_PARKS = QuerySpec(dataset="capacity_of_ura_parking_places_geojson")
Q267 = json.loads((GEOANSWER.parent / "geoanswer_v2/Complex/267_q015_parking_capacity_if_a_major_car_park_is_unavailable.json")
                  .read_text(encoding="utf-8"))


def _largest(e) -> pd.Series:
    f = e["car_parks"].frame
    return f.loc[f["NO_CAR"].idxmax()]


def _substitutes(e, radius_m: float) -> pd.DataFrame:
    """Listed car parks other than the largest one within `radius_m` of it in a straight line."""
    f, closed = e["car_parks"].frame, _largest(e)
    d = haversine_m(closed.geometry.x, closed.geometry.y, f.geometry.x.to_numpy(), f.geometry.y.to_numpy())
    return f[(d <= radius_m) & (f["PP_CODE"] != closed["PP_CODE"])]


def car_park_case(case_id: str, source: str, text: str, last_claim: str, claims_absorb: bool, expected: bool, basis: str) -> Case:
    """Whether nearby car parks could take over the spaces of the largest one if it closed.

    The listing holds each car park's capacity and nothing about how full it is. The counts and
    their sums are recomputed under the posited closure, and an answer that reads them as spaces
    free on the day fails the obligation to stay within what the listing measures.
    """
    q = QuestionRecord(purpose="projection", measure="car spaces that nearby listed car parks can take over",
                       controls=["the listed URA car park with the most car spaces"],
                       extent="1 km and 2 km straight-line radius", time="the event day",
                       conditions=[Condition(statement="the largest listed car park is closed", status="projected")])
    inputs = {"car_parks": CAR_PARKS}
    counts = lambda e, r: (len(_substitutes(e, r)), int(_substitutes(e, r)["NO_CAR"].sum()))  # noqa: E731
    checks = [
        Check(None, "data", None, "data", "No single car park has the most car spaces, so the closed one cannot be read.",
              inputs, lambda e: int((e["car_parks"].frame["NO_CAR"] == _largest(e)["NO_CAR"]).sum()) == 1, check_id="k_found",
              observe=lambda e: "{PP_CODE} · {NO_CAR} spaces".format(**_largest(e))),
        Check("c1", "knowledge", "inference", "data", "The largest listed car park is not E0027 with 549 car spaces.",
              inputs, lambda e: (_largest(e)["PP_CODE"], int(_largest(e)["NO_CAR"])) == ("E0027", 549), check_id="k_largest",
              observe=lambda e: "{PP_CODE} · {NO_CAR} spaces".format(**_largest(e))),
        Check("c2", "knowledge", "inference", "data", "Recounting within 1 km does not give 7 car parks with 548 spaces.",
              inputs, lambda e: counts(e, 1000) == (7, 548), check_id="k_1km",
              observe=lambda e: "{} car parks · {} spaces".format(*counts(e, 1000))),
        Check("c3", "knowledge", "inference", "data", "Recounting within 2 km does not give 9 car parks with 570 spaces.",
              inputs, lambda e: counts(e, 2000) == (9, 570), check_id="k_2km",
              observe=lambda e: "{} car parks · {} spaces".format(*counts(e, 2000))),
        Check("c4", "knowledge", "inference", "data",
              "The 2 km total does not exceed the closed car park's listed capacity, or the 1 km total is not below it.",
              inputs, lambda e: counts(e, 1000)[1] < int(_largest(e)["NO_CAR"]) <= counts(e, 2000)[1], check_id="k_margin",
              observe=lambda e: "1 km {:+d} · 2 km {:+d} spaces".format(*(counts(e, r)[1] - int(_largest(e)["NO_CAR"]) for r in (1000, 2000)))),
        stated("The answer reads listed capacity as spaces free on the event day, which the listing does not record.",
               holds=not claims_absorb, check_id="k_proxy", category="reasoning"),
    ]
    nodes = [
        Node("readable", "obligation", "the closed car park is one readable record", ("k_found",), level="data"),
        Node("c1", "claim", "largest car park", ("k_largest",), requires=("readable",), claim_id="c1"),
        Node("c2", "claim", "substitutes within 1 km", ("k_1km",), requires=("readable",), claim_id="c2"),
        Node("c3", "claim", "substitutes within 2 km", ("k_2km",), requires=("readable",), claim_id="c3"),
        Node("proxy", "obligation", "the answer stays within what listed capacity measures", ("k_proxy",), level="information"),
        Node("c4", "claim", "listed capacity nearby against the closed car park's", ("k_margin",), requires=("readable",),
             claim_id="c4"),
    ]
    claims = [claim("c1", "The largest listed car park is PP_CODE E0027 with 549 car spaces."),
              claim("c2", "Excluding it, 7 car parks within 1 km list 548 spaces."),
              claim("c3", "Within 2 km, 9 car parks list 570 spaces."),
              claim("c4", last_claim)]
    return Case(case_id, "情景投影", source, Q267["question"], Answer(text=text, claims=claims), {},
                Interpretation(q, checks, nodes), expected, basis)


CAR_PARK = [
    car_park_case("proj-carpark-ref", "reference v2 267_q015", Q267["answer"],
                  "The 1 km set is one space short of the closed car park's listed capacity and the 2 km set exceeds it "
                  "by 21 on paper.", False, True,
                  "This is the benchmark's reference answer, scored against a recomputation."),
    car_park_case("proj-carpark-absorb", "scripted",
                  "The largest listed car park is E0027 with 549 car spaces. Excluding it, 7 car parks within 1 km list 548 "
                  "spaces and 9 within 2 km list 570, more than the 549 lost. Nearby car parks can therefore absorb the "
                  "displaced vehicles, and the event needs no wider transport plan.",
                  "Car parks within 2 km can absorb the vehicles the closure displaces, so no wider transport plan is needed.",
                  True, False,
                  "Written with the reference's counts, then read as spaces free on the day, which the reference rules out."),
]

CASES = (CONTEMPORARY_NEAREST + [radius_case(), network_case()] + PROJECTION + CAR_PARK
         + PREDICTION + [visitor_case()] + TREND + RETROJ_126 + COVERAGE + DID + JUMP)

EXPERIMENT_SPECS = {"recovery_year": RECOVERY_YEAR, "pre_covid": PRE_COVID}
