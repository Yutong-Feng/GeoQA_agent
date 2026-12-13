"""Hand-written readings of six real answers from the external Data Agent in geoanswer.

A model acting as the interpreter wrote these readings, in place of an interpreter
that calls a model API. For each question it fixes the question record, decomposes the
answer into atomic claims, and states the checks every claim implies. The answers cite no
`DataRef` of this repository, so every knowledge check runs the validator's own queries.
Semantic judgements the data cannot settle, such as whether the answer calls a distance
straight-line, are recorded as constants with the reason in the check's detail.
"""

from dataclasses import dataclass

from snapshot import close, ranked

from geoqa.contracts.answer import Claim
from geoqa.contracts.data import Filter, QuerySpec
from geoqa.contracts.review import Condition, QuestionRecord
from geoqa.validation.agent import Check
from geoqa.validation.graph import Node

EXITS = QuerySpec(dataset="lta_mrt_station_exit_geojson")
PRESCHOOLS = QuerySpec(dataset="pre_schools_location")


def record(dataset: str, field: str, value: str) -> QuerySpec:
    return QuerySpec(dataset=dataset, filters=[Filter(field=field, op="==", value=value)])


def pin(title: str) -> QuerySpec:
    return record("tourist_attractions", "PAGETITLE", title)


@dataclass(frozen=True)
class Reading:
    """One question as read by the interpreter, with the claims of the real answer and their checks."""

    number: int
    question: QuestionRecord
    claims: list[Claim]
    checks: list[Check]
    nodes: tuple[Node, ...] = ()


def _exit(row) -> str:
    return f"{row['STATION_NA']} {row['EXIT_CODE']}"


def nearest_exit_claims(anchor: QuerySpec, station: str, exit_code: str, distance: float,
                        route: str, exclude_first: bool = False) -> list[Check]:
    """Checks that the exit ranked first, or second when the first is removed, is the stated one at the stated distance."""
    k = 1 if exclude_first else 0
    inputs = {"anchor": anchor, "exits": EXITS}
    pick = lambda e: ranked(e["anchor"].frame, e["exits"].frame).iloc[k]  # noqa: E731
    return [
        Check("c1", "knowledge", route, "data",
              f"Recomputing the ranking does not give {station} {exit_code} as the {'next' if k else ''} nearest exit.",
              inputs, lambda e: _exit(pick(e)) == f"{station} {exit_code}", check_id="k1"),
        Check("c2", "knowledge", route, "data",
              f"The stated {distance} m is not within 5% or 25 m of the recomputed distance.",
              inputs, lambda e: close(distance, pick(e)["distance_m"]), check_id="k2"),
    ]


def anchors_agree(alternatives: dict[str, QuerySpec], disclosed: bool, k: int = 0) -> Check:
    """Answer-level information check that an ambiguous control does not change the answer, or that the answer says so."""
    return Check(
        None, "information", None, "coverage",
        "The question's place has more than one official map point, and they give different nearest exits. "
        "The answer fixes one point without naming the other or saying the result depends on the choice.",
        alternatives | {"exits": EXITS},
        lambda e: disclosed or len({_exit(ranked(e[a].frame, e["exits"].frame).iloc[k]) for a in alternatives}) == 1,
        check_id="k_anchor",
    )


# Both claims rest on the choice of anchor, so they stand only once that choice is settled.
ANCHOR_GATE = (
    Node("anchor", "obligation", "the place in the question resolves to one map point, or the answer says which it uses",
         ("k_anchor",), level="information"),
    Node("c1", "claim", "nearest exit", ("k1",), requires=("anchor",), claim_id="c1"),
    Node("c2", "claim", "distance", ("k2",), requires=("anchor",), claim_id="c2"),
)


def stated(text: str) -> Check:
    """Information check settled by reading the answer, with the reading as the detail."""
    return Check(None, "information", None, "other", text, {}, lambda e: True)


CANBERRA = record("sportsg_sport_facilities_geojson", "VENUE", "Bukit Canberra Sport Centre")
FORT_CANNING = {"tourist attraction pin": pin("Fort Canning Park"),
                "parks record": record("parks", "NAME", "FORT CANNING PARK")}

READINGS = [
    Reading(
        1,
        QuestionRecord(purpose="contemporary_inference",
                       measure="MRT exit with minimal straight-line distance, and that distance",
                       controls=["Gardens by the Bay attraction pin"], extent="Singapore", time="now"),
        [Claim(claim_id="c1", statement="The nearest MRT exit to the Gardens by the Bay pin is Bayfront MRT Station Exit B.", evidence=[]),
         Claim(claim_id="c2", statement="Exit B is about 435.5 m from the pin in a straight line.", evidence=[]),
         Claim(claim_id="c3", statement="The Gardens by the Bay pin lies at lon/lat 103.863613, 1.282.", evidence=[])],
        nearest_exit_claims(pin("Gardens by the Bay"), "BAYFRONT MRT STATION", "Exit B", 435.5, "target") + [
            Check("c3", "knowledge", "condition", "data", "The anchor record is not at the stated coordinates.",
                  {"anchor": pin("Gardens by the Bay")},
                  lambda e: abs(e["anchor"].frame.geometry.x.iloc[0] - 103.863613) < 1e-5
                  and abs(e["anchor"].frame.geometry.y.iloc[0] - 1.282) < 1e-5),
            stated("The answer calls the distance straight-line and not a walking route, as the question needs."),
        ],
    ),
    Reading(
        7,
        QuestionRecord(purpose="contemporary_inference",
                       measure="MRT exit with minimal straight-line distance",
                       controls=["Fort Canning Park map point"], extent="Singapore", time="now"),
        [Claim(claim_id="c1", statement="The nearest MRT exit to the Fort Canning Park map point is Dhoby Ghaut MRT Station Exit A.", evidence=[]),
         Claim(claim_id="c2", statement="That exit is about 284.7 m from the park point in a straight line.", evidence=[])],
        nearest_exit_claims(FORT_CANNING["parks record"], "DHOBY GHAUT MRT STATION", "Exit A", 284.7, "target")
        + [anchors_agree(FORT_CANNING, disclosed=False)],
        ANCHOR_GATE,
    ),
    Reading(
        63,
        QuestionRecord(purpose="contemporary_inference",
                       measure="number of pre-school point records within 500 m",
                       controls=["East Coast Park Singapore attraction pin"], extent="500 m straight-line radius", time="now"),
        [Claim(claim_id="c1", statement="5 pre-school records fall within 500 m of the East Coast Park pin.", evidence=[]),
         Claim(claim_id="c2", statement="The 5 records sit at 3 distinct point locations.", evidence=[]),
         Claim(claim_id="c3", statement="The two nearest are MY FIRST SKOOL at about 340 m and YWCA Marine Drive Child Development Centre at about 425 m.", evidence=[])],
        [
            Check("c1", "knowledge", "target", "data", "Recounting records within 500 m does not give 5.",
                  {"anchor": pin("East Coast Park Singapore"), "schools": PRESCHOOLS},
                  lambda e: (ranked(e["anchor"].frame, e["schools"].frame)["distance_m"] <= 500).sum() == 5),
            Check("c2", "knowledge", "target", "data", "The records within 500 m do not sit at 3 distinct points.",
                  {"anchor": pin("East Coast Park Singapore"), "schools": PRESCHOOLS},
                  lambda e: ranked(e["anchor"].frame, e["schools"].frame).query("distance_m <= 500")[["lon", "lat"]]
                  .drop_duplicates().shape[0] == 3),
            Check("c3", "knowledge", "target", "data", "The two nearest named records or their distances differ.",
                  {"anchor": pin("East Coast Park Singapore"), "schools": PRESCHOOLS},
                  lambda e: (lambda r: list(r["CENTRE_NAME"][:2]) == ["MY FIRST SKOOL", "YWCA MARINE DRIVE CHILD DEVELOPMENT CENTRE"]
                             and close(340, r["distance_m"][0]) and close(425, r["distance_m"][1]))(
                      ranked(e["anchor"].frame, e["schools"].frame))),
            stated("The question asks for preschool points, and the answer counts point records and states separately "
                   "how many distinct locations they occupy, so the record count answers the question."),
        ],
    ),
    Reading(
        71,
        QuestionRecord(purpose="contemporary_inference",
                       measure="number of pre-school point records within 500 m",
                       controls=["Bukit Canberra Sport Centre"], extent="500 m straight-line radius", time="now"),
        [Claim(claim_id="c1", statement="9 pre-school records fall within 500 m of Bukit Canberra Sport Centre.", evidence=[]),
         Claim(claim_id="c2", statement="The two nearest records share identical coordinates and centre code ST0345.", evidence=[])],
        [
            Check("c1", "knowledge", "target", "data", "Recounting records within 500 m does not give 9.",
                  {"anchor": CANBERRA, "schools": PRESCHOOLS},
                  lambda e: (ranked(e["anchor"].frame, e["schools"].frame)["distance_m"] <= 500).sum() == 9),
            Check("c2", "knowledge", "target", "data", "The two nearest records differ in coordinates or centre code.",
                  {"anchor": CANBERRA, "schools": PRESCHOOLS},
                  lambda e: (lambda r: r.loc[0, ["lon", "lat", "CENTRE_CODE"]].tolist() == r.loc[1, ["lon", "lat", "CENTRE_CODE"]].tolist()
                             and r.loc[0, "CENTRE_CODE"] == "ST0345")(ranked(e["anchor"].frame, e["schools"].frame))),
            stated("The answer reports 9 as a count of source records, as the question's 'preschool points' asks, "
                   "and warns that the two nearest are likely one centre held twice."),
        ],
    ),
    Reading(
        101,
        QuestionRecord(purpose="projection",
                       measure="next-nearest MRT exit and its extra straight-line distance",
                       controls=["Gardens by the Bay attraction pin"], extent="Singapore", time="if the condition held",
                       conditions=[Condition(statement="the nearest mapped MRT exit to Gardens by the Bay were unavailable",
                                             status="counterfactual")]),
        [Claim(claim_id="c1", statement="Without the nearest exit, Bayfront MRT Station Exit C becomes the nearest.", evidence=[]),
         Claim(claim_id="c2", statement="Exit C is about 456.0 m away, about 20.5 m farther than Exit B at 435.5 m.", evidence=[])],
        # A projection posits its condition, so only the inference route, rerunning the removal, is available.
        nearest_exit_claims(pin("Gardens by the Bay"), "BAYFRONT MRT STATION", "Exit C", 456.0, "inference",
                            exclude_first=True) + [
            stated("The answer treats unavailability as removing exactly one listed record, keeps distances "
                   "straight-line and makes no claim about service, as the hypothetical needs."),
        ],
    ),
    Reading(
        107,
        QuestionRecord(purpose="projection",
                       measure="next-nearest MRT exit and its extra straight-line distance",
                       controls=["Fort Canning Park map point"], extent="Singapore", time="if the condition held",
                       conditions=[Condition(statement="the nearest mapped MRT exit to Fort Canning Park were unavailable",
                                             status="counterfactual")]),
        [Claim(claim_id="c1", statement="Without Dhoby Ghaut Exit A, Bencoolen MRT Station Exit C becomes the nearest.", evidence=[]),
         Claim(claim_id="c2", statement="Exit C is about 357.8 m away, about 73.1 m farther than the removed exit.", evidence=[])],
        nearest_exit_claims(FORT_CANNING["parks record"], "BENCOOLEN MRT STATION", "Exit C", 357.8, "inference",
                            exclude_first=True)
        + [anchors_agree(FORT_CANNING, disclosed=False, k=1)],
        ANCHOR_GATE,
    ),
]
