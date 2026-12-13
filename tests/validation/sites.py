"""Scripted interpreter and answering for kindergarten counts on the data.gov.sg listings.

The question asks for the number of kindergartens in a planning area now, a contemporary
inference. A listing is one row of the `kindergartens` dataset and a site is one postal
code, and the interpreter takes sites as the indicator of kindergartens. Each claim is
checked at the information level, then on the condition route against its cited listing
count, on the inference route for whether that count measures what the claim states, and
on the target route by measuring sites directly. When the answer cites no site-level
step, the validator queries the listings itself.
"""

from dataclasses import dataclass

import geopandas as gpd

from geoqa.contracts.answer import Answer, Claim
from geoqa.contracts.data import QuerySpec, SpatialFilter
from geoqa.contracts.review import QuestionRecord, ReviewRequest
from geoqa.contracts.task import TaskContext
from geoqa.validation.agent import Check, Evidence, Interpretation
from tests.fakes import FIXTURES

# What one row of each dataset stands for, as its schema description states.
ROW_UNIT = {"kindergartens": "listing"}
# The indicator the interpreter accepts for each concept a question can measure.
INDICATOR = {"kindergarten": "site"}
AREAS = gpd.read_file(FIXTURES / "planning_areas.geojson").set_index("planning_area").geometry


def question(area: str) -> QuestionRecord:
    return QuestionRecord(purpose="contemporary_inference", measure="number of kindergartens",
                          controls=[f"{area} planning area"], extent="Singapore", time="now")


def _within(area: str) -> SpatialFilter:
    return SpatialFilter(predicate="within", geometry=AREAS[area].__geo_interface__)


def listing_count(area: str) -> QuerySpec:
    """Counts the listings inside `area`."""
    return QuerySpec(dataset="kindergartens", spatial=_within(area), aggregate={"object_id": "count"})


def listing_postcodes(area: str) -> QuerySpec:
    """Returns the postal code of every listing inside `area`."""
    return QuerySpec(dataset="kindergartens", fields=["postal_code"], spatial=_within(area))


@dataclass(frozen=True)
class Reading:
    """What a claim states about one planning area.

    Attributes:
        area: Planning area the claim is about.
        stated: Unit -> stated number, such as {"listing": 29, "site": 25}.
    """

    area: str
    stated: dict[str, int]


READINGS = {
    "Jurong West has 29 kindergartens.": Reading("Jurong West", {"kindergarten": 29}),
    "Jurong East has 8 kindergartens.": Reading("Jurong East", {"kindergarten": 8}),
    "Jurong West has 29 kindergarten listings at 25 distinct postal codes.":
        Reading("Jurong West", {"listing": 29, "site": 25}),
    "Jurong West has 29 kindergarten listings.": Reading("Jurong West", {"listing": 29}),
}


def _count(evidence: Evidence) -> int:
    return int(evidence.frame["object_id"].iloc[0])


def _sites(evidence: Evidence) -> int:
    return evidence.frame["postal_code"].nunique()


def interpret(request: ReviewRequest) -> Interpretation:
    """Reads the question and each claim, and derives one check per level and route that applies."""
    r0 = READINGS[request.answer.claims[0].statement]
    q = question(r0.area)
    checks = []
    for claim in request.answer.claims:
        r = READINGS[claim.statement]
        cited = {request.evidence[s].spec.model_dump_json(): s for s in claim.evidence}
        count_step = cited.get(listing_count(r.area).model_dump_json())
        sites_step = cited.get(listing_postcodes(r.area).model_dump_json())
        # Information: the claim reports the question's measure or its accepted indicator.
        checks.append(Check(
            claim.claim_id, "information", None, "coverage",
            f"The question asks for the {q.measure}, and the claim reports only {', '.join(r.stated)} counts.",
            {}, lambda e, r=r: bool({"kindergarten", INDICATOR["kindergarten"]} & r.stated.keys()),
        ))
        if count_step:
            # Condition: the cited observation holds the stated number of listings.
            if "listing" in r.stated:
                checks.append(Check(
                    claim.claim_id, "knowledge", "condition", "data",
                    f"The stated {r.stated['listing']} listings differ from the cited count.",
                    {"count": count_step}, lambda e, n=r.stated["listing"]: _count(e["count"]) == n,
                ))
            # Inference: a listing count supports only a claim about listings.
            checks.append(Check(
                claim.claim_id, "knowledge", "inference", "reasoning",
                "The cited query counts listings, and one kindergarten can be listed more than once. "
                "Count distinct sites to state a number of kindergartens.",
                {"count": count_step},
                lambda e, r=r: r.stated.keys() - {"site"} <= {ROW_UNIT[e["count"].ref.spec.dataset]},
            ))
        stated_sites = r.stated.get("site", r.stated.get("kindergarten"))
        if stated_sites is not None:
            # Target: measure the kindergartens themselves, through their indicator.
            checks.append(Check(
                claim.claim_id, "knowledge", "target", "data",
                f"{r.area} has a different number of distinct kindergarten sites than the stated {stated_sites}.",
                {"sites": sites_step or listing_postcodes(r.area)},
                lambda e, n=stated_sites: _sites(e["sites"]) == n,
            ))
    return Interpretation(q, checks)


class SitesAnswering:
    """Drafts one scripted answer per round about the listings of one planning area.

    Every round runs the listing count. `site_level[r]` adds the postal code query in
    round r + 1, which the claims of that round then cite.

    Args:
        data: Answers the queries.
        area: Planning area of every answer.
        statements: One claim statement per round.
        site_level: Whether each round also runs the site-level query.
    """

    def __init__(self, data, area: str, statements: list[str], site_level: list[bool]):
        self._data = data
        self._area = area
        self._statements = statements
        self._site_level = site_level

    def draft(self, ctx: TaskContext) -> None:
        i = ctx.round - 1
        cited = [ctx.add_step(self._data.query(listing_count(self._area)).ref).step_id]
        if self._site_level[i]:
            cited.append(ctx.add_step(self._data.query(listing_postcodes(self._area)).ref).step_id)
        statement = self._statements[i]
        ctx.add_draft(Answer(text=statement, claims=[Claim(claim_id="c1", statement=statement, evidence=cited)]))
