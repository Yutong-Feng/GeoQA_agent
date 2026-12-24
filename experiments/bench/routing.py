"""Lists the Singapore questions whose solution chain mentions walking, routes or networks, and which of them need routing.

A keyword match does not mean a question needs a network: some state that they measure map
proximity, and others mention walking as an exercise or a crosswalk of addresses. `ROUTED`
holds the questions whose reference answer routes on a pedestrian or bicycle network, read
from their chains. No registered method routes, so their routed claims are expected to stay
UNKNOWN.

Usage: python routing.py
"""

import re

from questions import questions
from singapore import ROOT, SUBSET

MENTIONS = re.compile(r"walk|route|network|path|shortest|dijkstra|travel time", re.I)
STRAIGHT = re.compile(r"straight[- ]line|haversine|euclidean|great[- ]circle", re.I)
ROUTED = {
    "Single/062_osm_s1_coffee_near_the_national_gallery", "Single/064_osm_s4_mrt_station_for_the_science_centre",
    "Meidum/204_m081_chinatown_walking_loop", "Meidum/217_osm_m2_a_step_free_walk_to_the_botanic_gardens",
    "Meidum/218_osm_m3_alternatives_when_a_pharmacy_is_closed",
    "Meidum/219_osm_m4_toilet_and_playground_access_across_east_coast_park",
    "Complex/242_c002_choosing_between_two_cycling_plans", "Complex/249_osm_c1_a_short_chinatown_walking_loop",
    "Complex/250_osm_c2_comparing_cycling_routes_to_east_coast_park",
    "Complex/262_q010_pool_alternatives_if_toa_payoh_is_unavailable", "Complex/280_pearl_shelters",
}


def main() -> None:
    items = questions(ROOT, [SUBSET])
    mentions = [q for q in items if MENTIONS.search(q["exploration_chain"])]
    routed = [q for q in mentions if q["id"].removeprefix(f"{SUBSET}/") in ROUTED]
    if len(routed) != len(ROUTED):
        raise ValueError(f"{len(ROUTED) - len(routed)} routed questions are not among the keyword matches")
    straight = [q for q in mentions if q not in routed and STRAIGHT.search(q["exploration_chain"])]
    print(f"{len(items)} questions, {len(mentions)} mention walking, routes or networks")
    print(f"{len(routed)} need routing ({len(routed) / len(items):.1%} of all), {len(straight)} state straight-line "
          f"distance, {len(mentions) - len(routed) - len(straight)} match a keyword without measuring a route")


if __name__ == "__main__":
    main()
