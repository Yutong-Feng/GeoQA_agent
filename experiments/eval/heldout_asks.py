"""What each held-out question asks and its purpose, fixed before its reference answer was read."""

PURPOSE = {
    "256_q004_childcare_locations_under_a_family_service_centre_closure": "projection",
    "275_zion_playground": "projection",
}

ASKS = {
    "013_s209_bowling_near_our_tampines_hub": ["venue", "distance_m"],
    "005_s201_an_id_photo_near_bugis_junction": ["within_100", "nearest"],
    "122_s013_self_service_laundry_in_queenstown": ["laundromat"],
    "196_m026_orchard_bus_stop_matches": ["matched_50m", "unmatched"],
    "193_m021_punggol_preschool_proximity": ["matched"],
    "204_m081_chinatown_walking_loop": ["shortest_order", "legs"],
    "256_q004_childcare_locations_under_a_family_service_centre_closure":
        ["affected", "mean_added_m", "most_affected"],
    "252_tourist_attractions_without_a_nearby_listed_24_hour_aed":
        ["rank1.name", "rank1.aed", "rank1.m", "rank2.name", "rank3.name"],
    "275_zion_playground": ["both_increase", "a_only_total", "b_only_total", "a_alt_osm"],
}
