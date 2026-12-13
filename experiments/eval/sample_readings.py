"""Readings of the 12 sampled questions and the decomposition of each reference answer into claims.

A reading says what the question asks (its purpose and the parts an answer must cover) and
which recomputed fact each kind of claim is checked against. It is written from the question,
its exploration chain and the data, before any mutation exists, and is frozen by the digest
`run_eval.py` prints. Claude wrote these in place of a model-backed interpreter.

A claim is (claim_id, statement, fact key, value, kind). Tolerances follow how a value arises:
distances measured between mapped points (`m`) take the benchmark's 5% or 25 m, which absorbs
projection and point placement; values read or summed from data fields (`stated`) must match to
the precision they are stated with. That split was fixed on this development sample. `kind` picks the comparison in
`run_eval.py:matches`, and `value` is what the statement asserts about that fact.
"""

PURPOSE = {  # tagged by hand from the question form; the regex tags in audit.py were a first pass
    "283_q021_health_outreach_if_bishan_public_library_is_unavailable": "retrojection",
    "279_punggol_siblings": "retrojection",
}

# Parts of the question an answer must address, as fact keys. Coverage fails when a part has no claim.
ASKS = {
    "129_s045_bus_terminal_in_bugis": ["terminal"],
    "037_s004_veterinary_clinic_in_tiong_bahru": ["clinic"],
    "035_m080_aed_record_at_bishan_public_library": ["aed_id", "location", "hours"],
    "066_meeting_at_a_taxi_point_near_marine_parade_mrt": ["exit", "distance_m"],
    "182_m066_wi_fi_hotspots_near_libraries": ["leader", "leader_count", "runner_up"],
    "220_question_comparing_park_connector_loop_lengths": ["leader", "leader_records", "gap_m"],
    "224_childcare_and_kindergarten_options_near_central_public_library": ["childcare", "kindergarten", "gap_m"],
    "231_m164_healthier_dining_listings_around_orchard_station": ["gov_records", "osm_food"],
    "251_early_childhood_facilities_inside_dengue_clusters":
        ["rank1.locality", "rank1.preschools", "rank1.childcare", "rank1.cases",
         "rank2.locality", "rank3.locality"],
    "283_q021_health_outreach_if_bishan_public_library_is_unavailable": ["replacement", "increase_m"],
    "279_punggol_siblings": ["widest_window", "n_third_official_400", "n_next_mapped_400", "n_next_official_500"],
    "281_resale_supermarket": ["closest_supermarket", "cheapest_with_backup"],
}

GOLD = {
    "129_s045_bus_terminal_in_bugis": [
        ("c1", "The Bugis tile names Queen Street Terminal.", "terminal", "Queen Street Terminal", "name")],
    "037_s004_veterinary_clinic_in_tiong_bahru": [
        ("c1", "The Tiong Bahru tile lists The Animal Doctors.", "clinic", "The Animal Doctors", "name")],
    "035_m080_aed_record_at_bishan_public_library": [
        ("c1", "The matching AED record is 579841-001.", "aed_id", "579841-001", "name"),
        ("c2", "It is at Level 1 near the main entrance.", "location", "Level 1 near the main entrance", "words"),
        ("c3", "It is listed as open daily from 10:00 to 21:00.", "hours", "10:00 21:00", "times")],
    "066_meeting_at_a_taxi_point_near_marine_parade_mrt": [
        ("c1", "Exit 2 is the exit closest to an OSM taxi point.", "exit", "Exit 2", "name"),
        ("c2", "They are about 55 m apart.", "distance_m", 55, "m")],
    "182_m066_wi_fi_hotspots_near_libraries": [
        ("c1", "library@chinatown has the most hotspots within 300 m.", "leader", "library@chinatown", "name"),
        ("c2", "It has 13 hotspot points within 300 m.", "leader_count", 13, "count"),
        ("c3", "Bedok and Bishan Public Libraries tie for second.", "runner_up", "Bedok Public Library|Bishan Public Library", "names"),
        ("c4", "They have 9 each.", "runner_up_count", 9, "count")],
    "220_question_comparing_park_connector_loop_lengths": [
        ("c1", "Eastern Coastal Loop has the greatest cumulative length.", "leader", "Eastern Coastal Loop", "name"),
        ("c2", "It has 72 segment records.", "leader_records", 72, "count"),
        ("c3", "Its cumulative length is 91,793 m.", "leader_length_m", 91793, "stated"),
        ("c4", "Northern Explorer Loop is second.", "runner_up", "Northern Explorer Loop", "name"),
        ("c5", "The difference is 34,738 m.", "gap_m", 34738, "stated")],
    "224_childcare_and_kindergarten_options_near_central_public_library": [
        ("c1", "The nearest childcare centre is ICHIBAN MONTESSORI CHILDCARE CENTRE (PURVIS) PTE. LTD.", "childcare",
         "ICHIBAN MONTESSORI CHILDCARE CENTRE (PURVIS) PTE. LTD.", "name"),
        ("c2", "It is about 180 m away.", "childcare_m", 180, "m"),
        ("c3", "The nearest kindergarten is PCF Sparkletots Preschool @ Kampong Glam Blk 462 (DS).", "kindergarten",
         "PCF Sparkletots Preschool @ Kampong Glam Blk 462 (DS)", "name"),
        ("c4", "It is about 1,084 m away.", "kindergarten_m", 1084, "m"),
        ("c5", "The childcare centre is about 904 m closer.", "gap_m", 904, "m")],
    "231_m164_healthier_dining_listings_around_orchard_station": [
        ("c1", "The government file has 35 healthier-dining records within 400 m.", "gov_records", 35, "count"),
        ("c2", "The OSM snapshot has 89 food-place points within 400 m.", "osm_food", 89, "count"),
        ("c3", "39 of them are restaurants.", "osm_restaurant", 39, "count"),
        ("c4", "32 are cafes.", "osm_cafe", 32, "count"),
        ("c5", "27 government records lie within 35 m of an OSM food place.", "gov_matched_35m", 27, "count")],
    "251_early_childhood_facilities_inside_dengue_clusters": [
        ("c1", "The Ho Ching Road cluster ranks first.", "rank1.locality", "Ho Ching", "contains"),
        ("c2", "It holds 6 preschool records.", "rank1.preschools", 6, "count"),
        ("c3", "It holds 4 childcare records.", "rank1.childcare", 4, "count"),
        ("c4", "Its case count is 101.", "rank1.cases", 101, "count"),
        ("c5", "Bishan Street 12 ranks second.", "rank2.locality", "Bishan St 12", "contains"),
        ("c6", "Bishan Street 12 holds 9 records in total.", "rank2.total", 9, "count"),
        ("c7", "Woodlands Street 41 ranks third.", "rank3.locality", "Woodlands St 41", "contains")],
    "283_q021_health_outreach_if_bishan_public_library_is_unavailable": [
        ("c1", "Central Public Library should replace Bishan.", "replacement", "Central Public Library", "name"),
        ("c2", "Ten eldercare locations meet the clinic condition.", "targets", 10, "count"),
        ("c3", "The reach rises from 5.23 km at Bishan.", "bishan_reach_m", 5230, "m"),
        ("c4", "The increase is about 1.71 km.", "increase_m", 1710, "m"),
        ("c5", "Its nearest mapped bus stop is 73 m away.", "replacement_stop_m", 73, "m")],
    "279_punggol_siblings": [
        ("c1", "The third listed month has the widest choice.", "widest_window", "third", "name"),
        ("c2", "At 400 m the official exits give 5 centres in the third window.", "n_third_official_400", 5, "count"),
        ("c3", "At 400 m the official exits give 3 centres in the second window.", "n_next_official_400", 3, "count"),
        ("c4", "The mapped entrances give 4 centres in the second window.", "n_next_mapped_400", 4, "count"),
        ("c5", "At 500 m the official exits give 4 centres in the second window.", "n_next_official_500", 4, "count")],
    "281_resale_supermarket": [
        ("c1", "Block 334 has the shortest supermarket distance.", "closest_supermarket", "334", "name"),
        ("c2", "Its fallback supermarket is 384.3 m away.", "334_backup_m", 384.3, "m"),
        ("c3", "Block 503 has the lower four-room median among blocks with a backup.", "cheapest_with_backup", "503", "name"),
        ("c4", "Block 503's median is S$680,000.", "503_median", 680000, "stated"),
        ("c5", "Block 501's median is S$839,444.", "501_median", 839444, "stated")],
}
