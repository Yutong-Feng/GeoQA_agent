"""Claims of the external answers in data/api/answers.jsonl, split by hand under fixed rules.

The rules below were fixed before any answer but one was read (QTroute on 066, read to learn
the response format), and the claims follow them without reference to the labels. The label
of an external answer comes from the reference decomposition in `sample_readings.py:GOLD` and
`heldout_gold.py:GOLD`, which predate the external answers.

Splitting rules

1. Only `result.answer` is read. Method, limitation and caveat text counts only where it states
   a value for a fact key.
2. A claim states a value for one fact key of the question's reference decomposition, and takes
   that key's kind. Text that states no such value is not a claim, since no reading can check it.
3. One claim per key. When an answer states several values for one key, the headline or bold
   conclusion wins, and otherwise the first value stated.
4. Values are normalised as the kind needs: markdown stripped from names, counts as int,
   distances in metres (km times 1000), money as a number. Hedges such as "about" or "≈" are dropped.
5. A key the answer declines to give, or says it cannot determine, gets no claim.
6. The statement is the answer's own sentence or table row holding the value, trimmed.
7. Claim ids follow the order of the reference decomposition's keys, so `c1` of an external
   answer and of the reference concern the same key.

Label rule

An answer is valid when it has a claim for every key in the question's ASKS and each of its
claims matches the reference value of the same key under `run_eval.py:matches`. Otherwise it is
invalid, at the information level when an asked key has no claim, and at the knowledge level
when every asked key is covered but some claim does not match.
"""

# (question id, algorithm) -> [(claim_id, statement, fact key, value, kind)]
CLAIMS: dict[tuple[str, str], list[tuple]] = {
    ("283_q021_health_outreach_if_bishan_public_library_is_unavailable", "qtroute"): [],
    ("224_childcare_and_kindergarten_options_near_central_public_library", "qtroute"): [
        ("c1", "Child care centre: ICHIBAN MONTESSORI CHILDCARE CENTRE (PURVIS) PTE. LTD.", "childcare",
         "ICHIBAN MONTESSORI CHILDCARE CENTRE (PURVIS) PTE. LTD.", "name"),
        ("c2", "The childcare centre is 180.32 m away.", "childcare_m", 180.32, "m"),
        ("c3", "Kindergarten: PCF Sparkletots Preschool @ Kampong Glam Blk 462 (DS)", "kindergarten",
         "PCF Sparkletots Preschool @ Kampong Glam Blk 462 (DS)", "name"),
        ("c4", "The kindergarten is 1083.61 m away.", "kindergarten_m", 1083.61, "m"),
        ("c5", "The childcare centre is ~903 m closer (903.29 m).", "gap_m", 903.29, "m")],
    ("035_m080_aed_record_at_bishan_public_library", "qtroute"): [],
    ("066_meeting_at_a_taxi_point_near_marine_parade_mrt", "qtroute"): [
        ("c1", "Answer: Exit 6.", "exit", "Exit 6", "name"),
        ("c2", "Exit 6 is approximately 147 m from the nearest LTA-mapped taxi point.", "distance_m", 147.2, "m")],
    # Each answer below declares every asked part unresolved and states no value for any fact key.
    ("281_resale_supermarket", "qtroute"): [],
    ("182_m066_wi_fi_hotspots_near_libraries", "qtroute"): [],
    ("231_m164_healthier_dining_listings_around_orchard_station", "qtroute"): [],  # its counts are label filters, not the 400 m counts asked
    ("129_s045_bus_terminal_in_bugis", "qtroute"): [],
    ("037_s004_veterinary_clinic_in_tiong_bahru", "qtroute"): [],
    ("204_m081_chinatown_walking_loop", "qtroute"): [],
    ("196_m026_orchard_bus_stop_matches", "qtroute"): [],
    ("193_m021_punggol_preschool_proximity", "qtroute"): [],
    ("013_s209_bowling_near_our_tampines_hub", "qtroute"): [],
    ("122_s013_self_service_laundry_in_queenstown", "qtroute"): [],
}
