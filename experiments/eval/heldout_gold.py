"""Decomposition of the held-out reference answers into claims, written after `heldout_asks.py` and `heldout_facts.py` were frozen."""

GOLD = {
    "013_s209_bowling_near_our_tampines_hub": [
        ("c1", "Sonic Bowl is the mapped bowling venue in the Tampines tile.", "venue", "Sonic Bowl", "name"),
        ("c2", "It is about 195 m from Our Tampines Hub.", "distance_m", 195, "m")],
    "005_s201_an_id_photo_near_bugis_junction": [
        ("c1", "There is a photo booth within 100 m.", "within_100", 1, "count"),
        ("c2", "The closest mapped photo booth is Photo-Me.", "nearest", "Photo-Me", "name"),
        ("c3", "It is about 58 m from the Bugis Junction map point.", "nearest_m", 58, "m")],
    "122_s013_self_service_laundry_in_queenstown": [
        ("c1", "The Queenstown tile lists Paragon Laundromat.", "laundromat", "Paragon Laundromat", "name")],
    "196_m026_orchard_bus_stop_matches": [
        ("c1", "Fifteen of the 18 OSM bus-stop points have an LTA point within 50 m.", "matched_50m", 15, "count"),
        ("c2", "The remaining OSM stops are 09037, 13159 and 09149.", "unmatched", "09037|13159|09149", "names")],
    "193_m021_punggol_preschool_proximity": [
        ("c1", "Sparkletots Preschool and PCF Sparkletots Preschool meet the 100 m condition.", "matched",
         "Sparkletots Preschool|PCF Sparkletots Preschool", "names")],
    "204_m081_chinatown_walking_loop": [
        ("c1", "The computed loop is approximately 1.048 km.", "loop_m", 1048, "m"),
        ("c2", "Temple-first and food-centre-first tie at the reported precision.", "shortest_order", "tie", "name")],
    "256_q004_childcare_locations_under_a_family_service_centre_closure": [
        ("c1", "62 childcare records have Care Corner FSC (Queenstown) as their nearest centre.", "affected", 62, "count"),
        ("c2", "Removing it raises their mean nearest-centre distance by about 1,113 m.", "mean_added_m", 1113, "m"),
        ("c3", "The largest example is DAYSTAR CHILD DEVELOPMENT CENTRE.", "most_affected", "DAYSTAR CHILD DEVELOPMENT CENTRE", "name"),
        ("c4", "Its nearest centre was about 652 m away.", "most_before_m", 652, "m"),
        ("c5", "It becomes about 2,820 m.", "most_after_m", 2820, "m"),
        ("c6", "SCC@Hoy Fatt becomes the nearest remaining centre.", "most_replacement", "SCC@Hoy Fatt", "name")],
    "252_tourist_attractions_without_a_nearby_listed_24_hour_aed": [
        ("c1", "Kusu Island is farthest from a matching AED record.", "rank1.name", "Kusu Island, Singapore", "name"),
        ("c2", "Its nearest record is Cape Royale, Level 1 Management Office.", "rank1.aed", "Cape Royale", "name"),
        ("c3", "It is about 3,144 m away.", "rank1.m", 3144, "m"),
        ("c4", "Night Safari is second.", "rank2.name", "Night Safari, Singapore", "name"),
        ("c5", "River Safari is third.", "rank3.name", "River Safari Singapore", "name")],
    "275_zion_playground": [
        ("c1", "The combined 500 m area holds 2,678 private dwelling units.", "baseline_units", 2678, "stated"),
        ("c2", "Project A only gives 3,848.", "a_only_total", 3848, "stated"),
        ("c3", "Project B only gives 3,288.", "b_only_total", 3288, "stated"),
        ("c4", "Both give 4,458.", "both_total", 4458, "stated"),
        ("c5", "The closest remaining OSM playground is about 696 m from A.", "a_alt_osm_m", 696, "m"),
        ("c6", "Official record 477013 is about 199 m from A.", "a_official_m", 199, "m"),
        ("c7", "The two projects total 1,780 planned units.", "both_increase", 1780, "stated")],
}
