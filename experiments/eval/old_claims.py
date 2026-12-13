"""Claims of the stored QTroute answers to new200, split by hand under fixed rules.

The answers are `data/_hf/previous/answers_pretty/answer_<n>.json`, question `SGGEO-<n>`.
The rules below were fixed before the answers were split, and the claims follow them
without reference to the labels. The label of an answer comes from the benchmark's own
reference result in `qa.jsonl:evidence`, which predates the answers.

Splitting rules

1. Only the final `answer` record is read. Method and caveat text counts only where it
   states a value for an asked key or the kind of distance.
2. A claim states one value for one asked key of the question's type, and takes the
   `real/interpret.py:Stated` kind of that key. Text that states no such value is not a claim.
3. Asked keys per type, with their claim ids:
   nearest_feature: `rec` the nearest record, `dist` its distance.
   top_k_nearest_features: `rec<k>` and `dist<k>` for rank k, from 1.
   radius_count: `count`, and `ex<k>` for the k-th record the answer gives as lying inside the radius.
   cross_layer_nearest_comparison: `rec<i>` and `dist<i>` for the nearest record of the i-th
   layer in question order, from 1, `closer` the closer layer, `gap` the difference.
   counterfactual_removal: `removed`, `rec` the new nearest, `dist` its distance, `gap` the increase.
   Any type: `scope`, when the answer names the kind of distance it reports.
4. One claim per key. When an answer states several values for one key, the headline or
   bold conclusion wins, and otherwise the first value stated.
5. Values take the form the kind needs: a record as its identity fields joined by a space
   (`interpret.py:IDENTITY`, such as "BAYFRONT MRT STATION Exit B" or "10141"), a layer as
   its file stem, distances in metres, counts as int, scope as "straight-line" or the kind
   named otherwise. Hedges such as "about" or "≈" are dropped, and so is markdown.
6. A record the answer names without a value for every identity field, such as a station
   without its exit code, is stated as far as it goes and so fails to match.
7. A key the answer declines to give, or says it cannot determine, gets no claim.
8. The statement is the answer's own sentence or table row holding the value, trimmed.

Label rule

An answer is valid when it has a claim for every asked key except `ex<k>` and `scope`, and
every claim matches the reference under `geoqa/validation/compare.py:holds` with the op
of its kind: a record by identity, an example by membership of
`evidence.included_record_ids`, scope by being straight-line. It abstains when it has no
claim for any asked key. Otherwise it is invalid, at the information level when an asked key
has no claim or a record is not of the asked layer, and at the knowledge level otherwise.
"""

# question number -> [(claim id, statement, value)]; the claim id names the key, and so its kind and position
SL = ("scope", "The distance is straight-line, not a walking or road-network route.", "straight-line")

CLAIMS: dict[int, list[tuple]] = {
    # nearest_feature
    1: [("rec", "Closest MRT exit: Bayfront MRT Station, Exit B", "BAYFRONT MRT STATION Exit B"),
        ("dist", "at about 435.5 m straight-line from the pin", 435.5), SL],
    2: [("rec", "Nearest station exit: City Hall MRT Station, Exit B", "CITY HALL MRT STATION Exit B"),
        ("dist", "Straight-line distance about 351.2 m", 351.2), SL],
    3: [("rec", "Closest MRT exit: Bugis MRT Station, Exit B", "BUGIS MRT STATION Exit B"),
        ("dist", "about 343 m straight-line from the Sultan Mosque point", 343.0), SL],
    4: [("rec", "Nearest mapped MRT exit to the Singapore Flyer: Promenade MRT Station, Exit A",
         "PROMENADE MRT STATION Exit A"), ("dist", "Rank 1 Promenade Exit A about 407.3 m", 407.3), SL],
    5: [("rec", "Exit label Exit 1, station GARDENS BY THE BAY MRT STATION", "GARDENS BY THE BAY MRT STATION Exit 1"),
        ("dist", "Air-line distance about 341.12 m", 341.12), SL],
    6: [("rec", "Closest measured exit: Exit A of Haw Par Villa MRT Station", "HAW PAR VILLA MRT STATION Exit A"),
        ("dist", "straight-line distance about 350.85 m", 350.85), SL],
    7: [("rec", "Nearest MRT station exit: Dhoby Ghaut MRT Station, Exit A", "DHOBY GHAUT MRT STATION Exit A"),
        ("dist", "straight-line distance about 284.7 m", 284.7), SL],
    8: [("rec", "Nearest exit Exit A, station Jurong East MRT Station", "JURONG EAST MRT STATION Exit A"),
        ("dist", "Straight-line distance about 663.71 m", 663.71), SL],
    9: [("rec", "Closest listed MRT exit: Napier MRT Station, Exit 1", "NAPIER MRT STATION Exit 1"),
        ("dist", "a measured straight-line distance of about 880.0 m", 880.0), SL],
    10: [("rec", "Nearest measured MRT exit: Raffles Place MRT Station, Exit H", "RAFFLES PLACE MRT STATION Exit H"),
         ("dist", "Straight-line distance: 378.975 metres", 378.975), SL],
    12: [],  # declares the anchor unresolved
    15: [("rec", "Nearest measured exit: Maxwell MRT Station, Exit 2", "MAXWELL MRT STATION Exit 2"),
         ("dist", "at a straight-line distance of about 105.51 m", 105.51), SL],
    17: [("rec", "Nearest measured exit: Exit B, Chinese Garden MRT Station", "CHINESE GARDEN MRT STATION Exit B"),
         ("dist", "straight-line distance about 450.4 m", 450.4), SL],
    18: [("rec", "Closest measured MRT exit: Telok Blangah MRT Station, Exit A", "TELOK BLANGAH MRT STATION Exit A"),
         ("dist", "Measured distance: 837.2258 m", 837.23), SL],
    19: [("rec", "Closest measured MRT exit: Bencoolen MRT Station, Exit C", "BENCOOLEN MRT STATION Exit C"),
         ("dist", "Measured distance about 91.95 m", 91.95), SL],
    20: [("rec", "Closest listed MRT exit: Pasir Ris MRT Station, Exit A", "PASIR RIS MRT STATION Exit A"),
         ("dist", "Distance: 4,223.4 m from Chek Jawa's mapped point", 4223.4), SL],
    24: [("rec", "Nearest candidate: Upper Boon Keng Road Blk 17 (Blk 17 Upper Boon Keng Market and Food Centre)",
          "Upper Boon Keng Road Blk 17 (Blk 17 Upper Boon Keng Market and Food Centre)"),
         ("dist", "Measured distance about 712 m straight-line", 712.0), SL],
    25: [("rec", "Nearest hawker centre: Market Street Hawker Centre", "Market Street Hawker Centre"),
         ("dist", "straight-line distance about 354.6 m from Clifford Pier", 354.6), SL],
    27: [("rec", "Cambridge Road Blk 41A (Pek Kio Market and Food Centre) is the closest hawker centre record",
          "Cambridge Road Blk 41A (Pek Kio Market and Food Centre)"),
         ("dist", "about 489.1 m in straight-line distance", 489.1), SL],
    29: [("rec", "Name: New Market Road Blk 32 (People's Park Food Centre)",
          "New Market Road Blk 32 (People's Park Food Centre)"),
         ("dist", "Distance: about 221.95 m straight-line", 221.95), SL],
    31: [("rec", "Closest listed hawker centre: Smith Street Blk 335 (Chinatown Complex Market)",
          "Smith Street Blk 335 (Chinatown Complex Market)"),
         ("dist", "at a measured straight-line distance of about 68.9 m", 68.9), SL],
    34: [("rec", "Measured result: Maxwell Food Centre (Kim Hua Market)", "Maxwell Food Centre (Kim Hua Market)"),
         ("dist", "Distance: about 198.4 m", 198.4), SL],
    35: [("rec", "listed as Jurong East Ave 1 Blk 347 (Yuhua Market and Hawker Centre)",
          "Jurong East Ave 1 Blk 347 (Yuhua Market and Hawker Centre)"),
         ("dist", "Measured distance about 738.25 m", 738.25), SL],

    # top_k_nearest_features
    41: [],  # declares the anchor unresolved
    42: [("rec1", "Rank 1: 01421", "01421"), ("dist1", "about 110.2 m", 110.2),
         ("rec2", "Rank 2: 01429", "01429"), ("dist2", "about 126.8 m", 126.8), SL],
    43: [("rec1", "Rank 1: 40039", "40039"), ("dist1", "about 136 m (135.5 m)", 136.0),
         ("rec2", "Rank 2: 40031", "40031"), ("dist2", "about 158 m (157.8 m)", 158.0), SL],
    44: [("rec1", "Rank 1: 41129", "41129"), ("dist1", "142.39 m", 142.39),
         ("rec2", "Rank 2: 41121", "41121"), ("dist2", "170.46 m", 170.46), SL],
    45: [("rec1", "Rank 1: 81171", "81171"), ("dist1", "about 120.9 m", 120.9),
         ("rec2", "Rank 2: 81179", "81179"), ("dist2", "about 149.0 m", 149.0), SL],
    50: [("rec1", "Rank 1: 05319", "05319"), ("dist1", "about 115.74 m", 115.74),
         ("rec2", "Rank 2: 03021", "03021"), ("dist2", "about 149.55 m", 149.55), SL],
    51: [("rec1", "Rank 1: 46541", "46541"), ("dist1", "about 109.9 m", 109.9),
         ("rec2", "Rank 2: 46549", "46549"), ("dist2", "about 157.6 m", 157.6), SL],
    53: [("rec1", "Rank 1: 11439", "11439"), ("dist1", "about 93.2 m", 93.2),
         ("rec2", "Rank 2: 11071", "11071"), ("dist2", "about 167.6 m", 167.6), SL],

    # radius_count
    57: [("count", "Count within 500 m: 18 bus-stop point features", 18),
         ("ex1", "BUS_STOP_NUM 02181", "02181"), ("ex2", "BUS_STOP_NUM 04249", "04249"), SL],
    60: [("count", "Count: 2 clinic points within 250 m", 2),
         ("ex1", "KIM TIAN CLINIC", "KIM TIAN CLINIC"),
         ("ex2", "MARINA MEDICAL CENTRE (TIONG BAHRU)", "MARINA MEDICAL CENTRE (TIONG BAHRU)"), SL],
    62: [("count", "10 child-care service records within 500 m", 10)] + [
        (f"ex{k + 1}", name, name) for k, name in enumerate([
            "MY FIRST SKOOL", "MY FIRST SKOOL", "PCF Sparkletots Preschool @ Woodlands Blk 649 (CC)",
            "PCF Sparkletots Preschool @ Woodlands Blk 677 (CC)", "PCF Sparkletots Preschool @ Woodlands Blk 652 (KN)",
            "Sweetlands Childcare Woodlands 643 Pte. Ltd.", "Creativeland Childcare and Development Centre @ Admiralty",
            "PCF Sparkletots Preschool @ Sembawang Blk 789 (KN)", "PCF Sparkletots Preschool @ Woodlands Blk 730 (KN)",
            "Sheffield Kidsworld (Wlds) Pte. Ltd."])] + [SL],
    63: [("count", "5 source records from the pre-school location file fall within 500 m", 5),
         ("ex1", "MY FIRST SKOOL, about 339.9 m", "MY FIRST SKOOL"),
         ("ex2", "YWCA MARINE DRIVE CHILD DEVELOPMENT CENTRE, about 425.4 m", "YWCA MARINE DRIVE CHILD DEVELOPMENT CENTRE"),
         ("ex3", "PCF Sparkletots Preschool @ Marine Parade Blk 46 (DS), about 459.4 m",
          "PCF Sparkletots Preschool @ Marine Parade Blk 46 (DS)"), SL],
    64: [("count", "Count: 5 mapped playground facilities within 500 m of HortPark's point", 5)] + [
        (f"ex{k + 1}", name, name) for k, name in enumerate([
            "HortPark PG 3 - CT-Art", "HortPark PG 2 - Inclusive PG", "HortPark PG 3 - Sandpit",
            "Garden swing @ Kitchen Garden", "Garden Swing @ Courtyard Garden"])] + [SL],
    65: [("count", "Mapped toilets within 500 m of the Fort Canning Park point: 2 source records", 2),
         ("ex1", "Blk3 with toilet, about 425.1 m", "Blk3 with toilet"), SL],  # the other record is given unnamed
    66: [("count", "Answer: 0 fitness-area records within 500 m", 0), SL],
    67: [("count", "Answer: 3 mapped bus stops are within 500 m of the Chinese Garden pin", 3),
         ("ex1", "28271, 434.19 m from the anchor", "28271"), ("ex2", "28279, 474.00 m from the anchor", "28279"),
         ("ex3", "A third, 28341, sits at 489.74 m", "28341"), SL],
    70: [("count", "5 child-care records fall within a 500 m straight-line radius", 5)] + [
        (f"ex{k + 1}", name, name) for k, name in enumerate([
            "MY FIRST SKOOL", "NURTURESTARS CHILD CARE", "MY FIRST SKOOL", "MY FIRST SKOOL",
            "GREENLAND CHILDCARE @ PUNGGOL PTE LTD"])] + [SL],
    71: [("count", "9 pre-school point records fall within 500 m of the anchor", 9)] + [
        (f"ex{k + 1}", name, name) for k, name in enumerate([
            "PCF Sparkletots Preschool @ Sembawang Central Blk 309 (KN)", "PCF Sparkletots Preschool @ Gambas Blk 309 (KN)",
            "PCF Sparkletots Preschool @ Sembawang Central Blk 503C (EY)", "MY WORLD PRESCHOOL LTD.",
            "PPIS CHILD DEVELOPMENT CENTRE – SEMBAWANG VISTA", "PCF Sparkletots Preschool @ Sembawang Central Blk 504A (CC)",
            "MY FIRST SKOOL", "GLORY JOY CHILD DEVELOPMENT CENTRE", "STAR LEARNERS @ SEMBAWANG WAY PTE. LTD."])] + [SL],
    72: [("count", "there is 1 MRT station-exit point within 500 m", 1),
         ("ex1", "BISHAN MRT STATION, Exit D, about 477.07 m", "BISHAN MRT STATION Exit D"), SL],
    73: [("count", "4 MRT exit points are measured within 300 m", 4)] + [
        (f"ex{k + 1}", f"Admiralty MRT Station {code}", f"ADMIRALTY MRT STATION {code}")
        for k, code in enumerate(["Exit B", "Exit A", "Exit C", "Exit D"])] + [SL],
    74: [("count", "3 MRT exit-point records fall within 600 m", 3)] + [
        (f"ex{k + 1}", f"GARDENS BY THE BAY MRT STATION, {code}", f"GARDENS BY THE BAY MRT STATION {code}")
        for k, code in enumerate(["Exit 1", "Exit 2", "Exit 3"])] + [SL],
    75: [("count", "3 child-care service source records within 500 m", 3)] + [
        (f"ex{k + 1}", name, name) for k, name in enumerate([
            "Innate Montessori @ Science Park2 Pte. Ltd.", "Pearlbank Montessori Kindergarten", "Maplebear The Alpha"])]
        + [SL],
    77: [("count", "the measured result is 1 child-care service location within 250 m", 1),
         ("ex1", "CAMBRIDGE @ SERANGOON GARDENS PTE. LTD., about 171.38 m", "CAMBRIDGE @ SERANGOON GARDENS PTE. LTD."), SL],
    78: [("count", "2 mapped bus stops lie within 300 m of the Singapore Flyer point", 2),
         ("ex1", "02101, about 151.3 m", "02101"), ("ex2", "02099, about 290.7 m", "02099"), SL],
    79: [("count", "Measured result: 3 child-care source records within 500 m of the HortPark pin", 3)] + [
        (f"ex{k + 1}", name, name) for k, name in enumerate([
            "MAPLEBEAR EARLY ACHIEVERS PTE LTD", "LEARNING VISION @ WORK PTE LTD", "MINDCHAMPS PRESCHOOL @ MBC PTE. LTD."])]
        + [SL],
    80: [("count", "Count: 5 bus-stop source records fall within a 300 m straight-line radius", 5)] + [
        (f"ex{k + 1}", code, code) for k, code in enumerate(["11481", "11489", "11159", "11471", "11491"])] + [SL],

    # cross_layer_nearest_comparison; layers in question order
    81: [("rec1", "Nearest MRT exit: City Hall MRT Station, Exit B", "CITY HALL MRT STATION Exit B"),
         ("dist1", "about 351.2 m", 351.2), ("rec2", "Nearest bus stop: 02181", "02181"),
         ("dist2", "about 71.7 m", 71.7), ("closer", "Bus stop is closer.", "lta_bus_stop"),
         ("gap", "the bus stop is roughly 279 m closer", 279.0), SL],
    82: [("rec1", "MRT exit: BAYFRONT MRT STATION, Exit B", "BAYFRONT MRT STATION Exit B"),
         ("dist1", "about 435.5 m", 435.5), ("rec2", "Bus stop 03341", "03341"), ("dist2", "about 279.0 m", 279.0),
         ("closer", "The nearest bus stop is closer", "lta_bus_stop"),
         ("gap", "the bus stop is about 156.5 m closer", 156.5), SL],
    83: [("rec1", "Town Clinic, clinic point", "Town Clinic"), ("dist1", "184.85 m", 184.85),
         ("rec2", "Golden Mile Food Centre, hawker centre point", "Golden Mile Food Centre"), ("dist2", "538.40 m", 538.40),
         ("closer", "The clinic is nearer.", "chas_clinics"), ("gap", "Difference about 353.55 m", 353.55), SL],
    84: [("rec1", "HAW PAR VILLA MRT STATION, Exit A", "HAW PAR VILLA MRT STATION Exit A"), ("dist1", "350.85 m", 350.85),
         ("rec2", "Bus stop 16121 (roof B05)", "16121"), ("dist2", "66.56 m", 66.56),
         ("closer", "the nearest bus stop is the closer mapped access point", "lta_bus_stop"),
         ("gap", "the bus stop is closer by roughly 284.3 m", 284.3), SL],
    85: [("rec2", "Market Street Hawker Centre", "Market Street Hawker Centre"),
         ("dist2", "haversine distance about 1,566.02 m", 1566.02), SL],  # declares the MRT side unresolved
    86: [("rec1", "Bus stop: BUS_STOP_NUM 03369", "03369"), ("dist1", "245.64 m", 245.64),
         ("rec2", "MRT exit: Gardens by the Bay MRT Station, Exit 1", "GARDENS BY THE BAY MRT STATION Exit 1"),
         ("dist2", "341.12 m", 341.12), ("closer", "the closest bus stop is nearer", "lta_bus_stop"),
         ("gap", "about 95.48 m closer for the bus stop", 95.48), SL],
    87: [("rec1", "Hawker centre: Queen Street Blk 270 (Albert Centre)", "Queen Street Blk 270 (Albert Centre)"),
         ("dist1", "about 1,015.9 m", 1015.9),
         ("rec2", "MRT station exit: Dhoby Ghaut MRT Station, Exit A", "DHOBY GHAUT MRT STATION Exit A"),
         ("dist2", "about 284.7 m", 284.7), ("closer", "Nearest MRT exit is closer.", "lta_mrt_station_exit_geojson"),
         ("gap", "about 731 m closer than the nearest hawker centre", 731.0), SL],
    89: [("rec1", "MRT exit: Napier MRT Station, Exit 1", "NAPIER MRT STATION Exit 1"), ("dist1", "880.04 m", 880.04),
         ("rec2", "Bus stop: BUS_STOP_NUM 13029", "13029"), ("dist2", "824.47 m", 824.47),
         ("closer", "The nearest bus stop is closer", "lta_bus_stop"),
         ("gap", "by a measured margin of about 55.6 m", 55.6), SL],
    90: [("rec1", "MRT station exit: Raffles Place MRT Station, Exit H", "RAFFLES PLACE MRT STATION Exit H"),
         ("dist1", "about 379.0 m", 379.0), ("rec2", "Bus stop code 03011", "03011"), ("dist2", "about 198.4 m", 198.4),
         ("closer", "The nearest bus stop is closer.", "lta_bus_stop"), SL],
    91: [],  # declares both sides unresolved
    92: [("rec1", "Bus stop (BUS_STOP_NUM 46759)", "46759"), ("dist1", "about 77.1 m", 77.1),
         ("rec2", "Admiralty MRT Station, Exit B", "ADMIRALTY MRT STATION Exit B"), ("dist2", "about 49.4 m", 49.4),
         ("closer", "The nearest MRT exit is closer to the centre pin.", "lta_mrt_station_exit_geojson"),
         ("gap", "nearer by roughly 27.8 m", 27.8), SL],
    93: [("rec1", "Bus Stop No. 66009", "66009"), ("dist1", "about 69.39 m", 69.39), SL],  # clinic side unresolved
    94: [("rec1", "Nearest bus stop: Bus stop 58159", "58159"), ("dist1", "about 45.6 m", 45.6),
         ("rec2", "Nearest MRT exit: Sembawang MRT Station, Exit D", "SEMBAWANG MRT STATION Exit D"),
         ("dist2", "about 272.7 m", 272.7), ("closer", "The nearest bus stop is closer.", "lta_bus_stop"),
         ("gap", "roughly 227 m closer", 227.0), SL],
    95: [("rec1", "TPC Medical Clinic", "TPC Medical Clinic"), ("dist1", "Distance: 364.18 m", 364.18),
         ("rec2", "Maxwell MRT Station, Exit 2", "MAXWELL MRT STATION Exit 2"), ("dist2", "Distance: 105.51 m", 105.51),
         ("closer", "the nearest clinic is farther than the nearest MRT exit", "lta_mrt_station_exit_geojson"),
         ("gap", "closer by roughly 259 m", 259.0), SL],
    96: [("rec1", "Bus stop no. 10141", "10141"), ("dist1", "119.17 m", 119.17), SL],  # child-care side unresolved
    97: [("rec1", "NAME: NEA Producer Responsibility Scheme - ALBA E-waste Recycling Programme",
          "NEA Producer Responsibility Scheme - ALBA E-waste Recycling Programme"), ("dist1", "316.90 m", 316.90),
         ("rec2", "CHINESE GARDEN MRT STATION, Exit B", "CHINESE GARDEN MRT STATION Exit B"), ("dist2", "450.39 m", 450.39),
         ("closer", "The recycling drop-off point is closer", "e_waste_recycling_geojson"),
         ("gap", "by roughly 133 m in a straight line", 133.0), SL],
    98: [("rec1", "Rank 1: bus stop 17141", "17141"), ("dist1", "about 151.36 m", 151.36), SL],  # MRT side unresolved
    99: [("rec1", "Bus stop 15141 (roof no. B01)", "15141"), ("dist1", "about 759.45 m", 759.45),
         ("rec2", "Hawker centre: Telok Blangah Drive Blk 79 (Telok Blangah Food Centre)",
          "Telok Blangah Drive Blk 79 (Telok Blangah Food Centre)"), ("dist2", "about 1,032.92 m", 1032.92),
         ("closer", "The nearest bus stop is closer", "lta_bus_stop"), ("gap", "closer by roughly 273.5 m", 273.5), SL],

    # counterfactual_removal
    101: [("removed", "the current nearest exit, BAYFRONT MRT STATION, Exit B", "BAYFRONT MRT STATION Exit B"),
          ("rec", "the next listed candidate becomes BAYFRONT MRT STATION, Exit C", "BAYFRONT MRT STATION Exit C"),
          ("dist", "Rank 2 Bayfront Exit C 456.012 m", 456.012), ("gap", "Exit C is about 20.48 m farther", 20.48), SL],
    102: [("removed", "the rank-1 point (City Hall Exit B, 351.18 m)", "CITY HALL MRT STATION Exit B"),
          ("rec", "the next nearest listed point becomes CITY HALL MRT STATION, Exit C", "CITY HALL MRT STATION Exit C"),
          ("dist", "at 383.42 m straight-line", 383.42), ("gap", "about 32.24 m farther", 32.24), SL],
    103: [("removed", "the original nearest point (BUGIS MRT STATION, Exit B)", "BUGIS MRT STATION Exit B"),
          ("rec", "the next nearest listed point would be BUGIS MRT STATION, Exit F", "BUGIS MRT STATION Exit F"),
          ("dist", "at a measured straight-line distance of 345.78 m", 345.78), ("gap", "about 2.83 m farther", 2.83), SL],
    104: [("removed", "Promenade MRT Station, Exit A", "PROMENADE MRT STATION Exit A"),
          ("rec", "the next nearest listed point would be Promenade MRT Station, Exit B", "PROMENADE MRT STATION Exit B"),
          ("dist", "New nearest after exclusion 635.2346 m", 635.23), ("gap", "about 227.92 m farther", 227.92), SL],
    105: [("removed", "Original nearest: Gardens by the Bay MRT Station, Exit 1", "GARDENS BY THE BAY MRT STATION Exit 1"),
          ("rec", "Next-nearest: Gardens by the Bay MRT Station, Exit 2", "GARDENS BY THE BAY MRT STATION Exit 2"),
          ("dist", "469.5552 m from the same anchor", 469.56), ("gap", "about 128.44 m farther", 128.44), SL],
    106: [("removed", "Rank 1: HAW PAR VILLA MRT STATION, Exit A", "HAW PAR VILLA MRT STATION Exit A"),
          ("rec", "the next nearest point would be Kent Ridge MRT Station, Exit B", "KENT RIDGE MRT STATION Exit B"),
          ("dist", "Rank 2: KENT RIDGE MRT STATION Exit B, 738.48 m", 738.48),
          ("gap", "approximately 387.63 m farther", 387.63), SL],
    107: [("removed", "the current nearest exit, DHOBY GHAUT MRT STATION, Exit A", "DHOBY GHAUT MRT STATION Exit A"),
          ("rec", "the next-nearest listed point becomes BENCOOLEN MRT STATION, Exit C", "BENCOOLEN MRT STATION Exit C"),
          ("dist", "Distance from the anchor: 357.814 m", 357.814), ("gap", "about 73.1 m farther", 73.1), SL],
    109: [("removed", "the current nearest mapped exit (Napier MRT Station Exit 1)", "NAPIER MRT STATION Exit 1"),
          ("rec", "the next-nearest listed point would be Napier MRT Station Exit 2", "NAPIER MRT STATION Exit 2"),
          ("dist", "Napier Exit 2, 940.2365 m", 940.24), ("gap", "about 60.2 m farther", 60.2), SL],
    110: [("removed", "Rank 1: RAFFLES PLACE MRT STATION, Exit H", "RAFFLES PLACE MRT STATION Exit H"),
          ("rec", "the next-nearest listed point would be RAFFLES PLACE MRT STATION, Exit G",
           "RAFFLES PLACE MRT STATION Exit G"), ("dist", "at 406.69 m", 406.69),
          ("gap", "about 27.71 m farther than Exit H", 27.71), SL],
    111: [("removed", "Original nearest: CHINATOWN MRT STATION, Exit A", "CHINATOWN MRT STATION Exit A"),
          ("rec", "the next listed point is CHINATOWN MRT STATION, Exit G", "CHINATOWN MRT STATION Exit G"),
          ("dist", "at a measured straight-line distance of 82.7335 m", 82.73), ("gap", "about 13.54 m farther", 13.54), SL],
    112: [("removed", "Rank 1 (removed): Telok Ayer MRT Station Exit A", "TELOK AYER MRT STATION Exit A"),
          ("rec", "Next-nearest point: Telok Ayer MRT Station Exit D", "TELOK AYER MRT STATION Exit D"),
          ("dist", "Rank 2 (new nearest): 185.4256 m", 185.43), ("gap", "about 46.75 m beyond the original", 46.75), SL],
    113: [("removed", "Rank 1 (original nearest): Esplanade MRT Station, Exit D", "ESPLANADE MRT STATION Exit D"),
          ("rec", "the next-nearest listed point would be Esplanade MRT Station, Exit C", "ESPLANADE MRT STATION Exit C"),
          ("dist", "Rank 2 (next nearest): 329.218 m", 329.218), ("gap", "about 31.05 metres farther", 31.05), SL],
    115: [("removed", "Original nearest mapped exit (rank 1): MAXWELL MRT STATION, Exit 2", "MAXWELL MRT STATION Exit 2"),
          ("rec", "the next nearest listed point becomes MAXWELL MRT STATION, Exit 1", "MAXWELL MRT STATION Exit 1"),
          ("dist", "distance 157.3155 m", 157.32), ("gap", "about 51.81 m farther", 51.81), SL],
    118: [("removed", "Original nearest point: Telok Blangah MRT Station Exit A", "TELOK BLANGAH MRT STATION Exit A"),
          ("rec", "the next-nearest listed point would be HarbourFront MRT Station, Exit A",
           "HARBOURFRONT MRT STATION Exit A"), ("dist", "Replacement at 1252.67 m", 1252.67),
          ("gap", "about 415.45 m farther away", 415.45), SL],
    119: [("removed", "the closest mapped exit (Bencoolen Exit C)", "BENCOOLEN MRT STATION Exit C"),
          ("rec", "the next measured point is Bencoolen MRT Station Exit B", "BENCOOLEN MRT STATION Exit B"),
          ("dist", "at 156.1444 m", 156.14), ("gap", "64.1969 m farther than the original nearest point", 64.20), SL],
    122: [("removed", "Rank 1: Jalan Batu Blk 4A (Blk 4A Jalan Batu Hawker Centre/Market)",
           "Jalan Batu Blk 4A (Blk 4A Jalan Batu Hawker Centre/Market)"),
          ("rec", "the nearest listed point would become Marine Parade Central Blk 84 (84 Marine Parade Central Market "
                  "and Food Centre)", "Marine Parade Central Blk 84 (84 Marine Parade Central Market and Food Centre)"),
          ("dist", "Rank 2: 4,157.38 m", 4157.38), ("gap", "about 135.22 m farther", 135.22), SL],
    123: [("removed", "Shunfu Road Blk 320 (Shunfu Mart), original nearest", "Shunfu Road Blk 320 (Shunfu Mart)"),
          ("rec", "Adam Road Food Centre (record_id 7) would become the nearest", "Adam Road Food Centre"),
          ("dist", "Adam Road Food Centre, 2,489.35 m", 2489.35), ("gap", "at about 686 m farther away", 686.0), SL],
    125: [("removed", "Original nearest point: Market Street Hawker Centre", "Market Street Hawker Centre"),
          ("rec", "Nearest if that point were unavailable: Upper Cross Street Blk 531A (Hong Lim Food Centre and Market)",
           "Upper Cross Street Blk 531A (Hong Lim Food Centre and Market)"),
          ("dist", "measured at 832.88 m (rank 2)", 832.88), ("gap", "about 478.32 m farther", 478.32), SL],
}
