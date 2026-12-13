"""Recomputed facts for the held-out sample, written from each question, its exploration chain and the data.

Written and frozen before the reference answers of these questions were read, so the
checks cannot lean on them. Conventions as in `facts.py`.
"""

import numpy as np
import pandas as pd

from facts import OSM, dist, norm, pts


def _osm(o, tile: str, col: str, value: str):
    return o[(o["tile"] == tile) & (o[col] == value)] if col in o else o.iloc[0:0]


def _node(o, osm_id: str):
    hit = o[o["osm_id"].astype(str) == osm_id]
    assert len(hit) == 1, (osm_id, len(hit))
    return hit


def _tile_box(o, tile: str):
    """Bounds of every feature of one OSM tile, as (xmin, ymin, xmax, ymax) metres."""
    return o[o["tile"] == tile].total_bounds


def _inside(frame, box):
    p = pts(frame)
    return frame[(p[:, 0] >= box[0]) & (p[:, 0] <= box[2]) & (p[:, 1] >= box[1]) & (p[:, 1] <= box[3])]


# ---------------------------------------------------------------- Simple

def q013(e) -> dict:
    o = e["osm"]
    hub, venues = _node(o, "410477186"), _osm(o, "tampines", "leisure", "bowling_alley")
    d = dist(pts(hub), pts(venues))[0]
    return {"venue": venues["name"].iloc[d.argmin()], "distance_m": float(d.min())}


def q005(e) -> dict:
    o = e["osm"]
    origin, booths = _node(o, "2863808039"), _osm(o, "bugis", "amenity", "photo_booth")
    d = dist(pts(origin), pts(booths))[0]
    return {"nearest": str(booths["name"].iloc[d.argmin()]), "nearest_m": float(d.min()), "within_100": int((d <= 100).sum())}


def q122(e) -> dict:
    hit = _osm(e["osm"], "queenstown", "shop", "laundry")
    return {"laundromat": sorted(hit["name"].dropna())}


# ---------------------------------------------------------------- Medium

def q196(e) -> dict:
    o, lta = e["osm"], e["bus_stops"]
    stops = _osm(o, "orchard", "highway", "bus_stop")
    near = _inside(lta, _tile_box(o, "orchard"))
    d = dist(pts(stops), pts(near)).min(axis=1)
    far = stops.assign(d=d)[d > 50].sort_values("d")
    return {"osm_stops": len(stops), "matched_50m": int((d <= 50).sum()),
            "unmatched": sorted(far["ref"].astype(str)), "unmatched_m": [float(x) for x in far["d"]]}


def q193(e) -> dict:
    o, gov = e["osm"], e["kindergartens"]
    mine = _osm(o, "punggol", "amenity", "kindergarten")
    near = _inside(gov, _tile_box(o, "punggol"))
    d = dist(pts(mine), pts(near))
    j = d.argmin(axis=1)
    ok = d.min(axis=1) <= 100
    return {"osm_points": len(mine), "matched": sorted(mine["name"][ok]),
            "pairs": {n: (near["NAME"].iloc[k], float(m)) for n, k, m, keep in zip(mine["name"], j, d.min(axis=1), ok) if keep}}


def q204(e) -> dict:
    raise NotImplementedError("needs a pedestrian routing service, which the data package does not hold")


# ---------------------------------------------------------------- Complex

def q256(e) -> dict:
    fsc, cc = e["fsc"], e["childcare"]
    d = dist(pts(cc), pts(fsc))
    target = [i for i, n in enumerate(fsc["NAME"]) if "carecorner" in norm(n) and "queenstown" in norm(n)]
    assert len(target) == 1, target
    t = target[0]
    mine = d.argmin(axis=1) == t
    before = d[mine].min(axis=1)
    rest = np.delete(d[mine], t, axis=1)
    others = fsc.drop(index=fsc.index[t])
    after, repl = rest.min(axis=1), rest.argmin(axis=1)
    added = after - before
    k = added.argmax()
    return {"affected": int(mine.sum()), "mean_added_m": float(added.mean()),
            "most_affected": cc["NAME"][mine].iloc[k], "most_before_m": float(before[k]), "most_after_m": float(after[k]),
            "most_replacement": others["NAME"].iloc[repl[k]]}


def q252(e) -> dict:
    att, aed = e["attractions"], e["aeds"]
    open_ = aed[aed["OPERATING_HOURS"] == "Mon - Sun 00:00-23:59;"]
    d = dist(pts(att), pts(open_))
    none = (d <= 500).sum(axis=1) == 0
    t = pd.DataFrame({"name": att["PAGETITLE"].to_numpy(), "m": d.min(axis=1),
                      "aed": open_["AED_ID"].to_numpy()[d.argmin(axis=1)]})[none].sort_values("m", ascending=False).head(3)
    return {f"rank{i + 1}": {"name": r.name, "aed": r.aed, "m": float(r.m)} for i, r in enumerate(t.itertuples(index=False))}


def q275(e) -> dict:
    sites, du, o, parks = e["sites"], e["dwellings"], e["osm"], e["parks"]
    a = sites[sites["OBJECTID"].astype(str) == "23539"]  # Zion Road (Parcel A)
    b = sites[sites["OBJECTID"].astype(str) == "23538"]  # Zion Road (Parcel B)
    chosen = o[o["osm_id"].astype(str).isin(["11279316027", "1217311252"])]
    assert len(a) == len(b) == 1 and len(chosen) == 2
    union = chosen.geometry.buffer(500).union_all()
    base = int(du[du.within(union)]["DU"].astype(float).sum())
    ua, ub = int(a["HOUSING_UN"].iloc[0]), int(b["HOUSING_UN"].iloc[0])
    play = o[(o["leisure"] == "playground") & ~o.index.isin(chosen.index)]
    official = parks[parks["OBJECTID"].astype(str) == "477013"]
    out = {"baseline_units": base, "both_total": base + ua + ub, "a_only_total": base + ua, "b_only_total": base + ub,
           "both_increase": ua + ub}
    for tag, parcel in (("a", a), ("b", b)):
        g = parcel.geometry.iloc[0]
        dd = play.distance(g)
        out[f"{tag}_alt_osm"] = str(play["osm_id"].loc[dd.idxmin()])
        out[f"{tag}_alt_osm_m"] = float(dd.min())
        out[f"{tag}_official_m"] = float(official.distance(g).iloc[0])
    return out


INPUTS = {
    "013_s209_bowling_near_our_tampines_hub": {"osm": OSM},
    "005_s201_an_id_photo_near_bugis_junction": {"osm": OSM},
    "122_s013_self_service_laundry_in_queenstown": {"osm": OSM},
    "196_m026_orchard_bus_stop_matches": {"osm": OSM, "bus_stops": "lta_bus_stop"},
    "193_m021_punggol_preschool_proximity": {"osm": OSM, "kindergartens": "kindergartens"},
    # Walking legs need a pedestrian routing service, which the snapshot Data Agent does not serve.
    "204_m081_chinatown_walking_loop": {"osm": OSM, "routing": "osm_pedestrian_routing"},
    "256_q004_childcare_locations_under_a_family_service_centre_closure":
        {"fsc": "family_services_geojson", "childcare": "child_care_services"},
    "252_tourist_attractions_without_a_nearby_listed_24_hour_aed":
        {"attractions": "tourist_attractions", "aeds": "public_access_aeds"},
    "275_zion_playground": {"sites": "ura_sale_sites_2025", "dwellings": "ura_private_dwelling_units_q4_2022",
                            "osm": OSM, "parks": "park_facilities"},
}
FACTS = {q: globals()["q" + q[:3]] for q in INPUTS}
