"""Recomputes, from the geoanswer v2 snapshots, the facts each sampled question asks for.

Each function follows the question and the dataset's own exploration chain, never an answer,
so the facts it returns can judge any answer, the reference one included. Distances are
straight-line metres in SVY21 (EPSG:3414), Singapore's projected grid.
"""

import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
from snapshot import _flatten  # noqa: E402

SOURCE = Path(__file__).resolve().parents[2] / "data/geoanswer_v2/source_data"
OSM = "osm_singapore_selected_features_2026-11-26"
SVY21 = 3414


def load(name: str) -> gpd.GeoDataFrame | pd.DataFrame:
    """One snapshot by file stem: vector data projected to SVY21 with KML attributes flattened, tables as read."""
    if (SOURCE / f"{name}.csv").exists():
        return pd.read_csv(SOURCE / f"{name}.csv", low_memory=False)
    return _flatten(gpd.read_file(SOURCE / f"{name}.geojson")).to_crs(SVY21)


def pts(frame: gpd.GeoDataFrame) -> np.ndarray:
    """Representative points as (N, 2) metres, so polygons and lines count at a point inside them."""
    g = frame.geometry.representative_point()
    return np.c_[g.x.to_numpy(), g.y.to_numpy()]


def dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(A, 2), (B, 2) -> (A, B) Euclidean metres."""
    return np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


# ---------------------------------------------------------------- Simple

def q129(e) -> dict:
    o = e["osm"]
    hit = o[(o["tile"] == "bugis") & (o["amenity"] == "bus_station") & o["name"].notna()]
    return {"terminal": sorted(hit["name"])}


def q037(e) -> dict:
    o = e["osm"]
    hit = o[(o["tile"] == "tiong_bahru") & (o["amenity"] == "veterinary") & o["name"].notna()]
    return {"clinic": sorted(hit["name"])}


def q035(e) -> dict:
    a = e["aeds"]
    hit = a[a["BUILDING_NAME"].map(norm).str.contains("bishanpubliclibrary")]
    return {"aed_id": sorted(hit["AED_ID"]), "location": sorted(hit["AED_LOCATION_DESCRIPTION"]),
            "hours": sorted(hit["OPERATING_HOURS"])}


def q066(e) -> dict:
    x, taxi = e["exits"], e["taxi"]
    x = x[x["STATION_NA"].str.contains("MARINE PARADE", case=False)]
    d = dist(pts(x), pts(taxi))
    i, j = np.unravel_index(d.argmin(), d.shape)
    return {"exit": x["EXIT_CODE"].iloc[i], "distance_m": float(d[i, j]),
            "taxi_point": str(taxi["ref"].iloc[j]) if "ref" in taxi else str(taxi["osm_id"].iloc[j])}


# ---------------------------------------------------------------- Medium

def q182(e) -> dict:
    o, h = e["osm"], e["hotspots"]
    lib = o[(o["amenity"] == "library") & o["name"].notna()]
    n = (dist(pts(lib), pts(h)) <= 300).sum(axis=1)
    counts = pd.Series(n, index=lib["name"].to_numpy()).groupby(level=0).max().sort_values(ascending=False)
    top, second = counts.iloc[0], counts[counts < counts.iloc[0]].iloc[0]
    return {"leader": sorted(counts[counts == top].index), "leader_count": int(top),
            "runner_up": sorted(counts[counts == second].index), "runner_up_count": int(second)}


def q220(e) -> dict:
    p = e["loops"]
    g = p.groupby("PCN_LOOP").agg(records=("PCN_LOOP", "size"), length=("SHAPE.LEN", "sum")).sort_values("length", ascending=False)
    a, b = g.iloc[0], g.iloc[1]
    return {"leader": g.index[0], "leader_records": int(a["records"]), "leader_length_m": float(a["length"]),
            "runner_up": g.index[1], "runner_up_records": int(b["records"]), "runner_up_length_m": float(b["length"]),
            "gap_m": float(a["length"] - b["length"])}


def q224(e) -> dict:
    lib = e["libraries"][e["libraries"]["NAME"].map(norm) == "centralpubliclibrary"]
    assert len(lib) == 1, len(lib)
    out = {}
    for key, frame in (("childcare", e["childcare"]), ("kindergarten", e["kindergartens"])):
        d = dist(pts(lib), pts(frame))[0]
        out[key], out[f"{key}_m"] = frame["NAME"].iloc[d.argmin()], float(d.min())
    out["gap_m"] = out["kindergarten_m"] - out["childcare_m"]
    return out


FOOD = ["restaurant", "cafe", "fast_food", "food_court"]


def q231(e) -> dict:
    o, gov = e["osm"], e["eateries"]
    centre = o[o["name"] == "Orchard Station Exit 13"]  # the named point the question refers to
    assert len(centre) == 1, centre["name"].tolist()
    food = o[o["amenity"].isin(FOOD)]
    c = pts(centre)
    near_gov = gov[dist(c, pts(gov))[0] <= 400]
    near_food = food[dist(c, pts(food))[0] <= 400]
    matched = int((dist(pts(near_gov), pts(food)).min(axis=1) <= 35).sum())
    by = near_food["amenity"].value_counts()
    return {"gov_records": len(near_gov), "osm_food": len(near_food), **{f"osm_{k}": int(by.get(k, 0)) for k in FOOD},
            "gov_matched_35m": matched}


# ---------------------------------------------------------------- Complex

def q251(e) -> dict:
    cl = e["clusters"]
    counts = pd.DataFrame({"locality": cl["LOCALITY"], "cases": cl["CASE_SIZE"].astype(int)})
    for key in ("preschools", "childcare"):
        joined = gpd.sjoin(e[key][["geometry"]], cl[["geometry"]], predicate="within")
        counts[key] = joined["index_right"].value_counts().reindex(cl.index, fill_value=0).to_numpy()
    counts["total"] = counts["preschools"] + counts["childcare"]
    top = counts.sort_values(["total", "cases"], ascending=False).head(3)
    return {f"rank{i + 1}": r._asdict() for i, r in enumerate(top.drop(columns=[]).itertuples(index=False))}


def q283(e) -> dict:
    eld, clinics, libs, o = e["eldercare"], e["clinics"], e["libraries"], e["osm"]
    far = eld[dist(pts(eld), pts(clinics)).min(axis=1) > 300]
    reach = np.sort(dist(pts(libs), pts(far)), axis=1)[:, 4]  # distance to the fifth nearest retained point
    stops = o[o["highway"] == "bus_stop"]
    stop_m = dist(pts(libs), pts(stops)).min(axis=1)
    t = pd.DataFrame({"library": libs["NAME"].to_numpy(), "reach_m": reach, "stop_m": stop_m})
    bishan = t[t["library"].map(norm) == "bishanpubliclibrary"].iloc[0]
    ok = t[(t["library"] != bishan["library"]) & (t["stop_m"] <= 250)].sort_values("reach_m")
    best = ok.iloc[0]
    any_ = t[t["library"] != bishan["library"]].sort_values("reach_m").iloc[0]
    return {"targets": len(far), "replacement": best["library"], "bishan_reach_m": float(bishan["reach_m"]),
            "replacement_reach_m": float(best["reach_m"]), "increase_m": float(best["reach_m"] - bishan["reach_m"]),
            "replacement_stop_m": float(best["stop_m"]), "closest_unconstrained": any_["library"],
            "closest_unconstrained_reach_m": float(any_["reach_m"]), "closest_unconstrained_stop_m": float(any_["stop_m"])}


MONTHS = ["current", "next", "third"]


def q279(e) -> dict:
    v, schools, x, o = e["vacancy"], e["preschools"], e["exits"], e["osm"]
    official = x[x["STATION_NA"].str.contains("PUNGGOL MRT", case=False)]
    ids = {1712383724, 2402427004, 10061553754, 10061759856, 10061759857}  # the chain's selected OSM entrances
    mapped = o[o["osm_id"].astype("int64").isin(ids)]
    loc = schools.drop_duplicates("CENTRE_CODE").set_index("CENTRE_CODE")
    out = {}
    for m in MONTHS:
        ok = v[(v[f"infant_vacancy_{m}_month"] == "Available") & (v[f"n1_vacancy_{m}_month"] == "Available")]
        ok = ok[ok["centre_code"].isin(loc.index)]
        p = pts(loc.loc[ok["centre_code"]])
        for name, ex in (("official", official), ("mapped", mapped)):
            d = dist(p, pts(ex)).min(axis=1)
            for r in (400, 500):
                out[f"{m}_{name}_{r}"] = sorted(ok["centre_code"][d <= r])
    for k in list(out):
        out[f"n_{k}"] = len(out[k])
    best = max(MONTHS, key=lambda m: (len(out[f"{m}_official_400"]), MONTHS.index(m)))
    out["widest_window"] = best
    return out


def q281(e) -> dict:
    b, x, o, sales = e["buildings"], e["exits"], e["osm"], e["resale"]
    blocks = {"334": "080334", "503": "520503", "501": "570501"}
    shops = o[o["shop"] == "supermarket"]
    out = {}
    for blk, postal in blocks.items():
        poly = b[b["POSTAL_COD"].astype(str).str.zfill(6) == postal]
        assert len(poly) == 1, (blk, len(poly))
        g = poly.geometry.iloc[0]
        out[f"{blk}_exit_m"] = float(x.distance(g).min())
        ds = np.sort(shops.distance(g).to_numpy())
        out[f"{blk}_supermarket_m"], out[f"{blk}_backup_m"] = float(ds[0]), float(ds[1])
    streets = {"334": "KRETA AYER RD", "503": "TAMPINES CTRL 1", "501": "BISHAN ST 11"}
    s = sales[(sales["flat_type"] == "4 ROOM") & (sales["month"] >= "2023-01")]
    for blk, st in streets.items():
        t = s[(s["block"].astype(str) == blk) & (s["street_name"] == st)]["resale_price"]
        out[f"{blk}_median"], out[f"{blk}_sales"] = float(t.median()), len(t)
    ok = [blk for blk in blocks if out[f"{blk}_backup_m"] <= 200 and out[f"{blk}_exit_m"] <= 250]
    out["closest_supermarket"] = min(blocks, key=lambda k: out[f"{k}_supermarket_m"])
    out["cheapest_with_backup"] = min(ok, key=lambda k: out[f"{k}_median"])
    return out


# The datasets each question reads, by evidence key -> snapshot stem.
INPUTS = {
    "129_s045_bus_terminal_in_bugis": {"osm": OSM},
    "037_s004_veterinary_clinic_in_tiong_bahru": {"osm": OSM},
    "035_m080_aed_record_at_bishan_public_library": {"osm": OSM, "aeds": "public_access_aeds"},
    # The bundled OSM extract has no Marine Parade tile, so the taxi points come from live OpenStreetMap,
    # which the snapshot Data Agent does not serve.
    "066_meeting_at_a_taxi_point_near_marine_parade_mrt": {"exits": "lta_mrt_station_exit_geojson", "taxi": "osm_live_taxi_points"},
    "182_m066_wi_fi_hotspots_near_libraries": {"osm": OSM, "hotspots": "wireless_hotspots_geojson"},
    "220_question_comparing_park_connector_loop_lengths": {"loops": "park_connector_loop"},
    "224_childcare_and_kindergarten_options_near_central_public_library":
        {"libraries": "libraries", "childcare": "child_care_services", "kindergartens": "kindergartens"},
    "231_m164_healthier_dining_listings_around_orchard_station": {"osm": OSM, "eateries": "healthier_eateries"},
    "251_early_childhood_facilities_inside_dengue_clusters":
        {"clusters": "dengue_clusters_geojson", "preschools": "pre_schools_location", "childcare": "child_care_services"},
    "283_q021_health_outreach_if_bishan_public_library_is_unavailable":
        {"eldercare": "eldercare_services", "clinics": "chas_clinics", "libraries": "libraries", "osm": OSM},
    "279_punggol_siblings": {"vacancy": "ecda_centre_vacancy_snapshot_2026-12-03", "preschools": "pre_schools_location",
                             "exits": "lta_mrt_station_exit_geojson", "osm": OSM},
    "281_resale_supermarket": {"buildings": "hdb_existing_buildings_2026", "exits": "lta_mrt_station_exit_geojson",
                               "osm": OSM, "resale": "hdb_resale_transactions_2017_to_2026"},
}
FACTS = {q: globals()["q" + q[:3]] for q in INPUTS}


if __name__ == "__main__":
    import json
    import warnings
    warnings.filterwarnings("ignore")
    cache = {}
    for q, inputs in INPUTS.items():
        if not all((SOURCE / f"{v}.geojson").exists() or (SOURCE / f"{v}.csv").exists() for v in inputs.values()):
            print(q[:40], "inputs not bundled"); continue
        e = {k: cache.setdefault(v, load(v)) for k, v in inputs.items()}
        print(q[:40], json.dumps(FACTS[q](e), default=str)[:900])
