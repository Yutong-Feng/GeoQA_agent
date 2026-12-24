"""Data Agent over the data.gov.sg snapshots bundled with the geoanswer new200 benchmark.

KML exports keep their attributes in an HTML table inside `Description`. The agent
flattens that table into fields, so callers query `CENTRE_NAME` rather than parse HTML.
"""

import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tests.fakes import FakeDataAgent, _schema  # noqa: E402

SOURCE = Path(__file__).resolve().parents[2] / "data/geoanswer_main/new200/source_data"
DATASETS = ["tourist_attractions", "lta_mrt_station_exit_geojson", "pre_schools_location", "parks",
            "sportsg_sport_facilities_geojson", "lta_bus_stop", "chas_clinics", "hawker_centres_geojson", "libraries",
            "cycling_path_network_geojson", "healthier_eateries", "historic_sites_geojson", "child_care_services",
            "park_facilities", "social_service_offices_geojson", "e_waste_recycling_geojson",
            "capacity_of_ura_parking_places_geojson"]
EARTH_RADIUS_M = 6371008.8  # mean Earth radius, the value the benchmark builder uses for haversine


def _flatten(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if "Description" not in frame:
        return frame
    rows = [dict(re.findall(r"<th>(.*?)</th>\s*<td>(.*?)</td>", d or "")) for d in frame["Description"]]
    return gpd.GeoDataFrame(pd.concat([frame.drop(columns=["Description"]).reset_index(drop=True),
                                       pd.DataFrame(rows)], axis=1), geometry="geometry", crs=frame.crs)


def resident_population() -> pd.DataFrame:
    """Annual residents per planning region, one row per region and year.

    The source README states that the 2026 figures use a different URA boundary vintage,
    which `boundary_vintage` records so a caller cannot mix the two silently.
    """
    raw = pd.read_csv(SOURCE / "singapore_residents_planning_region_age_sex_annual.csv")
    regions = raw[raw["DataSeries"].str.fullmatch(r"[A-Za-z-]+ Region")]
    long = regions.melt(id_vars="DataSeries", var_name="year", value_name="residents")
    long = long.rename(columns={"DataSeries": "region"}).astype({"year": int, "residents": float})
    long["boundary_vintage"] = np.where(long["year"] >= 2026, "2026 vintage", "pre-2026 vintage")
    return long.sort_values(["region", "year"]).reset_index(drop=True)


def region_arrivals() -> pd.DataFrame:
    """Annual international visitor arrivals per residence region, one row per region and complete year."""
    raw = pd.read_csv(SOURCE / "international_visitor_arrivals_by_residence_monthly.csv")
    depth = raw["DataSeries"].str.len() - raw["DataSeries"].str.lstrip().str.len()
    reg = raw[depth == 4].copy()  # regions sit one level below the total
    reg["region"] = reg["DataSeries"].str.strip()
    long = reg.drop(columns="DataSeries").melt(id_vars="region", var_name="month", value_name="arrivals")
    long["year"] = long["month"].str[:4].astype(int)
    long["arrivals"] = pd.to_numeric(long["arrivals"], errors="coerce")
    annual = long.groupby(["region", "year"])["arrivals"].agg(["sum", "count"]).reset_index()
    annual = annual[annual["count"] == 12]  # a partial year would understate the total
    return annual.rename(columns={"sum": "arrivals"}).drop(columns="count").reset_index(drop=True)


def snapshot_agent() -> FakeDataAgent:
    """Serves each snapshot in `DATASETS` under its file stem, the resident table and the arrivals panel."""
    sys.path.insert(0, str(Path(__file__).parent.parent / "cases"))
    from arrivals import arrivals_panel
    datasets = {}
    for name in DATASETS:
        # feature_index is the record's position in the file, the id the benchmark gives files without an id field
        frame = _flatten(gpd.read_file(SOURCE / f"{name}.geojson")).rename_axis("feature_index").reset_index()
        frame = frame.drop(columns=[c for c in frame.columns if frame[c].dtype.kind == "M"])  # timestamps unused
        datasets[name] = (_schema(name, f"data.gov.sg snapshot {name}.geojson", frame, {}), frame, f"{name}.geojson")
    pop = resident_population()
    datasets["resident_population"] = (
        _schema("resident_population", "Singapore residents per planning region and year (SingStat). "
                "Figures from 2026 use a different URA boundary vintage.", pop, {"residents": "persons"}),
        pop, "singapore_residents_planning_region_age_sex_annual.csv")
    regions = region_arrivals()
    datasets["region_arrivals"] = (
        _schema("region_arrivals", "Annual international visitor arrivals per residence region, complete years only (SingStat)",
                regions, {"arrivals": "visitors/year"}), regions, "international_visitor_arrivals_by_residence_monthly.csv")
    panel = arrivals_panel()
    datasets["visitor_arrivals"] = (
        _schema("visitor_arrivals", "Monthly international visitor arrivals to Singapore by market of residence, "
                "one row per market and month (SingStat)", panel, {"arrivals": "visitors/month"}, time_field="month"),
        panel, "international_visitor_arrivals_by_residence_monthly.csv")
    return FakeDataAgent(datasets)


def haversine_m(lon0: float, lat0: float, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Great-circle distance from one point to many, in metres. Shapes (N,) -> (N,)."""
    lon0, lat0, lon, lat = map(np.radians, (lon0, lat0, lon, lat))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat0) * np.cos(lat) * np.sin((lon - lon0) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def ranked(anchor: gpd.GeoDataFrame, targets: gpd.GeoDataFrame) -> pd.DataFrame:
    """Targets sorted by straight-line distance from the single anchor point, with a `distance_m` column."""
    assert len(anchor) == 1, f"anchor must be one record, got {len(anchor)}"
    p = anchor.geometry.iloc[0]
    out = targets.drop(columns="geometry").assign(
        lon=targets.geometry.x, lat=targets.geometry.y,
        distance_m=haversine_m(p.x, p.y, targets.geometry.x.to_numpy(), targets.geometry.y.to_numpy()))
    return out.sort_values("distance_m", kind="stable").reset_index(drop=True)


def close(stated: float, measured: float) -> bool:
    """The benchmark's distance tolerance, within 5% or 25 m, whichever is larger."""
    return abs(stated - measured) <= max(25.0, 0.05 * measured)
