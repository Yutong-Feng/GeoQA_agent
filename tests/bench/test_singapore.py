"""The Singapore data layer: SingStat tables reshaped to one row per series and period, and the snapshots themselves.

Tests on the snapshots are skipped when `experiments/get_data.py` has not downloaded them.
"""

import importlib.util
import re
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]


def _module(name: str):
    spec = importlib.util.spec_from_file_location(f"bench_{name}", REPO / "experiments" / "bench" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


singapore, bench = _module("singapore"), _module("questions")
HAVE_DATA = (singapore.ROOT / singapore.SUBSET).exists()


def wide(rows: list[list[str]], periods: list[str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["DataSeries", *periods])


def test_indentation_becomes_a_path_so_repeated_leaves_stay_apart():
    raw = wide([["Acute Hospitals", "12767", "12620"],
                ["    Public", "10784", "10611"],
                ["        Central Region", "6462", "6463"],
                ["    Private", "1649", "1661"],
                ["        Central Region", "1530", "1538"],
                ["Community Hospitals", "na", "-"]], ["2025", "2024"])
    long = singapore.singstat_long(raw)
    cell = long.set_index(["series", "year"])["value"]
    assert cell["Acute Hospitals > Public > Central Region", 2025] == 6462
    assert cell["Acute Hospitals > Private > Central Region", 2024] == 1538
    assert cell[["Community Hospitals"]].isna().all()
    assert list(long.columns) == ["series", "period", "year", "value"] and len(long) == 12


@pytest.mark.parametrize("periods, column, values", [
    (["2024Jan", "2024Feb"], "month", [1, 2]),
    (["20241Q", "20242Q"], "quarter", [1, 2]),
])
def test_monthly_and_quarterly_headers(periods, column, values):
    long = singapore.singstat_long(wide([["Total", "1", "2"]], periods))
    assert long[column].tolist() == values and long["year"].tolist() == [2024, 2024]


@pytest.mark.parametrize("rows, periods, problem", [
    ([["Total", "1"], ["        Deep", "2"]], ["2024"], None),  # two indentation widths are two levels, whatever the width
    ([["Total", "1"], ["    A", "2"], ["Other", "x1"]], ["2024"], "neither numbers nor missing"),
    ([["Total", "1"], ["Total", "2"]], ["2024"], "recur"),
    ([["Total", "1"]], ["FY2024"], "unrecognised SingStat period"),
])
def test_malformed_tables_raise(rows, periods, problem):
    if problem is None:
        assert singapore.singstat_long(wide(rows, periods))["series"].tolist() == ["Total", "Total > Deep"]
        return
    with pytest.raises(ValueError, match=problem):
        singapore.singstat_long(wide(rows, periods))


@pytest.fixture(scope="module")
def data():
    return singapore.SingaporeSnapshots()


@pytest.mark.skipif(not HAVE_DATA, reason="Singapore snapshots not downloaded")
def test_every_file_a_question_names_is_in_the_catalog(data):
    held = {d.name for d in data.catalog()}
    items = bench.questions(singapore.ROOT, [singapore.SUBSET])
    assert len(items) == 607
    named = {Path(f).stem for q in items for f in re.findall(r"`([^`]+\.(?:csv|geojson))`", q["data_source"])}
    assert named and named <= held, named - held


@pytest.mark.skipif(not HAVE_DATA, reason="Singapore snapshots not downloaded")
def test_singstat_series_select_one_row_and_are_listed(data):
    schema = data.describe("hospital_beds_by_facility_and_region")
    series = next(f for f in schema.fields if f.name == "series")
    assert "Acute Hospitals > Public > North Region" in series.description
    frame = data._get("hospital_beds_by_facility_and_region")[1]
    north = frame[(frame["series"] == "Acute Hospitals > Public > North Region") & (frame["year"] == 2025)]
    assert north["value"].tolist() == [1414.0]  # the figure the benchmark's question 001 reads


@pytest.mark.skipif(not HAVE_DATA, reason="Singapore snapshots not downloaded")
def test_kml_attributes_are_fields_and_layers_carry_a_crs(data):
    schema = data.describe("hawker_centres_geojson")
    assert schema.kind == "vector" and schema.crs == "EPSG:4326"
    assert "NAME" in {f.name for f in schema.fields} and "Description" not in {f.name for f in schema.fields}


@pytest.mark.skipif(not HAVE_DATA, reason="Singapore snapshots not downloaded")
def test_the_split_is_stratified_and_disjoint():
    items = bench.questions(singapore.ROOT, [singapore.SUBSET])
    halves = bench.split(items, 1, 0.5)
    assert not set(halves["dev"]) & set(halves["test"])
    assert len(halves["dev"]) + len(halves["test"]) == 607
    test = [q for q in items if q["id"] in set(halves["test"])]
    assert {q["category"] for q in test} == {"GovData Only", "Hybrid", "OSM only"}
    assert len({q["label"] for q in test}) == 6
