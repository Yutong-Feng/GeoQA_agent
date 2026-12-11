"""Conformance suite every `DataAgent` implementation must pass. See `conftest.py` to add one."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box, mapping

from geoqa.contracts.data import DatasetSchema, QuerySpec, SpatialFilter, TimeWindow
from geoqa.data_agent.service import SingaporeDataAgent


def _dataset(agent, kind: str | None = None, need_time: bool = False) -> DatasetSchema:
    """Returns the first catalog dataset that fits, and skips the test when none does."""
    for info in agent.catalog():
        schema = agent.describe(info.name)
        if (kind is None or schema.kind == kind) and (schema.time_field or not need_time):
            return schema
    pytest.skip(f"catalog has no dataset with kind={kind} need_time={need_time}")


def test_catalog_matches_describe(data_agent):
    catalog = data_agent.catalog()
    assert catalog
    for info in catalog:
        schema = data_agent.describe(info.name)
        assert (schema.name, schema.kind, schema.description) == (info.name, info.kind, info.description)
        frame = data_agent.query(QuerySpec(dataset=info.name)).frame
        assert {f.name for f in schema.fields} == set(frame.columns)


def test_same_spec_gives_same_frame(data_agent):
    for info in data_agent.catalog():
        spec = QuerySpec(dataset=info.name)
        pd.testing.assert_frame_equal(data_agent.query(spec).frame, data_agent.query(spec).frame)


def test_fetch_returns_the_queried_data(data_agent):
    for info in data_agent.catalog():
        result = data_agent.query(QuerySpec(dataset=info.name))
        fetched = data_agent.fetch(result.ref)
        assert fetched.ref == result.ref
        pd.testing.assert_frame_equal(fetched.frame, result.frame)


def test_unknown_dataset_raises_key_error(data_agent):
    with pytest.raises(KeyError):
        data_agent.describe("__no_such_dataset__")
    with pytest.raises(KeyError):
        data_agent.query(QuerySpec(dataset="__no_such_dataset__"))


def test_unknown_field_raises_value_error(data_agent):
    name = data_agent.catalog()[0].name
    with pytest.raises(ValueError):
        data_agent.query(QuerySpec(dataset=name, fields=["__no_such_field__"]))


def test_unconfigured_source_directory_discovers_supported_files(tmp_path):
    (tmp_path / "records.csv").write_text("name,count\na,2\n", encoding="utf-8")
    (tmp_path / "places.geojson").write_text(
        '{"type":"FeatureCollection","features":[]}', encoding="utf-8"
    )
    (tmp_path / "notes.txt").write_text("not a dataset", encoding="utf-8")

    agent = SingaporeDataAgent(root=tmp_path)

    assert {item.name for item in agent.catalog()} == {"places", "records"}


def test_vector_results_carry_the_declared_crs(data_agent):
    schema = _dataset(data_agent, kind="vector")
    frame = data_agent.query(QuerySpec(dataset=schema.name)).frame
    assert isinstance(frame, gpd.GeoDataFrame)
    assert frame.crs == schema.crs


def test_time_window_restricts_rows(data_agent):
    schema = _dataset(data_agent, need_time=True)
    times = data_agent.query(QuerySpec(dataset=schema.name)).frame[schema.time_field]
    start, end = times.min(), times.max()
    if start == end:
        pytest.skip("time field holds a single distinct time")
    window = TimeWindow(start=start.to_pydatetime(), end=end.to_pydatetime())
    kept = data_agent.query(QuerySpec(dataset=schema.name, time_window=window)).frame[schema.time_field]
    assert 0 < len(kept) < len(times)
    assert ((kept >= start) & (kept < end)).all()


@pytest.mark.parametrize("predicate", ["intersects", "within"])
def test_spatial_filter_restricts_rows(data_agent, predicate):
    schema = _dataset(data_agent, kind="vector")
    frame = data_agent.query(QuerySpec(dataset=schema.name)).frame
    # A tiny box around the first feature, sent in another CRS so the agent must reproject it.
    area = box(*frame.geometry.iloc[0].bounds).buffer(1e-6)
    area = gpd.GeoSeries([area], crs=frame.crs).to_crs("EPSG:3857").iloc[0]
    spatial = SpatialFilter(predicate=predicate, geometry=mapping(area), crs="EPSG:3857")
    kept = data_agent.query(QuerySpec(dataset=schema.name, spatial=spatial)).frame
    assert 0 < len(kept) < len(frame)
