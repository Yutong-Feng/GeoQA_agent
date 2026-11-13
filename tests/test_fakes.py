"""Query features of `FakeDataAgent` that the conformance suite does not cover."""

import geopandas as gpd
import pytest

from geoqa.contracts.data import Filter, QuerySpec
from tests.fakes import FakeDataAgent


@pytest.fixture(scope="module")
def agent():
    return FakeDataAgent.from_fixtures()


def test_filters_and_field_selection(agent):
    spec = QuerySpec(dataset="traffic", fields=["district", "volume"],
                     filters=[Filter(field="district", op="in", value=["D01", "D03"]),
                              Filter(field="volume", op=">=", value=1400)])
    frame = agent.query(spec).frame
    assert list(frame.columns) == ["district", "volume"]
    assert sorted(frame["volume"]) == [1400, 1490, 1530, 1610, 1655]


def test_vector_selection_keeps_geometry(agent):
    frame = agent.query(QuerySpec(dataset="stations", fields=["station_id"])).frame
    assert isinstance(frame, gpd.GeoDataFrame)
    assert list(frame.columns) == ["station_id", "geometry"]


def test_grouped_and_whole_table_aggregates(agent):
    grouped = agent.query(QuerySpec(dataset="stations", group_by=["district"],
                                    aggregate={"daily_riders": "sum"})).frame
    assert dict(zip(grouped["district"], grouped["daily_riders"])) == {"D01": 39500, "D02": 9200, "D03": 57300}
    total = agent.query(QuerySpec(dataset="traffic", aggregate={"volume": "count", "speed_kmh": "max"})).frame
    assert total.to_dict("records") == [{"volume": 12, "speed_kmh": 41.0}]


def test_fetch_rejects_a_tampered_ref(agent):
    ref = agent.query(QuerySpec(dataset="traffic")).ref
    tampered = ref.model_copy(update={"spec": QuerySpec(dataset="stations")})
    with pytest.raises(ValueError):
        agent.fetch(tampered)
