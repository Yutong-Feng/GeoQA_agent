"""Text views of query and experiment outputs shown to the Answering Agent's model."""

from geoqa.answering.preview import preview_experiment, preview_frame, summarize
from geoqa.contracts.data import QuerySpec
from tests.answering.scripted import FakeExperimentAgent
from tests.answering.test_agent import SHIFT
from tests.fakes import FakeDataAgent

DATA = FakeDataAgent.from_fixtures()


def test_table_preview_shows_shape_dtypes_and_rows():
    frame = DATA.query(QuerySpec(dataset="traffic", group_by=["district"], aggregate={"volume": "mean"})).frame
    lines = preview_frame(frame, rows=20).splitlines()
    assert lines[:2] == ["3 rows x 2 columns", "dtypes district: str, volume: float64"]
    assert lines[2].split() == ["district", "volume"]
    assert [line.split() for line in lines[3:]] == [["D01", "1282.50"], ["D02", "885.00"], ["D03", "1571.25"]]


def test_long_table_preview_is_cut_to_rows():
    lines = preview_frame(DATA.query(QuerySpec(dataset="traffic")).frame, rows=2).splitlines()
    assert lines[0] == "12 rows x 4 columns"
    assert lines[2] == "first 2 rows"
    assert len(lines) == 6  # shape, dtypes, cut notice, header and 2 rows


def test_vector_preview_replaces_coordinates_with_type_crs_and_bounds():
    text = preview_frame(DATA.query(QuerySpec(dataset="stations")).frame, rows=20)
    lines = text.splitlines()
    assert lines[1] == "geometry Point in EPSG:4326, bounds (minx, miny, maxx, maxy) [116.31, 39.86, 116.49, 39.95]"
    assert lines[2] == "dtypes station_id: str, district: str, daily_riders: int32"
    assert "S5" in text and "POINT" not in text and "116.47" not in text


def test_experiment_preview_omits_spec_and_refs():
    text = preview_experiment(FakeExperimentAgent(DATA).run(SHIFT))
    assert '"shift"' in text and '"methodology"' in text and '"diagnostics"' in text
    assert "data_refs" not in text and '"spec"' not in text


def test_summaries_name_the_query_or_experiment_in_one_line():
    query = DATA.query(QuerySpec(dataset="traffic", aggregate={"volume": "sum"})).ref
    assert summarize(query) == 'query {"dataset":"traffic","aggregate":{"volume":"sum"}}'
    experiment = summarize(FakeExperimentAgent(DATA).run(SHIFT))
    assert experiment.startswith('experiment {"method": "mean_shift"') and experiment.endswith("estimated shift = 105.833")
    assert "\n" not in experiment
