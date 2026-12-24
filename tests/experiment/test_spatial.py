"""The spatial experiment methods against a naive computation with pyproj and shapely, feature by feature."""

import math

import geopandas as gpd
import pytest
from pyproj import Transformer
from pydantic import ValidationError
from shapely.geometry import Point, Polygon

from geoqa.experiment.agent import ExperimentRunner
from tests.fakes import FakeDataAgent, _schema

TO_SVY21 = Transformer.from_crs("EPSG:4326", "EPSG:3414", always_xy=True)
ANCHORS = gpd.GeoDataFrame({"name": ["Garden", "Museum"]},
                           geometry=[Point(103.8636, 1.2816), Point(103.8490, 1.2966)], crs="EPSG:4326")
EXITS = gpd.GeoDataFrame({"exit": ["A", "B", "C", "D", "E"], "line": ["DT", "DT", "CE", "NS", "CE"]},
                         geometry=[Point(103.8610, 1.2820), Point(103.8590, 1.2830), Point(103.8660, 1.2790),
                                   Point(103.8500, 1.2970), Point(103.8700, 1.2900)], crs="EPSG:4326")
AREAS = gpd.GeoDataFrame({"area": ["Bay", "Bay", "Civic"]}, geometry=[
    Polygon([(103.858, 1.278), (103.865, 1.278), (103.865, 1.285), (103.858, 1.285)]),
    Polygon([(103.865, 1.278), (103.868, 1.278), (103.868, 1.281), (103.865, 1.281)]),
    Polygon([(103.846, 1.293), (103.853, 1.293), (103.853, 1.300), (103.846, 1.300)])], crs="EPSG:4326")
DATA = FakeDataAgent({name: (_schema(name, name, frame, {}), frame, f"{name}.geojson")
                      for name, frame in {"anchors": ANCHORS, "exits": EXITS, "areas": AREAS}.items()})
RUNNER = ExperimentRunner(DATA)
GARDEN = {"dataset": "anchors", "label": "name", "filters": [{"field": "name", "op": "==", "value": "Garden"}]}


def naive_distances(anchor: str, exclude=()) -> list[tuple[str, float]]:
    ax, ay = TO_SVY21.transform(*ANCHORS[ANCHORS.name == anchor].geometry.iloc[0].coords[0])
    out = []
    for _, row in EXITS.iterrows():
        if row["exit"] in exclude:
            continue
        x, y = TO_SVY21.transform(row.geometry.x, row.geometry.y)
        out.append((row["exit"], math.hypot(x - ax, y - ay)))
    return sorted(out, key=lambda t: t[1])


def run(**spec):
    return [(e.name, e.value) for e in RUNNER.run(spec).estimates]


def test_nearest_features_match_the_naive_ranking():
    got = run(method="nearest_features", anchor=GARDEN, target={"dataset": "exits", "label": "exit"}, k=3)
    want = naive_distances("Garden")[:3]
    assert [n for n, _ in got] == [n for n, _ in want]
    assert [d for _, d in got] == pytest.approx([d for _, d in want], abs=0.01)


def test_excluding_the_nearest_promotes_the_next():
    first = naive_distances("Garden")[0][0]
    got = run(method="nearest_features", anchor=GARDEN, target={"dataset": "exits", "label": "exit"}, k=1,
              exclude=[{"field": "exit", "op": "==", "value": first}])
    assert got[0][0] == naive_distances("Garden", exclude={first})[0][0] != first


def test_an_empty_exclusion_removes_nothing():
    got = run(method="nearest_features", anchor=GARDEN, target={"dataset": "exits", "label": "exit"}, k=5, exclude=[])
    assert len(got) == 5


def test_target_filters_restrict_the_layer():
    got = run(method="nearest_features", anchor=GARDEN,
              target={"dataset": "exits", "label": "exit", "filters": [{"field": "line", "op": "==", "value": "CE"}]}, k=2)
    assert {n for n, _ in got} == {"C", "E"}


@pytest.mark.parametrize("radius", [150.0, 400.0, 2000.0])
def test_within_radius_matches_the_naive_count(radius):
    got = run(method="within_radius", anchor=GARDEN, target={"dataset": "exits", "label": "exit"}, radius_m=radius)
    want = [(n, d) for n, d in naive_distances("Garden") if d <= radius]
    assert [n for n, _ in got] == [n for n, _ in want]


def test_points_in_polygons_count_labelled_areas_once():
    got = dict(run(method="points_in_polygons", points={"dataset": "exits", "label": "exit"},
                   polygons={"dataset": "areas", "label": "area"}))
    # AREAS.area would be the geometric area, so the label column is indexed by name.
    want = {label: sum(any(p.within(poly) for poly in AREAS[AREAS["area"] == label].geometry) for p in EXITS.geometry)
            for label in AREAS["area"].unique()}
    assert want == {"Bay": 3, "Civic": 1}
    assert got == want


@pytest.mark.parametrize("anchor, k, reason", [
    ({"dataset": "anchors", "label": "name"}, 1, "exactly one"),
    (GARDEN, 9, "fewer than k"),
])
def test_specs_the_data_cannot_support_are_rejected(anchor, k, reason):
    with pytest.raises(ValueError, match=reason):
        RUNNER.run({"method": "nearest_features", "anchor": anchor, "target": {"dataset": "exits", "label": "exit"}, "k": k})


def test_a_layer_needs_a_label_and_a_positive_radius():
    with pytest.raises(ValidationError):
        RUNNER.run({"method": "nearest_features", "anchor": {"dataset": "anchors"}, "target": {"dataset": "exits", "label": "exit"}})
    with pytest.raises(ValidationError):
        RUNNER.run({"method": "within_radius", "anchor": GARDEN, "target": {"dataset": "exits", "label": "exit"}, "radius_m": 0})


def test_queries_name_each_layer():
    queries = RUNNER.queries({"method": "within_radius", "anchor": GARDEN, "target": {"dataset": "exits", "label": "exit"},
                              "radius_m": 300})
    assert [q.dataset for q in queries] == ["anchors", "exits"] and queries[0].filters[0].value == "Garden"
