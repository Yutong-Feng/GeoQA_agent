"""Spatial experiments on vector layers: nearest features, features within a radius, and points per polygon.

Distances are straight-line metres between representative points in SVY21 (EPSG:3414),
Singapore's projected grid, so a polygon or a line is measured at a point inside it. Each
method reports its result as estimates named by the `label` field of the measured layer,
in the order the method ranks them, so a claim can be checked against a name, a rank or a
value.
"""

from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd
from pydantic import Field

from geoqa.contracts.base import Contract
from geoqa.contracts.data import Filter, QuerySpec
from geoqa.contracts.experiment import Estimate, SpecBase
from geoqa.experiment.methods import Estimation, Method, matching

METRIC_CRS = "EPSG:3414"
DISTANCE = "straight-line distance between representative points in SVY21 (EPSG:3414) metres"


class Layer(Contract):
    """The features of one vector dataset that `filters` select, each named by its `label` field."""

    dataset: str
    label: str
    filters: list[Filter] = []


class NearestSpec(SpecBase):
    """The `k` features of `target` nearest to the single feature `anchor` selects.

    `exclude` removes the target features that match every one of its filters before ranking,
    as when a question asks what is nearest once a facility closes.
    """

    method: Literal["nearest_features"] = "nearest_features"
    anchor: Layer
    target: Layer
    k: int = Field(1, ge=1)
    exclude: list[Filter] = []


class WithinRadiusSpec(SpecBase):
    """The features of `target` within `radius_m` metres of the single feature `anchor` selects, nearest first."""

    method: Literal["within_radius"] = "within_radius"
    anchor: Layer
    target: Layer
    radius_m: float = Field(gt=0)
    exclude: list[Filter] = []


class InPolygonsSpec(SpecBase):
    """How many features of `points` fall inside each polygon of `polygons`, most first.

    Polygons sharing a label, such as the parts of one planning area, count as one.
    """

    method: Literal["points_in_polygons"] = "points_in_polygons"
    points: Layer
    polygons: Layer


def _query(layer: Layer) -> QuerySpec:
    return QuerySpec(dataset=layer.dataset, filters=layer.filters)


def _points(frame: pd.DataFrame, what: str) -> gpd.GeoSeries:
    if not isinstance(frame, gpd.GeoDataFrame):
        raise ValueError(f"the {what} layer has no geometry")
    return frame.geometry.to_crs(METRIC_CRS).representative_point()


def _anchor(frame: pd.DataFrame) -> np.ndarray:
    if len(frame) != 1:
        raise ValueError(f"the anchor filters select {len(frame)} features, expected exactly one")
    p = _points(frame, "anchor").iloc[0]
    return np.array([p.x, p.y])


def _distances(spec: NearestSpec | WithinRadiusSpec, frames: list[pd.DataFrame]) -> pd.DataFrame:
    """The kept target features with `label` and `distance_m`, nearest first, ties in layer order."""
    anchor, target = frames
    # Every row matches an empty filter list, so no exclusion must remove nothing rather than everything.
    kept = target.loc[~matching(target, spec.exclude)] if spec.exclude else target
    p = _points(kept, "target")
    a = _anchor(anchor)
    out = pd.DataFrame({"label": kept[spec.target.label].astype(str).to_numpy(),
                        "distance_m": np.hypot(p.x.to_numpy() - a[0], p.y.to_numpy() - a[1])})
    return out.sort_values("distance_m", kind="stable", ignore_index=True)


def _estimates(ranked: pd.DataFrame, value: str) -> list[Estimate]:
    return [Estimate(name=label, value=float(v)) for label, v in zip(ranked["label"], ranked[value])]


def nearest(spec: NearestSpec, frames: list[pd.DataFrame]) -> Estimation:
    ranked = _distances(spec, frames)
    if len(ranked) < spec.k:
        raise ValueError(f"the target layer keeps {len(ranked)} features, fewer than k = {spec.k}")
    return Estimation(estimates=_estimates(ranked.head(spec.k), "distance_m"),
                      methodology=f"The {spec.k} nearest target features by {DISTANCE}, after removing excluded ones.",
                      diagnostics={"n_targets": float(len(ranked))})


def within_radius(spec: WithinRadiusSpec, frames: list[pd.DataFrame]) -> Estimation:
    ranked = _distances(spec, frames)
    inside = ranked[ranked["distance_m"] <= spec.radius_m]
    return Estimation(estimates=_estimates(inside, "distance_m"),
                      methodology=f"Every target feature within {spec.radius_m:g} m by {DISTANCE}, nearest first.",
                      diagnostics={"n_targets": float(len(ranked)), "count": float(len(inside))})


def in_polygons(spec: InPolygonsSpec, frames: list[pd.DataFrame]) -> Estimation:
    points, polygons = frames
    p = gpd.GeoDataFrame(geometry=_points(points, "points"))
    if not isinstance(polygons, gpd.GeoDataFrame):
        raise ValueError("the polygons layer has no geometry")
    shapes = gpd.GeoDataFrame({"label": polygons[spec.polygons.label].astype(str).to_numpy()},
                              geometry=polygons.geometry.to_crs(METRIC_CRS).to_numpy(), crs=METRIC_CRS)
    hits = gpd.sjoin(p, shapes, predicate="within", how="inner")
    # A point inside two parts of one labelled polygon counts once.
    counts = hits.reset_index().drop_duplicates(["index", "label"])["label"].value_counts()
    counts = counts.reindex(sorted(shapes["label"].unique()), fill_value=0)
    ranked = pd.DataFrame({"label": counts.index, "count": counts.to_numpy()})
    ranked = ranked.sort_values(["count", "label"], ascending=[False, True], kind="stable", ignore_index=True)
    return Estimation(estimates=_estimates(ranked, "count"),
                      methodology="Points counted by the polygon whose interior holds their representative point, "
                                  "in SVY21 (EPSG:3414). Points in no polygon are not counted.",
                      diagnostics={"n_points": float(len(p)), "n_counted": float(ranked["count"].sum())})


METHODS = (
    Method(spec=NearestSpec, queries=lambda s: [_query(s.anchor), _query(s.target)], estimate=nearest),
    Method(spec=WithinRadiusSpec, queries=lambda s: [_query(s.anchor), _query(s.target)], estimate=within_radius),
    Method(spec=InPolygonsSpec, queries=lambda s: [_query(s.points), _query(s.polygons)], estimate=in_polygons),
)
