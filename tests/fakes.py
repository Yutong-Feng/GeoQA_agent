"""In-memory `DataAgent` over the csv and geojson files in `tests/fixtures`."""

import hashlib
import json
import operator
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import shape

from geoqa.contracts.data import (
    DataRef, DatasetInfo, DatasetSchema, FieldInfo, QueryResult, QuerySpec, SpatialFilter, TimeWindow,
)

FIXTURES = Path(__file__).parent / "fixtures"

_OPS = {
    "==": operator.eq, "!=": operator.ne,
    "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
    "in": lambda s, v: s.isin(v), "not_in": lambda s, v: ~s.isin(v),
}


class FakeDataAgent:
    """`DataAgent` over in-memory frames, for tests and for running the pipeline without a data lake."""

    def __init__(self, datasets: dict[str, tuple[DatasetSchema, pd.DataFrame, str]]):
        """Args: datasets: name -> (schema, frame, source file name)."""
        self._datasets = datasets

    @classmethod
    def from_fixtures(cls) -> "FakeDataAgent":
        """Builds the agent over `tests/fixtures`: traffic, stations, knowledge-base chunks, kindergartens and planning areas."""
        traffic = pd.read_csv(FIXTURES / "traffic.csv", parse_dates=["recorded_at"], dtype={"district": str})
        stations = gpd.read_file(FIXTURES / "stations.geojson")
        chunks = pd.read_csv(FIXTURES / "urban_chunks.csv")
        kindergartens = gpd.read_file(FIXTURES / "kindergartens.geojson", columns=["object_id", "name", "postal_code"])
        areas = gpd.read_file(FIXTURES / "planning_areas.geojson")
        return cls({
            "traffic": (
                _schema("traffic", "Monthly traffic counts per district", traffic,
                        {"volume": "vehicles/day", "speed_kmh": "km/h"}, time_field="recorded_at"),
                traffic, "traffic.csv",
            ),
            "stations": (
                _schema("stations", "Subway stations with ridership", stations, {"daily_riders": "riders/day"}),
                stations, "stations.geojson",
            ),
            "urban_chunks": (
                _schema("urban_chunks",
                        "Synthetic text chunks of an urban knowledge base, one row per chunk. "
                        "has_kindergartens_label marks chunks whose text holds the [Kindergartens] label. "
                        "A chunk is a passage of text, so one facility can appear in several chunks.",
                        chunks, {}),
                chunks, "urban_chunks.csv",
            ),
            "kindergartens": (
                _schema("kindergartens",
                        "Kindergarten listings from data.gov.sg, one row per listing. The same kindergarten "
                        "can be listed more than once, under the same or a different name.",
                        kindergartens, {}),
                kindergartens, "kindergartens.geojson",
            ),
            "planning_areas": (
                _schema("planning_areas", "URA Master Plan 2019 planning area boundaries for three areas",
                        areas, {}),
                areas, "planning_areas.geojson",
            ),
        })

    def catalog(self) -> list[DatasetInfo]:
        return [DatasetInfo(name=s.name, kind=s.kind, description=s.description) for s, _, _ in self._datasets.values()]

    def describe(self, dataset: str) -> DatasetSchema:
        return self._get(dataset)[0]

    def query(self, spec: QuerySpec) -> QueryResult:
        frame = self._run(spec)
        ref = DataRef(ref_id=_ref_id(spec), spec=spec, source=self._get(spec.dataset)[2],
                      queried_at=datetime.now(timezone.utc))
        return QueryResult(ref=ref, frame=frame)

    def fetch(self, ref: DataRef) -> QueryResult:
        if ref.ref_id != _ref_id(ref.spec):
            raise ValueError(f"ref_id {ref.ref_id!r} does not match its spec")
        # shortcut: no snapshots, so fetch re-runs the spec, which is exact only because fixtures never change; a real Data Agent pins the data version in the ref
        return QueryResult(ref=ref, frame=self._run(ref.spec))

    def _get(self, dataset: str) -> tuple[DatasetSchema, pd.DataFrame, str]:
        if dataset not in self._datasets:
            raise KeyError(f"unknown dataset {dataset!r}")
        return self._datasets[dataset]

    def _run(self, spec: QuerySpec) -> pd.DataFrame:
        schema, frame, _ = self._get(spec.dataset)
        referenced = {*spec.fields, *spec.group_by, *spec.aggregate} | {f.field for f in spec.filters}
        unknown = referenced - set(frame.columns)
        if unknown:
            raise ValueError(f"unknown fields in {spec.dataset!r}: {sorted(unknown)}")

        mask = pd.Series(True, index=frame.index)
        for f in spec.filters:
            mask &= _OPS[f.op](frame[f.field], f.value)
        if spec.time_window:
            mask &= _in_window(frame, schema, spec.time_window)
        if spec.spatial:
            mask &= _in_area(frame, schema, spec.spatial)
        out = frame.loc[mask]

        if spec.aggregate and spec.group_by:
            out = out.groupby(spec.group_by, as_index=False).agg(spec.aggregate)
        elif spec.aggregate:
            out = pd.DataFrame({k: [out[k].agg(fn)] for k, fn in spec.aggregate.items()})
        elif spec.fields:
            keep = list(spec.fields)
            if schema.kind == "vector" and frame.geometry.name not in keep:
                keep.append(frame.geometry.name)
            out = out[keep]
        return out.reset_index(drop=True)


def _schema(name: str, description: str, frame: pd.DataFrame, units: dict[str, str],
            time_field: str | None = None) -> DatasetSchema:
    geo = isinstance(frame, gpd.GeoDataFrame)
    fields = [
        FieldInfo(name=c, dtype="geometry" if geo and c == frame.geometry.name else str(t), unit=units.get(c))
        for c, t in frame.dtypes.items()
    ]
    return DatasetSchema(
        name=name, kind="vector" if geo else "table", description=description, fields=fields,
        time_field=time_field,
        crs=frame.crs.to_string() if geo else None,
        bounds=tuple(frame.total_bounds) if geo else None,
    )


def _ref_id(spec: QuerySpec) -> str:
    canonical = json.dumps(spec.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def _in_window(frame: pd.DataFrame, schema: DatasetSchema, window: TimeWindow) -> pd.Series:
    if schema.time_field is None:
        raise ValueError(f"dataset {schema.name!r} has no time field")
    t = frame[schema.time_field]
    if (window.start.tzinfo is None) != (t.dt.tz is None):
        raise ValueError("time_window and the time field disagree on timezone awareness")
    return (t >= window.start) & (t < window.end)


def _in_area(frame: pd.DataFrame, schema: DatasetSchema, spatial: SpatialFilter) -> pd.Series:
    if schema.kind != "vector":
        raise ValueError(f"dataset {schema.name!r} has no geometry")
    area = gpd.GeoSeries([shape(spatial.geometry)], crs=spatial.crs).to_crs(frame.crs).iloc[0]
    return getattr(frame.geometry, spatial.predicate)(area)
