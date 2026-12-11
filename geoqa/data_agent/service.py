"""Serve versioned Singapore data through GeoQA's DataAgent contract."""
from datetime import datetime, timezone
import hashlib
from io import BytesIO
from pathlib import Path
import operator
import tomllib

import geopandas as gpd
import pandas as pd
from shapely.geometry import shape

from geoqa.contracts.data import DataRef, DatasetInfo, DatasetSchema, FieldInfo, QueryResult

DEFAULT_DATA = Path(__file__).with_name("singapore")
RAINFALL = "rainfall_monthly_highest_daily_total"
OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le,
       ">": operator.gt, ">=": operator.ge, "in": lambda col, vals: col.isin(vals),
       "not_in": lambda col, vals: ~col.isin(vals)}


class SingaporeDataAgent:
    def __init__(self, root=DEFAULT_DATA, config_path=None):
        self.root = Path(root).resolve(strict=True)
        self.sources = {}
        self.metadata = {}
        if config_path:
            with Path(config_path).open("rb") as handle:
                entries = tomllib.load(handle)["datasets"]
        else:
            entries = {}
            for path in sorted(self.root.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in {".csv", ".geojson"}:
                    continue
                relative_path = path.relative_to(self.root)
                dataset_id = relative_path.with_suffix("").as_posix().replace("/", "__")
                entries[dataset_id] = {
                    "file": relative_path.as_posix(),
                    "description": path.stem.replace("_", " "),
                }
                if path.name == f"{RAINFALL}.csv":
                    entries[dataset_id].update({
                        "description": "Singapore NEA monthly highest daily rainfall",
                        "time_field": "month", "time_format": "%Y-%m",
                        "units": {"maximum_rainfall_in_a_day": "mm"},
                    })
        for name, info in entries.items():
            path = (self.root / info["file"]).resolve(strict=True)
            if not path.is_relative_to(self.root) or not path.is_file():
                raise ValueError(f"Dataset {name!r} must refer to a file inside the data directory.")
            if path.suffix.lower() not in {".csv", ".geojson"}:
                raise ValueError(f"Unsupported source format for {name!r}.")
            self.sources[name] = path
            self.metadata[name] = info

    def _info(self, name):
        path = self.sources[name]
        return DatasetInfo(name=name, kind="vector" if path.suffix.lower() == ".geojson" else "table",
                           description=self.metadata[name].get("description", name.replace("_", " ")))

    def catalog(self):
        return [self._info(name) for name in self.sources]

    def _load(self, name):
        path = self.sources[name]
        content = path.read_bytes()
        if path.suffix.lower() == ".geojson":
            frame = gpd.read_file(BytesIO(content), driver="GeoJSON")
        else:
            frame = pd.read_csv(BytesIO(content))
        info = self.metadata[name]
        if field := info.get("time_field"):
            frame[field] = pd.to_datetime(frame[field], format=info.get("time_format"))
        return path.name, content, frame

    def describe(self, dataset):
        _, _, frame = self._load(dataset)
        geo = isinstance(frame, gpd.GeoDataFrame)
        return DatasetSchema(**self._info(dataset).model_dump(), fields=[
            FieldInfo(name=field, dtype=str(dtype),
                      unit=self.metadata[dataset].get("units", {}).get(field))
            for field, dtype in frame.dtypes.items()
        ], time_field=self.metadata[dataset].get("time_field"),
           crs=frame.crs.to_string() if geo else None,
           bounds=tuple(frame.total_bounds) if geo and len(frame) else None)

    def query(self, spec):
        source, content, frame = self._load(spec.dataset)
        return QueryResult(
            ref=DataRef(ref_id=self._id(spec, content), spec=spec, source=source,
                        queried_at=datetime.now(timezone.utc)),
            frame=self._select(frame, spec),
        )

    def fetch(self, ref):
        source, content, frame = self._load(ref.spec.dataset)
        if source != ref.source or self._id(ref.spec, content) != ref.ref_id:
            raise ValueError("Reference does not match the current source snapshot.")
        return QueryResult(ref=ref, frame=self._select(frame, ref.spec))

    def _id(self, spec, content):
        import json
        fingerprint = hashlib.sha256(content)
        fingerprint.update(json.dumps({
            "spec": spec.model_dump(mode="json"), "dataset_config": self.metadata[spec.dataset],
        }, sort_keys=True).encode())
        return fingerprint.hexdigest()

    def _select(self, frame, spec):
        fields = {*spec.fields, *spec.group_by, *spec.aggregate, *(f.field for f in spec.filters)}
        if unknown := fields - set(frame.columns):
            raise ValueError(f"Unknown fields: {sorted(unknown)}")
        for condition in spec.filters:
            col = frame[condition.field]
            value = condition.value
            if pd.api.types.is_datetime64_any_dtype(col):
                value = pd.to_datetime(value)
            frame = frame.loc[OPS[condition.op](col, value)]
        if spec.time_window:
            field = self.metadata[spec.dataset].get("time_field")
            if not field:
                raise ValueError("This dataset has no declared time field.")
            start, end = spec.time_window.start, spec.time_window.end
            col = frame[field]
            if (start.tzinfo is None) != (col.dt.tz is None):
                raise ValueError("Time window and source field disagree on timezone awareness.")
            frame = frame.loc[(col >= start) & (col < end)]
        if spec.spatial:
            if not isinstance(frame, gpd.GeoDataFrame):
                raise ValueError("This dataset has no geometry.")
            area = gpd.GeoSeries([shape(spec.spatial.geometry)], crs=spec.spatial.crs).to_crs(frame.crs).iloc[0]
            frame = frame.loc[getattr(frame.geometry, spec.spatial.predicate)(area)]
        if spec.aggregate:
            if spec.group_by:
                return frame.groupby(spec.group_by, dropna=False, as_index=False).agg(spec.aggregate)
            return pd.DataFrame({field: [frame[field].agg(func)] for field, func in spec.aggregate.items()})
        if spec.fields:
            fields = list(spec.fields)
            if isinstance(frame, gpd.GeoDataFrame) and frame.geometry.name not in fields:
                fields.append(frame.geometry.name)
            frame = frame[fields]
        return frame.reset_index(drop=True)
