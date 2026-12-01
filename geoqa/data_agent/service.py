"""Serve versioned Singapore data through GeoQA's DataAgent contract."""
from datetime import datetime, timezone
import hashlib
from io import BytesIO
from pathlib import Path
import operator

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
    def __init__(self, root=DEFAULT_DATA):
        self.root = Path(root).resolve()
        self.sources = {}
        for path in sorted(self.root.iterdir()):
            if path.suffix.lower() not in {".csv", ".geojson"} or path.is_symlink() or not path.is_file():
                continue
            if path.stem.endswith("_manifest"):
                continue
            if path.stem in self.sources:
                raise ValueError(f"Duplicate dataset ID: {path.stem}")
            self.sources[path.stem] = path

    def _info(self, name):
        path = self.sources[name]
        return DatasetInfo(name=name, kind="vector" if path.suffix.lower() == ".geojson" else "table",
                           description=name.replace("_", " "))

    def catalog(self):
        return [self._info(name) for name in self.sources]

    def _load(self, name):
        path = self.sources[name]
        content = path.read_bytes()
        if path.suffix.lower() == ".geojson":
            frame = gpd.read_file(BytesIO(content), driver="GeoJSON")
        else:
            frame = pd.read_csv(BytesIO(content))
            if name == RAINFALL:
                frame["month"] = pd.to_datetime(frame["month"], format="%Y-%m")
                frame["maximum_rainfall_in_a_day"] = pd.to_numeric(
                    frame["maximum_rainfall_in_a_day"], errors="raise")
        return path.name, content, frame

    def describe(self, dataset):
        _, _, frame = self._load(dataset)
        geo = isinstance(frame, gpd.GeoDataFrame)
        return DatasetSchema(**self._info(dataset).model_dump(), fields=[
            FieldInfo(name=field, dtype=str(dtype),
                      unit="mm" if dataset == RAINFALL and field == "maximum_rainfall_in_a_day" else None)
            for field, dtype in frame.dtypes.items()
        ], time_field="month" if dataset == RAINFALL else None,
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

    @staticmethod
    def _id(spec, content):
        import json
        fingerprint = hashlib.sha256(content)
        fingerprint.update(json.dumps(spec.model_dump(mode="json"), sort_keys=True).encode())
        return fingerprint.hexdigest()

    @staticmethod
    def _select(frame, spec):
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
            if spec.dataset != RAINFALL:
                raise ValueError("This dataset has no declared time field.")
            start, end = spec.time_window.start, spec.time_window.end
            if start.tzinfo is not None:
                raise ValueError("Rainfall months are timezone-naive.")
            frame = frame.loc[(frame["month"] >= start) & (frame["month"] < end)]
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
