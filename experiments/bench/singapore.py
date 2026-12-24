"""Data of the Singapore subset of the benchmark: government open data and OpenStreetMap snapshots.

SingStat tables arrive wide, one column per period and one row per series, with the series
hierarchy written as indentation, so a leaf such as "Central Region" recurs under several
parents. They are reshaped into one row per series and period, the series named by its full
path, such as "Acute Hospitals > Public > Central Region", so one series and one period
select one row. KML exports keep their attributes in an HTML table, which is flattened into
fields. Field descriptions list the values of low-cardinality text fields, so a reader can
write filters with the exact values the data holds. Files load on first use, since the
largest layer alone is 190 MB.
"""

import re
import sys
from functools import cache
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "real"))

from geoqa.contracts.data import DatasetInfo, DatasetSchema, FieldInfo  # noqa: E402
from snapshot import _flatten  # noqa: E402
from tests.fakes import FakeDataAgent  # noqa: E402

ROOT = REPO / "data" / "geoanswer_bench"
SUBSET = "Singapore GeoData"
MANIFEST = "additional_sources_manifest.csv"
MISSING = {"na", "-"}  # SingStat's markers of a value not available
LISTED = 40  # text fields with at most this many distinct values list them all
SERIES_LISTED = 600  # a SingStat series path is the only way to select a row, so far more are listed
MONTHS = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                      "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


def _period(label: str) -> dict[str, int]:
    """The year and, for monthly or quarterly columns, the month or quarter a SingStat column header names.

    Raises:
        ValueError: The header is none of "2024", "2024Jan" or "20241Q".
    """
    label = label.strip()
    if m := re.fullmatch(r"(\d{4})", label):
        return {"year": int(m[1])}
    if (m := re.fullmatch(r"(\d{4})([A-Z][a-z]{2})", label)) and m[2] in MONTHS:
        return {"year": int(m[1]), "month": MONTHS[m[2]]}
    if m := re.fullmatch(r"(\d{4})([1-4])Q", label):
        return {"year": int(m[1]), "quarter": int(m[2])}
    raise ValueError(f"unrecognised SingStat period {label!r}")


def singstat_long(raw: pd.DataFrame) -> pd.DataFrame:
    """A wide SingStat table, `DataSeries` then one column per period, as one row per series and period.

    Returns:
        Columns `series` (the path of labels from the top level, joined by " > "), `period`
        (the column header), `year`, `month` or `quarter` when the table has them, and
        `value` (float, NaN where SingStat marks a value not available).

    Raises:
        ValueError: An indentation skips a level, a value is neither a number nor a missing
            marker, or a series and period recur.
    """
    labels = raw["DataSeries"].astype(str)
    indents = labels.str.len() - labels.str.lstrip(" ").str.len()
    depth = {w: i for i, w in enumerate(sorted(indents.unique()))}
    path: list[str] = []
    series = []
    for label, indent in zip(labels.str.strip(), indents):
        level = depth[indent]
        if level > len(path):
            raise ValueError(f"series {label!r} is indented {level} levels below a parent at level {len(path) - 1}")
        path = path[:level] + [label]
        series.append(" > ".join(path))
    periods = [c for c in raw.columns if c != "DataSeries"]
    cells = raw[periods].astype(str).map(str.strip)
    bad = sorted({v for v in cells.to_numpy().ravel() if v not in MISSING and not re.fullmatch(r"-?[\d.]+", v)})
    if bad:
        raise ValueError(f"values that are neither numbers nor missing markers: {bad[:5]}")
    values = cells.where(~cells.isin(MISSING)).astype(float)
    long = pd.concat([pd.Series(series, index=values.index, name="series"), values], axis=1).melt(
        id_vars="series", var_name="period", value_name="value")
    stamps = pd.DataFrame([_period(p) for p in long["period"]], index=long.index)
    long = pd.concat([long[["series", "period"]], stamps, long[["value"]]], axis=1)
    if long.duplicated(["series", "period"]).any():
        raise ValueError(f"series recur: {sorted(long.loc[long.duplicated(['series', 'period']), 'series'].unique())[:5]}")
    return long


def _is_singstat(path: Path) -> bool:
    return path.read_text(encoding="utf-8-sig").split(",", 1)[0] == "DataSeries"


def _load(path: Path) -> pd.DataFrame:
    if path.suffix == ".geojson":
        frame = _flatten(gpd.read_file(path))
        return frame if frame.crs is not None else frame.set_crs("EPSG:4326")
    raw = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    return singstat_long(raw) if _is_singstat(path) else raw


def _describe_values(column: pd.Series, limit: int) -> str:
    """The values of a text field when there are few, else how many and a few of them."""
    values = sorted(column.dropna().astype(str).unique())
    if len(values) <= limit:
        return "Values: " + "; ".join(values)
    return f"{len(values)} distinct values, such as " + "; ".join(values[:10])


def _fields(frame: pd.DataFrame, singstat: bool) -> list[FieldInfo]:
    out = []
    geometry = frame.geometry.name if isinstance(frame, gpd.GeoDataFrame) else None
    for name, dtype in frame.dtypes.items():
        if name == geometry:
            types = ", ".join(sorted(frame.geometry.geom_type.dropna().unique()))
            out.append(FieldInfo(name=name, dtype="geometry", description=f"{types} in {frame.crs.to_string()}"))
            continue
        column = frame[name]
        if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
            text = f"from {column.min()} to {column.max()}" if column.notna().any() else "all missing"
        else:
            text = _describe_values(column, SERIES_LISTED if singstat and name == "series" else LISTED)
        out.append(FieldInfo(name=name, dtype=str(dtype), description=text))
    return out


class SingaporeSnapshots(FakeDataAgent):
    """`DataAgent` over the Singapore snapshots that loads each file on first use and keeps it."""

    def __init__(self, root: Path = ROOT):
        source = root / SUBSET / "source_data"
        manifest = pd.read_csv(source / MANIFEST).set_index("filename")
        self._paths = {p.stem: p for p in sorted(source.iterdir())
                       if p.suffix in (".csv", ".geojson") and p.name != MANIFEST}
        self._info = {name: self._entry(name, path, manifest) for name, path in self._paths.items()}
        super().__init__({})

    @staticmethod
    def _entry(name: str, path: Path, manifest: pd.DataFrame) -> DatasetInfo:
        if path.name in manifest.index:
            row = manifest.loc[path.name]
            title = f"{row['official_dataset_name']} ({row['agency']})"
        else:
            title = name.replace("_", " ")
        if path.suffix == ".geojson":
            info = pyogrio.read_info(path)
            return DatasetInfo(name=name, kind="vector", description=f"{title}. {info['features']} features.")
        shape = "SingStat table, one row per series and period" if _is_singstat(path) else "table"
        return DatasetInfo(name=name, kind="table", description=f"{title}. {shape}.")

    def catalog(self) -> list[DatasetInfo]:
        return list(self._info.values())

    def describe(self, dataset: str) -> DatasetSchema:
        return self._get(dataset)[0]

    def _get(self, dataset: str) -> tuple[DatasetSchema, pd.DataFrame, str]:
        if dataset not in self._paths:
            raise KeyError(f"unknown dataset {dataset!r}")
        return self._loaded(dataset)

    @cache
    def _loaded(self, dataset: str) -> tuple[DatasetSchema, pd.DataFrame, str]:
        path, info = self._paths[dataset], self._info[dataset]
        frame = _load(path)
        geo = isinstance(frame, gpd.GeoDataFrame)
        schema = DatasetSchema(
            name=dataset, kind=info.kind, description=info.description,
            fields=_fields(frame, path.suffix == ".csv" and _is_singstat(path)),
            crs=frame.crs.to_string() if geo else None,
            bounds=tuple(float(b) for b in frame.total_bounds) if geo and len(frame) else None)
        return schema, frame, path.name


