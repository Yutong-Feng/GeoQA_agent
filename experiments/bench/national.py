"""Data of the World Bank and Our World in Data subsets of the benchmark.

Each snapshot becomes one table with one row per entity and year. World Bank fields carry
the indicator name as their description, and Our World in Data fields carry the unit and
description of the chart metadata bundled with each file, so a reader of the catalog can
tell nominal GDP per capita in current US$ from GDP per capita at purchasing power parity.
"""

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from geoqa.contracts.data import DatasetSchema, FieldInfo  # noqa: E402
from tests.fakes import FakeDataAgent  # noqa: E402

ROOT = REPO / "data" / "geoanswer_bench"
SUBSETS = ["World Bank Open Data", "Our World in Data"]
KEYS = [FieldInfo(name="country", dtype="str", description="country or region name"),
        FieldInfo(name="iso3", dtype="str", description="ISO 3166-1 alpha-3 code, empty for regions"),
        FieldInfo(name="year", dtype="int64", unit="year")]


def world_bank(path: Path) -> tuple[DatasetSchema, pd.DataFrame]:
    """A World Bank API dump `[meta, records]` of one indicator as a table."""
    _, records = json.loads(path.read_text(encoding="utf-8"))
    indicators = {(r["indicator"]["id"], r["indicator"]["value"]) for r in records}
    if len(indicators) != 1:
        raise ValueError(f"{path.name} holds {len(indicators)} indicators, expected one")
    (code, name), = indicators
    frame = pd.DataFrame({"country": [r["country"]["value"] for r in records],
                          "iso3": [r["countryiso3code"] for r in records],
                          "year": [int(r["date"]) for r in records],
                          code: pd.to_numeric(pd.Series([r["value"] for r in records]), errors="raise").astype(float)})
    schema = DatasetSchema(name=path.stem, kind="table", fields=[*KEYS, FieldInfo(name=code, dtype="float64", description=name)],
                           description=f"World Bank World Development Indicators: {name}. One row per country and year.")
    return schema, frame.sort_values(["country", "year"], ignore_index=True)


def our_world_in_data(path: Path) -> tuple[DatasetSchema, pd.DataFrame]:
    """An Our World in Data chart CSV as a table, with field units and descriptions from its metadata file."""
    raw = pd.read_csv(path)
    meta = json.loads(path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    values = [c for c in raw.columns if c not in ("Entity", "Code", "Year")]
    columns = list(meta["columns"].values())
    if len(columns) != len(values):
        raise ValueError(f"{path.name} has {len(values)} value columns but its metadata describes {len(columns)}")
    # The metadata lists the chart's columns in the order the CSV holds them.
    fields = [FieldInfo(name=v, dtype=str(raw[v].dtype), unit=m.get("unit") or None,
                        description=f"{m['titleLong']}. {m.get('descriptionShort', '')}".strip())
              for v, m in zip(values, columns)]
    frame = raw.rename(columns={"Entity": "country", "Code": "iso3", "Year": "year"})
    frame["iso3"] = frame["iso3"].fillna("")
    chart = meta["chart"]
    schema = DatasetSchema(name=path.stem, kind="table", fields=[*KEYS, *fields],
                           description=f"Our World in Data: {chart['title']}. {chart.get('citation', '')}. "
                                       "One row per country or region and year.")
    return schema, frame


def national_agent(root: Path = ROOT) -> FakeDataAgent:
    """A Data Agent over every snapshot of both subsets."""
    datasets = {}
    for subset in SUBSETS:
        for path in sorted((root / subset / "source_data").iterdir()):
            if path.suffix == ".json" and path.name.startswith("worldbank_"):
                schema, frame = world_bank(path)
            elif path.suffix == ".csv":
                schema, frame = our_world_in_data(path)
            else:
                continue
            datasets[schema.name] = (schema, frame, path.name)
    return FakeDataAgent(datasets)
