"""Contract between every agent and the Data Agent, the only component that reads the data lake.

File formats (csv, xlsx, geojson, ...) never cross this boundary. Tables arrive as
`pd.DataFrame` and vector data as `gpd.GeoDataFrame`, a DataFrame subclass with a CRS.
"""

from datetime import datetime
from typing import Any, Literal, Protocol

import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator, model_validator
from shapely.geometry import shape
from shapely.validation import explain_validity

from geoqa.contracts.base import Contract

Scalar = str | int | float | bool
AggFunc = Literal["sum", "mean", "median", "min", "max", "count"]


class TimeWindow(Contract):
    """Half-open time interval, start <= t < end."""

    start: datetime
    end: datetime

    @field_validator("end")
    @classmethod
    def _after_start(cls, end: datetime, info: ValidationInfo) -> datetime:
        start = info.data.get("start")
        if start is None:
            return end
        if (start.tzinfo is None) != (end.tzinfo is None):
            raise ValueError("start and end must both carry a timezone or both omit it")
        if end <= start:
            raise ValueError("end must be after start")
        return end


class Filter(Contract):
    """Attribute condition `field op value`. Membership ops take a list, the others a scalar."""

    field: str
    op: Literal["==", "!=", "<", "<=", ">", ">=", "in", "not_in", "contains"]
    value: Scalar | list[Scalar]

    @model_validator(mode="after")
    def _value_matches_op(self) -> "Filter":
        wants_list = self.op in ("in", "not_in")
        if wants_list != isinstance(self.value, list):
            raise ValueError(f"op {self.op!r} needs a {'list' if wants_list else 'scalar'} value")
        return self


class SpatialFilter(Contract):
    """Keep features whose geometry satisfies `predicate` against `geometry`."""

    predicate: Literal["intersects", "within"]
    geometry: dict[str, Any]  # GeoJSON geometry object
    crs: str = "EPSG:4326"

    @field_validator("geometry")
    @classmethod
    def _is_valid_geometry(cls, geometry: dict[str, Any]) -> dict[str, Any]:
        try:
            parsed = shape(geometry)
        except Exception as e:  # shapely raises several unrelated types for malformed GeoJSON
            raise ValueError(f"not a GeoJSON geometry: {e}") from e
        if not parsed.is_valid:
            # Predicates on invalid geometry, such as a self-intersecting ring, give wrong answers.
            raise ValueError(f"invalid geometry: {explain_validity(parsed)}")
        return geometry


class QuerySpec(Contract):
    """A complete, self-contained query. The same spec on the same snapshot yields the same data.

    `time_window` applies to the dataset's `DatasetSchema.time_field`. Without `aggregate`,
    the result holds `fields` (every field when empty), and vector results keep their
    geometry. With `aggregate`, each listed field is reduced by its function, per `group_by`
    group when given, and the result holds only the `group_by` and `aggregate` fields.
    """

    dataset: str
    fields: list[str] = []  # empty selects every field
    filters: list[Filter] = []
    time_window: TimeWindow | None = None
    spatial: SpatialFilter | None = None
    group_by: list[str] = []
    aggregate: dict[str, AggFunc] = {}

    @model_validator(mode="after")
    def _output_columns_are_unambiguous(self) -> "QuerySpec":
        if self.group_by and not self.aggregate:
            raise ValueError("group_by requires at least one aggregate")
        if self.fields and self.aggregate:
            raise ValueError("fields and aggregate are exclusive, since aggregate defines the output fields")
        return self


class DataRef(Contract):
    """Provenance handle that the Data Agent exchanges for exactly the same data."""

    ref_id: str
    spec: QuerySpec
    source: str  # where the rows came from, such as a file or table name
    queried_at: datetime


class QueryResult(BaseModel):
    """Data plus its provenance. Raw data only travels on edges that touch the Data Agent."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    ref: DataRef
    frame: pd.DataFrame  # a GeoDataFrame for vector datasets unless aggregated


class FieldInfo(Contract):
    name: str
    dtype: str  # pandas dtype name, or "geometry"
    unit: str | None = None
    description: str = ""


class DatasetInfo(Contract):
    """One catalog entry."""

    name: str
    kind: Literal["table", "vector"]
    description: str


class DatasetSchema(DatasetInfo):
    """Everything a caller needs to write a valid `QuerySpec` for one dataset."""

    fields: list[FieldInfo]
    time_field: str | None = None
    time_coverage: TimeWindow | None = None
    crs: str | None = None
    bounds: tuple[float, float, float, float] | None = None  # (minx, miny, maxx, maxy) in `crs`

    @model_validator(mode="after")
    def _vector_has_crs(self) -> "DatasetSchema":
        if self.kind == "vector" and self.crs is None:
            raise ValueError("vector datasets must declare a crs")
        return self


class DataAgent(Protocol):
    """Single gateway to the data lake.

    Implementations are stateless, so every call depends only on its arguments. An unknown
    dataset raises `KeyError` and an invalid spec (such as an unknown field) raises
    `ValueError`, which lets callers tell a bad request apart from an infrastructure failure.
    """

    def catalog(self) -> list[DatasetInfo]:
        """Lists every dataset callers may query."""
        ...

    def describe(self, dataset: str) -> DatasetSchema:
        """Returns the fields, units and coverage of one dataset."""
        ...

    def query(self, spec: QuerySpec) -> QueryResult:
        """Runs a query and returns the data with a `DataRef` that reproduces it."""
        ...

    def fetch(self, ref: DataRef) -> QueryResult:
        """Returns exactly the data that `ref` was issued for."""
        ...
