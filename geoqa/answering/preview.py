"""Bounded text views of step outputs, the only form in which data reaches the Answering Agent's model."""

import json

import geopandas as gpd
import pandas as pd

from geoqa.contracts.data import DataRef
from geoqa.contracts.experiment import ExperimentResult


def preview_frame(frame: pd.DataFrame, rows: int) -> str:
    """Renders the shape, dtypes and first `rows` rows of a query result.

    Vector results show their geometry types, CRS and bounds in place of coordinates,
    which cost many tokens and which claims rarely cite.
    """
    lines = [f"{len(frame)} rows x {frame.shape[1]} columns"]
    if isinstance(frame, gpd.GeoDataFrame):
        geometry = frame.geometry
        types = ", ".join(sorted(geometry.geom_type.dropna().unique()))
        bounds = geometry.total_bounds.tolist()
        lines.append(f"geometry {types} in {frame.crs.to_string()}, bounds (minx, miny, maxx, maxy) {bounds}")
        frame = pd.DataFrame(frame.drop(columns=geometry.name))
    lines.append("dtypes " + ", ".join(f"{name}: {dtype}" for name, dtype in frame.dtypes.items()))
    if len(frame) > rows:
        lines.append(f"first {rows} rows")
    lines.append(frame.head(rows).to_string(index=False))
    return "\n".join(lines)


def preview_experiment(result: ExperimentResult) -> str:
    """Renders the estimates, diagnostics and methodology of an experiment as JSON."""
    return result.model_dump_json(include={"method", "estimates", "ci_level", "diagnostics", "methodology"})


def summarize(output: DataRef | ExperimentResult) -> str:
    """Names in one line what a step computed, for listing the steps of earlier rounds."""
    if isinstance(output, DataRef):
        return f"query {output.spec.model_dump_json(exclude_defaults=True)}"
    estimates = ", ".join(f"{e.name} = {e.value:g}" for e in output.estimates)
    return f"experiment {json.dumps(output.spec, ensure_ascii=False)} estimated {estimates}"
