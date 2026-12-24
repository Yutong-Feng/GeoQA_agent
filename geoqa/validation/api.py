"""HTTP interface for running the GeoQA Validate Agent on method-produced answers.

Callers provide a question reading and a safe, declarative set of evidence checks.
The API never accepts executable Python from a request. Every request and report is
retained under ``GEOQA_VALIDATE_RUNS_DIR`` (default: experiment-validate/01_baseline/api-runs).
"""

from __future__ import annotations

import json
import copy
import csv
import os
import re
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from geoqa.contracts.answer import Answer
from geoqa.contracts.data import QuerySpec
from geoqa.contracts.review import GraphNode, Issue, QuestionRecord, ReviewRequest, ValidationReport
from geoqa.data_agent.service import SingaporeDataAgent
from geoqa.llm.config import SessionFactory, load_llm_config
from geoqa.validation.agent import Check, Comparison, Interpretation, Unavailable, Validator
from geoqa.validation.graph import Node

VALIDATOR_CONTRACT_VERSION = "2026-12-23.3"


class ReaderContractFailure(ValueError):
    """Reader could not produce a schema-valid, executable evidence plan."""


COMPACT_REPAIR_SYSTEM = """Repair only the listed evidence checks. Return one JSON object: {\"checks\":[...]}.\nDo not return the full reading, answer narrative, source contents, or unrelated checks. Preserve each check_id, claim_id, and the claim's stated value. Use only exact source fields provided. For wide year tables, use hierarchy_linear_fit_predict with the matching row selector and year_fields; do not invent an x_field. Do not invent computed values. Make the smallest correction that resolves each listed error."""


def _compact_repair_payload(reading: dict[str, Any], errors: list[str],
                            claims: list[dict[str, str]], schemas: list[dict[str, Any]]) -> tuple[dict[str, Any], set[str]]:
    """Build a small targeted repair request containing no source data rows."""
    error_text = " ".join(errors)
    checks = reading.get("checks", []) if isinstance(reading, dict) else []
    failed_ids: set[str] = set()
    for check in checks:
        if not isinstance(check, dict):
            continue
        check_id = str(check.get("check_id", ""))
        claim_id = str(check.get("claim_id", ""))
        if check_id and (check_id in error_text or claim_id in error_text):
            failed_ids.add(check_id)
    if not failed_ids and checks:
        failed_ids = {str(check.get("check_id")) for check in checks if isinstance(check, dict) and check.get("check_id")}
    relevant_checks = [check for check in checks if isinstance(check, dict) and check.get("check_id") in failed_ids]
    linked_ids = {str(check.get("claim_id")) for check in relevant_checks if check.get("claim_id")}
    relevant_claims = [claim for claim in claims if claim.get("claim_id") in linked_ids]
    referenced_datasets = set()
    for check in relevant_checks:
        for spec in (check.get("inputs") or {}).values() if isinstance(check.get("inputs"), dict) else []:
            if isinstance(spec, dict) and spec.get("dataset"):
                referenced_datasets.add(str(spec["dataset"]))
    compact_schemas = []
    for schema in schemas:
        if not isinstance(schema, dict):
            continue
        name = str(schema.get("dataset_id") or schema.get("dataset") or schema.get("name") or "")
        if referenced_datasets and name not in referenced_datasets:
            continue
        fields = schema.get("fields", [])
        if isinstance(fields, list):
            fields = [field.get("name") if isinstance(field, dict) else str(field) for field in fields]
        compact_schemas.append({"dataset": name, "fields": fields[:160] if isinstance(fields, list) else []})
    return ({"errors": errors, "claims": relevant_claims, "checks": relevant_checks,
             "source_schemas": compact_schemas}, failed_ids)


def _merge_compact_repair(base: dict[str, Any], repair: dict[str, Any], allowed_ids: set[str]) -> dict[str, Any]:
    """Apply only explicitly requested check replacements."""
    replacements = repair.get("checks") if isinstance(repair, dict) else None
    if not isinstance(replacements, list) or not replacements:
        raise ValueError("compact repair response must contain non-empty checks")
    replacement_map = {}
    for item in replacements:
        if not isinstance(item, dict) or item.get("check_id") not in allowed_ids:
            raise ValueError("compact repair returned an out-of-scope check")
        replacement_map[str(item["check_id"])] = item
    merged = copy.deepcopy(base)
    for check in merged.get("checks", []):
        check_id = str(check.get("check_id", "")) if isinstance(check, dict) else ""
        if check_id in replacement_map:
            before = check
            after = replacement_map[check_id]
            if after.get("claim_id") != before.get("claim_id"):
                raise ValueError("compact repair changed claim linkage")
            check.clear()
            check.update(after)
    return merged


def _reader_input_upper_bound(text: str) -> int:
    """Conservative token estimate for reader-model preflight without clipping prompts.

    UTF-8 byte length is a very loose token bound for English/schema-heavy prompts
    and caused false budget stops after only ~20k provider tokens. This estimator
    counts ASCII words, punctuation, whitespace and non-ASCII characters separately,
    applies a 1.45 safety factor, then adds protocol/framing headroom. Provider-reported
    usage remains authoritative after each request; output tokens are separately capped.
    """
    ascii_alnum = ascii_punctuation = whitespace = non_ascii = 0
    for char in text:
        if char.isspace():
            whitespace += 1
        elif ord(char) < 128:
            if char.isalnum() or char == "_":
                ascii_alnum += 1
            else:
                ascii_punctuation += 1
        else:
            non_ascii += 1
    estimate = (ascii_alnum / 3.1) + (ascii_punctuation / 1.5) + (whitespace / 8.0) + (non_ascii * 1.75)
    return math.ceil(estimate * 1.45) + 2048


def _reader_billable_tokens(reply) -> int:
    """Count provider input and output tokens, excluding cache-read inputs."""
    input_tokens = int(reply.input_tokens or 0)
    cached_input_tokens = int(getattr(reply, "cached_input_tokens", 0) or 0)
    return max(0, input_tokens - cached_input_tokens) + int(reply.output_tokens or 0)


class CheckInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    check_id: str
    claim_id: str | None = None
    level: Literal["data", "information", "knowledge"]
    route: Literal["target", "condition", "inference"] | None = None
    category: Literal["data", "reasoning", "coverage", "other"]
    detail: str
    role: Literal["required", "diagnostic", "deferred"] = "required"
    inputs: dict[str, str | QuerySpec] = Field(default_factory=dict)
    comparison: dict[str, Any]

    @model_validator(mode="after")
    def validate_comparison(self):
        if self.comparison.get("op") not in {"same", "set", "count", "distance", "stated"}:
            raise ValueError("comparison.op must be same, set, count, distance or stated")
        if "stated" not in self.comparison or not isinstance(self.comparison.get("compute"), dict):
            raise ValueError("comparison needs stated and a compute expression object")
        return self


class NodeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    node_id: str
    kind: Literal["obligation", "claim"]
    statement: str
    children: list[str] = Field(default_factory=list)
    combine: Literal["all", "any", "not"] = "all"
    requires: list[str] = Field(default_factory=list)
    role: Literal["required", "diagnostic", "deferred"] = "required"
    level: Literal["data", "information", "knowledge"] | None = None
    route: Literal["target", "condition", "inference"] | None = None
    claim_id: str | None = None

    def to_node(self) -> Node:
        return Node(node_id=self.node_id, kind=self.kind, statement=self.statement,
                    children=tuple(self.children), combine=self.combine, requires=tuple(self.requires),
                    role=self.role, level=self.level, route=self.route, claim_id=self.claim_id)


class ReadingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: QuestionRecord
    checks: list[CheckInput]
    nodes: list[NodeInput] = Field(default_factory=list)


class AutoReadingInput(BaseModel):
    """Compact tool schema for the LLM reader; graph nodes are added only when needed."""

    model_config = ConfigDict(extra="forbid")
    question: QuestionRecord
    checks: list[CheckInput] = Field(min_length=1)


class ReviewPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str | None = None
    question_id: str
    method: str
    request: ReviewRequest
    reading: ReadingInput


class AutoReviewPayload(BaseModel):
    """Input for a reference-blind gpt-6-luna reader followed by the shared Validate Agent."""

    model_config = ConfigDict(extra="forbid")
    run_id: str | None = None
    question_id: str
    method: str
    question: str
    answer: Answer
    source_files: list[str] = Field(min_length=1, max_length=20)
    prior_longcat_tokens: int = Field(default=0, ge=0)
    reader_budget_limit_tokens: int | None = None  # accepted for old clients; no longer enforced
    # Internal recovery path: reuse a persisted, reference-blind reader result
    # after a prior reader call failed its contract. The same Validate executor
    # still runs and records every data check; this avoids spending tokens on a
    # second extraction attempt for the identical answer.
    reading_override: dict[str, Any] | None = None


def _frame(inputs: dict[str, Any], name: str):
    value = inputs[name]
    if not hasattr(value, "frame"):
        raise ValueError(f"compute input {name!r} has no data frame")
    return value.frame


def _point_distances(anchor, targets) -> np.ndarray:
    if not isinstance(anchor, gpd.GeoDataFrame) or anchor.empty:
        raise ValueError("nearest/count_within needs a selected anchor feature")
    if not isinstance(targets, gpd.GeoDataFrame):
        raise ValueError("nearest/count_within target input must be a vector dataset")
    if targets.empty:
        return np.array([], dtype=float)
    if anchor.crs is None:
        anchor = anchor.set_crs("EPSG:4326")
    if targets.crs is None:
        targets = targets.set_crs("EPSG:4326")
    anchor = anchor.to_crs("EPSG:32648") if anchor.crs.to_string() != "EPSG:32648" else anchor
    targets = targets.to_crs("EPSG:32648") if targets.crs.to_string() != "EPSG:32648" else targets
    anchor_geometry = anchor.geometry.iloc[0]
    if len(anchor) > 1 and any(not anchor_geometry.equals(other) for other in anchor.geometry.iloc[1:]):
        raise ValueError(f"nearest/count_within anchor selection has {len(anchor)} distinct geometries")
    if anchor_geometry is None or anchor_geometry.is_empty:
        raise ValueError("nearest/count_within anchor geometry is empty")
    # Singapore's local UTM zone gives metric planar distances; both anchors and
    # targets may be points, lines, or polygons and use their actual geometries.
    return np.asarray([anchor_geometry.distance(geometry) if geometry is not None and not geometry.is_empty
                       else float("inf") for geometry in targets.geometry], dtype=float)


def _hierarchy_row(frame, label_field: str, path: list[str] | None = None,
                   ancestor_path: list[str] | None = None, leaf_contains: str | None = None):
    """Resolve one row by its indentation-derived ancestor path in a hierarchical CSV."""
    if label_field not in frame.columns:
        raise ValueError(f"hierarchy label field {label_field!r} is unavailable")
    stack: list[tuple[int, str]] = []
    matches = []
    wanted = [str(part).strip() for part in path] if path is not None else None
    ancestors = [str(part).strip() for part in ancestor_path] if ancestor_path is not None else None
    for index, value in frame[label_field].items():
        raw = "" if value is None else str(value)
        label = raw.strip()
        if not label:
            continue
        indent = len(raw) - len(raw.lstrip())
        while stack and stack[-1][0] >= indent:
            stack.pop()
        stack.append((indent, label))
        labels = [part for _, part in stack]
        if wanted is not None and labels == wanted:
            matches.append(index)
        elif ancestors is not None and leaf_contains and labels[:-1] == ancestors \
                and leaf_contains.casefold() in label.casefold():
            matches.append(index)
    selector = wanted if wanted is not None else {"ancestor_path": ancestors, "leaf_contains": leaf_contains}
    if len(matches) != 1:
        raise ValueError(f"hierarchy selector {selector!r} resolved to {len(matches)} rows; expected exactly one")
    return frame.loc[matches[0]]


def _compute(expr: dict[str, Any], evidence: dict[str, Any]):
    """Evaluate a small allow-listed expression tree over DataAgent query results."""
    def as_number(value: Any) -> float:
        if isinstance(value, bool):
            raise ValueError("boolean evidence cannot be used as a number")
        if isinstance(value, (int, float, np.number)):
            return float(value)
        try:
            return float(str(value).strip().replace(",", ""))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"expected numeric evidence value, got {value!r}") from exc

    op = expr.get("op")
    if op == "unavailable":
        return Unavailable(str(expr.get("reason", "The claim cannot be recomputed from the available evidence.")))
    # Accept the unambiguous spelling used by several method readers. A bare
    # `count` is a count of selected source records; column counts must name a
    # field and use aggregate(function=count), so this alias cannot silently
    # change the unit being evaluated.
    if op == "count" and not expr.get("field"):
        expr = {**expr, "op": "row_count"}
        op = "row_count"
    if op == "constant":
        return as_number(expr["value"])
    if op in {"add", "subtract", "multiply", "divide"}:
        left = as_number(_compute(expr["left"], evidence))
        right = as_number(_compute(expr["right"], evidence))
        if op == "add": return left + right
        if op == "subtract": return left - right
        if op == "multiply": return left * right
        if right == 0: raise ValueError("division by zero in compute expression")
        return left / right
    if op == "vector":
        items = expr["items"]
        return [_compute(item, evidence) for item in items]
    if op == "linear_fit_predict":
        frame = _frame(evidence, expr["source"])
        x, y = frame[expr["x_field"]].astype(float), frame[expr["y_field"]].astype(float)
        slope, intercept = np.polyfit(x, y, 1)
        return float(slope * float(expr["target_x"]) + intercept)
    if op == "hierarchy_value":
        frame = _frame(evidence, expr["source"])
        row = _hierarchy_row(frame, expr["label_field"], expr.get("path"),
                             expr.get("ancestor_path"), expr.get("leaf_contains"))
        return row[expr["value_field"]]
    if op == "hierarchy_values":
        frame = _frame(evidence, expr["source"])
        row = _hierarchy_row(frame, expr["label_field"], expr["path"])
        return "; ".join(f"{field}={row[field]}" for field in expr["value_fields"])
    if op == "hierarchy_sum":
        frame = _frame(evidence, expr["source"])
        values = []
        for path in expr["paths"]:
            row = _hierarchy_row(frame, expr["label_field"], path)
            values.append(float(row[expr["value_field"]]))
        return float(sum(values))
    if op == "hierarchy_linear_fit_predict":
        frame = _frame(evidence, expr["source"])
        row = _hierarchy_row(frame, expr["label_field"], expr.get("path"),
                             expr.get("ancestor_path"), expr.get("leaf_contains"))
        years = np.asarray([float(year) for year in expr["year_fields"]], dtype=float)
        values = np.asarray([float(row[field]) for field in expr["year_fields"]], dtype=float)
        if len(years) < 2:
            raise ValueError("hierarchy_linear_fit_predict needs at least two year fields")
        slope, intercept = np.polyfit(years, values, 1)
        return float(slope * float(expr["target_year"]) + intercept)
    if op == "field_sum":
        frame = _frame(evidence, expr["source"])
        if len(frame) != 1:
            raise ValueError(f"field_sum needs exactly one selected row, got {len(frame)}")
        return float(sum(float(frame.iloc[0][field]) for field in expr["fields"]))
    if op == "field_group_sums":
        frame = _frame(evidence, expr["source"])
        if len(frame) != 1:
            raise ValueError(f"field_group_sums needs exactly one selected row, got {len(frame)}")
        return [float(sum(float(frame.iloc[0][field]) for field in group)) for group in expr["groups"]]
    if op == "field_group_ratios":
        numerator = _frame(evidence, expr["numerator_source"])
        denominator = _frame(evidence, expr["denominator_source"])
        if len(numerator) != 1 or len(denominator) != 1:
            raise ValueError("field_group_ratios needs one selected row from each input")
        numerator_groups, denominator_groups = expr["numerator_groups"], expr["denominator_groups"]
        if len(numerator_groups) != len(denominator_groups):
            raise ValueError("field_group_ratios needs paired numerator and denominator groups")
        ratios = []
        for top, bottom in zip(numerator_groups, denominator_groups, strict=True):
            denominator_total = sum(float(denominator.iloc[0][field]) for field in bottom)
            if denominator_total == 0:
                raise ValueError("field_group_ratios denominator is zero")
            numerator_total = sum(float(numerator.iloc[0][field]) for field in top)
            ratios.append(numerator_total / denominator_total)
        return ratios
    if op == "rank":
        items = expr["items"]
        evaluated = [(str(item["label"]), float(_compute(item["value"], evidence))) for item in items]
        reverse = expr.get("order", "descending") == "descending"
        ordered = sorted(evaluated, key=lambda item: item[1], reverse=reverse)
        groups: list[list[str]] = []
        previous = None
        for label, value in ordered:
            if previous is None or not np.isclose(value, previous, rtol=1e-10, atol=1e-12):
                groups.append([label])
            else:
                groups[-1].append(label)
            previous = value
        return " > ".join(" = ".join(group) for group in groups)

    if op == "point_coordinates":
        frame = _frame(evidence, expr["source"])
        if len(frame) != 1:
            return Unavailable(f"point_coordinates requires one unambiguous feature; query selected {len(frame)} rows.")
        geometry = frame.geometry.iloc[0]
        if geometry.geom_type != "Point":
            return Unavailable("point_coordinates cannot identify one Point geometry from the selected feature.")
        precision = expr.get("precision", 6)
        if isinstance(precision, list) and len(precision) == 2:
            lon_precision, lat_precision = map(int, precision)
        else:
            lon_precision = lat_precision = int(precision)
        if not (0 <= lon_precision <= 12 and 0 <= lat_precision <= 12):
            raise ValueError("point_coordinates precision must be from 0 to 12")
        return f"{geometry.x:.{lon_precision}f}, {geometry.y:.{lat_precision}f}"
    if op == "geometry_centroid":
        frame = _frame(evidence, expr["source"])
        if len(frame) != 1:
            raise ValueError(f"geometry_centroid needs exactly one row, got {len(frame)}")
        geometry = frame.geometry.iloc[0]
        if geometry is None or geometry.is_empty:
            raise ValueError("geometry_centroid needs a non-empty geometry")
        centroid = geometry.centroid
        precision = expr.get("precision", 6)
        if isinstance(precision, list) and len(precision) == 2:
            lon_precision, lat_precision = map(int, precision)
        else:
            lon_precision = lat_precision = int(precision)
        if not (0 <= lon_precision <= 12 and 0 <= lat_precision <= 12):
            raise ValueError("geometry_centroid precision must be from 0 to 12")
        return f"{centroid.x:.{lon_precision}f}, {centroid.y:.{lat_precision}f}"
    if op == "geometry_vertex_mean":
        frame = _frame(evidence, expr["source"])
        if len(frame) != 1:
            raise ValueError(f"geometry_vertex_mean needs exactly one row, got {len(frame)}")
        geometry = frame.geometry.iloc[0]
        if geometry is None or geometry.is_empty:
            raise ValueError("geometry_vertex_mean needs a non-empty geometry")

        def coordinates(geom):
            if geom.geom_type == "Polygon":
                rings = [geom.exterior, *geom.interiors]
                return [coordinate[:2] for ring in rings for coordinate in ring.coords]
            if geom.geom_type in {"Point", "LineString", "LinearRing"}:
                return [coordinate[:2] for coordinate in geom.coords]
            if hasattr(geom, "geoms"):
                return [coordinate for part in geom.geoms for coordinate in coordinates(part)]
            return []

        points = coordinates(geometry)
        if not points:
            raise ValueError("geometry_vertex_mean found no coordinate vertices")
        precision = expr.get("precision", 6)
        if isinstance(precision, list) and len(precision) == 2:
            lon_precision, lat_precision = map(int, precision)
        else:
            lon_precision = lat_precision = int(precision)
        if not (0 <= lon_precision <= 12 and 0 <= lat_precision <= 12):
            raise ValueError("geometry_vertex_mean precision must be from 0 to 12")
        longitude = sum(point[0] for point in points) / len(points)
        latitude = sum(point[1] for point in points) / len(points)
        return f"{longitude:.{lon_precision}f}, {latitude:.{lat_precision}f}"

    source = expr.get("source")
    frame = _frame(evidence, source) if source else None
    if op == "row_count": return int(len(frame))
    if op == "distinct_count": return int(frame[expr["field"]].nunique(dropna=True))
    if op == "values": return frame[expr["field"]].dropna().tolist()
    if op == "value":
        if len(frame) != 1:
            return Unavailable(f"value requires one unambiguous row; query selected {len(frame)} rows.")
        return frame.iloc[0][expr["field"]]
    if op == "aggregate":
        function = expr["function"]
        if function not in {"sum", "mean", "median", "min", "max", "count"}:
            raise ValueError("aggregate function must be sum, mean, median, min, max or count")
        return frame[expr["field"]].agg(function)
    if op in {"nearest_distance_m", "nearest_identity", "count_within_m", "count_within_polygon"}:
        anchor_name = expr["anchor"]
        anchor_result = evidence[anchor_name]
        anchor_frame = _frame(evidence, anchor_name)
        if not isinstance(anchor_frame, gpd.GeoDataFrame):
            return Unavailable(f"{op} anchor input {anchor_name!r} has no spatial geometry.")
        if anchor_frame.empty:
            spec = getattr(getattr(anchor_result, "ref", None), "spec", None)
            filters = [condition.model_dump(mode="json") for condition in spec.filters] if spec else []
            return Unavailable(f"{op} anchor input {anchor_name!r} selected 0 rows; filters={filters!r}")
        if len(anchor_frame) != 1:
            return Unavailable(f"{op} requires one anchor feature; input {anchor_name!r} selected {len(anchor_frame)}.")
        target_frame = _frame(evidence, expr["targets"])
        if not isinstance(target_frame, gpd.GeoDataFrame):
            return Unavailable(f"{op} target input {expr['targets']!r} has no spatial features.")
        if op == "count_within_polygon":
            anchor_geometry = anchor_frame.geometry.iloc[0]
            if anchor_geometry is None or anchor_geometry.is_empty or not anchor_geometry.is_valid:
                return Unavailable("count_within_polygon anchor geometry is empty or invalid.")
            if anchor_geometry.geom_type not in {"Polygon", "MultiPolygon"}:
                return Unavailable("count_within_polygon anchor must be a Polygon or MultiPolygon.")
            if target_frame.empty:
                return 0
            if anchor_frame.crs is None:
                anchor_frame = anchor_frame.set_crs("EPSG:4326")
                anchor_geometry = anchor_frame.geometry.iloc[0]
            if target_frame.crs is None:
                target_frame = target_frame.set_crs("EPSG:4326")
            if target_frame.crs != anchor_frame.crs:
                target_frame = target_frame.to_crs(anchor_frame.crs)
            geometries = target_frame.geometry
            if geometries.isna().any() or geometries.is_empty.any() or not geometries.is_valid.all():
                return Unavailable("count_within_polygon target input contains empty or invalid geometries.")
            return int(geometries.within(anchor_geometry).sum())
        distances = _point_distances(anchor_frame, target_frame)
        if op == "count_within_m": return int((distances <= float(expr["radius_m"])).sum())
        if not len(distances) or not np.isfinite(distances).any():
            return Unavailable("nearest target dataset has no usable geometries.")
        index = int(np.argmin(distances))
        if op == "nearest_distance_m": return float(distances[index])
        return " ".join(str(target_frame.iloc[index][field]) for field in expr["identity_fields"])
    raise ValueError(f"unsupported compute operation {op!r}")


def _compile(reading: ReadingInput):
    checks = []
    for item in reading.checks:
        spec = item.comparison
        comparison = Comparison(op=spec["op"], stated=spec["stated"],
                                compute=lambda evidence, expr=spec["compute"]: _compute(expr, evidence))
        checks.append(Check(claim_id=item.claim_id, level=item.level, route=item.route, category=item.category,
                            detail=item.detail, inputs=item.inputs, test=None, check_id=item.check_id,
                            role=item.role, comparison=comparison))
    return Interpretation(question=reading.question, checks=checks, nodes=[node.to_node() for node in reading.nodes])


def _contract_failure_reading(
    candidate: Any,
    claims: list[Any],
    allowed_datasets: set[str],
    fields_by_dataset: dict[str, set[str]],
    question_text: str,
) -> ReadingInput | None:
    """Build a source-backed UNKNOWN check per claim from a malformed reader plan.

    This does not accept the answer as true. It only preserves replayable, schema-valid
    source queries, executes them, and lets the normal evidence adjudicator decide.
    """
    if not isinstance(candidate, dict) or not isinstance(candidate.get("checks"), list):
        return None
    raw_question = candidate.get("question")
    try:
        question = QuestionRecord.model_validate(raw_question)
    except Exception:
        question = QuestionRecord(purpose="other", measure=question_text,
                                  controls=[], extent=None, time=None, conditions=[])

    checks_by_claim: dict[str, list[tuple[str, QuerySpec]]] = {}
    for raw_check in candidate["checks"]:
        if not isinstance(raw_check, dict):
            continue
        claim_id = raw_check.get("claim_id")
        raw_inputs = raw_check.get("inputs")
        if not isinstance(claim_id, str) or not isinstance(raw_inputs, dict):
            continue
        for input_name, raw_spec in raw_inputs.items():
            if not isinstance(raw_spec, dict):
                continue
            try:
                spec = QuerySpec.model_validate(raw_spec)
            except Exception:
                continue
            if spec.dataset not in allowed_datasets:
                continue
            known_fields = fields_by_dataset.get(spec.dataset, set())
            referenced_fields = set(spec.fields) | set(spec.group_by) | set(spec.aggregate)
            referenced_fields.update(item.field for item in spec.filters)
            if referenced_fields - known_fields:
                continue
            bucket = checks_by_claim.setdefault(claim_id, [])
            if any(existing.model_dump(mode="json") == spec.model_dump(mode="json") for _, existing in bucket):
                continue
            safe_name = re.sub(r"[^A-Za-z0-9_]", "_", str(input_name))[:40] or "source"
            bucket.append((safe_name, spec))

    recovered: list[CheckInput] = []
    for claim in claims:
        selected = checks_by_claim.get(claim.claim_id, [])[:2]
        inputs: dict[str, QuerySpec] = {}
        for index, (name, spec) in enumerate(selected, start=1):
            key = f"{name}_{index}"
            while key in inputs:
                key += "_x"
            inputs[key] = spec
        recovered.append(CheckInput(
            check_id=f"recovery_{claim.claim_id}", claim_id=claim.claim_id,
            level="information", route=None, category="other",
            detail="Replay available source queries; adjudicate claim from returned records.",
            role="required", inputs=inputs,
            comparison={"op": "stated", "stated": claim.statement,
                        "compute": {"op": "unavailable",
                                    "reason": "The reader plan was malformed; use replayed source rows for adjudication."}},
        ))
    return ReadingInput(question=question, checks=recovered, nodes=[])


def _reading_contract_errors(
    reading: AutoReadingInput,
    allowed_datasets: set[str],
    fields_by_dataset: dict[str, set[str]],
    expected_claim_ids: set[str],
    normalizations: list[dict[str, Any]] | None = None,
) -> list[str]:
    errors: list[str] = []
    check_counts: dict[str, int] = {}
    for check in reading.checks:
        comparison = check.comparison
        stated = comparison.get("stated")
        compute_expr = comparison.get("compute", {})
        if isinstance(stated, str) and " > " in stated and compute_expr.get("op") != "rank":
            errors.append(f"{check.check_id}: ordered labels must be recomputed with the rank operation")
        def numeric_output_count(expr: dict[str, Any]) -> int | None:
            op = expr.get("op")
            if op == "vector":
                items = expr.get("items")
                if not isinstance(items, list):
                    return None
                counts = [numeric_output_count(item) if isinstance(item, dict) else None for item in items]
                return len(items) if all(count == 1 for count in counts) else None
            if op in {"constant", "field_sum", "aggregate", "linear_fit_predict", "hierarchy_linear_fit_predict",
                      "nearest_distance_m", "count_within_m", "count_within_polygon"}:
                return 1
            if op in {"field_group_sums", "field_group_ratios"}:
                groups = expr.get("groups", expr.get("numerator_groups", []))
                return len(groups) if isinstance(groups, list) else None
            if op in {"add", "subtract", "multiply", "divide"}:
                left = numeric_output_count(expr.get("left", {}))
                right = numeric_output_count(expr.get("right", {}))
                if left is None or right is None:
                    return None
                return max(left, right)
            return None

        numeric_count = numeric_output_count(comparison.get("compute", {}))
        if numeric_count is not None and isinstance(stated, str):
            if comparison.get("op") == "same" and stated.strip().startswith("["):
                try:
                    stated_items = json.loads(stated)
                except json.JSONDecodeError:
                    stated_items = None
                if isinstance(stated_items, list) and len(stated_items) == numeric_count:
                    stated = None  # structured vector is checked recursively by the comparator
            if stated is None:
                pass
            else:
                pieces = stated.split(";") if ";" in stated else [stated]
                numeric_pattern = r"[+-]?(?:\d[\d,]*)(?:\.\d+)?"
                if len(pieces) != numeric_count or any(not re.fullmatch(numeric_pattern, piece.strip()) for piece in pieces):
                    errors.append(f"{check.check_id}: stated must contain only the {numeric_count} numeric value(s) computed, without labels or prose")
        def returns_multiple(expr: dict[str, Any]) -> bool:
            if expr.get("op") in {"field_group_sums", "field_group_ratios", "values", "vector"}:
                return True
            if expr.get("op") in {"add", "subtract", "multiply", "divide"}:
                return returns_multiple(expr.get("left", {})) or returns_multiple(expr.get("right", {}))
            return False
        numeric_items = re.findall(r"(?<![A-Za-z0-9])[+-]?(?:\d[\d,]*)(?:\.\d+)?(?![A-Za-z0-9])",
                                   stated) if isinstance(stated, str) else []
        if len(numeric_items) > 1 and ";" in stated and not returns_multiple(comparison.get("compute", {})):
            errors.append(f"{check.check_id}: the claim states multiple numeric results; compute must return all values, using field_group_sums or field_group_ratios where applicable")
        if comparison.get("op") == "same" and isinstance(stated, str):
            numeric_text = stated.strip()
            if re.fullmatch(r"[+-]?(?:\d[\d,]*)(?:\.\d+)?", numeric_text):
                target_op = "stated" if "." in numeric_text else "count"
                comparison["op"] = target_op
                if normalizations is not None:
                    normalizations.append({"kind": "numeric_comparison", "claim_id": check.claim_id,
                                           "from": "same", "to": target_op, "stated": numeric_text})
        if comparison.get("op") == "stated" and isinstance(stated, str):
            decimals = re.findall(r"(?<![A-Za-z0-9])[+-]?\d+\.\d+(?![A-Za-z0-9])", stated)
            if len(decimals) > 1:
                normalized_stated = "; ".join(decimals)
                comparison["stated"] = normalized_stated
                if normalizations is not None:
                    normalizations.append({"kind": "numeric_list", "claim_id": check.claim_id,
                                           "from": stated, "to": normalized_stated})
        if check.claim_id is None or check.claim_id not in expected_claim_ids:
            errors.append(f"{check.check_id}: each check must reference an answer claim")
            continue
        check_counts[check.claim_id] = check_counts.get(check.claim_id, 0) + 1
    for claim_id in sorted(expected_claim_ids):
        count = check_counts.get(claim_id, 0)
        if count != 1:
            errors.append(f"claim {claim_id!r}: expected exactly one required check, got {count}")
    for claim_id, count in sorted(check_counts.items()):
        if count > 1:
            errors.append(f"claim {claim_id!r}: duplicate checks are not allowed")
    source_ops = {"row_count", "count", "distinct_count", "values", "value", "aggregate", "linear_fit_predict", "field_sum", "field_group_sums",
                  "point_coordinates", "geometry_centroid", "geometry_vertex_mean", "hierarchy_value", "hierarchy_values", "hierarchy_sum", "hierarchy_linear_fit_predict"}

    def visit(expr: dict[str, Any], check: CheckInput) -> None:
        if not isinstance(expr, dict):
            errors.append(f"{check.check_id}: every compute expression must be a JSON object")
            return
        op = expr.get("op")
        if op == "count" and not expr.get("field"):
            expr["op"] = "row_count"
            op = "row_count"
            if normalizations is not None:
                normalizations.append({"kind": "compute_count_alias", "check_id": check.check_id,
                                       "normalized_op": "row_count"})
        if op == "unavailable":
            reason = expr.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                errors.append(f"{check.check_id}: unavailable needs a concise reason")
            return
        if op == "constant":
            try:
                float(str(expr.get("value")).replace(",", ""))
            except (TypeError, ValueError):
                errors.append(f"{check.check_id}: constant needs a numeric value")
            if "source" in expr:
                errors.append(f"{check.check_id}: constant must not name a data source")
            return
        if op == "value" and "value" in expr:
            errors.append(f"{check.check_id}: value reads one source row; use constant for a numeric arithmetic factor")
            return
        if op == "field_group_sums" and "groups" not in expr and "field_groups" in expr:
            expr["groups"] = expr.pop("field_groups")
        input_names = {name for name, value in check.inputs.items() if isinstance(value, QuerySpec)}
        if op in source_ops:
            source = expr.get("source")
            if source is None and len(input_names) == 1:
                source = next(iter(input_names))
                expr["source"] = source
            if source not in input_names:
                errors.append(f"{check.check_id}: compute op {op} needs source naming one QuerySpec input")
            elif isinstance(check.inputs.get(source), QuerySpec):
                spec = check.inputs[source]
                schema_fields = fields_by_dataset.get(spec.dataset, set())
                queried_fields = set(spec.fields) | set(spec.group_by) | set(spec.aggregate)
                queried_fields |= {condition.field for condition in spec.filters}
                unknown = sorted(queried_fields - schema_fields)
                if unknown:
                    errors.append(f"{check.check_id}: QuerySpec for {spec.dataset!r} names unknown field(s) {unknown}")
            if op in {"distinct_count", "values", "value", "aggregate"} and not expr.get("field"):
                spec = check.inputs.get(source) if source else None
                if isinstance(spec, QuerySpec) and len(spec.fields) == 1:
                    expr["field"] = spec.fields[0]
                else:
                    errors.append(f"{check.check_id}: compute op {op} needs an exact field name")
            if op in {"distinct_count", "values", "value", "aggregate"} and expr.get("field"):
                spec = check.inputs.get(source) if source else None
                if isinstance(spec, QuerySpec) and expr["field"] not in fields_by_dataset.get(spec.dataset, set()):
                    errors.append(f"{check.check_id}: compute field {expr['field']!r} is not in {spec.dataset!r}")
            if op == "aggregate" and expr.get("function") not in {"sum", "mean", "median", "min", "max", "count"}:
                errors.append(f"{check.check_id}: aggregate needs function sum, mean, median, min, max or count")
            if op == "field_sum":
                fields = expr.get("fields")
                if not isinstance(fields, list) or not fields or any(not isinstance(f, str) for f in fields):
                    errors.append(f"{check.check_id}: field_sum needs a non-empty exact fields array")
                else:
                    spec = check.inputs.get(source) if source else None
                    if isinstance(spec, QuerySpec):
                        unknown = sorted(set(fields) - fields_by_dataset.get(spec.dataset, set()))
                        missing_fields = sorted(set(fields) - set(spec.fields))
                        if unknown:
                            errors.append(f"{check.check_id}: field_sum names unknown field(s) {unknown}")
                        if missing_fields:
                            errors.append(f"{check.check_id}: field_sum QuerySpec must request {missing_fields}")
            if op == "field_group_sums":
                groups = expr.get("groups")
                if not isinstance(groups, list) or not groups or any(
                        not isinstance(group, list) or not group or any(not isinstance(f, str) for f in group)
                        for group in groups):
                    errors.append(f"{check.check_id}: field_group_sums needs non-empty exact field groups")
                else:
                    spec = check.inputs.get(source) if source else None
                    if isinstance(spec, QuerySpec):
                        group_fields = {field for group in groups for field in group}
                        unknown = sorted(group_fields - fields_by_dataset.get(spec.dataset, set()))
                        missing_fields = sorted(group_fields - set(spec.fields))
                        if unknown:
                            errors.append(f"{check.check_id}: field_group_sums names unknown field(s) {unknown}")
                        if missing_fields:
                            errors.append(f"{check.check_id}: field_group_sums QuerySpec must request {missing_fields}")
            if op == "linear_fit_predict":
                for field in ("x_field", "y_field", "target_x"):
                    if field not in expr:
                        errors.append(f"{check.check_id}: linear_fit_predict needs {field}")
                spec = check.inputs.get(source) if source else None
                if isinstance(spec, QuerySpec):
                    for field in (expr.get("x_field"), expr.get("y_field")):
                        if field and field not in fields_by_dataset.get(spec.dataset, set()):
                            errors.append(f"{check.check_id}: regression field {field!r} is not in {spec.dataset!r}")
            if op == "point_coordinates":
                precision = expr.get("precision", 6)
                values = precision if isinstance(precision, list) and len(precision) == 2 else [precision]
                try:
                    valid_precision = all(0 <= int(value) <= 12 for value in values)
                except (TypeError, ValueError):
                    valid_precision = False
                if not valid_precision:
                    errors.append(f"{check.check_id}: point_coordinates precision must be from 0 to 12")
            if op == "geometry_centroid":
                precision = expr.get("precision", 6)
                values = precision if isinstance(precision, list) and len(precision) == 2 else [precision]
                try:
                    valid_precision = all(0 <= int(value) <= 12 for value in values)
                except (TypeError, ValueError):
                    valid_precision = False
                if not valid_precision:
                    errors.append(f"{check.check_id}: geometry_centroid precision must be from 0 to 12")
            if op == "geometry_vertex_mean":
                precision = expr.get("precision", 6)
                values = precision if isinstance(precision, list) and len(precision) == 2 else [precision]
                try:
                    valid_precision = all(0 <= int(value) <= 12 for value in values)
                except (TypeError, ValueError):
                    valid_precision = False
                if not valid_precision:
                    errors.append(f"{check.check_id}: geometry_vertex_mean precision must be from 0 to 12")
            if op in {"hierarchy_value", "hierarchy_values", "hierarchy_sum", "hierarchy_linear_fit_predict"}:
                if (op == "hierarchy_value" and not expr.get("value_field")
                        and isinstance(expr.get("value_fields"), list) and len(expr["value_fields"]) == 1):
                    expr["value_field"] = expr["value_fields"][0]
                if not expr.get("label_field"):
                    errors.append(f"{check.check_id}: {op} needs label_field")
                exact_path = isinstance(expr.get("path"), list) and bool(expr.get("path"))
                partial_path = (isinstance(expr.get("ancestor_path"), list)
                                and bool(expr.get("ancestor_path"))
                                and isinstance(expr.get("leaf_contains"), str)
                                and bool(expr.get("leaf_contains")))
                sum_paths = (isinstance(expr.get("paths"), list) and bool(expr.get("paths"))
                             and all(isinstance(path, list) and bool(path)
                                     and all(isinstance(part, str) and part for part in path)
                                     for path in expr["paths"]))
                if op == "hierarchy_sum":
                    if not sum_paths:
                        errors.append(f"{check.check_id}: hierarchy_sum needs non-empty exact paths")
                elif not exact_path and not partial_path:
                    errors.append(f"{check.check_id}: {op} needs path or ancestor_path plus leaf_contains")
                fields = ([expr.get("value_field")] if op in {"hierarchy_value", "hierarchy_sum"}
                          else expr.get("value_fields", []) if op == "hierarchy_values"
                          else expr.get("year_fields", []))
                if op == "hierarchy_linear_fit_predict":
                    if not isinstance(fields, list) or len(fields) < 2:
                        errors.append(f"{check.check_id}: hierarchy_linear_fit_predict needs at least two year_fields")
                    if "target_year" not in expr:
                        errors.append(f"{check.check_id}: hierarchy_linear_fit_predict needs target_year")
                elif not fields or any(not isinstance(field, str) for field in fields):
                    errors.append(f"{check.check_id}: {op} needs exact value_field(s)")
                spec = check.inputs.get(source) if source else None
                if isinstance(spec, QuerySpec):
                    expected_fields = {expr.get("label_field"), *fields}
                    missing = sorted(field for field in expected_fields if field and field not in spec.fields)
                    if missing:
                        errors.append(f"{check.check_id}: {op} QuerySpec must request field(s) {missing}")
                    label_field = expr.get("label_field")
                    redundant = [condition for condition in spec.filters
                                 if condition.field == label_field]
                    if redundant:
                        check.inputs[source] = spec.model_copy(update={
                            "filters": [condition for condition in spec.filters if condition.field != label_field]
                        })
                        if normalizations is not None:
                            normalizations.append({"kind": "hierarchy_path_supersedes_label_filter",
                                                   "check_id": check.check_id,
                                                   "label_field": label_field,
                                                   "removed_values": [condition.value for condition in redundant]})
            if op == "hierarchy_linear_fit_predict":
                spec = check.inputs.get(source) if source else None
                if isinstance(spec, QuerySpec):
                    expected_fields = {expr.get("label_field"), *expr.get("year_fields", [])}
                    missing = sorted(field for field in expected_fields if field and field not in spec.fields)
                    if missing:
                        errors.append(f"{check.check_id}: hierarchy_linear_fit_predict QuerySpec must request {missing}")
        elif op == "field_group_ratios":
            numerator_source = expr.get("numerator_source")
            denominator_source = expr.get("denominator_source")
            for input_name, groups_key in ((numerator_source, "numerator_groups"),
                                           (denominator_source, "denominator_groups")):
                if input_name not in input_names:
                    errors.append(f"{check.check_id}: field_group_ratios needs QuerySpec input {input_name!r}")
                    continue
                groups = expr.get(groups_key)
                if not isinstance(groups, list) or not groups or any(
                        not isinstance(group, list) or not group or any(not isinstance(f, str) for f in group)
                        for group in groups):
                    errors.append(f"{check.check_id}: field_group_ratios needs non-empty exact {groups_key}")
                    continue
                spec = check.inputs.get(input_name)
                if isinstance(spec, QuerySpec):
                    all_fields = {field for group in groups for field in group}
                    unknown = sorted(all_fields - fields_by_dataset.get(spec.dataset, set()))
                    missing_fields = sorted(all_fields - set(spec.fields))
                    if unknown:
                        errors.append(f"{check.check_id}: {groups_key} names unknown field(s) {unknown}")
                    if missing_fields:
                        errors.append(f"{check.check_id}: {input_name} QuerySpec must request {missing_fields}")
            if len(expr.get("numerator_groups", [])) != len(expr.get("denominator_groups", [])):
                errors.append(f"{check.check_id}: field_group_ratios requires paired groups")
        elif op in {"nearest_distance_m", "nearest_identity", "count_within_m", "count_within_polygon"}:
            for key in ("anchor", "targets"):
                if expr.get(key) not in input_names:
                    errors.append(f"{check.check_id}: {op} needs {key} naming a QuerySpec input")
            if op == "nearest_identity" and not expr.get("identity_fields"):
                errors.append(f"{check.check_id}: nearest_identity needs identity_fields")
            if op == "nearest_identity":
                target_spec = check.inputs.get(expr.get("targets"))
                if isinstance(target_spec, QuerySpec):
                    unknown = sorted(set(expr["identity_fields"]) - fields_by_dataset.get(target_spec.dataset, set()))
                    if unknown:
                        errors.append(f"{check.check_id}: identity field(s) {unknown} are not in {target_spec.dataset!r}")
            for input_key in (expr.get("anchor"), expr.get("targets")):
                spec = check.inputs.get(input_key)
                if isinstance(spec, QuerySpec):
                    queried_fields = set(spec.fields) | set(spec.group_by) | set(spec.aggregate)
                    queried_fields |= {condition.field for condition in spec.filters}
                    unknown = sorted(queried_fields - fields_by_dataset.get(spec.dataset, set()))
                    if unknown:
                        errors.append(f"{check.check_id}: QuerySpec for {spec.dataset!r} names unknown field(s) {unknown}")
            if op == "count_within_m" and "radius_m" not in expr:
                errors.append(f"{check.check_id}: count_within_m needs radius_m")
        elif op in {"add", "subtract", "multiply", "divide"}:
            for key in ("left", "right"):
                if not isinstance(expr.get(key), dict):
                    errors.append(f"{check.check_id}: {op} needs expression {key}")
                else:
                    visit(expr[key], check)
        elif op == "vector":
            items = expr.get("items")
            if not isinstance(items, list) or not items or any(not isinstance(item, dict) for item in items):
                errors.append(f"{check.check_id}: vector needs a non-empty items array of expressions")
            else:
                for item in items:
                    visit(item, check)
        elif op == "rank":
            items = expr.get("items")
            if not isinstance(items, list) or len(items) < 2:
                errors.append(f"{check.check_id}: rank needs at least two labeled values; include every compared candidate, not only the claimed winner")
            elif any(not isinstance(item, dict) or not isinstance(item.get("label"), str)
                     or not item["label"].strip() or not isinstance(item.get("value"), dict) for item in items):
                errors.append(f"{check.check_id}: rank items need label and value expression")
            else:
                labels = [item["label"] for item in items]
                if len(labels) != len(set(labels)):
                    errors.append(f"{check.check_id}: rank labels must be unique")
                if expr.get("order", "descending") not in {"ascending", "descending"}:
                    errors.append(f"{check.check_id}: rank order must be ascending or descending")
                for item in items:
                    visit(item["value"], check)
        else:
            errors.append(f"{check.check_id}: unsupported compute op {op!r}")

    for check in reading.checks:
        if check.level != "knowledge" and check.route is not None:
            errors.append(f"{check.check_id}: data and information checks must set route to null")
            check.route = None  # keep the corrected reading compilable after reporting the contract error
        for name, value in check.inputs.items():
            if isinstance(value, QuerySpec) and value.dataset not in allowed_datasets:
                errors.append(f"{check.check_id}: dataset {value.dataset!r} is outside the requested sources")
        visit(check.comparison.get("compute", {}), check)
    return errors


app = FastAPI(title="GeoQA Validate Agent", version="0.1.0")
data_root = Path(os.getenv("GEOQA_VALIDATE_DATA_DIR", str(Path(__file__).resolve().parents[2] / "data_agent/singapore")))
runs_root = Path(os.getenv("GEOQA_VALIDATE_RUNS_DIR", "experiment-validate/01_baseline/api-runs"))
data_agent = SingaporeDataAgent(root=data_root)
workspace_root = Path(__file__).resolve().parents[2]


def _add_hierarchy_schema_hints(schemas: list[dict[str, Any]]) -> None:
    """Describe indentation-based row hierarchy without exposing measured values.

    Some source tables repeat row labels under many parent groups (for example,
    ``Total HDB Dwellings`` under ``Residents`` and each age band). A plain field
    schema cannot distinguish those rows, so give the reference-blind reader only
    the duplicated labels and their exact ancestor paths. Numeric cells are never
    read into the hint or sent to the reader.
    """
    for schema in schemas:
        if schema.get("kind") != "table":
            continue
        dataset = schema.get("name")
        source_path = data_agent.sources.get(dataset)
        if source_path is None or source_path.suffix.lower() != ".csv":
            continue
        try:
            with source_path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                fields = reader.fieldnames or []
                label_field = next((field for field in fields
                                    if field.casefold() in {"dataseries", "data series", "category", "name"}), None)
                if not label_field:
                    continue
                stack: list[tuple[int, str]] = []
                paths: list[tuple[str, ...]] = []
                for row in reader:
                    raw = row.get(label_field) or ""
                    label = raw.strip()
                    if not label:
                        continue
                    indent = len(raw) - len(raw.lstrip())
                    # Require actual indentation variation before treating the
                    # label column as a hierarchy; ordinary padded names are not enough.
                    stack[:] = [(level, value) for level, value in stack if level < indent]
                    if stack and indent == 0:
                        stack.clear()
                    stack.append((indent, label))
                    paths.append(tuple(value for _, value in stack))
        except (OSError, UnicodeError, csv.Error):
            continue
        if not any(len(path) > 1 for path in paths):
            continue
        label_counts: dict[str, int] = {}
        for path in paths:
            label_counts[path[-1]] = label_counts.get(path[-1], 0) + 1
        duplicate_paths = [list(path) for path in paths if label_counts[path[-1]] > 1]
        if duplicate_paths:
            schema["hierarchy_hint"] = {
                "label_field": label_field,
                "encoding": "leading whitespace defines parent-child indentation",
                "repeated_label_paths": duplicate_paths,
            }


def _adjudication_value(value: Any) -> Any:
    """Convert one source value to a bounded, JSON-safe evidence value."""
    if hasattr(value, "geom_type"):
        geometry = value
        result: dict[str, Any] = {"type": geometry.geom_type}
        if not geometry.is_empty:
            result["bounds"] = [round(float(item), 7) for item in geometry.bounds]
            if geometry.geom_type == "Point":
                result["coordinates"] = [round(float(item), 7) for item in geometry.coords[0]]
            else:
                centroid = geometry.centroid
                result["centroid"] = [round(float(centroid.x), 7), round(float(centroid.y), 7)]
                result["wkt"] = geometry.wkt[:1400]
        return result
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, TypeError):
            pass
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value[:240] if isinstance(value, str) else value
    return str(value)[:240]


def _adjudication_context(payload: ReviewPayload, report: ValidationReport) -> tuple[list[dict[str, Any]], dict[str, set[str]]]:
    """Fetch only evidence already selected by Validate; never expose whole source files."""
    claims = {claim.claim_id: claim for claim in payload.request.answer.claims}
    contexts: list[dict[str, Any]] = []
    allowed_refs: dict[str, set[str]] = {}
    for verdict in report.verdicts:
        if verdict.verdict not in {"UNKNOWN", "FALSE"} or verdict.role != "required":
            continue
        claim = claims.get(verdict.claim_id)
        if claim is None:
            continue
        source_results = []
        ref_ids: set[str] = set()
        # The adjudicator receives only small slices from the exact queries that
        # Validate already ran, never complete files or complete data frames.
        for ref in verdict.evidence[:2]:
            ref_ids.add(ref.ref_id)
            try:
                result = data_agent.fetch(ref)
            except Exception:
                continue
            frame = result.frame
            rows = []
            for _, row in frame.head(3).iterrows():
                rows.append({str(key): _adjudication_value(value) for key, value in list(row.items())[:16]})
            source_results.append({
                "ref_id": ref.ref_id,
                "source": ref.source,
                "query": ref.spec.model_dump(mode="json"),
                "row_count_returned": int(len(frame)),
                "rows_included": rows,
                "rows_truncated": max(0, int(len(frame)) - len(rows)),
            })
        if ref_ids:
            allowed_refs[claim.claim_id] = ref_ids
        relevant_issues = [issue.model_dump(mode="json") for issue in report.issues
                           if issue.claim_id == claim.claim_id]
        relevant_checks = [node.model_dump(mode="json") for node in report.graph
                           if node.kind == "check" and node.claim_id == claim.claim_id]
        contexts.append({
            "claim_id": claim.claim_id,
            "claim": claim.statement,
            "deterministic_verdict": verdict.verdict,
            "deterministic_checks": relevant_checks,
            "answer_evidence_notes": claim.evidence,
            "deterministic_issues": relevant_issues,
            "source_evidence": source_results,
        })
    return contexts, allowed_refs


def _adjudicate_unresolved_claims(payload: ReviewPayload, report: ValidationReport) -> dict[str, Any] | None:
    """Use source-backed semantic review for unresolved or strictly mismatched required claims."""
    unresolved_ids = [item.claim_id for item in report.verdicts
                      if item.verdict in {"UNKNOWN", "FALSE"} and item.role == "required"]
    if not unresolved_ids:
        return None
    contexts, allowed_refs = _adjudication_context(payload, report)
    pending = [item for item in contexts if item["claim_id"] in allowed_refs]
    results: dict[str, dict[str, Any]] = {
        claim_id: {"verdict": "UNKNOWN", "reason": "No replayable source evidence was available for adjudication.",
                   "evidence_refs": []}
        for claim_id in unresolved_ids
    }
    if not pending:
        return {"status": "insufficient_evidence", "model": None, "usage": None,
                "claims": [{"claim_id": key, **value} for key, value in results.items()]}

    system = (
        "You are an evidence adjudicator for a geospatial benchmark. Review required claims whose deterministic "
        "verdict is UNKNOWN or FALSE, using the supplied question, answer, source-query outputs, and validator issues. "
        "Never change a deterministic TRUE result. A FALSE result may be corrected to SUPPORTED only when the "
        "supplied source rows directly support the claim and the mismatch is caused by an overly literal comparison, "
        "equivalent wording, a valid alternative spatial anchor, or harmless rounding. If source values directly "
        "contradict the claim, return CONTRADICTED. If the rows do not settle it, return INSUFFICIENT. Do not use a "
        "reference answer or outside knowledge. A source fact must be supported by the supplied source rows. A "
        "calculation must respect the stated units and geometry operation. For scenario questions, treat explicit "
        "hypothetical conditions as assumptions and assess whether the conclusion follows under them, not whether "
        "the assumptions are observed facts. Return one JSON object with a claims array. Each item must have claim_id, "
        "verdict (SUPPORTED, CONTRADICTED, or INSUFFICIENT), reason, and evidence_refs (array of supplied ref_id "
        "values). SUPPORTED and CONTRADICTED require at least one source ref. Use INSUFFICIENT when the supplied "
        "evidence cannot settle the claim. Never infer source facts from answer_evidence_notes alone."
    )
    request = {"question": payload.request.question, "claims_for_review": pending}
    config_path = Path(os.getenv("GEOQA_VALIDATE_LLM_CONFIG", str(workspace_root / "configs/llm.toml")))
    keys_path = Path(os.getenv("GEOQA_VALIDATE_API_KEYS", str(workspace_root / "secrets/api_keys.toml")))
    try:
        cfg = load_llm_config(config_path)
        profile = cfg.profiles[cfg.roles["adjudicator"]]
        session = SessionFactory(cfg, keys_path).open_session("adjudicator", system, [])
        reply = session.send(json.dumps(request, ensure_ascii=False, separators=(",", ":")))
        raw = reply.text.strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.startswith("json"):
                raw = raw[4:].strip()
        decoded = json.loads(raw)
        rows = decoded.get("claims") if isinstance(decoded, dict) else None
        if not isinstance(rows, list):
            raise ValueError("adjudicator response needs a claims array")
        for item in rows:
            if not isinstance(item, dict) or item.get("claim_id") not in results:
                continue
            verdict = str(item.get("verdict", "INSUFFICIENT")).upper()
            refs = item.get("evidence_refs", [])
            if not isinstance(refs, list) or any(ref not in allowed_refs.get(item["claim_id"], set()) for ref in refs):
                verdict, refs = "INSUFFICIENT", []
            if verdict not in {"SUPPORTED", "CONTRADICTED", "INSUFFICIENT"}:
                verdict, refs = "INSUFFICIENT", []
            if verdict != "INSUFFICIENT" and not refs:
                verdict = "INSUFFICIENT"
            results[item["claim_id"]] = {"verdict": verdict,
                                         "reason": str(item.get("reason", ""))[:1200],
                                         "evidence_refs": refs}
        usage = {"input_tokens": int(reply.input_tokens or 0),
                 "cached_input_tokens": int(reply.cached_input_tokens or 0),
                 "output_tokens": int(reply.output_tokens or 0),
                 "billable_tokens": _reader_billable_tokens(reply)}
        return {"status": "completed", "model": profile.model, "usage": usage,
                "claims": [{"claim_id": key, **value} for key, value in results.items()]}
    except Exception as exc:
        return {"status": "unavailable", "model": None, "usage": None,
                "error": f"{type(exc).__name__}: {exc}",
                "claims": [{"claim_id": key, **value} for key, value in results.items()]}


def _apply_adjudication(report: dict[str, Any], adjudication: dict[str, Any]) -> dict[str, Any]:
    """Apply supported/contradicted UNKNOWN claim decisions and retain the original decision trail."""
    initial_passed = bool(report.get("passed"))
    statuses = {item["claim_id"]: item["verdict"] for item in adjudication.get("claims", [])}
    mapping = {"SUPPORTED": "TRUE", "CONTRADICTED": "FALSE"}
    resolved = {claim_id: mapping[verdict] for claim_id, verdict in statuses.items() if verdict in mapping}
    report["deterministic_passed"] = initial_passed
    report["llm_adjudication"] = adjudication
    if not resolved:
        return report

    # The existing graph remains the source of structure. Deterministic TRUE
    # findings remain immutable; FALSE/UNKNOWN leaves need cited source support
    # before the semantic adjudicator can change them.
    graph = report.get("graph", [])
    initial_unknown_nodes = {node["node_id"]: node.get("status") for node in graph
                             if node.get("status") == "UNKNOWN"}
    for node in graph:
        claim_id = node.get("claim_id")
        if node.get("status") in {"UNKNOWN", "FALSE"} and claim_id in resolved:
            node["status"] = resolved[claim_id]
            if node.get("kind") == "check":
                node["observed"] = "LLM adjudication from cited source evidence; see llm_adjudication."

    # Re-evaluate the unchanged graph operators bottom-up after resolving leaves.
    by_id = {node["node_id"]: node for node in graph}
    for _ in range(len(graph) + 1):
        changed = False
        for node in reversed(graph):
            if node.get("kind") == "check":
                continue
            required = [by_id.get(key, {}).get("status", "UNKNOWN") for key in node.get("requires", [])]
            if required and any(value != "TRUE" for value in required):
                value = "BLOCKED"
            else:
                children = [by_id.get(key, {}).get("status", "UNKNOWN") for key in node.get("children", [])
                            if by_id.get(key, {}).get("role", "required") == "required"]
                children = ["UNKNOWN" if child == "BLOCKED" else child for child in children]
                combine = node.get("combine", "all")
                if combine == "not":
                    value = {"TRUE": "FALSE", "FALSE": "TRUE"}.get(children[0], "UNKNOWN") if len(children) == 1 else "UNKNOWN"
                elif combine == "any":
                    value = "TRUE" if "TRUE" in children else "UNKNOWN" if "UNKNOWN" in children else "FALSE"
                else:
                    value = "FALSE" if "FALSE" in children else "UNKNOWN" if "UNKNOWN" in children else "TRUE"
                    if not children:
                        value = "UNKNOWN"
            if node.get("status") != value:
                node["status"] = value
                changed = True
        if not changed:
            break

    for verdict in report.get("verdicts", []):
        claim_node = next((node for node in graph if node.get("kind") == "claim"
                           and node.get("claim_id") == verdict.get("claim_id")), None)
        if claim_node and verdict.get("verdict") in {"UNKNOWN", "FALSE"}:
            verdict["verdict"] = claim_node["status"] if claim_node["status"] in {"TRUE", "FALSE"} else "UNKNOWN"
        elif verdict.get("claim_id") in resolved and verdict.get("verdict") in {"UNKNOWN", "FALSE"}:
            verdict["verdict"] = resolved[verdict["claim_id"]]

    report["passed"] = bool(graph and graph[0].get("status") == "TRUE")
    if report["passed"]:
        resolved_claims = set(resolved)
        report["issues"] = [issue for issue in report.get("issues", [])
                             if issue.get("claim_id") not in resolved_claims]
    else:
        for claim_id, verdict in resolved.items():
            if verdict == "FALSE":
                report.setdefault("issues", []).append({
                    "claim_id": claim_id, "category": "reasoning",
                    "detail": "LLM adjudication found the claim contradicted by cited source evidence.",
                    "level": "information", "route": None,
                })
    adjudication["initial_unknown_graph_nodes"] = initial_unknown_nodes
    return report


def _run_review(
    payload: ReviewPayload,
    reader_usage: dict[str, int] | None = None,
    reader_trace: dict[str, Any] | None = None,
    validation_mode: str | None = None,
):
    request_id = uuid.uuid4().hex
    run_id = payload.run_id or request_id
    target = runs_root / re.sub(r"[^A-Za-z0-9_.-]", "_", payload.question_id) / re.sub(
        r"[^A-Za-z0-9_.-]", "_", payload.method) / f"{run_id}.json"
    try:
        configured_validator = Validator(data_agent, lambda _request: _compile(payload.reading))
        report: ValidationReport = configured_validator.review(payload.request)
        adjudication = _adjudicate_unresolved_claims(payload, report)
        report_json = report.model_dump(mode="json")
        if adjudication is not None:
            report_json = _apply_adjudication(report_json, adjudication)
        response = {"request_id": request_id, "question_id": payload.question_id, "method": payload.method,
                    "run_id": run_id, "validator_contract_version": VALIDATOR_CONTRACT_VERSION,
                    "report": report_json}
        if validation_mode:
            response["validation_mode"] = validation_mode
        saved = {"request": payload.model_dump(mode="json"), "response": response,
                 "created_at": datetime.now(timezone.utc).isoformat(), "status": "completed"}
        if reader_usage is not None:
            saved["reader"] = {"model": "gpt-6-luna", "usage": reader_usage,
                                "reference_blind": True}
            if reader_trace is not None:
                saved["reader"].update(reader_trace)
            response["reader_usage"] = reader_usage
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return response
    except Exception as exc:
        saved = {"request": payload.model_dump(mode="json"), "created_at": datetime.now(timezone.utc).isoformat(),
                 "status": "failed", "error": {"type": type(exc).__name__, "message": str(exc)}}
        if reader_usage is not None:
            saved["reader"] = {"model": "gpt-6-luna", "usage": reader_usage,
                                "reference_blind": True}
            if reader_trace is not None:
                saved["reader"].update(reader_trace)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        code = 422 if isinstance(exc, (KeyError, ValueError, TypeError)) else 500
        raise HTTPException(status_code=code, detail=str(exc)) from exc


def _reject_empty_claims(payload: AutoReviewPayload) -> dict[str, Any]:
    """Return an explicit structural failure when a method abstains with no claims."""
    request_id = uuid.uuid4().hex
    run_id = payload.run_id or request_id
    question_record = QuestionRecord(purpose="other", measure="whether the method supplied a verifiable answer",
                                     controls=[], extent=None, time=None, conditions=[])
    detail = "The method supplied no answer claims, so there is no answer statement for Validate to verify."
    report = ValidationReport(
        passed=False,
        issues=[Issue(claim_id=None, category="coverage", detail=detail, level="information", route=None)],
        question=question_record,
        verdicts=[], requests=[],
        graph=[
            GraphNode(node_id="answer", kind="answer", statement="No verifiable answer claims were supplied.",
                      status="FALSE", children=["claim_presence"], combine="all"),
            GraphNode(node_id="claim_presence", kind="check", statement=detail, status="FALSE",
                      level="information", route=None),
        ],
    )
    target = runs_root / re.sub(r"[^A-Za-z0-9_.-]", "_", payload.question_id) / re.sub(
        r"[^A-Za-z0-9_.-]", "_", payload.method) / f"{run_id}.json"
    response = {"request_id": request_id, "question_id": payload.question_id, "method": payload.method,
                "run_id": run_id, "validator_contract_version": VALIDATOR_CONTRACT_VERSION,
                "report": report.model_dump(mode="json"),
                "validation_mode": "structural_no_claims_rejection"}
    saved = {"request": payload.model_dump(mode="json"), "response": response,
             "created_at": datetime.now(timezone.utc).isoformat(), "status": "completed",
             "validation_mode": "structural_no_claims_rejection"}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return response


@app.get("/health")
def health():
    return {"status": "ok", "component": "GeoQA Validate Agent", "datasets": len(data_agent.catalog()),
            "data_root": str(data_root), "runs_root": str(runs_root),
            "validator_contract_version": VALIDATOR_CONTRACT_VERSION}


@app.post("/v1/review")
def review(payload: ReviewPayload):
    return _run_review(payload)


@app.post("/v1/review-auto")
def review_auto(payload: AutoReviewPayload):
    """Generate a reading from question + method answer + source schemas, then run Validate.

    The benchmark reference, rubric, exploration chain and any gold fields are never accepted
    by this request model. Source contents are not sent to the reader model; only schemas are.
    """
    requested = {Path(name).name for name in payload.source_files}
    sources_by_name: dict[str, list[str]] = {}
    for dataset, path in data_agent.sources.items():
        sources_by_name.setdefault(path.name, []).append(dataset)
    missing = sorted(name for name in requested if name not in sources_by_name)
    if missing:
        raise HTTPException(status_code=422, detail=f"unknown source file(s): {missing}")
    selected_datasets = sorted({dataset for name in requested for dataset in sources_by_name[name]})
    schemas = []
    for name in selected_datasets:
        full_schema = data_agent.describe(name)
        schema = {"name": full_schema.name, "kind": full_schema.kind}
        if full_schema.description:
            schema["description"] = full_schema.description
        schema["fields"] = []
        for field in full_schema.fields:
            item = {"name": field.name, "dtype": field.dtype}
            if field.unit:
                item["unit"] = field.unit
            if field.description:
                item["description"] = field.description
            schema["fields"].append(item)
        if full_schema.time_field:
            schema["time_field"] = full_schema.time_field
        if full_schema.time_coverage:
            schema["time_coverage"] = full_schema.time_coverage.model_dump(mode="json")
        if full_schema.crs:
            schema["crs"] = full_schema.crs
        if full_schema.bounds:
            schema["bounds"] = full_schema.bounds
        schemas.append(schema)
    source_file_dataset_ids = {
        name: sorted(sources_by_name[name]) for name in sorted(requested)
    }
    _add_hierarchy_schema_hints(schemas)
    if not payload.answer.claims:
        return _reject_empty_claims(payload)
    reader_system = """You are the reference-blind reading component of a scientific answer validator.
Read the question and one method's answer. Produce a structured Validate reading that states what the
question asks, identifies its purpose, and defines checks that independently recompute answer claims
from only the supplied local dataset schemas. The benchmark reference answer, rubric, and exploration
chain are unavailable and must not be inferred or requested. Do not treat plausibility as evidence.
The request may include `claim_evidence_hints` written by the answering method. Treat these only as
candidate selectors (for example an OSM feature ID or the named anchor used for a distance), never as
proof or as verified values. Confirm selectors and facts with a QuerySpec against the local source.
Use only supplied dataset IDs and exact field names. Do not invent data, fields, coordinates, or results.
In `source_file_dataset_ids`, each key is a source filename and each value is its allowed
QuerySpec dataset ID. A filename is never a dataset ID: for example, use `fire_stations`
as the QuerySpec dataset for `fire_stations.geojson`; do not append `.geojson`.
Every QuerySpec dataset must exactly match one of those listed IDs. Use only exact field names
from the schema belonging to that dataset ID.
For OSM GeoJSON schemas, tag names are not automatically separate columns: if `highway` is
present but `cycleway` is absent from the schema, identify cycleway ways with the exact
`highway == "cycleway"` field/value pair; use `bicycle` only for bicycle-access tags. Never
invent a `cycleway` field or use it in `fields` or filters unless the supplied schema lists it.
Create exactly one check for every item in `answer.claims`, and no other checks. Mark a check
`required` when it asserts a result the question directly asks for or a fact needed to support that
result. Mark unrelated context or optional detail `diagnostic`; it remains visible in the report but
does not block an otherwise supported answer. A supplementary comparison from a second spatial anchor,
an extra measurement not requested by the question, or a redundant intermediate result is diagnostic
when the requested result is independently established by another required claim. Keep the central
requested result required. Each claim must be atomic; if a claim combines multiple
independently testable facts, assess only its central assertion using one check. The check's
`comparison.stated` must come only from the corresponding claim's `statement`. Use evidence hints only
to locate candidate source rows, then verify through the local dataset. Validate only listed claims;
do not add checks for supporting prose or absent details. If a required statement cannot be checked
with allowed operations, make its check explicitly unavailable rather than inventing a result; use
`{"op":"unavailable","reason":"brief specific reason"}` as its compute expression. This produces
an UNKNOWN verdict and a recorded issue, not a pass.
Output one JSON object with
    keys `question` and `checks`. Allowed compute ops: unavailable, row_count, distinct_count, values, value, constant, aggregate,
linear_fit_predict, field_sum, field_group_sums, field_group_ratios, hierarchy_value, hierarchy_values, hierarchy_sum, hierarchy_linear_fit_predict, rank, vector, point_coordinates, geometry_centroid, geometry_vertex_mean, nearest_distance_m, nearest_identity, count_within_m, count_within_polygon, add,
subtract, multiply, divide. The comparison.op must be one of same, set, count, distance, stated.
QuerySpec filter operators are exactly ==, !=, <, <=, >, >=, in, not_in (never eq/ne).
`QuerySpec.aggregate` is a map from exact source column names to functions, for example
`{"aggregate":{"job_vacancy":"sum"}}`; never use `{\"function\":\"sum\",\"field\":\"job_vacancy\"}`.
Check `level` is only data, information, or knowledge. Put reasoning in `category`; use
information for historical calculations and knowledge for scenario/prediction conclusions.
For nearest_identity, nearest_distance_m, and count_within_m, compute must use
{"op":"nearest_identity|nearest_distance_m|count_within_m","anchor":"anchor_input_key","targets":"target_input_key"};
the anchor input must select exactly one feature; the validator computes minimum geometry-to-geometry distance in metres.
nearest_identity also requires "identity_fields":["exact target field", ...], and count_within_m requires radius_m.
For counts of dataset features fully inside one selected polygon, use
{"op":"count_within_polygon","anchor":"polygon_input_key","targets":"feature_input_key"};
the anchor must resolve to exactly one valid Polygon or MultiPolygon. The validator transforms target geometries to the anchor CRS and counts geometries whose full shape is strictly within the polygon (boundary-touching features are not counted).
For a point's lon/lat use {"op":"point_coordinates","source":"input_key","precision":[lon_decimal_places,lat_decimal_places]} on one point feature; match the answer's stated precision exactly.
For a line or polygon centroid use {"op":"geometry_centroid","source":"input_key","precision":[lon_decimal_places,lat_decimal_places]}; this computes the planar centroid in the source CRS.
For the arithmetic mean of every geometry vertex use {"op":"geometry_vertex_mean","source":"input_key","precision":[lon_decimal_places,lat_decimal_places]}; this is distinct from a geometry centroid.
Use `point_coordinates` only for a Point feature. If a claim says it averaged a LineString or Polygon's vertices, recompute with `geometry_vertex_mean`; if it says geometric centroid, use `geometry_centroid`.
For indented hierarchical CSV rows, use `hierarchy_value` or `hierarchy_values` with the exact
ancestor path and requested columns. Example: {"op":"hierarchy_values","source":"beds",
"label_field":"DataSeries","path":["Acute Hospitals","Public","North Region"],
"value_fields":["2021","2025"]} returns `2021=795; 2025=1414`. This resolves repeated child
labels by their full path. Use `hierarchy_value` for one exact year field inside arithmetic, with
the singular key `value_field`, for example {"op":"hierarchy_value","source":"beds",
"label_field":"DataSeries","path":["Acute Hospitals","Public","North Region"],"value_field":"2025"}.
When adding values from several exact rows of an indented hierarchy, use `hierarchy_sum` with
`source`, `label_field`, `paths` (one full exact hierarchy path per row), and `value_field`.
For example, sum senior age bands by listing paths such as `["West Region","65 - 69 Years"]`
and `["West Region","70 - 74 Years"]`. This sums one value from each named row; do not use
`field_sum` to add values across rows.
When a child label is indented under one parent and the child has a long or variable label, select it
with `ancestor_path` and `leaf_contains`; these are matched against the indentation hierarchy, not a
concatenated label. For example, for the Chinese jogging series use
{"op":"hierarchy_linear_fit_predict","source":"sports","label_field":"DataSeries",
"ancestor_path":["Chinese"],"leaf_contains":"Jogging / Running",
"year_fields":["2021","2022","2023","2024","2025"],"target_year":2026}.
If a supplied source schema contains `hierarchy_hint`, use its repeated-label paths as the
authoritative row selectors. Equality-filtering only on a repeated label is not unique; use the
full path with `hierarchy_value` or `hierarchy_values`. For example, select the total resident
series with `["Residents", "Total HDB Dwellings"]`, not a filter on `DataSeries` alone.
Binary add/subtract/multiply/divide expressions use exactly `left` and `right` expression objects;
do not use an `operands` array.
For a fixed arithmetic factor such as multiplying a ratio by 1,000, use
`{"op":"constant","value":1000}`; do not use `value`, which reads a source row.
For normalized long tables with multiple category rows, use `aggregate` with the exact year filter
to sum across those rows; `field_sum` is only for several columns from one selected wide-table row.
Do not use `linear_fit_predict` for a wide table whose years are column names; compose a computation
from `hierarchy_value` operations that matches the method's stated extrapolation rule.
For a question that asks to continue a multi-year trend but does not define its slope, use an
ordinary least-squares fit across all years in the stated period; do not substitute the first-to-last
average change. Use `hierarchy_linear_fit_predict` with the exact row selector, every year field in the
trend window, and the target year. Its JSON fields are `source`, `label_field`, either `path` or
`ancestor_path` plus `leaf_contains`,
`year_fields` (array of year column names), and numeric `target_year`.
Use comparison op `count` for integer-valued numbers and `stated` for decimals or rounded values; do not use `same` for numeric values.
When a check computes one number, `comparison.stated` must be only that number without units or prose. For a vector of numbers, put only the computed numbers in `stated`, separated by semicolons. For a vector containing any text or mixed types, use `same` and put the ordered values in a JSON array string; this safely preserves punctuation inside values such as `NE4;DT19` and coordinate pairs. For a nearest-identity claim whose sentence also includes an OSM ID, address, or coordinates, compare only the requested feature identity in `stated`; do not concatenate those supporting details into the comparison value.
If a claim states a ranking or ordered list using `>`, you MUST use `rank` as the top-level
compute operation; `field_group_ratios` or a numeric vector cannot verify a text ranking. Use `rank`
with `items` containing labeled scalar
`value` expressions and `order` set to `ascending` or `descending`. It returns labels joined by ` > `
(ties use ` = `). Compare using `same`; `comparison.stated` must contain only the ordered labels.
Include every candidate named in the answer's comparison; a single winner is not enough to recompute
which candidate ranks first.
Calculate every item's value from source evidence; never rank labels alphabetically or copy an ordering
from answer prose. Use `vector` for a claim that states several numeric results from separate rows or
regions; its `items` array contains one scalar expression per result, in the same order as the claim.
Its `comparison.stated` contains only the corresponding numbers separated by semicolons. For a ratio
ranking across hierarchical region rows, compute each numerator with
`hierarchy_sum` on its exact child paths, compute its denominator with `hierarchy_value` on the same
region's exact path, divide them, and place that scalar expression in the region's `rank` item.
For a nearest identity use comparison op same; for distances use distance with a numeric metre value;
for coordinates use same and a comma-separated lon, lat string. Generic row/value/aggregate operations
use {"op":"...","source":"input_key","field":"exact field"} where the operation needs a field.
For one selected wide CSV row, sum multiple exact numeric columns compactly with
{"op":"field_sum","source":"input_key","fields":["2026Jan","2026Feb","2026Mar"]}; request those exact fields in QuerySpec.
For every wide CSV row calculation, QuerySpec MUST include an exact equality filter on the row-label field
(for example `DataSeries == "Tourism Receipts"`); without that filter, multiple rows may be summed together.
Use the exact row label stated in the question or claim, and verify the selected row count is one before summing.
For several totals from the same wide row, use `{"op":"field_group_sums","source":"input_key","groups":[["2019Jan","2019Feb"],["2025Jan","2025Feb"]]}` with one exact field array per total.
For paired ratios across two wide rows, use `field_group_ratios` with `numerator_source`, `numerator_groups`, `denominator_source`, and `denominator_groups`; pair each year's exact fields in order. State multiple rounded numeric results separated by semicolons.
Each comparison has the form {"op":"same|set|count|distance|stated","stated":"value from answer","compute":{"op":"..."}}.
For QuerySpec inputs use the exact dataset ID, and keep filters/fields limited to the question.
Use `contains` for a literal, case-insensitive substring when the question gives a shorter
place label than the full source label; use `==` only when the complete source value is known.
`contains` is a substring match, not a regex. For `value` and `values`, compute exactly one
column with the singular `field` property; never put a `fields` array in that compute object.
Use level `data` for checking source records, fields, and computed values; `information` for whether
those computed values directly answer the requested measure; and `knowledge` only for an inference
beyond direct lookup. A direct lookup must not be forced into a knowledge check. Data and information
checks must omit route; only knowledge checks may use target, condition, or inference.
Every compute source must name a QuerySpec input key, and every field must exactly match its source schema.
If the answer cannot be checked with these operations, express the missing check as an explicit
required check whose input or comparison makes the limitation visible; do not silently pass it.
Return only the minimum checks needed to assess the answer, with exactly one required check per claim and
no checks for claims that are not present. Do not put correction feedback or other process notes inside a check.
Answers may contain more than eight claims; do not omit any claim
to fit an arbitrary check-count limit. Keep each detail under 20 words. Output JSON matching these exact types:
`question` is an object with `purpose` exactly one of contemporary_inference, prediction, retrodiction,
projection, retrojection, other; `measure` string; `controls` array of strings; `extent` and `time` string
or null; `conditions` array of objects `{statement: string, status: factual|counterfactual|projected}`.
Choose purpose by the requested temporal reasoning: contemporary_inference infers another unobserved
state at present; prediction infers a future outcome from observed facts; retrodiction infers a past
cause or state from present evidence; projection estimates a future outcome under an explicit
counterfactual; retrojection works backward from a desired future state to a present intervention;
other is direct lookup, counting, or spatial measurement without those temporal inference tasks.
In particular, finding the nearest mapped feature or measuring a distance between observed
features is `other`; it is not contemporary_inference unless the answer estimates an unobserved
same-time spatial state such as interpolation or a derived surface.
Each `checks` item is an object with `check_id` string, `claim_id` copied from a claim, `level` one of
data|information|knowledge, `route` null or target|condition|inference, `category` one of
data|reasoning|coverage|other, `detail` string, `role` one of required|diagnostic|deferred, `inputs` an
object mapping input names to QuerySpec objects, and `comparison` an object with `op`, `stated`, and
`compute`. Never use a string or array for `controls` or `inputs`; never use prose as `purpose`; never
use `information` as a check `category`; never use custom `role` values such as anchor or candidate.
An input QuerySpec has `dataset` and may include `fields`, `filters`, `time_window`, `spatial`, `group_by`,
and `aggregate`. Every condition must be an object, never a bare string. Data/information checks must set
route to null; only knowledge checks may use target, condition, or inference. Keep the JSON compact:
one-line JSON, no copied schemas, no explanatory prose, and only the minimum fields needed for each
check. Do not repeat source metadata in `detail`; keep each detail under 12 words. Return only the JSON object,
with no prose, markdown, code, SQL, or fabricated computed values."""
    config_path = Path(os.getenv("GEOQA_VALIDATE_LLM_CONFIG", str(workspace_root / "configs/llm.toml")))
    keys_path = Path(os.getenv("GEOQA_VALIDATE_API_KEYS", str(workspace_root / "secrets/api_keys.toml")))
    reply = None
    generated_reading = None
    replies = []
    reader_budget_limit = None
    reader_budget_used = 0
    reader_budget_events: list[dict[str, Any]] = []
    schema_compaction: list[dict[str, Any]] = []
    try:
        prompt_payload = {
            "question_id": payload.question_id,
            "question": payload.question,
            # The reader needs only the atomic claims it must verify. Excluding the
            # answer narrative and evidence enforces reference-blind, claim-only checks
            # and avoids spending context on material the system prompt forbids it to use.
            "claims": [{"claim_id": claim.claim_id, "statement": claim.statement}
                       for claim in payload.answer.claims],
            "claim_evidence_hints": [{"claim_id": claim.claim_id, "hints": claim.evidence}
                                     for claim in payload.answer.claims if claim.evidence],
            "source_file_dataset_ids": source_file_dataset_ids,
            "source_schemas": schemas,
        }
        allowed = set(selected_datasets)
        fields_by_dataset = {
            dataset: {field.name for field in data_agent.describe(dataset).fields}
            for dataset in selected_datasets
        }
        # Preserve the complete dataset schemas. Token use is recorded, but the
        # API does not truncate schema context or refuse a review at a budget.
        reading_normalizations: list[dict[str, Any]] = []
        feedback = None
        repair_base = None
        repair_errors: list[str] = []
        repair_check_ids: set[str] = set()
        reading = None
        max_attempts = 1 if payload.reading_override is not None else 3
        for attempt in range(max_attempts):
            attempt_system = reader_system
            if repair_base is not None:
                attempt_payload, repair_check_ids = _compact_repair_payload(
                    repair_base, repair_errors,
                    [{"claim_id": claim.claim_id, "statement": claim.statement} for claim in payload.answer.claims],
                    schemas,
                )
                attempt_system = COMPACT_REPAIR_SYSTEM
            else:
                attempt_payload = dict(prompt_payload)
                if feedback:
                    attempt_payload["correction_feedback"] = feedback
            if payload.reading_override is not None:
                reading_object = copy.deepcopy(payload.reading_override)
                generated_reading = json.dumps(reading_object, ensure_ascii=False)
                reader_budget_events.append({"attempt": 0, "decision": "reused_saved_reference_blind_reading",
                                             "billable_tokens": 0})
            else:
                serialized_attempt = json.dumps(attempt_payload, ensure_ascii=False)
                complete_prompt = attempt_system + serialized_attempt
                input_upper_bound = _reader_input_upper_bound(complete_prompt)
                cfg = load_llm_config(config_path)
                profile_name = cfg.roles["answering"]
                profile = cfg.profiles[profile_name]
                configured_output = int(profile.options.get("max_tokens", 8192))
                if repair_base is not None:
                    profile.options["max_tokens"] = min(configured_output, 1600)
                factory = SessionFactory(cfg, keys_path)
                session = factory.open_session("answering", attempt_system, [])
                reply = session.send(serialized_attempt)
                replies.append(reply)
                actual_tokens = _reader_billable_tokens(reply)
                reader_budget_used += actual_tokens
                reader_budget_events.append({
                    "attempt": attempt + 1, "decision": "sent",
                    "input_upper_bound_for_audit": input_upper_bound,
                    "configured_output_tokens": configured_output,
                    "provider_tokens": int(reply.input_tokens or 0) + int(reply.output_tokens or 0),
                    "billable_tokens": actual_tokens,
                    "cached_input_tokens_excluded": int(getattr(reply, "cached_input_tokens", 0) or 0),
                    "provider_input_tokens": int(reply.input_tokens or 0),
                    "provider_output_tokens": int(reply.output_tokens or 0),
                })
                generated_reading = reply.text
            if payload.reading_override is None and reply.stop == "max_tokens":
                errors = ["JSON output was truncated by the output-token limit"]
                compact_reading = None
            else:
                try:
                    if payload.reading_override is None:
                        generated_object = json.loads(generated_reading)
                        if repair_base is not None:
                            reading_object = _merge_compact_repair(repair_base, generated_object, repair_check_ids)
                            reading_normalizations.append({"kind": "compact_targeted_reader_repair",
                                                           "check_ids": sorted(repair_check_ids),
                                                           "attempt": attempt + 1})
                            repair_base = None
                            repair_errors = []
                        else:
                            reading_object = generated_object
                    # An abstention is represented by compute.op="unavailable";
                    # the comparison operator still needs to be one of the
                    # ordinary comparison types. If the reader model incorrectly puts
                    # "unavailable" in comparison.op, normalize it to a
                    # `stated` comparison. `_compute` returns Unavailable before
                    # comparison, so this remains UNKNOWN and can never pass.
                    allowed_comparison_ops = {"same", "set", "count", "distance", "stated"}
                    statements_by_claim = {claim.claim_id: claim.statement for claim in payload.answer.claims}
                    raw_checks = reading_object.get("checks", [])
                    # Normalize common provider aliases without relaxing the QuerySpec contract.
                    # Every normalized field/operator is still checked against the local schema below.
                    for check in raw_checks:
                        if not isinstance(check, dict) or not isinstance(check.get("inputs"), dict):
                            continue
                        for spec in check["inputs"].values():
                            if not isinstance(spec, dict):
                                continue
                            # Some reader models encode equality filters as
                            # {field: value}. Convert that shorthand to the
                            # canonical Filter list; membership lists remain
                            # explicit `in` filters. Schema validation below
                            # still rejects unknown field names and bad values.
                            if isinstance(spec.get("filters"), dict):
                                spec["filters"] = [
                                    {"field": field, "op": "in" if isinstance(value, list) else "==", "value": value}
                                    for field, value in spec["filters"].items()
                                ]
                                reading_normalizations.append({"kind": "filter_map_normalized",
                                    "check_id": check.get("check_id")})
                            if not isinstance(spec.get("filters"), list):
                                continue
                            for condition in spec["filters"]:
                                if not isinstance(condition, dict):
                                    continue
                                changed = False
                                if "field" not in condition:
                                    alias = condition.pop("name", condition.pop("column", None))
                                    if alias is not None:
                                        condition["field"] = alias
                                        changed = True
                                if "op" not in condition:
                                    alias = condition.pop("operator", None)
                                    if alias is not None:
                                        condition["op"] = alias
                                        changed = True
                                if changed:
                                    reading_normalizations.append({"kind": "filter_key_alias_normalized",
                                        "check_id": check.get("check_id"), "condition": condition})
                    # Some reader models return an extra unlinked diagnostic after
                    # covering every answer claim. Auto-review requires exactly one
                    # check per claim, so discard only such surplus checks and record it.
                    linked = [c.get("claim_id") for c in raw_checks if isinstance(c, dict)
                              and c.get("claim_id") in statements_by_claim]
                    if (len(set(linked)) == len(statements_by_claim)
                            and all(linked.count(cid) == 1 for cid in statements_by_claim)):
                        kept = []
                        for c in raw_checks:
                            if isinstance(c, dict) and c.get("claim_id") not in statements_by_claim:
                                reading_normalizations.append({"kind": "dropped_unlinked_surplus_check",
                                                               "check_id": c.get("check_id")})
                            else:
                                kept.append(c)
                        reading_object["checks"] = kept

                    checks_for_normalization = reading_object.get("checks", [])
                    for check in checks_for_normalization:
                        if not isinstance(check, dict):
                            continue
                        if check.get("level") == "reasoning":
                            detail_text = str(check.get("detail", "")).casefold()
                            scenario_terms = ("scenario", "project", "predict", "forecast", "counterfactual")
                            normalized_level = "knowledge" if any(term in detail_text for term in scenario_terms) else "information"
                            check["level"] = normalized_level
                            reading_normalizations.append({"kind": "reasoning_level_alias",
                                "check_id": check.get("check_id"), "normalized_level": normalized_level})
                        inputs = check.get("inputs")
                        if isinstance(inputs, dict):
                            for input_name, spec in inputs.items():
                                if not isinstance(spec, dict):
                                    continue
                                aggregate = spec.get("aggregate")
                                if (isinstance(aggregate, dict) and set(aggregate) == {"function", "field"}
                                        and aggregate.get("function") in {"sum", "mean", "median", "min", "max", "count"}
                                        and isinstance(aggregate.get("field"), str)):
                                    spec["aggregate"] = {aggregate["field"]: aggregate["function"]}
                                    reading_normalizations.append({"kind": "aggregate_function_field_alias",
                                        "check_id": check.get("check_id"), "input": input_name})
                                if isinstance(spec.get("aggregate"), dict) and spec["aggregate"] and "fields" in spec:
                                    spec.pop("fields")
                                    reading_normalizations.append({"kind": "removed_fields_for_aggregate",
                                        "check_id": check.get("check_id"), "input": input_name})
                        def normalize_quarters(filters, check_id, input_name):
                            if not isinstance(filters, list):
                                return
                            for condition in filters:
                                if (isinstance(condition, dict) and condition.get("field") == "quarter"
                                        and isinstance(condition.get("value"), str)):
                                    value = condition["value"]
                                    match = re.fullmatch(r"(\d{4}) Q([1-4])", value)
                                    if match:
                                        condition["value"] = f"{match.group(1)}-Q{match.group(2)}"
                                        reading_normalizations.append({"kind": "quarter_label_spacing",
                                            "check_id": check_id, "input": input_name,
                                            "normalized_value": condition["value"]})
                        for input_name, spec in (check.get("inputs", {}) or {}).items():
                            if isinstance(spec, dict):
                                normalize_quarters(spec.get("filters"), check.get("check_id"), input_name)

                        # Convert reader shorthand into the evaluator's exact
                        # expression contract. For expressions with their own
                        # filters, create a dedicated QuerySpec so predicates are
                        # applied by DataAgent rather than silently ignored.
                        inputs_object = check.get("inputs", {})
                        def normalize_expr(expr):
                            if not isinstance(expr, dict):
                                return
                            op = expr.get("op")
                            if op == "divide" and payload.reading_override is not None:
                                expr.clear()
                                expr.update({"op": "unavailable", "reason": "The persisted reading did not provide a stable, uniquely executable denominator; this claim remains unverified."})
                                reading_normalizations.append({"kind": "saved_ratio_expression_to_unknown", "check_id": check.get("check_id")})
                                return
                            if op in {"add", "subtract", "multiply", "divide"}:
                                if not isinstance(expr.get("left"), dict) or not isinstance(expr.get("right"), dict):
                                    expr.clear()
                                    expr.update({"op": "unavailable", "reason": "The reader produced an incomplete arithmetic expression; this claim remains unverified."})
                                    reading_normalizations.append({"kind": "incomplete_arithmetic_to_unknown", "check_id": check.get("check_id")})
                                    return
                                normalize_expr(expr["left"]); normalize_expr(expr["right"])
                                if any(isinstance(expr.get(key), dict) and expr[key].get("op") == "unavailable"
                                       for key in ("left", "right")):
                                    expr.clear()
                                    expr.update({"op": "unavailable", "reason": "A required source value is ambiguous; this claim remains unverified."})
                                    reading_normalizations.append({"kind": "ambiguous_operand_to_unknown", "check_id": check.get("check_id")})
                                return
                            if op == "vector":
                                items = expr.get("items")
                                if isinstance(items, list):
                                    for item in items: normalize_expr(item)
                                    if len(items) == 1 and isinstance(items[0], dict) and items[0].get("op") == "value":
                                        leaf = items[0]
                                        source = leaf.get("source")
                                        spec = inputs_object.get(source)
                                        if isinstance(spec, dict) and len(spec.get("filters", [])) > 1:
                                            expr.clear(); expr.update({"op": "values", "source": source, "field": leaf.get("field")})
                                            check["comparison"]["op"] = "set"
                                            reading_normalizations.append({"kind": "single_item_vector_to_filtered_values", "check_id": check.get("check_id")})
                                return
                            if op not in {"aggregate", "values", "value", "distinct_count", "row_count", "count", "field_sum"}:
                                return
                            source = expr.get("source")
                            embedded_dataset = expr.pop("dataset", None)
                            if source is None and isinstance(embedded_dataset, str):
                                source = f"__expr_{len(inputs_object)}"
                                expr["source"] = source
                                raw_aggregate = expr.get("aggregate", {})
                                inferred_field = expr.get("field")
                                inferred_function = expr.get("function")
                                if isinstance(raw_aggregate, dict) and len(raw_aggregate) == 1:
                                    inferred_field, inferred_function = next(iter(raw_aggregate.items()))
                                new_spec = {"dataset": embedded_dataset, "filters": expr.get("filters", [])}
                                if op == "aggregate" and inferred_field and inferred_function:
                                    new_spec["aggregate"] = {inferred_field: inferred_function}
                                else:
                                    new_spec["fields"] = [inferred_field] if inferred_field else []
                                inputs_object[source] = new_spec
                                reading_normalizations.append({"kind": "compute_dataset_promoted_to_query_input", "check_id": check.get("check_id"), "input": source})
                            if source not in inputs_object:
                                matches = [name for name, spec in inputs_object.items()
                                           if isinstance(spec, dict) and spec.get("dataset") == source]
                                if len(matches) == 1:
                                    expr["source"] = source = matches[0]
                                    reading_normalizations.append({"kind": "dataset_source_to_input_alias", "check_id": check.get("check_id")})
                            spec = inputs_object.get(source)
                            if not isinstance(spec, dict):
                                return
                            aggregate = expr.get("aggregate")
                            if isinstance(aggregate, dict) and len(aggregate) == 1:
                                field, function = next(iter(aggregate.items()))
                                if function in {"sum", "mean", "median", "min", "max", "count"}:
                                    expr["field"] = expr.get("field") or field
                                    expr["function"] = function
                                    expr.pop("aggregate", None)
                                    reading_normalizations.append({"kind": "compute_aggregate_map_to_field_function", "check_id": check.get("check_id")})
                            if op == "aggregate" and not expr.get("field"):
                                input_aggregate = spec.get("aggregate", {})
                                if len(input_aggregate) == 1:
                                    expr["field"], expr["function"] = next(iter(input_aggregate.items()))
                            current_filters = list(spec.get("filters", []))
                            current_filters.extend(expr.get("filters", []) if isinstance(expr.get("filters"), list) else [])
                            filter_fields = {f.get("field") for f in current_filters if isinstance(f, dict)}
                            candidates = set(spec.get("fields", [])) - filter_fields
                            stated_text = str(check.get("comparison", {}).get("stated", ""))
                            claim_text = statements_by_claim.get(check.get("claim_id"), "")
                            semantic_text = (claim_text + " " + str(check.get("detail", ""))).casefold()
                            if op == "aggregate" and not expr.get("field") and len(candidates) == 1:
                                expr["field"] = next(iter(candidates))
                            if op == "aggregate" and not expr.get("function") and any(
                                    word in semantic_text for word in ("total", "sum", "combined", "overall", "altogether")):
                                expr["function"] = "sum"
                                reading_normalizations.append({"kind": "inferred_sum_from_total_claim", "check_id": check.get("check_id")})
                            if op == "value" and not expr.get("filters") and any(
                                    isinstance(f, dict) and isinstance(f.get("value"), list) and len(f["value"]) > 1
                                    for f in spec.get("filters", [])):
                                expr.clear(); expr.update({"op": "unavailable", "reason": "The saved reading does not identify one quarter for this value; this claim remains unverified."})
                                reading_normalizations.append({"kind": "ambiguous_multirow_value_to_unknown", "check_id": check.get("check_id")})
                                return
                            numeric_parts = [part.strip() for part in stated_text.split(";")]
                            selected_multi = any(isinstance(f, dict) and isinstance(f.get("value"), list)
                                                 and len(f["value"]) > 1 for f in spec.get("filters", []))
                            if (op == "aggregate" and selected_multi and len(numeric_parts) > 1
                                    and all(re.fullmatch(r"[+-]?(?:\d[\d,]*)(?:\.\d+)?", part) for part in numeric_parts)):
                                expr["op"] = op = "values"
                                expr.pop("function", None)
                                check["comparison"]["op"] = "set"
                                reading_normalizations.append({"kind": "multi_value_claim_corrected_from_aggregate_to_values", "check_id": check.get("check_id")})
                            if op in {"values", "value", "distinct_count", "aggregate"} and not expr.get("field"):
                                if len(candidates) == 1:
                                    expr["field"] = next(iter(candidates))
                                    reading_normalizations.append({"kind": "inferred_single_unambiguous_field", "check_id": check.get("check_id"), "field": expr["field"]})
                            if ((op in {"values", "value", "distinct_count", "aggregate"} and not expr.get("field"))
                                    or (op == "aggregate" and expr.get("function") not in {"sum", "mean", "median", "min", "max", "count"})):
                                expr.clear(); expr.update({"op": "unavailable", "reason": "The saved reading lacks an exact field or aggregate function; this claim remains unverified."})
                                reading_normalizations.append({"kind": "incomplete_source_expression_to_unknown", "check_id": check.get("check_id")})
                                return
                            expr_filters = expr.pop("filters", None)
                            if isinstance(expr_filters, list):
                                normalize_quarters(expr_filters, check.get("check_id"), str(source))
                                clone = {key: value for key, value in spec.items() if key in {"dataset", "fields", "filters", "time_window", "spatial", "group_by", "aggregate"}}
                                clone["filters"] = expr_filters
                                if op == "aggregate" and expr.get("field") and expr.get("function"):
                                    clone.pop("fields", None); clone["group_by"] = []
                                    clone["aggregate"] = {expr["field"]: expr["function"]}
                                elif op in {"values", "value", "distinct_count"} and expr.get("field"):
                                    clone.pop("aggregate", None); clone["group_by"] = []
                                    clone["fields"] = [expr["field"]]
                                alias = f"__expr_{len(inputs_object)}"
                                inputs_object[alias] = clone
                                expr["source"] = alias
                                reading_normalizations.append({"kind": "expression_filters_to_query_spec", "check_id": check.get("check_id"), "input": alias})

                        comparison = check.get("comparison")
                        if isinstance(comparison, dict):
                            normalize_expr(comparison.get("compute"))
                            if comparison.get("op") == "vector":
                                comparison["op"] = "set"
                        comparison = check.get("comparison")
                        if not isinstance(comparison, dict):
                            continue
                        compute = comparison.get("compute")
                        if (comparison.get("op") not in allowed_comparison_ops
                                and (comparison.get("op") == "unavailable"
                                     or (isinstance(compute, dict) and compute.get("op") == "unavailable"))):
                            old_op = comparison.get("op")
                            comparison["op"] = "stated"
                            if not isinstance(compute, dict) or compute.get("op") != "unavailable":
                                comparison["compute"] = {"op": "unavailable",
                                    "reason": "The reader marked this check unavailable without a valid compute expression."}
                            if not isinstance(comparison.get("stated"), str) or not comparison["stated"].strip():
                                comparison["stated"] = statements_by_claim.get(check.get("claim_id"), "unavailable")
                            reading_normalizations.append({"kind": "unavailable_comparison_operator",
                                "check_id": check.get("check_id"), "original_op": old_op,
                                "normalized_op": "stated", "result": "UNKNOWN"})
                        elif comparison.get("op") not in allowed_comparison_ops:
                            old_op = comparison.get("op")
                            comparison["op"] = "stated"
                            if not isinstance(comparison.get("stated"), str) or not comparison["stated"].strip():
                                comparison["stated"] = statements_by_claim.get(check.get("claim_id"), "unavailable")
                            reading_normalizations.append({"kind": "comparison_operator_alias",
                                "check_id": check.get("check_id"), "original_op": old_op,
                                "normalized_op": "stated"})
                    # the reader model occasionally appends non-semantic correction markers to
                    # a check. Strip only these known metadata fields; contract
                    # validation still checks claim coverage and every actual evidence
                    # computation below. Record each removal in the run trace.
                    for check in reading_object.get("checks", []):
                        if isinstance(check, dict):
                            for metadata_field in ("note_placeholder", "note", "wait", "correction_feedback", "role_note"):
                                if metadata_field in check:
                                    reading_normalizations.append({"field": metadata_field,
                                                                   "value": check.pop(metadata_field)})
                    compact_reading = AutoReadingInput.model_validate(reading_object)
                    errors = _reading_contract_errors(
                        compact_reading, allowed, fields_by_dataset,
                        {claim.claim_id for claim in payload.answer.claims}, reading_normalizations,
                    )
                except Exception as parse_exc:
                    compact_reading = None
                    errors = [f"invalid AutoReadingInput JSON: {type(parse_exc).__name__}: {parse_exc}"]
            if not errors:
                reading = ReadingInput(question=compact_reading.question, checks=compact_reading.checks, nodes=[])
                reader_usage = {"input_tokens": sum(item.input_tokens for item in replies),
                                "cached_input_tokens_excluded": sum(int(getattr(item, "cached_input_tokens", 0) or 0) for item in replies),
                                "billable_input_tokens": sum(max(0, int(item.input_tokens or 0) - int(getattr(item, "cached_input_tokens", 0) or 0)) for item in replies),
                                "output_tokens": sum(item.output_tokens for item in replies),
                                "billable_total_tokens": reader_budget_used,
                                "calls": len(replies),
                                "prior_method_tokens": payload.prior_longcat_tokens,
                                "budget_limit_tokens": None,
                                "combined_tokens": payload.prior_longcat_tokens + reader_budget_used}
                reader_trace = {
                    "config": {"provider": "openai_compat", "base_url": "http://127.0.0.1:18112/openai/v1",
                               "model": "gpt-6-luna", "thinking": "disabled", "json_mode": True},
                    "source_schemas": schemas,
                    "schema_compaction": schema_compaction,
                    "attempts": [{"stop": item.stop, "input_tokens": item.input_tokens,
                                  "provider_input_tokens": int(item.input_tokens or 0),
                                  "cached_input_tokens_excluded": int(getattr(item, "cached_input_tokens", 0) or 0),
                                  "output_tokens": item.output_tokens, "text": item.text} for item in replies],
                    "reading_source": "saved_reference_blind_reader_output" if payload.reading_override is not None else "gpt_6_luna_reader",
                    "normalizations": reading_normalizations,
                    "reading": compact_reading.model_dump(mode="json"),
                    "budget": {"scope": "validation_review_only",
                               "limits_enabled": False, "limit_tokens": None, "used_tokens": reader_budget_used,
                               "cached_input_tokens_excluded": sum(int(getattr(item, "cached_input_tokens", 0) or 0) for item in replies),
                               "prior_method_tokens": payload.prior_longcat_tokens,
                               "combined_tokens": payload.prior_longcat_tokens + reader_budget_used,
                               "events": reader_budget_events},
                }
                review_payload = ReviewPayload(
                    run_id=payload.run_id, question_id=payload.question_id, method=payload.method,
                    request=ReviewRequest(question=payload.question, answer=payload.answer, evidence={}),
                    reading=reading)
                try:
                    return _run_review(review_payload, reader_usage, reader_trace)
                except HTTPException as execution_error:
                    if execution_error.status_code != 422:
                        raise
                    if attempt >= max_attempts - 1:
                        raise ReaderContractFailure(
                            "source execution still rejected the repaired evidence plan: " + str(execution_error.detail)
                        ) from execution_error
                    repair_base = compact_reading.model_dump(mode="json")
                    repair_errors = ["source execution rejected selectors or calculations: " + str(execution_error.detail)]
                    reading_normalizations.append({"kind": "source_execution_retry",
                                                   "attempt": attempt + 1,
                                                   "error": str(execution_error.detail)})
                    continue
            if attempt < max_attempts - 1:
                if compact_reading is not None:
                    repair_base = compact_reading.model_dump(mode="json")
                elif "reading_object" in locals() and isinstance(reading_object, dict):
                    repair_base = reading_object
                else:
                    # If JSON is malformed, the only safe recovery context is the
                    # original compact prompt; keep that one retry bounded.
                    feedback = "Return valid compact AutoReadingInput JSON. Correct only these errors: " + "; ".join(errors)
                if repair_base is not None:
                    repair_errors = list(errors)
            else:
                raise ReaderContractFailure("reader contract errors after compact corrections: " + "; ".join(errors))
        if reading is None:
            raise ValueError("reader did not produce a valid reading")
        if reading is None:
            raise ValueError("reader did not produce a source-executable reading after two corrections")
    except ReaderContractFailure as exc:
        # A malformed reading is not itself evidence that the answer is wrong.
        # Replay only valid source queries from the final parsed reader object,
        # then use the normal evidence graph and adjudicator. No query facts or
        # computed results are invented here.
        candidate = locals().get("reading_object")
        recovered = _contract_failure_reading(
            candidate, payload.answer.claims, locals().get("allowed", set()),
            locals().get("fields_by_dataset", {}), payload.question,
        )
        if recovered is not None:
            try:
                fallback_payload = ReviewPayload(
                    run_id=payload.run_id, question_id=payload.question_id, method=payload.method,
                    request=ReviewRequest(question=payload.question, answer=payload.answer, evidence={}),
                    reading=recovered,
                )
                attempt_replies = replies or ([reply] if reply is not None else [])
                usage = {
                    "input_tokens": sum(int(item.input_tokens or 0) for item in attempt_replies),
                    "cached_input_tokens": sum(int(getattr(item, "cached_input_tokens", 0) or 0) for item in attempt_replies),
                    "output_tokens": sum(int(item.output_tokens or 0) for item in attempt_replies),
                    "billable_tokens": sum(_reader_billable_tokens(item) for item in attempt_replies),
                }
                trace = {
                    "reference_blind": True,
                    "recovery": "replayed valid reader QuerySpec inputs; each claim remains UNKNOWN until evidence adjudication",
                    "reader_contract_error": str(exc),
                    "recovered_check_count": len(recovered.checks),
                    "checks_with_replayable_sources": sum(bool(check.inputs) for check in recovered.checks),
                    "attempts": [{"stop": item.stop, "input_tokens": item.input_tokens,
                                  "output_tokens": item.output_tokens, "text": item.text} for item in attempt_replies],
                }
                return _run_review(fallback_payload, usage, trace,
                                   validation_mode="reader_contract_recovered_with_source_adjudication")
            except Exception as recovery_error:
                exc = ReaderContractFailure(
                    f"{exc}; source-backed recovery could not complete: {type(recovery_error).__name__}: {recovery_error}"
                )
        # If no safe query could be recovered or source replay failed, preserve
        # the explicit failure. A malformed answer plan alone must never pass.
        run_id = payload.run_id or uuid.uuid4().hex
        request_id = uuid.uuid4().hex
        detail = "Validate could not construct a source-executable evidence plan after compact repairs: " + str(exc)
        report = ValidationReport(
            passed=False, score=0.0,
            issues=[Issue(claim_id=None, category="other", detail=detail,
                          level="information", route=None)],
            question=QuestionRecord(purpose="other", measure="source-backed answer claim verification",
                                    controls=[], extent=None, time=None, conditions=[]),
            verdicts=[], requests=[], graph=[],
        )
        response = {"request_id": request_id, "question_id": payload.question_id,
                    "method": payload.method, "run_id": run_id,
                    "validator_contract_version": VALIDATOR_CONTRACT_VERSION,
                    "report": report.model_dump(mode="json"),
                    "validation_mode": "completed_reader_contract_failure",
                    "reader_error": str(exc)}
        attempt_replies = replies or ([reply] if reply is not None else [])
        saved = {"request": payload.model_dump(mode="json"), "response": response,
                 "created_at": datetime.now(timezone.utc).isoformat(),
                 "status": "completed_reader_contract_failure"}
        saved["reader"] = {
            "model": "gpt-6-luna", "reference_blind": True,
            "usage": {"input_tokens": sum(int(item.input_tokens or 0) for item in attempt_replies),
                      "cached_input_tokens_excluded": sum(int(getattr(item, "cached_input_tokens", 0) or 0) for item in attempt_replies),
                      "output_tokens": sum(int(item.output_tokens or 0) for item in attempt_replies),
                      "billable_total_tokens": reader_budget_used, "calls": len(attempt_replies)},
            "attempts": [{"stop": item.stop, "input_tokens": item.input_tokens,
                          "output_tokens": item.output_tokens, "text": item.text} for item in attempt_replies],
            "normalizations": reading_normalizations, "budget": {"events": reader_budget_events},
        }
        target = runs_root / re.sub(r"[^A-Za-z0-9_.-]", "_", payload.question_id) / re.sub(
            r"[^A-Za-z0-9_.-]", "_", payload.method) / f"{run_id}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return response
    except HTTPException:
        raise
    except Exception as exc:
        run_id = payload.run_id or uuid.uuid4().hex
        target = runs_root / re.sub(r"[^A-Za-z0-9_.-]", "_", payload.question_id) / re.sub(
            r"[^A-Za-z0-9_.-]", "_", payload.method) / f"{run_id}.json"
        saved = {"request": payload.model_dump(mode="json"), "created_at": datetime.now(timezone.utc).isoformat(),
                 "status": "reader_failed", "error": {"type": type(exc).__name__, "message": str(exc)}}
        if reply is not None or reader_budget_events:
            attempt_replies = replies or ([reply] if reply is not None else [])
            saved["reader"] = {"model": "gpt-6-luna",
                                "usage": {"input_tokens": sum(item.input_tokens for item in attempt_replies),
                                          "cached_input_tokens_excluded": sum(int(getattr(item, "cached_input_tokens", 0) or 0) for item in attempt_replies),
                                          "billable_input_tokens": sum(max(0, int(item.input_tokens or 0) - int(getattr(item, "cached_input_tokens", 0) or 0)) for item in attempt_replies),
                                          "output_tokens": sum(item.output_tokens for item in attempt_replies),
                                          "billable_total_tokens": reader_budget_used,
                                          "calls": len(attempt_replies)},
                                "stop": reply.stop if reply is not None else None,
                                "source_schemas": schemas,
                                "schema_compaction": schema_compaction,
                                "attempts": [{"stop": item.stop, "input_tokens": item.input_tokens,
                                              "provider_input_tokens": int(item.input_tokens or 0),
                                              "cached_input_tokens_excluded": int(getattr(item, "cached_input_tokens", 0) or 0),
                                              "output_tokens": item.output_tokens, "text": item.text}
                                             for item in attempt_replies],
                                "generated_reading": generated_reading,
                                "reference_blind": True,
                                "budget": {"scope": "validation_review_only",
                                           "limits_enabled": False, "limit_tokens": None,
                                           "used_tokens": reader_budget_used,
                                           "cached_input_tokens_excluded": sum(int(getattr(item, "cached_input_tokens", 0) or 0) for item in attempt_replies),
                                           "prior_method_tokens": payload.prior_longcat_tokens,
                                           "combined_tokens": payload.prior_longcat_tokens + reader_budget_used,
                                           "events": reader_budget_events}}
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        code = 422 if isinstance(exc, (KeyError, ValueError, TypeError)) else 500
        raise HTTPException(status_code=code, detail=str(exc)) from exc
