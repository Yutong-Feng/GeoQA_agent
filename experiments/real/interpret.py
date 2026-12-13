"""Interpreters for the five new200 task types whose answers can be recomputed from the snapshots.

All five rank the records of a target layer by straight-line distance from one anchor
record, so one mechanism serves them. A claim names a position in that ranking, a layer
and a rank, and states a record, a distance, a difference of two distances, a count
within the radius, or which layer is closer. Removing the rank-1 record, as the
counterfactual type asks, leaves rank 2 as the new nearest, so the counterfactual is the
same ranking read one rank deeper and checked on the inference route.

A diagnostic experiment moves the anchor within the place's positional uncertainty and
recomputes the ranking or the count, reported beside the verdict without counting toward it.

The interpreter reads only the question side of a benchmark record: the anchor record,
the target layers, the radius and the class filter. It never reads the reference result.
"""

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from snapshot import ranked

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cases"))
from experiments import ROBUST_SHARE, UNCERTAINTY_M, anchor_jitter, closure_scenario, count_jitter  # noqa: E402

from geoqa.contracts.data import Filter, QuerySpec
from geoqa.contracts.review import Condition, QuestionRecord
from geoqa.validation.agent import Check, Interpretation
from geoqa.validation.compare import Comparison, norm
from geoqa.validation.graph import Node

TYPES = ("nearest_feature", "top_k_nearest_features", "radius_count", "cross_layer_nearest_comparison",
         "counterfactual_removal")
# Fields that name a record of each layer the way answers and the reference name it.
IDENTITY = {
    "lta_mrt_station_exit_geojson": ("STATION_NA", "EXIT_CODE"),
    "lta_bus_stop": ("BUS_STOP_NUM",),
    "tourist_attractions": ("PAGETITLE",),
    "historic_sites_geojson": ("NAME",),
    "hawker_centres_geojson": ("NAME",),
    "chas_clinics": ("HCI_NAME",),
    "child_care_services": ("NAME",),
    "pre_schools_location": ("CENTRE_NAME",),
    "park_facilities": ("NAME",),
    "libraries": ("NAME",),
    "social_service_offices_geojson": ("NAME",),
    "sportsg_sport_facilities_geojson": ("VENUE",),
    "e_waste_recycling_geojson": ("NAME",),
}
# Anchors whose place is an area, such as a park, rather than a building, by their layer or name.
# shortcut: a name rule, replace with the anchor's footprint when the snapshots carry one.
AREA = r"^parks |park\b|garden|reserve|reservoir|beach|nature"
# How a question names each target layer of a comparison.
MENTION = {
    "lta_mrt_station_exit_geojson": r"mrt|station exit|train",
    "lta_bus_stop": r"bus",
    "hawker_centres_geojson": r"hawker",
    "chas_clinics": r"clinic",
    "child_care_services": r"child[- ]?care",
    "e_waste_recycling_geojson": r"recycl",
}
Kind = Literal["record", "distance", "difference", "count", "example", "closer", "scope"]


@dataclass(frozen=True)
class Stated:
    """One atomic claim of an answer, as the splitting rules write it.

    Attributes:
        claim_id: Id of the claim in the answer.
        statement: The claim in words.
        kind: What the claim states, see the module docstring. `example` names a record inside
            the radius, `scope` states what kind of distance the answer reports.
        value: The stated value: an identity for `record` and `example`, metres for `distance`
            and `difference`, an integer for `count`, a layer stem for `closer`, text for `scope`.
        at: (layer index, rank from 0) the claim is about.
        minus: The second position of a `difference`, whose distance is subtracted.
    """

    claim_id: str
    statement: str
    kind: Kind
    value: Any
    at: tuple[int, int] = (0, 0)
    minus: tuple[int, int] | None = None


def stem(snapshot_file: str) -> str:
    return snapshot_file.rsplit("/", 1)[-1].removesuffix(".geojson")


def record(ref: dict) -> QuerySpec:
    """Query for one benchmark record, named by `record_id` as `FIELD=VALUE`."""
    field, value = ref["record_id"].split("=", 1)
    return QuerySpec(dataset=stem(ref["snapshot_file"]),
                     filters=[Filter(field=field, op="==", value=value if field == "CENTRE_CODE" else int(value))])


def question_side(qa: dict) -> tuple[dict, list[str], float | None, dict]:
    """The anchor record, the target layer stems in question order, the radius in metres and the class filter."""
    e, t = qa["evidence"], qa["task_type"]
    layer_refs = {"nearest_feature": lambda: e["nearest_result"][:1], "radius_count": lambda: [e["target_source"]],
                  "counterfactual_removal": lambda: [e["removed_record"]]}.get(t, lambda: e["nearest_results"])()
    # Only the file of a result is read, which names the layer the question asks about.
    layers = list(dict.fromkeys(stem(r["snapshot_file"]) for r in layer_refs))
    # The reference lists layers in its own order, so they are put in the order the question names them.
    text = qa["question"].lower()
    layers.sort(key=lambda s: min((m.start() for m in re.finditer(MENTION.get(s, "$^"), text)), default=len(text)))
    method = e.get("method", {})
    return e["anchor_record"], layers, method.get("radius_m"), method.get("property_filter", {})


def identity(row, layer: str) -> str:
    return " ".join(str(row[f]) for f in IDENTITY[layer])


def asked(qa: dict) -> list[tuple[str, tuple[int, int], tuple[int, int] | None]]:
    """The parts the question asks for, as (kind, position, second position) of `Stated`.

    The number of ranks of a top-k question is the k its text states, read here from the
    length of the reference list, whose records are not read.
    """
    e, t = qa["evidence"], qa["task_type"]
    if t == "nearest_feature":
        return [("record", (0, 0), None), ("distance", (0, 0), None)]
    if t == "top_k_nearest_features":
        return [(kind, (0, k), None) for k in range(len(e["nearest_results"])) for kind in ("record", "distance")]
    if t == "radius_count":
        return [("count", (0, 0), None)]
    if t == "cross_layer_nearest_comparison":
        return [(kind, (i, 0), None) for i in range(2) for kind in ("record", "distance")] + [
            ("closer", (0, 0), None), ("difference", (0, 0), (1, 0))]
    return [("record", (0, 0), None), ("record", (0, 1), None), ("distance", (0, 1), None),
            ("difference", (0, 1), (0, 0))]


def queries(qa: dict) -> tuple[QuerySpec, list[QuerySpec]]:
    """The query for the anchor record and one query per target layer, in question order, with the class filter."""
    anchor_ref, layers, _, where = question_side(qa)
    return record(anchor_ref), [QuerySpec(dataset=s, filters=[Filter(field=k, op="==", value=v) for k, v in where.items()])
                                for s in layers]


def place_kind(anchor_ref: dict) -> str:
    """`area` for a park-like place, else `building`, which sets its positional uncertainty."""
    return "area" if re.search(AREA, f"{stem(anchor_ref['snapshot_file'])} {anchor_ref['label']}".lower()) else "building"


def experiment(qa: dict, anchor, targets, i: int) -> dict:
    """Moves the anchor within its positional uncertainty and recomputes the ranking, or the count, of layer `i`.

    Args:
        anchor: The anchor record, one row with point geometry.
        targets: The records of layer `i`, point geometry.

    Returns:
        `experiments.py:anchor_jitter` for a ranking down to the deepest rank the question asks
        about, or `count_jitter` for a count, with the place kind added.
    """
    anchor_ref, _, radius, _ = question_side(qa)
    kind = place_kind(anchor_ref)
    p, x = anchor.geometry.iloc[0], targets.geometry
    args = (p.x, p.y, x.x.to_numpy(), x.y.to_numpy())
    if radius is not None:
        return count_jitter(*args, radius, UNCERTAINTY_M[kind]) | {"place_kind": kind}
    deepest = max(at[1] for _, at, _ in asked(qa) if at[0] == i)
    return anchor_jitter(*args, deepest, UNCERTAINTY_M[kind]) | {"place_kind": kind, "k": deepest}


def interpret(qa: dict, claims: list[Stated]) -> Interpretation:
    """Reads a new200 question of a type in `TYPES` and turns the stated claims into checks and their graph.

    Raises:
        ValueError: The task type is not in `TYPES`, or a claim names a layer the question lacks.
    """
    if qa["task_type"] not in TYPES:
        raise ValueError(f"no interpreter for {qa['task_type']!r}")
    anchor_ref, layers, radius, _ = question_side(qa)
    counterfactual = qa["task_type"] == "counterfactual_removal"
    route = "inference" if counterfactual else "target"
    anchor, targets = queries(qa)
    inputs = {"anchor": anchor} | {f"layer{i}": q for i, q in enumerate(targets)}

    def rank(e, i):
        return ranked(e["anchor"].frame, e[f"layer{i}"].frame)

    def distance(e, at):
        return float(rank(e, at[0])["distance_m"].iloc[at[1]])

    def inside(e, i):
        r = rank(e, i)
        return r[r["distance_m"] <= radius]

    def layer_names(e, i):
        return {norm(identity(row, layers[i])) for _, row in e[f"layer{i}"].frame.iterrows()}

    compute = {
        "record": lambda c: lambda e: identity(rank(e, c.at[0]).iloc[c.at[1]], layers[c.at[0]]),
        "distance": lambda c: lambda e: distance(e, c.at),
        "difference": lambda c: lambda e: abs(distance(e, c.at) - distance(e, c.minus)),
        "count": lambda c: lambda e: len(inside(e, c.at[0])),
        "closer": lambda c: lambda e: layers[min(range(len(layers)), key=lambda i: distance(e, (i, 0)))],
        "scope": lambda c: lambda e: "straight-line",
    }
    op = {"record": "same", "distance": "distance", "difference": "distance", "count": "count", "closer": "same",
          "scope": "same"}
    what = {"record": "record", "distance": "distance", "difference": "difference of distances",
            "count": "count within the radius", "closer": "closer layer", "scope": "kind of distance",
            "example": "record inside the radius"}

    checks = [Check(None, "data", None, "data", "The question's anchor does not resolve to exactly one record.",
                    {"anchor": anchor}, None, check_id="k_anchor",
                    comparison=Comparison("count", 1, lambda e: len(e["anchor"].frame)))]
    nodes = [Node("anchor", "obligation", f"the anchor {anchor_ref['label']!r} resolves to one record",
                  ("k_anchor",), level="data")]
    for c in claims:
        if c.at[0] >= len(layers) or (c.minus and c.minus[0] >= len(layers)):
            raise ValueError(f"claim {c.claim_id} names a layer the question lacks")
        k, requires = f"k_{c.claim_id}", ["anchor"]
        if c.kind == "scope":
            # What kind of distance the answer reports is read from the answer, not the data.
            checks.append(Check(c.claim_id, "information", None, "reasoning",
                                f"The answer reports a {c.value} distance where the question asks for a straight-line one.",
                                {}, None, check_id=k, comparison=Comparison("same", c.value, compute["scope"](c))))
            nodes.append(Node(c.claim_id, "claim", c.statement, (k,), claim_id=c.claim_id))
            continue
        children = (k,)
        if c.kind in ("record", "example"):
            # A record outside the question's layer means the answer measured something else, an information
            # failure, and its value is then not worth comparing.
            i = c.at[0]
            checks.append(Check(c.claim_id, "information", None, "data",
                                f"{c.value!r} is not a record of {layers[i]}, the layer the question asks about.",
                                {"anchor": anchor, f"layer{i}": targets[i]},
                                lambda e, c=c, i=i: norm(c.value) in layer_names(e, i), check_id=f"{k}_layer"))
            nodes.append(Node(f"{c.claim_id}:value", "obligation", f"the stated {what[c.kind]} matches the data", (k,),
                              requires=(f"{k}_layer",), level="knowledge"))
            children = (f"{k}_layer", f"{c.claim_id}:value")
        if c.kind == "example":
            checks.append(Check(c.claim_id, "knowledge", route, "data",
                                f"{c.value!r} is not within {radius:g} m of the anchor.", inputs,
                                lambda e, c=c: norm(c.value) in {norm(identity(r, layers[c.at[0]]))
                                                                 for _, r in inside(e, c.at[0]).iterrows()},
                                check_id=k))
        else:
            checks.append(Check(c.claim_id, "knowledge", route, "data",
                                f"The stated {what[c.kind]} does not match the recomputed one.", inputs, None,
                                check_id=k, comparison=Comparison(op[c.kind], c.value, compute[c.kind](c))))
        nodes.append(Node(c.claim_id, "claim", c.statement, children, requires=tuple(requires), claim_id=c.claim_id))

    # Diagnostic experiment: move the anchor within the place's positional uncertainty and recompute. It reports
    # whether the answer depends on where exactly the map point sits, and does not count toward the verdict.
    kind = place_kind(anchor_ref)
    memo = {}

    def jitter(e, i):
        if i not in memo:
            memo[i] = experiment(qa, e["anchor"].frame, e[f"layer{i}"].frame, i)
        return memo[i]

    what_holds = "count" if radius is not None else "ranking"
    robust = []
    for i, layer in enumerate(layers):
        robust.append(f"k_robust{i}")
        checks.append(Check(None, "knowledge", "inference", "other",
                            f"Experiment: moving the anchor within the {UNCERTAINTY_M[kind]:g} m positional uncertainty of the "
                            f"{kind} anchor changes the {what_holds} of {layer} at more than {1 - ROBUST_SHARE:.0%} of positions.",
                            inputs, lambda e, i=i: jitter(e, i)["share"] >= ROBUST_SHARE, check_id=f"k_robust{i}",
                            observe=lambda e, i=i: f"same {what_holds} at {jitter(e, i)['share']:.1%} of positions "
                            f"within {UNCERTAINTY_M[kind]:g} m", role="diagnostic"))
    replacement = next((c for c in claims if c.kind == "record" and c.at == (0, 1)), None)
    if counterfactual and layers[0] == "lta_mrt_station_exit_geojson" and replacement is not None:
        # The question posits "unavailable" without saying whether one exit or the whole station closes.
        def closure(e):
            p, x = e["anchor"].frame.geometry.iloc[0], e["layer0"].frame
            return closure_scenario(p.x, p.y, x.assign(lon=x.geometry.x, lat=x.geometry.y))

        robust.append("k_closure")
        checks.append(Check(None, "information", None, "coverage",
                            "Reading 'unavailable' as the whole station closing, rather than one exit, gives a different answer.",
                            inputs, lambda e: norm(closure(e)["nearest"]) == norm(replacement.value), check_id="k_closure",
                            observe=lambda e: "station closed: {nearest} · {distance_m:.0f} m".format(**closure(e)),
                            role="diagnostic"))
    nodes.append(Node("robust", "obligation", "the answer survives what the question leaves uncertain", tuple(robust),
                      role="diagnostic"))

    # The answer must give every part the question asks for, whatever the parts it gives say.
    stated = {(c.kind, c.at, c.minus) for c in claims}
    missing = [part for part in asked(qa) if part not in stated]
    checks.append(Check(None, "information", None, "coverage",
                        "The answer leaves parts of the question unanswered.",
                        {}, lambda e: not missing, check_id="k_covers",
                        observe=lambda e: f"{len(missing)} of {len(asked(qa))} asked parts missing" + "".join(
                            f"; {kind} at layer {at[0] + 1}, rank {at[1] + 1}" for kind, at, _ in missing)))
    nodes.append(Node("covers", "obligation", "the answer gives every part the question asks for", ("k_covers",),
                      level="information"))

    question = QuestionRecord(
        purpose="projection" if counterfactual else "contemporary_inference",
        measure=f"number of {layers[0]} records within {radius:g} m" if radius is not None
        else f"straight-line distance ranking of {', '.join(layers)}",
        controls=[f"{anchor_ref['label']} ({stem(anchor_ref['snapshot_file'])})"], extent="Singapore",
        time="if the condition held" if counterfactual else "now",
        conditions=[Condition(statement=f"the nearest {layers[0]} record were removed", status="counterfactual")]
        if counterfactual else [])
    return Interpretation(question, checks, nodes)
