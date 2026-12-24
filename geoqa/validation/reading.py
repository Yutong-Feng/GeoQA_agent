"""Readings that a model writes, their static checks, and their assembly into a validation graph.

The question reading holds what any valid answer must meet, read from the question and the
data catalog alone: the parts to answer, with the unit each must be stated in, and for each
measure the sources and scope it may be read from, and the parameters it fixes, such as a
radius. The answer reading decomposes each claim into a tree whose leaves are atomic criteria
over the claim's own cited steps, so review recomputes along the answer's path instead of
solving the question anew. A criterion may also run an experiment of its own on the layers
the claim's steps read, such as the ranking before a facility is removed. `assemble` turns
both into checks: coverage of the asked parts, the unit, source, scope and parameters of
everything a criterion reads, and the criteria themselves, which run only once the reads are
in scope.
"""

import json
from collections.abc import Callable
from typing import Annotated, Any, Literal, Union

from pydantic import Field, model_validator

from geoqa.contracts.base import Contract
from geoqa.contracts.data import DataRef, DatasetSchema, QuerySpec
from geoqa.contracts.experiment import ExperimentResult
from geoqa.contracts.review import Purpose, QuestionRecord, ReviewRequest, Route
from geoqa.validation.agent import Check, Interpretation, OwnExperiment, Source, Uncheckable, Unavailable
from geoqa.validation.compare import Comparison
from geoqa.validation.criteria import (
    Criterion, Scalar, Slice, evaluate, experiment_reads, formula, is_arithmetic, measured, rows, selected, slices,
)
from geoqa.validation.graph import Node

# Routes a criterion that reads one cell as it stands takes, per purpose. Reading a recorded value
# measures the target of a present-day question, checks a condition of a prediction or retrodiction,
# and only feeds the inference where conditions are posited (validation.agent.ROUTES).
READ_ROUTE: dict[Purpose, Route] = {
    "contemporary_inference": "target", "other": "target",
    "prediction": "condition", "retrodiction": "condition",
    "projection": "inference", "retrojection": "inference",
}
# Experiment parameters a question can fix, named as the spatial methods of geoqa/experiment/methods/spatial.py name them.
PARAMETERS = {"radius_m": "the radius in metres", "k": "how many nearest features"}
SpecQueries = Callable[[dict[str, Any]], list[QuerySpec]]  # an experiment spec -> the queries it runs, raising ValueError


class Ask(Contract):
    """A part of the question an answer must address, split into smaller parts or answered by claims."""

    ask_id: str
    statement: str
    expected_unit: str | None = None  # the unit the question asks the value in, such as "percentage points per year"
    parts: list["Ask"] = []


class SourceField(Contract):
    dataset: str
    field: str


class MeasureUse(Contract):
    """Where the values of one measure the question names may be read from.

    Attributes:
        sources: The dataset fields that report the measure as the question means it.
        scope: Field -> the values rows may take, such as the years a fit must use. A field
            left out is not constrained.
        reason: Why these sources and this scope, from the question and the catalog.
    """

    measure_id: str
    statement: str
    sources: list[SourceField] = Field(min_length=1)
    scope: dict[str, list[Scalar]] = {}
    reason: str


class QuestionReading(Contract):
    """What any valid answer to the question must meet, written before any answer is seen."""

    question: QuestionRecord
    asks: list[Ask] = Field(min_length=1)
    measures: list[MeasureUse] = []
    parameters: dict[str, Scalar] = {}  # experiment parameters the question fixes, keys from `PARAMETERS`


class Leaf(Contract):
    """An atomic criterion. `experiments` names the experiments it runs itself, which its compute may read like steps."""

    node: Literal["criterion"]
    node_id: str
    statement: str
    criterion: Criterion
    experiments: dict[str, dict[str, Any]] = {}


class Group(Contract):
    """A part of a claim that holds when all, any or not its parts hold."""

    node: Literal["group"]
    node_id: str
    statement: str
    combine: Literal["all", "any", "not"]
    parts: list["ClaimTree"] = Field(min_length=1)

    @model_validator(mode="after")
    def _not_negates_one(self) -> "Group":
        if self.combine == "not" and len(self.parts) != 1:
            raise ValueError(f"group {self.node_id!r} negates {len(self.parts)} parts, expected 1")
        return self


ClaimTree = Annotated[Union[Leaf, Group], Field(discriminator="node")]
Group.model_rebuild()


class ClaimReading(Contract):
    """One claim of the answer, decomposed into atomic criteria over its cited steps."""

    claim_id: str
    answers: list[str] = []  # ids of the leaf asks the claim answers
    stated_unit: str | None = None  # the unit the claim states its value in
    tree: ClaimTree


class AnswerReading(Contract):
    claims: list[ClaimReading]


Problems = dict[str, list[str]]  # claim id, or "" for the reading as a whole -> what is wrong with it


def leaf_asks(asks: list[Ask]) -> list[Ask]:
    return [leaf for a in asks for leaf in ([a] if not a.parts else leaf_asks(a.parts))]


def _all_asks(asks: list[Ask]) -> list[Ask]:
    return [x for a in asks for x in (a, *_all_asks(a.parts))]


def _depth(node: Ask | Group | Leaf) -> int:
    parts = node.parts if isinstance(node, (Ask, Group)) else []
    return 1 + max((_depth(p) for p in parts), default=0)


def _tree_nodes(tree: ClaimTree) -> list[Leaf | Group]:
    return [tree, *(n for p in tree.parts for n in _tree_nodes(p))] if isinstance(tree, Group) else [tree]


def _fits(dtype: str, value: Scalar) -> bool:
    """Whether `value` can equal a value of a column of pandas dtype `dtype`, so a filter on it can match."""
    if dtype.startswith(("int", "uint", "float", "Int", "Float")):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if dtype.startswith(("bool", "boolean")):
        return isinstance(value, bool)
    return isinstance(value, str)


def _values(v: Scalar | list[Scalar]) -> list[Scalar]:
    return v if isinstance(v, list) else [v]


def question_problems(reading: QuestionReading, describe: Callable[[str], DatasetSchema], max_depth: int) -> Problems:
    """What keeps a question reading from being frozen: duplicate ids, unknown sources and scope that cannot match."""
    out: list[str] = []
    asks = _all_asks(reading.asks)
    for kind, ids in (("ask", [a.ask_id for a in asks]), ("measure", [m.measure_id for m in reading.measures])):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            out.append(f"duplicate {kind} ids {dup}")
    out += [f"ask {a.ask_id!r} nests {_depth(a)} levels deep, more than {max_depth}"
            for a in reading.asks if _depth(a) > max_depth]
    out += [f"parameter {k!r} is none of {sorted(PARAMETERS)}" for k in reading.parameters if k not in PARAMETERS]
    for m in reading.measures:
        for s in m.sources:
            try:
                schema = describe(s.dataset)
            except KeyError:
                out.append(f"measure {m.measure_id!r} names dataset {s.dataset!r}, which the catalog lacks")
                continue
            dtypes = {f.name: f.dtype for f in schema.fields}
            if s.field not in dtypes:
                out.append(f"measure {m.measure_id!r} names field {s.field!r}, which {s.dataset!r} lacks")
            for key, allowed in m.scope.items():
                if key not in dtypes:
                    out.append(f"measure {m.measure_id!r} scopes field {key!r}, which {s.dataset!r} lacks")
                elif bad := [v for v in allowed if not _fits(dtypes[key], v)]:
                    out.append(f"measure {m.measure_id!r} scopes {key!r} of dtype {dtypes[key]} with {bad}")
    return {"": out} if out else {}


def _columns(ref: DataRef, schema: DatasetSchema) -> dict[str, str]:
    """Field -> dtype of the rows a query step returned."""
    dtypes = {f.name: f.dtype for f in schema.fields}
    spec = ref.spec
    if spec.aggregate:
        return {f: dtypes[f] for f in spec.group_by} | {f: "int64" if fn == "count" else "float64"
                                                        for f, fn in spec.aggregate.items()}
    return {f: dtypes[f] for f in spec.fields} if spec.fields else dtypes


def _datasets(output: DataRef | ExperimentResult) -> set[str]:
    return {output.spec.dataset} if isinstance(output, DataRef) else {r.spec.dataset for r in output.data_refs}


def answer_problems(question: QuestionReading, reading: AnswerReading, request: ReviewRequest,
                    describe: Callable[[str], DatasetSchema], max_depth: int,
                    spec_queries: SpecQueries | None = None) -> Problems:
    """What keeps each claim reading from becoming checks, keyed by claim id, "" for the reading as a whole.

    A claim reading must answer only leaf asks, state a unit where an ask expects one, nest no
    deeper than `max_depth`, read rows only of fields its own cited query steps returned, with
    filter values of the field's dtype, and read estimates only of its cited experiments or of
    experiments of its own. An experiment of its own must be a spec `spec_queries` accepts and
    read only datasets the claim's steps read.
    """
    out: Problems = {}
    claims = {c.claim_id: c for c in request.answer.claims}
    read = [c.claim_id for c in reading.claims]
    extra = sorted(set(read) - set(claims))
    dup = sorted({i for i in read if read.count(i) > 1})
    if extra or dup:
        out[""] = [f"claim readings for claims the answer lacks: {extra}"] * bool(extra) + \
                  [f"claims read more than once: {dup}"] * bool(dup)
    for cid in claims.keys() - set(read):
        out[cid] = ["the reading has no entry for this claim"]
    leaves = {a.ask_id: a for a in leaf_asks(question.asks)}
    for c in reading.claims:
        if c.claim_id not in claims:
            continue
        p: list[str] = []
        unknown = sorted(set(c.answers) - set(leaves))
        if unknown:
            p.append(f"answers {unknown}, which are not leaf asks of the question reading")
        if any(leaves[a].expected_unit for a in c.answers if a in leaves) and not c.stated_unit:
            p.append("answers an ask that expects a unit but gives no stated_unit")
        if _depth(c.tree) > max_depth:
            p.append(f"the tree nests {_depth(c.tree)} levels deep, more than {max_depth}")
        ids = [n.node_id for n in _tree_nodes(c.tree)]
        if len(ids) != len(set(ids)):
            p.append(f"duplicate node ids {sorted({i for i in ids if ids.count(i) > 1})}")
        cited = set(claims[c.claim_id].evidence)
        reachable = {d for step in cited for d in _datasets(request.evidence[step])}
        for leaf in (n for n in _tree_nodes(c.tree) if isinstance(n, Leaf)):
            for name, spec in leaf.experiments.items():
                where = f"criterion {leaf.node_id!r} runs experiment {name!r}"
                if name in request.evidence:
                    p.append(f"{where}, named like a cited step")
                elif spec_queries is None:
                    p.append(f"{where}, but no Experiment Agent is available")
                else:
                    try:
                        datasets = {q.dataset for q in spec_queries(spec)}
                    except ValueError as e:  # pydantic's ValidationError is a ValueError
                        p.append(f"{where}, whose spec is invalid: {e}")
                        continue
                    if outside := sorted(datasets - reachable):
                        p.append(f"{where}, which reads {outside}, datasets none of the claim's steps read")
            for name in experiment_reads(leaf.criterion.compute):
                if name not in leaf.experiments and not isinstance(request.evidence.get(name) if name in cited else None,
                                                                   ExperimentResult):
                    p.append(f"criterion {leaf.node_id!r} reads estimates of {name!r}, "
                             "which is neither a cited experiment nor one of its own experiments")
            for s in slices(leaf.criterion.compute):
                where = f"criterion {leaf.node_id!r} reads step {s.input}"
                if s.input not in cited:
                    p.append(f"{where}, which the claim does not cite")
                    continue
                ref = request.evidence[s.input]
                if not isinstance(ref, DataRef):
                    p.append(f"{where}, an experiment, whose estimates `estimate` reads")
                    continue
                columns = _columns(ref, describe(ref.spec.dataset))
                for name in measured(s) + selected(s):
                    if name not in columns:
                        p.append(f"{where}, which returned no field {name!r} (it has {sorted(columns)})")
                for name, value in s.where.items():
                    if name in columns and (bad := [v for v in _values(value) if not _fits(columns[name], v)]):
                        p.append(f"{where} where {name!r} of dtype {columns[name]} is {bad}")
        if p:
            out[c.claim_id] = p
    return out


def _slice_key(s: Slice, column: str) -> str:
    return f"{s.input}|{column}|{sorted((k, str(v)) for k, v in s.where.items())}"


def _scope_values(s: Slice, column: str) -> Callable[[dict], list]:
    def compute(e: dict) -> list:
        hit = rows(e[s.input].frame, s.where, s.input)
        if column not in hit.columns:
            raise Unavailable(f"step {s.input} returned no field {column!r}")
        if hit.empty:
            raise Unavailable(f"step {s.input} has no rows where {s.where}")
        return sorted(hit[column].unique().tolist(), key=str)
    return compute


def _layers(spec: dict[str, Any]) -> list[tuple[str, dict]]:
    """The vector layers an experiment spec reads, as (field name, layer), such as its anchor and target."""
    return [(k, v) for k, v in spec.items() if isinstance(v, dict) and {"dataset", "label"} <= v.keys()]


def _layer_values(column: str) -> Callable[[dict], list]:
    def compute(e: dict) -> list:
        frame = e["rows"].frame
        if column not in frame.columns:
            raise Unavailable(f"the layer has no field {column!r}")
        if frame.empty:
            raise Unavailable("the layer's filters select no rows")
        return sorted(frame[column].unique().tolist(), key=str)
    return compute


def _unreadable(reason: str) -> Callable[[dict], None]:
    def compute(_e: dict) -> None:
        raise Uncheckable(reason)
    return compute


def _info_checks(cid: str, claim: ClaimReading, question: QuestionReading, request: ReviewRequest) -> list[Check]:
    """The unit of the claim, and the source and scope of every value its criteria read."""
    asks = {a.ask_id: a for a in leaf_asks(question.asks)}
    checks = [
        Check(cid, "information", None, "reasoning",
              f"The claim states its value in {claim.stated_unit!r}, where the question asks for {asks[a].expected_unit!r}.",
              {}, None, check_id=f"{cid}:unit:{a}",
              comparison=Comparison("same", claim.stated_unit, lambda e, u=asks[a].expected_unit: u,
                                    formula=f"expected_unit({a})"))
        for a in claim.answers if asks[a].expected_unit
    ]
    # Fields a scope constrains, such as country and year, identify rows rather than report a measure.
    allowed = sorted({f"{s.dataset}.{f}" for m in question.measures for s in m.sources for f in (s.field, *m.scope)})
    seen: set[str] = set()

    def users(dataset: str, value_field: str) -> list[MeasureUse]:
        return [m for m in question.measures if any(x.dataset == dataset and x.field == value_field for x in m.sources)]

    def scoped(measures: list[MeasureUse]) -> list[tuple[str, list]]:
        # A field is in scope when every measure read from this source constrains it, and then to the union of their values.
        return [(column, sorted({v for m in measures for v in m.scope[column]}, key=str))
                for column in (sorted(set.intersection(*(set(m.scope) for m in measures))) if measures else [])]

    reads = [s for leaf in _tree_nodes(claim.tree) if isinstance(leaf, Leaf) for s in slices(leaf.criterion.compute)]
    for s in reads:
        dataset = request.evidence[s.input].spec.dataset
        for value_field in measured(s):
            if (key := f"{s.input}|{value_field}") not in seen:
                seen.add(key)
                checks.append(Check(
                    cid, "information", None, "data",
                    f"Step {s.input} reads {dataset}.{value_field}, which reports no measure the question asks about.",
                    {s.input: s.input}, None, check_id=f"{cid}:source:{len(seen)}",
                    comparison=Comparison("subset", allowed, lambda e, i=s.input, f=value_field: [f"{e[i].ref.spec.dataset}.{f}"],
                                          formula=f"source({s.input}.{value_field})")))
            for column, values in scoped(users(dataset, value_field)):
                if (key := _slice_key(s, column)) not in seen:
                    seen.add(key)
                    checks.append(Check(
                        cid, "information", None, "coverage",
                        f"Step {s.input} reads {value_field} for {column} values outside those the question allows ({values}).",
                        {s.input: s.input}, None, check_id=f"{cid}:scope:{len(seen)}",
                        comparison=Comparison("subset", values, _scope_values(s, column),
                                              formula=f"scope({key})")))
    leaves = [leaf for leaf in _tree_nodes(claim.tree) if isinstance(leaf, Leaf)]
    specs = {(name, json_key(spec)): spec for leaf in leaves for name in experiment_reads(leaf.criterion.compute)
             for spec in [leaf.experiments.get(name) or request.evidence[name].spec]}
    for (name, _), spec in specs.items():
        for role, layer in _layers(spec):
            source = f"{layer['dataset']}.{layer['label']}"
            if (key := f"{json_key(spec)}|{role}") in seen:
                continue
            seen.add(key)
            checks.append(Check(
                cid, "information", None, "data",
                f"The {role} of experiment {name} is {source}, which reports no measure the question asks about.",
                {}, None, check_id=f"{cid}:source:{len(seen)}",
                comparison=Comparison("subset", allowed, lambda e, x=source: [x], formula=f"layer({key})")))
            rows_query = QuerySpec(dataset=layer["dataset"], filters=layer.get("filters", []))
            for column, values in scoped(users(layer["dataset"], layer["label"])):
                seen.add(f"{key}|{column}")
                checks.append(Check(
                    cid, "information", None, "coverage",
                    f"The {role} of experiment {name} selects {column} values outside those the question allows ({values}).",
                    {"rows": rows_query}, None, check_id=f"{cid}:scope:{len(seen)}",
                    comparison=Comparison("subset", values, _layer_values(column), formula=f"layer_scope({key}|{column})")))
        for parameter in sorted(question.parameters.keys() & spec.keys()):
            if (key := f"{json_key(spec)}|{parameter}") not in seen:
                seen.add(key)
                checks.append(Check(
                    cid, "information", None, "coverage",
                    f"Experiment {name} sets {parameter} to {spec[parameter]}, where the question fixes "
                    f"{question.parameters[parameter]}.", {}, None, check_id=f"{cid}:parameter:{len(seen)}",
                    comparison=Comparison("stated", question.parameters[parameter],
                                          lambda e, v=spec[parameter]: v, formula=f"parameter({key})")))
    return checks


def json_key(spec: dict[str, Any]) -> str:
    """A spec's canonical JSON, which identifies it among the reads of a claim."""
    return json.dumps(spec, sort_keys=True, default=str)


def _tree(cid: str, tree: ClaimTree, purpose: Purpose, checks: list[Check], nodes: list[Node]) -> str:
    """Adds the checks and nodes of a claim tree and returns the id of its root."""
    node_id = f"{cid}/{tree.node_id}"
    if isinstance(tree, Group):
        parts = tuple(_tree(cid, p, purpose, checks, nodes) for p in tree.parts)
        nodes.append(Node(node_id, "obligation", tree.statement, parts, combine=tree.combine, level="knowledge"))
        return node_id
    c = tree.criterion
    derived = is_arithmetic(c.compute)
    names = sorted({s.input for s in slices(c.compute)} | set(experiment_reads(c.compute)))
    inputs: dict[str, Source] = {i: OwnExperiment(spec=tree.experiments[i]) if i in tree.experiments else i
                                 for i in names}
    checks.append(Check(
        cid, "knowledge", "inference" if derived else READ_ROUTE[purpose], "reasoning" if derived else "data",
        f"{tree.statement}: the stated value does not match the one recomputed from the cited steps.",
        inputs, None, check_id=node_id,
        comparison=Comparison(c.op, c.stated, lambda e, x=c.compute: evaluate(x, e), formula=formula(c.compute))))
    return node_id


def assemble(question: QuestionReading, reading: AnswerReading, problems: Problems,
             request: ReviewRequest) -> Interpretation:
    """Turns the frozen question reading and an answer reading into the checks and nodes the validator evaluates.

    Every leaf ask becomes an answer-level coverage check. A claim becomes the AND of an
    information obligation, on the unit, sources and scope of what it reads, and a knowledge
    obligation, its criteria tree, which requires the information obligation, so a value read
    from the wrong measure fails the claim at the information level and its recomputation is
    blocked. A claim whose reading has problems is UNKNOWN, with the problems as the reason.
    """
    checks: list[Check] = []
    nodes: list[Node] = []
    claim_ids = [c.claim_id for c in request.answer.claims]
    usable = {c.claim_id: c for c in reading.claims if c.claim_id in claim_ids and c.claim_id not in problems}
    leaves = {a.ask_id for a in leaf_asks(question.asks)}
    answered = sorted({a for c in reading.claims for a in c.answers if a in leaves})
    unread = [cid for cid in claim_ids if cid not in usable]

    def asked(ask_id: str) -> Callable[[dict], list[str]]:
        def compute(_e: dict) -> list[str]:
            if ask_id not in answered and unread:
                raise Uncheckable(f"claims {unread} could not be read, and one of them may answer this part")
            return [ask_id]
        return compute

    def ask(a: Ask) -> str:
        if not a.parts:
            checks.append(Check(None, "information", None, "coverage", f"No claim answers: {a.statement}", {}, None,
                                check_id=f"ask:{a.ask_id}",
                                comparison=Comparison("subset", answered, asked(a.ask_id),
                                                      formula=f"answered({a.ask_id})")))
            return f"ask:{a.ask_id}"
        nodes.append(Node(f"asks:{a.ask_id}", "obligation", a.statement, tuple(ask(p) for p in a.parts),
                          level="information"))
        return f"asks:{a.ask_id}"

    for a in question.asks:
        ask(a)
    statements = dict(zip(claim_ids, (c.statement for c in request.answer.claims)))
    for cid in claim_ids:
        if cid not in usable:
            reason = "; ".join(problems.get(cid, ["the reading gives no tree for this claim"]))
            checks.append(Check(cid, "knowledge", "inference", "other", "The reading of this claim is incomplete.",
                                {}, None, check_id=f"{cid}:unread",
                                comparison=Comparison("same", True, _unreadable(reason), formula="unread")))
            nodes.append(Node(cid, "claim", statements[cid], (f"{cid}:unread",), claim_id=cid))
            continue
        claim = usable[cid]
        info = _info_checks(cid, claim, question, request)
        checks += info
        parts = []
        if info:
            nodes.append(Node(f"{cid}:measure", "obligation", "the claim reads the measure, scope and unit the question asks for",
                              tuple(k.check_id for k in info), level="information"))
            parts.append(f"{cid}:measure")
        root = _tree(cid, claim.tree, question.question.purpose, checks, nodes)
        nodes.append(Node(f"{cid}:value", "obligation", "the claim's values follow from its cited steps", (root,),
                          requires=(f"{cid}:measure",) if info else (), level="knowledge"))
        nodes.append(Node(cid, "claim", statements[cid], (*parts, f"{cid}:value"), claim_id=cid))
    return Interpretation(question.question, checks, nodes)
