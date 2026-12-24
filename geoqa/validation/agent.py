"""Validate Agent that judges each claim through a validation graph of checks run on evidence it obtains itself."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from geoqa.contracts.base import Contract
from geoqa.contracts.data import DataAgent, DataRef, QueryResult, QuerySpec
from geoqa.contracts.experiment import ExperimentAgent, ExperimentResult
from geoqa.contracts.review import (
    ClaimVerdict, EvidenceRequest, EvidenceService, GraphNode, Issue, Level, Predicate, Purpose, QuestionRecord,
    ResponseStatus, ReviewRequest, Route, ValidationReport, Verdict,
)
from geoqa.validation.compare import TOLERANCE, Comparison, holds, show
from geoqa.validation.graph import Node, Role, as_verdict, evaluate, kleene_and

Evidence = QueryResult | ExperimentResult
ROOT = "answer"

# Knowledge-level routes that can be checked when the answer is reviewed, per purpose
# (Scheider and Verstegen 2024, section 4). A future target can only be measured once it
# has happened, a past one cannot be rerun, and a posited condition was never observed.
ROUTES: dict[Purpose, frozenset[Route]] = {
    "contemporary_inference": frozenset({"target", "condition", "inference"}),
    "prediction": frozenset({"condition", "inference"}),
    "retrodiction": frozenset({"condition", "inference"}),
    "projection": frozenset({"inference"}),
    "retrojection": frozenset({"inference"}),
    # No experiment frame means no unobservable target and no posited condition, so no route is ruled out.
    "other": frozenset({"target", "condition", "inference"}),
}


class OwnExperiment(Contract):
    """An experiment the validator runs itself, as the spec the Experiment Agent accepts."""

    spec: dict[str, Any]


Source = str | QuerySpec | OwnExperiment  # a cited step id, or a query or experiment of the validator's own


@dataclass(frozen=True)
class Check:
    """One atomic test that a claim, or the answer as a whole, implies about the data.

    Attributes:
        claim_id: Claim under test, or None for an obligation of the answer as a whole.
        level: Validity level the test belongs to.
        route: Knowledge-level route, None for data and information checks.
        category: Issue category reported when the test fails.
        detail: Issue text reported when the test is FALSE.
        inputs: Name -> a cited step id, whose output the validator replays, or a
            `QuerySpec` or `OwnExperiment` the validator runs itself.
        test: Maps the obtained evidence, keyed like `inputs`, to whether the claim holds.
            None when `comparison` is the test.
        check_id: Id that graph nodes use to name the check, `k<n>` by position when None.
        observe: Maps the obtained evidence to a short account of what it showed, such as
            the recomputed value, which the report shows beside the verdict.
        role: `diagnostic` checks are reported without counting, and `deferred` checks
            wait for a target that cannot be observed at review. A deferred check may
            take a route the purpose leaves unavailable, since it records what to check later.
        comparison: The test as a comparison of a stated value with a computed one, which the
            report shows as the node's `predicate`. Exactly one of `test` and `comparison` is given.
    """

    claim_id: str | None
    level: Level
    route: Route | None
    category: Literal["data", "reasoning", "coverage", "other"]
    detail: str
    inputs: dict[str, Source]
    test: Callable[[dict[str, Evidence]], bool] | None
    check_id: str | None = None
    role: Role = "required"
    observe: Callable[[dict[str, Evidence]], str] | None = None
    comparison: Comparison | None = None

    def __post_init__(self):
        if (self.test is None) == (self.comparison is None):
            raise ValueError("a check needs exactly one of `test` and `comparison`")


@dataclass(frozen=True)
class Interpretation:
    """The question as an experiment, the checks it and the claims imply, and how they combine.

    Without `nodes`, every claim is the AND of its checks and the answer is the AND of
    its claims and of the checks on the answer as a whole. With `nodes`, those nodes
    define the structure. A claim that no node stands for still gets the AND of its
    checks, and nodes and checks that nothing contains join the answer directly.
    """

    question: QuestionRecord
    checks: list[Check]
    nodes: list[Node] = field(default_factory=list)


Interpreter = Callable[[ReviewRequest], Interpretation]


class Unavailable(Exception):
    """Evidence a check needs cannot be obtained or does not hold what the check reads, with the reason as message."""


class Uncheckable(Exception):
    """A check's test has no value on the evidence, such as a formula that divides by zero, with the reason as message.

    The fault lies with the reading rather than the answer, so the check is UNKNOWN without a level.
    """


def combine(verdicts: list[Verdict]) -> Verdict:
    """Joins verdicts with three-valued AND: any FALSE is FALSE, else any UNKNOWN is UNKNOWN, else TRUE."""
    return kleene_and(list(verdicts))


def _key(source: Source) -> str:
    """Hashable identity of a check input, since a query or experiment holds lists."""
    return source if isinstance(source, str) else source.model_dump_json()


class Validator:
    """`geoqa.contracts.review.ValidateAgent` that passes an answer only when its validation graph is TRUE.

    An interpreter reads the question as an experiment with a purpose and turns the
    request into checks at the data, information and knowledge levels, and optionally
    into obligation and claim nodes that combine them. The validator evaluates the graph
    from the answer down. It replays cited steps and runs its own queries through the
    Data Agent only for checks the graph reaches, so no check reads data the Answering
    Agent merely reported. Exceptions other than `KeyError` and `ValueError` from the
    Data Agent are infrastructure failures and propagate. A cited experiment is rerun from
    its recorded spec, so its result is evidence only when an Experiment Agent reproduces it.

    When its own query fails, the validator asks the evidence service before giving up,
    within the same review, and runs the check on what comes back. A check whose inputs
    still cannot all be obtained is UNKNOWN and leaves an evidence request in the report.

    A check's verdict depends only on what it tests and on its inputs, which `key` names.
    A check whose key matches a TRUE or FALSE check of the previous review keeps that
    verdict without obtaining evidence again, so a revision re-checks only what it changed.
    """

    def __init__(self, data: DataAgent, interpret: Interpreter, evidence: EvidenceService | None = None,
                 request_budget: int = 8, experiments: ExperimentAgent | None = None):
        """Args:
            data: Replays cited `DataRef`s and runs the validator's own queries.
            interpret: Derives the question reading, the checks and their graph.
            evidence: Settles the validator's failed queries, None to report them as open requests.
            request_budget: Most requests sent to `evidence` in one review, which bounds its cost.
            experiments: Reruns cited experiments, None to leave every check on an experiment UNKNOWN.
        """
        self._data = data
        self._interpret = interpret
        self._evidence = evidence
        self._budget = request_budget
        self._experiments = experiments

    def review(self, request: ReviewRequest) -> ValidationReport:
        """Evaluates the validation graph and reports every root cause of a shortfall.

        Raises:
            ValueError: A check names a claim the answer lacks, takes a route the
                question's purpose leaves unavailable, or the graph is malformed.
        """
        reading = self._interpret(request)
        checks = {c.check_id or f"k{i + 1}": c for i, c in enumerate(reading.checks)}
        claim_ids = [c.claim_id for c in request.answer.claims]
        self._validate(reading, checks, set(claim_ids))
        nodes = _structure(reading.nodes, checks, claim_ids)
        roles = {i: c.role for i, c in checks.items()} | {i: n.role for i, n in nodes.items()}

        results: dict[str, Evidence | Unavailable] = {}  # each distinct input is obtained once
        asked: dict[str, ResponseStatus] = {}  # input -> the evidence service's reply, so no input is asked twice
        observed: dict[str, str] = {}
        computed: dict[str, str] = {}  # check id -> the value its comparison computed, as shown
        evidence: dict[str | None, dict[str, DataRef]] = {c: {} for c in [*claim_ids, None]}
        issues: list[Issue] = []
        requests: list[EvidenceRequest] = []
        statements = {c.claim_id: c.statement for c in request.answer.claims}
        keys = {i: _check_key(i, c, statements.get(c.claim_id), request) for i, c in checks.items()}
        earlier = _verdicts(request.history[-1]) if request.history else {}
        reused: set[str] = set()

        def fail(check: Check) -> Verdict:
            if check.role != "diagnostic":  # an issue is a reason the answer falls short
                issues.append(Issue(claim_id=check.claim_id, category=check.category, detail=check.detail,
                                    level=check.level, route=check.route))
            return "FALSE"

        sent = 0  # requests sent to the evidence service in this review

        def ask(check_id: str, check: Check, missing: dict[str, str]) -> ResponseStatus | None:
            """Sends the check's failed queries to the evidence service, stores what comes back, and
            returns how far the replies to its failed queries go, None when none was asked."""
            nonlocal sent
            failed = {n: q for n, q in check.inputs.items() if n in missing and isinstance(q, QuerySpec)}
            fresh = {n: q for n, q in failed.items() if _key(q) not in asked}
            if fresh and self._evidence is not None and sent < self._budget:
                sent += 1
                reply = self._evidence.resolve(EvidenceRequest(
                    claim_id=check.claim_id, gap="; ".join(f"{n}: {missing[n]}" for n in fresh),
                    queries=list(fresh.values()), node_id=check_id))
                for q, r in zip(fresh.values(), reply.results, strict=True):
                    asked[_key(q)] = "complete" if r is not None else "unavailable"
                    if r is not None:
                        results[_key(q)] = r
            answered = [asked[_key(q)] for q in failed.values() if _key(q) in asked]
            if not answered:
                return None
            found = answered.count("complete")
            return "complete" if found == len(failed) else "unavailable" if found == 0 else "partial"

        def leaf(check_id: str) -> Verdict:
            check = checks[check_id]
            if keys[check_id] in earlier:
                verdict, seen, value = earlier[keys[check_id]]
                reused.add(check_id)
                if seen is not None:
                    observed[check_id] = seen
                if value is not None:
                    computed[check_id] = value
                return "TRUE" if verdict == "TRUE" else fail(check)

            def gather():
                for name, src in check.inputs.items():
                    if _key(src) not in results:
                        results[_key(src)] = self._obtain(src, request)
                got = {name: results[_key(src)] for name, src in check.inputs.items()}
                return got, {name: str(e) for name, e in got.items() if isinstance(e, Unavailable)}

            def unknown(gap: str, queries: list[QuerySpec], status: ResponseStatus | None) -> Verdict:
                # Evidence that cannot be read is a failure at the data level, whatever the check was for.
                issue = Issue(claim_id=check.claim_id, category="data", level="data",
                              detail=f"{gap}, so the claim cannot be checked")
                request_ = EvidenceRequest(claim_id=check.claim_id, gap=gap, queries=queries, node_id=check_id,
                                           status=status)
                # Checks that share a missing input report it once.
                issues.extend([issue] if issue not in issues else [])
                requests.extend([request_] if all(r.gap != gap or r.claim_id != check.claim_id for r in requests) else [])
                return "UNKNOWN"

            obtained, missing = gather()
            status = ask(check_id, check, missing) if missing else None
            if status is not None and status != "unavailable":
                obtained, missing = gather()
            evidence[check.claim_id] |= {e.ref.ref_id: e.ref for e in obtained.values() if isinstance(e, QueryResult)}
            if missing:
                gap = "; ".join(f"{name}: {reason}" for name, reason in missing.items())
                queries = [q for name, q in check.inputs.items() if name in missing and isinstance(q, QuerySpec)]
                return unknown(gap, queries, status)
            if check.observe is not None:
                observed[check_id] = check.observe(obtained)
            if check.comparison is None:
                return "TRUE" if check.test(obtained) else fail(check)
            try:
                value = check.comparison.compute(obtained)
            except Unavailable as e:
                # The inputs replayed but lack what the comparison reads, such as a year no cited step returned.
                return unknown(str(e), [], None)
            except Uncheckable as e:
                issues.append(Issue(claim_id=check.claim_id, category="other", detail=f"{check.detail} Not checked: {e}"))
                return "UNKNOWN"
            computed[check_id] = show(value)
            observed.setdefault(check_id, computed[check_id])
            return "TRUE" if holds(check.comparison.op, check.comparison.stated, value) else fail(check)

        status = evaluate(ROOT, nodes, leaf, roles)

        verdicts = []
        for cid in claim_ids:
            node_id = _claim_node(nodes, cid)
            verdicts.append(ClaimVerdict(claim_id=cid, verdict=as_verdict(status[node_id]),
                                         evidence=list(evidence[cid].values())))
            if not nodes[node_id].children and not nodes[node_id].requires:
                issues.append(Issue(claim_id=cid, category="data", level="knowledge",
                                    detail="no check ties this claim to evidence"))
        graph = _report_graph(nodes, checks, status, observed, computed, keys, reused)
        return ValidationReport(passed=status[ROOT] == "TRUE", issues=issues, question=reading.question,
                                verdicts=verdicts, requests=requests, graph=graph)

    @staticmethod
    def _validate(reading: Interpretation, checks: dict[str, Check], claim_ids: set[str]) -> None:
        unknown_claims = {c.claim_id for c in checks.values()} - claim_ids - {None}
        if unknown_claims:
            raise ValueError(f"checks name claims the answer does not have: {sorted(unknown_claims)}")
        for c in checks.values():
            if (c.route is None) != (c.level != "knowledge"):
                raise ValueError(f"a {c.level}-level check cannot take route {c.route!r}")
            if c.route is not None and c.role != "deferred" and c.route not in ROUTES[reading.question.purpose]:
                raise ValueError(f"route {c.route!r} is unavailable for {reading.question.purpose}")

    def _obtain(self, source: Source, request: ReviewRequest) -> Evidence | Unavailable:
        try:
            return self._one(source, request)
        except Unavailable as e:
            return e

    def _one(self, source: Source, request: ReviewRequest) -> Evidence:
        if isinstance(source, QuerySpec):
            return self._call(self._data.query, source, f"the query on {source.dataset!r} is rejected")
        if isinstance(source, OwnExperiment):
            if self._experiments is None:
                raise Unavailable("the check runs an experiment, and no Experiment Agent is given")
            return self._call(self._experiments.run, source.spec, f"the experiment {source.spec.get('method')!r} is rejected")
        if source not in request.evidence:
            raise Unavailable(f"step {source} is not cited by the answer")
        output = request.evidence[source]
        if isinstance(output, ExperimentResult):
            if self._experiments is None:
                raise Unavailable(f"step {source} is an experiment, and no Experiment Agent is given to rerun it")
            return self._call(self._experiments.run, output.spec, f"step {source} cannot be rerun")
        return self._call(self._data.fetch, output, f"step {source} cannot be replayed")

    @staticmethod
    def _call(fn: Callable, arg, failure: str) -> Evidence:
        try:
            return fn(arg)
        except (KeyError, ValueError) as e:
            # The agent rejects the request itself, so the evidence does not exist as cited.
            raise Unavailable(f"{failure} ({type(e).__name__}: {e})") from e


def _claim_node(nodes: dict[str, Node], claim_id: str) -> str:
    return next(i for i, n in nodes.items() if n.kind == "claim" and n.claim_id == claim_id)


def _structure(given: list[Node], checks: dict[str, Check], claim_ids: list[str]) -> dict[str, Node]:
    """Completes the interpreter's nodes into a graph rooted at `ROOT`.

    Raises:
        ValueError: Ids collide, a node names an unknown id, or two nodes stand for one claim.
    """
    nodes = {n.node_id: n for n in given}
    if len(nodes) != len(given) or set(nodes) & set(checks) or ROOT in nodes:
        raise ValueError("node and check ids must be unique and differ from 'answer'")
    named = {c for n in given for c in (*n.children, *n.requires)}
    unknown = named - set(nodes) - set(checks)
    if unknown:
        raise ValueError(f"nodes name unknown ids: {sorted(unknown)}")
    claimed = [n.claim_id for n in given if n.kind == "claim"]
    if len(claimed) != len(set(claimed)):
        raise ValueError("two nodes stand for the same claim")
    for cid in claim_ids:
        if cid not in claimed:
            own = tuple(i for i, c in checks.items() if c.claim_id == cid and i not in named)
            nodes[f"claim:{cid}"] = Node(f"claim:{cid}", "claim", cid, own, claim_id=cid)
    contained = {c for n in nodes.values() for c in n.children}
    required = {r for n in nodes.values() for r in n.requires}
    # A node named only as a requirement is a precondition of what requires it, not an
    # obligation of the answer, so it counts only through the nodes that require it.
    top = [i for i in nodes if i not in contained and i not in required]
    top += [i for i, c in checks.items() if i not in contained and i not in named and c.claim_id is None]
    nodes[ROOT] = Node(ROOT, "obligation", "the answer is valid for the question", tuple(top))
    return nodes


def _source(src: Source) -> str:
    if isinstance(src, OwnExperiment):
        return f"experiment {src.spec.get('method')}"
    return f"step {src}" if isinstance(src, str) else src.dataset


def _check_key(check_id: str, check: Check, statement: str | None, request: ReviewRequest) -> str:
    """Digest of everything a check's verdict depends on: what it tests, the claim it tests, and its inputs.

    A cited step enters by its recorded output, since a `DataRef` reproduces its data exactly.
    A comparison enters by its rule, its stated value and its formula.
    shortcut: a test function, or a compute function without a formula, cannot be hashed, so two readings that
    give one check id and one `detail` different such functions share a key; give them a formula if that matters.
    """
    def source(src: Source) -> str:
        if not isinstance(src, str):
            return src.model_dump_json()
        output = request.evidence.get(src)
        return output.model_dump_json() if output is not None else f"uncited step {src}"

    c = check.comparison
    compared = (c.op, show(c.stated), c.formula) if c else None
    parts = [check_id, check.detail, check.level, check.route, check.role, statement, compared,
             {name: source(src) for name, src in sorted(check.inputs.items())}]
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _verdicts(report: ValidationReport) -> dict[str, tuple[Verdict, str | None, str | None]]:
    """Key -> verdict, observation and computed value of every check that ran to TRUE or FALSE in `report`."""
    return {n.key: (n.status, n.observed, n.predicate.computed if n.predicate else None) for n in report.graph
            if n.kind == "check" and n.key is not None and n.status in ("TRUE", "FALSE")}


def _predicate(check: Check, computed: str | None) -> Predicate | None:
    c = check.comparison
    return Predicate(op=c.op, stated=show(c.stated), computed=computed, tolerance=TOLERANCE[c.op]) if c else None


def _report_graph(nodes: dict[str, Node], checks: dict[str, Check], status: dict, observed: dict[str, str],
                  computed: dict[str, str], keys: dict[str, str], reused: set[str]) -> list[GraphNode]:
    """Every node and check as the report shows it, root first. Unreached ids are BLOCKED or DEFERRED."""
    def unreached(role: str) -> str:
        return "DEFERRED" if role == "deferred" else "BLOCKED"

    out = []
    for i, n in sorted(nodes.items(), key=lambda kv: kv[0] != ROOT):
        out.append(GraphNode(
            node_id=i, kind="answer" if i == ROOT else n.kind, statement=n.statement,
            status=status.get(i, unreached(n.role)), level=n.level, route=n.route, claim_id=n.claim_id,
            combine=n.combine, children=list(n.children), requires=list(n.requires), role=n.role,
        ))
    for i, c in checks.items():
        out.append(GraphNode(
            node_id=i, kind="check", statement=c.detail, status=status.get(i, unreached(c.role)),
            level=c.level, route=c.route, claim_id=c.claim_id, role=c.role,
            inputs=list(dict.fromkeys(_source(s) for s in c.inputs.values())), observed=observed.get(i),
            key=keys[i], reused=i in reused, predicate=_predicate(c, computed.get(i)),
        ))
    return out
