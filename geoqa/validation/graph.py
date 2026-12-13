"""Validation graph: how the verdicts of atomic checks combine into verdicts on claims, obligations and the answer.

A node is an obligation the question imposes, a claim the answer makes, or an atomic
check. Inner nodes join their children with three-valued AND (`all`, which also reads
as for-all over a set of children), OR (`any`, there-exists) or NOT. A node may require
other nodes. When a requirement is not TRUE the node is BLOCKED and its own children are
never evaluated, so the report names the root cause and no evidence is fetched for
conclusions that cannot stand anyway.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from geoqa.contracts.review import Level, NodeStatus, Route, Verdict

Combine = Literal["all", "any", "not"]
Role = Literal["required", "diagnostic", "deferred"]


@dataclass(frozen=True)
class Node:
    """An inner node of the validation graph.

    Attributes:
        node_id: Unique among nodes and check ids.
        kind: `obligation` for what the question requires, `claim` for what the answer states.
        statement: The obligation or claim in words.
        children: Ids of nodes or checks this node is made of.
        combine: How the children's verdicts join.
        requires: Ids of nodes that must be TRUE before this node is evaluated.
        role: `diagnostic` nodes are reported but do not count for their parent, and
            `deferred` nodes cannot be observed at review, such as a predicted target.
        level: Validity level, when the node sits in one.
        route: Knowledge route, only for knowledge-level nodes.
        claim_id: The answer's claim, for claim nodes.
    """

    node_id: str
    kind: Literal["obligation", "claim"]
    statement: str
    children: tuple[str, ...]
    combine: Combine = "all"
    requires: tuple[str, ...] = ()
    role: Role = "required"
    level: Level | None = None
    route: Route | None = None
    claim_id: str | None = None


def kleene_and(verdicts: list[Verdict]) -> Verdict:
    """Any FALSE is FALSE, else any UNKNOWN is UNKNOWN, else TRUE. Nothing to join is UNKNOWN."""
    if not verdicts:
        return "UNKNOWN"
    if "FALSE" in verdicts:
        return "FALSE"
    return "UNKNOWN" if "UNKNOWN" in verdicts else "TRUE"


def kleene_or(verdicts: list[Verdict]) -> Verdict:
    """Any TRUE is TRUE, else any UNKNOWN is UNKNOWN, else FALSE. Nothing to join is UNKNOWN."""
    if not verdicts:
        return "UNKNOWN"
    if "TRUE" in verdicts:
        return "TRUE"
    return "UNKNOWN" if "UNKNOWN" in verdicts else "FALSE"


_NOT: dict[Verdict, Verdict] = {"TRUE": "FALSE", "FALSE": "TRUE", "UNKNOWN": "UNKNOWN"}


def as_verdict(status: NodeStatus) -> Verdict:
    """A BLOCKED node counts as UNKNOWN for its parent, since nothing beneath it was settled."""
    return "UNKNOWN" if status == "BLOCKED" else status  # DEFERRED never reaches a parent


def evaluate(root: str, nodes: dict[str, Node], leaf: Callable[[str], Verdict],
             roles: dict[str, Role]) -> dict[str, NodeStatus]:
    """Evaluates the graph below `root`, calling `leaf` once per check that is reached.

    Args:
        root: Id of the node whose verdict decides the review.
        nodes: Inner nodes by id. Any other id a node names is a check.
        leaf: Runs one check and returns its verdict.
        roles: Role of every node and check id.

    Returns:
        Status of every id reached. Deferred ids are DEFERRED without being evaluated,
        and ids below a BLOCKED node are absent unless reached another way.

    Raises:
        ValueError: The graph has a cycle.
    """
    status: dict[str, NodeStatus] = {}
    active: set[str] = set()

    def visit(i: str) -> NodeStatus:
        if i in status:
            return status[i]
        if i in active:
            raise ValueError(f"the validation graph has a cycle through {i!r}")
        if roles.get(i) == "deferred":
            status[i] = "DEFERRED"
            return "DEFERRED"
        active.add(i)
        node = nodes.get(i)
        if node is None:
            status[i] = leaf(i)
        elif any(visit(r) != "TRUE" for r in node.requires):
            status[i] = "BLOCKED"
        else:
            counted = [as_verdict(visit(c)) for c in node.children if roles.get(c) == "required"]
            for c in node.children:  # diagnostic and deferred children are reported, not counted
                if roles.get(c) in ("diagnostic", "deferred"):
                    visit(c)
            if node.combine == "not":
                if len(counted) != 1:
                    raise ValueError(f"node {i!r} negates {len(counted)} children, expected 1")
                status[i] = _NOT[counted[0]]
            else:
                status[i] = (kleene_and if node.combine == "all" else kleene_or)(counted)
        active.discard(i)
        return status[i]

    visit(root)
    return status
