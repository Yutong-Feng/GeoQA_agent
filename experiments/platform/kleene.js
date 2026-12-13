// Three-valued evaluation of a reported validation graph, the same rules as geoqa/validation/graph.py:evaluate.
// `leaf(id)` gives a check's verdict; ids the evaluation never reaches are BLOCKED, or DEFERRED for deferred ones,
// as geoqa/validation/agent.py:_report_graph reports them.
function kleeneEvaluate(graph, leaf) {
  const by = Object.fromEntries(graph.map(n => [n.node_id, n])), status = {}, active = new Set();
  const asVerdict = s => s === "BLOCKED" ? "UNKNOWN" : s;
  const and = vs => !vs.length ? "UNKNOWN" : vs.includes("FALSE") ? "FALSE" : vs.includes("UNKNOWN") ? "UNKNOWN" : "TRUE";
  const or = vs => !vs.length ? "UNKNOWN" : vs.includes("TRUE") ? "TRUE" : vs.includes("UNKNOWN") ? "UNKNOWN" : "FALSE";
  const NOT = {TRUE: "FALSE", FALSE: "TRUE", UNKNOWN: "UNKNOWN"};
  const visit = i => {
    if (i in status) return status[i];
    if (active.has(i)) throw new Error(`the validation graph has a cycle through ${i}`);
    const n = by[i];
    if (n.role === "deferred") return (status[i] = "DEFERRED");
    active.add(i);
    if (n.kind === "check") status[i] = leaf(i);
    else if ((n.requires || []).some(r => visit(r) !== "TRUE")) status[i] = "BLOCKED";  // stops at the first unmet requirement, as any() does
    else {
      const counted = n.children.filter(c => by[c].role === "required").map(c => asVerdict(visit(c)));
      n.children.filter(c => by[c].role !== "required").forEach(visit);  // reported, not counted
      if (n.combine === "not") {
        if (counted.length !== 1) throw new Error(`node ${i} negates ${counted.length} children, expected 1`);
        status[i] = NOT[counted[0]];
      } else status[i] = (n.combine === "any" ? or : and)(counted);
    }
    active.delete(i);
    return status[i];
  };
  visit("answer");
  return Object.fromEntries(graph.map(n => [n.node_id, status[n.node_id] ?? (n.role === "deferred" ? "DEFERRED" : "BLOCKED")]));
}

// A check's verdict under a what-if: the override if one is set, else its reported verdict; a check the review never reached has no evidence.
function whatIfLeaf(graph, overrides) {
  const reported = Object.fromEntries(graph.map(n => [n.node_id, n.status]));
  return id => overrides[id] ?? (["TRUE", "FALSE", "UNKNOWN"].includes(reported[id]) ? reported[id] : "UNKNOWN");
}

if (typeof module !== "undefined") module.exports = {kleeneEvaluate, whatIfLeaf};
