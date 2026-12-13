// Self-test: with no overrides, kleene.js gives every node the status the Python review reported.
// Run: node check_kleene.js ../cases/catalog_results.json ../../data/old_eval.json
const fs = require("fs");
const {kleeneEvaluate, whatIfLeaf} = require("./kleene.js");

const graphs = process.argv.slice(2).flatMap(path => {
  const d = JSON.parse(fs.readFileSync(path, "utf8"));
  return (d.cases || d.answers).filter(x => x.report).map(x => [x.case_id || x.id, x.report.graph]);
});
let nodes = 0;
for (const [id, graph] of graphs) {
  const got = kleeneEvaluate(graph, whatIfLeaf(graph, {}));
  for (const n of graph) {
    nodes++;
    if (got[n.node_id] !== n.status) throw new Error(`${id} ${n.node_id}: reported ${n.status}, evaluated ${got[n.node_id]}`);
  }
}
// A check forced FALSE must make an all-node above it FALSE: the smallest case of the rules.
const g = [{node_id: "answer", kind: "answer", combine: "all", children: ["k"], requires: [], role: "required", status: "TRUE"},
           {node_id: "k", kind: "check", children: [], requires: [], role: "required", status: "TRUE"}];
if (kleeneEvaluate(g, whatIfLeaf(g, {k: "FALSE"})).answer !== "FALSE") throw new Error("override does not propagate");
console.log(`${graphs.length} graphs, ${nodes} nodes: evaluation equals the report`);
