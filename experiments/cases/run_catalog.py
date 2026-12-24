"""Validates every case in `catalog.py`, and writes the reports, graphs, each case's own experiment and the visa-exemption experiment for the demo.

Usage: python run_catalog.py <out.json>
"""

import json
import sys
import warnings

warnings.filterwarnings("ignore")
from catalog import CASES, DATA, EXPERIMENT_SPECS, RUNNER  # noqa: E402
from arrivals import arrivals_panel  # noqa: E402

from geoqa.contracts.review import ReviewRequest  # noqa: E402
from geoqa.validation.agent import Validator  # noqa: E402

out = {"cases": [], "experiment": {}}
for c in CASES:
    report = Validator(DATA, lambda _, c=c: c.reading, experiments=RUNNER).review(
        ReviewRequest(question=c.question, answer=c.answer, evidence=c.evidence))
    out["cases"].append({"case_id": c.case_id, "purpose_zh": c.purpose_zh, "source": c.source, "question": c.question,
                         "answer": c.answer.model_dump(mode="json"), "expected_pass": c.expected_pass,
                         "expected_basis": c.expected_basis, "plot": c.plot() if c.plot else None,
                         "report": report.model_dump(mode="json", exclude={"verdicts": {"__all__": {"evidence"}}})})
    ok = report.passed == c.expected_pass
    print(f"{c.purpose_zh:<5} {c.case_id:<22} passed={report.passed!s:<5} expected={c.expected_pass!s:<5} {'OK' if ok else 'XX'}"
          f"  {[(n.node_id, n.status) for n in report.graph if n.kind != 'check']}")

# The experiment behind the retrodiction cases: estimates, and monthly mean log arrivals for China and the controls.
for name, spec in EXPERIMENT_SPECS.items():
    r = RUNNER.run(spec)
    att = next(e for e in r.estimates if e.name == "att")
    out["experiment"][name] = {"spec": r.spec, "att": att.value, "ci": att.ci, "p": att.p_value,
                               "diagnostics": r.diagnostics, "methodology": r.methodology}
panel = arrivals_panel()
panel = panel[(panel["month"] >= "2018-01-01") & (panel["month"] < "2025-04-01")]
series = panel.assign(group=(panel["market"] == "China").map({True: "China", False: "controls"})) \
    .groupby(["group", "month"])["log_arrivals"].mean().unstack(0)
out["experiment"]["series"] = {"month": [m.strftime("%Y-%m") for m in series.index],
                               "China": series["China"].round(4).tolist(), "controls": series["controls"].round(4).tolist()}
open(sys.argv[1], "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
print(sum(r["report"]["passed"] == r["expected_pass"] for r in out["cases"]), "/", len(out["cases"]), "match")
