"""Validates every case in `purposes.py` and writes the reports with their graphs.

Usage: python run_cases.py <out.json>
"""

import json
import sys
import warnings

warnings.filterwarnings("ignore")
from purposes import CASES, DATA, RUNNER  # noqa: E402

from geoqa.contracts.review import ReviewRequest  # noqa: E402
from geoqa.validation.agent import Validator  # noqa: E402

out = []
for c in CASES:
    report = Validator(DATA, lambda _, c=c: c.reading, experiments=RUNNER).review(
        ReviewRequest(question=c.question, answer=c.answer, evidence=c.evidence))
    out.append({"case_id": c.case_id, "purpose_zh": c.purpose_zh, "source": c.source, "question": c.question,
                "answer": c.answer.model_dump(mode="json"), "expected_pass": c.expected_pass,
                "expected_basis": c.expected_basis,
                "report": report.model_dump(mode="json", exclude={"verdicts": {"__all__": {"evidence"}}})})
    print(f"{c.case_id:<18} passed={report.passed!s:<5} expected={c.expected_pass!s:<5} "
          f"{'OK ' if report.passed == c.expected_pass else 'XX '}"
          f"verdicts={[v.verdict for v in report.verdicts]} "
          f"graph={ {n.node_id: n.status for n in report.graph if n.kind != 'check'} }")
open(sys.argv[1], "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
