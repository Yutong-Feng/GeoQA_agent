"""Validates six real answers of the external Data Agent and compares each verdict with the benchmark reference.

Usage: python run_real.py <out.json>
"""

import json
import sys
from pathlib import Path

from readings import READINGS
from snapshot import snapshot_agent

from geoqa.contracts.answer import Answer
from geoqa.contracts.review import ReviewRequest
from geoqa.validation.agent import Interpretation, Validator

GEOANSWER = Path(__file__).resolve().parents[2] / "data/geoanswer_main"
QA = {json.loads(l)["id"]: json.loads(l) for l in (GEOANSWER / "new200/qa.jsonl").open(encoding="utf-8")}

# The answer agrees with the benchmark when its key result appears in the reference answer.
REFERENCE_KEY = {
    1: "BAYFRONT MRT STATION, EXIT_CODE Exit B",
    7: "DHOBY GHAUT MRT STATION, EXIT_CODE Exit A",
    63: "There are 5 ",
    71: "There are 9 ",
    101: "BAYFRONT MRT STATION, EXIT_CODE Exit C, OBJECTID 25003 becomes nearest",
    107: "BENCOOLEN MRT STATION, EXIT_CODE Exit C",
}


def real_answer(n: int) -> str:
    rows = [json.loads(l) for l in (GEOANSWER / f"answer_{n}.jsonl").open(encoding="utf-8")]
    return [r for r in rows if r["type"] == "answer"][-1]["answer"]


def main(out: Path) -> None:
    data = snapshot_agent()
    results = []
    for r in READINGS:
        qa = QA[f"SGGEO-{r.number:03d}"]
        request = ReviewRequest(question=qa["question"], answer=Answer(text=real_answer(r.number), claims=r.claims),
                                evidence={})
        report = Validator(data, lambda _, r=r: Interpretation(r.question, r.checks, list(r.nodes))).review(request)
        agrees = REFERENCE_KEY[r.number] in qa["reference_answer"]
        results.append({
            "number": r.number, "id": qa["id"], "task_type": qa["task_type"], "question": qa["question"],
            "answer": request.answer.text, "reference": qa["reference_answer"], "matches_reference": agrees,
            "report": report.model_dump(mode="json", exclude={"verdicts": {"__all__": {"evidence"}}}),
            "evidence": {v.claim_id: [ref.spec.model_dump(mode="json", exclude_defaults=True) for ref in v.evidence]
                         for v in report.verdicts},
            "claims": [c.model_dump(mode="json") for c in r.claims],
        })
        print(f"{r.number:>4} {qa['task_type']:<22} passed={report.passed!s:<5} matches_reference={agrees!s:<5} "
              f"verdicts={[v.verdict for v in report.verdicts]} issues={[(i.level, i.route) for i in report.issues]}")
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
