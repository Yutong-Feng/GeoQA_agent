"""Draws the 20% of split answers a person re-splits by hand, and writes them out without labels.

Each entry holds the question, the answer and the claims of `old_claims.py`, so the person
can compare them with their own split under the rules of that file.

Usage: python old_resplit.py OUT.md
"""

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "real")]
from old_claims import CLAIMS  # noqa: E402
from run_old import QA, answer_text  # noqa: E402

SEED = 20261209
SHARE = 0.2


def main(out: Path) -> None:
    picked = sorted(random.Random(SEED).sample(sorted(CLAIMS), round(SHARE * len(CLAIMS))))
    lines = [f"# Re-split sample, seed {SEED}, {len(picked)} of {len(CLAIMS)} answers", ""]
    for n in picked:
        qa = QA[f"SGGEO-{n:03d}"]
        lines += [f"## {n} {qa['task_type']}", "", f"**Question** {qa['question']}", "", "**Answer**", "",
                  answer_text(n), "", "**Claims split under the rules**", "", "| key | statement | value |", "|---|---|---|"]
        lines += [f"| {k} | {s} | {json.dumps(v, ensure_ascii=False)} |" for k, s, v in CLAIMS[n]] or ["| (none) | | |"]
        lines += ["", "**Your split agrees?** yes / no, and which key differs:", ""]
    out.write_text("\n".join(lines), encoding="utf-8")
    print(picked)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
