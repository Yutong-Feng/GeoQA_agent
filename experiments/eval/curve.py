"""Catch rate against error size: every numeric claim of every reference answer, moved by each of a fixed set of relative errors.

A count moves by round(value x error), at least 1; a metre or money value by value x error.
A move the rounding erases is skipped, since it leaves the answer unchanged.

Usage: python curve.py dev|test <out.json>
"""

import json
import sys
from pathlib import Path

import pandas as pd

from run_eval import ASKS, GOLD, SAMPLES, build_agent, INPUTS, review
from geoqa.validation.scoring import record

ERRORS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]  # relative size of the injected error, both signs


def moved(value, kind: str, err: float, sign: int):
    if kind == "count":
        step = max(1, round(abs(value) * err))
        return max(0, value + sign * step)
    return round(value * (1 + sign * err), 2)


def main(split: str, out: str) -> None:
    ids = [q for q in GOLD if q in pd.read_csv(Path(__file__).parent / SAMPLES[split])["id"].tolist()]
    agent = build_agent({q: INPUTS[q] for q in ids})
    rows = []
    for qid in ids:
        claims = GOLD[qid]
        for i, (cid, st, key, value, kind) in enumerate(claims):
            if kind not in ("count", "m", "money", "stated"):
                continue
            for err in ERRORS:
                for sign in (-1, 1):
                    new = moved(value, kind, err, sign)
                    if new == value:
                        continue
                    variant = claims[:i] + [(cid, st, key, new, kind)] + claims[i + 1:]
                    r = record(review(agent, qid, variant, False))
                    rows.append({"qid": qid, "claim": cid, "kind": kind, "error": err, "sign": sign,
                                 "realised": abs(new - value) / abs(value) if value else None, "decision": r["decision"]})
    t = pd.DataFrame(rows)
    t["caught"] = t["decision"] != "pass"
    table = t.pivot_table(index="kind", columns="error", values="caught", aggfunc="mean").round(3)
    counts = t.pivot_table(index="kind", columns="error", values="caught", aggfunc="size")
    Path(out).write_text(json.dumps({"split": split, "rows": rows, "catch": table.to_dict(), "n": counts.to_dict()}, indent=1), encoding="utf-8")
    print("catch rate by claim kind (rows) and relative error (columns)\n", table.to_string())
    print("answers per cell\n", counts.to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
