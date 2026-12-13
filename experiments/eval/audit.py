"""Audits the geoanswer v2 questions: purpose, and whether their source files are bundled.

A question's purpose is the benchmark's own `label` when it has one. Otherwise it is the first
question form below that matches, and `other` when none does, so an unrecognised question is
reported apart instead of being counted as contemporary inference.

Usage: python audit.py <out.csv>
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "data/geoanswer_v2"
FOLDERS = {"Single": "Simple", "Meidum": "Medium", "Complex": "Complex"}  # folder names as published

# Question forms of the five purposes (Scheider and Verstegen, COSIT 2024), checked in this order.
# The target decides the purpose, so a design question under a posited closure is retrojection:
# "should be ... so that" outranks "would be ... if". The tags are a first pass for sampling;
# sampled questions are tagged by hand.
FORMS = [
    ("retrojection", r"\b(should|choose|choosing|select|selecting|prioriti[sz](e|ing)|recommend|minimi[sz]e|maximi[sz]e|most practical|"
                     r"can (add|fund|host|run|advance|use|survey|keep|prioriti[sz]e|pilot) (one|two|only)|where to (add|place|start)|which (pair|site|start window))\b"),
    ("projection", r"\b(suppose|imagine|scenario|unavailable|closure|close[sd]?|if .{0,60}\b(were|was|had to|stayed))\b"),
    ("prediction", r"\b(forecast|project\w* .{0,40}20(2[6-9]|[3-9]\d)|(by|in|for) 20(2[7-9]|[3-9]\d)|will (be|reach)|extrapolat)\b"),
    ("retrodiction", r"\b(why did|what (explains|caused|drove)|attribut|caused)\b"),
    ("contemporary_inference", r"\b(which|what|where|how (many|much|far|long|did|has|have|does|do)|is there|are there|"
                               r"list|name|identify|report|count|compare|nearest|closest|within)\b"),
]
# The benchmark's labels, as written in its question records.
LABELS = {"Contemporary Inference": "contemporary_inference", "Prediction": "prediction", "Retrodiction": "retrodiction",
          "Projection": "projection", "Retrojection": "retrojection", "Other": "other"}


def purpose(record: dict) -> str:
    """The benchmark label of a question record, else its first matching form, else `other`."""
    if "label" in record:
        return LABELS[record["label"]]  # an unknown label raises rather than being guessed
    q = record["question"].lower()
    return next((p for p, form in FORMS if re.search(form, q)), "other")


def files(source: str) -> list[str]:
    return [n.strip(" `") for n in re.split(r"[;,]", source) if re.search(r"\.(csv|geojson|json)\b", n)]


def main(out: str) -> None:
    have = {p.name for p in (ROOT / "source_data").iterdir()}
    rows = []
    for folder, level in FOLDERS.items():
        for f in sorted((ROOT / folder).glob("*.json")):
            x = json.loads(f.read_text(encoding="utf-8"))
            need = files(x["data_source"])
            rows.append({"id": f.stem, "difficulty": level, "category": x["category"], "purpose": purpose(x),
                         "files": ";".join(need), "missing": ";".join(n for n in need if n not in have),
                         "bundled": bool(need) and all(n in have for n in need), "question": x["question"]})
    t = pd.DataFrame(rows)
    assert t["id"].is_unique
    t.to_csv(out, index=False)
    print(pd.crosstab(t["difficulty"], t["purpose"], margins=True))  # `other` stays its own column
    print(pd.crosstab([t["difficulty"], t["category"]], t["bundled"]))


if __name__ == "__main__":
    main(sys.argv[1])
