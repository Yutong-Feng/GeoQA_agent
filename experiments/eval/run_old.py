"""Reviews the stored QTroute answers to new200 and scores the validator against the benchmark's reference results.

The claims come from `old_claims.py`, split before any label was computed. Each answer is
reviewed by `real/interpret.py`, which reads only the question side of the benchmark record.
The label of an answer then comes from the reference result under the label rule of
`old_claims.py`, so the validator never sees what it is scored against.

Usage: python run_old.py OUT.json
"""

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "real")]
from interpret import Stated, experiment, identity, interpret, queries, question_side, stem  # noqa: E402
from old_claims import CLAIMS  # noqa: E402
from snapshot import SOURCE, snapshot_agent  # noqa: E402

from geoqa.contracts.answer import Answer, Claim  # noqa: E402
from geoqa.contracts.review import ReviewRequest  # noqa: E402
from geoqa.validation.agent import Validator  # noqa: E402
from geoqa.validation.compare import holds, norm  # noqa: E402
from geoqa.validation.scoring import Label, metrics, record  # noqa: E402

QA = {q["id"]: q for q in map(json.loads, (SOURCE.parent / "qa.jsonl").open(encoding="utf-8"))}
ANSWERS = SOURCE.parents[2] / "_hf/previous/answers_pretty"


def position(task: str, key: str) -> tuple[str, tuple[int, int], tuple[int, int] | None]:
    """The `Stated` kind and ranking position of an asked key, as rule 3 of `old_claims.py` names keys."""
    if key == "scope":
        return "scope", (0, 0), None
    n = int(key[-1]) - 1 if key[-1].isdigit() else 0
    if task == "counterfactual_removal":
        return {"removed": ("record", (0, 0), None), "rec": ("record", (0, 1), None),
                "dist": ("distance", (0, 1), None), "gap": ("difference", (0, 1), (0, 0))}[key]
    if key.startswith("ex"):
        return "example", (0, 0), None
    if task == "cross_layer_nearest_comparison":
        if key == "closer":
            return "closer", (0, 0), None
        if key == "gap":
            return "difference", (0, 0), (1, 0)
        return ("record" if key.startswith("rec") else "distance"), (n, 0), None
    if key == "count":
        return "count", (0, 0), None
    return ("record" if key.startswith("rec") else "distance"), (0, n if task == "top_k_nearest_features" else 0), None


def asked(qa: dict) -> list[str]:
    """Keys the question asks for, which an answer must cover to be valid."""
    e, t = qa["evidence"], qa["task_type"]
    return {"nearest_feature": ["rec", "dist"], "radius_count": ["count"],
            "top_k_nearest_features": [f"{p}{k + 1}" for k in range(len(e.get("nearest_results", []))) for p in ("rec", "dist")],
            "cross_layer_nearest_comparison": ["rec1", "dist1", "rec2", "dist2", "closer", "gap"],
            "counterfactual_removal": ["removed", "rec", "dist", "gap"]}[t]


def reference(qa: dict, key: str, data) -> tuple[str, object]:
    """The op and reference value the label rule compares a claim of `key` with."""
    e, t = qa["evidence"], qa["task_type"]
    name = lambda r: identity(r["fields"], stem(r["snapshot_file"]))  # noqa: E731
    if key == "scope":
        return "same", "straight-line"
    if t == "counterfactual_removal":
        r = {"removed": e["removed_record"], "rec": e["replacement_record"]}.get(key, e["replacement_record"])
        return {"removed": ("same", name(r)), "rec": ("same", name(r)), "dist": ("distance", r["distance_m"]),
                "gap": ("distance", e["distance_increase_m"])}[key]
    if t == "radius_count":
        if key == "count":
            return "count", e["count"]
        layer = stem(e["target_source"]["snapshot_file"])
        frame = data._datasets[layer][1]
        ids = [i.split("=", 1) for i in e["included_record_ids"]]
        inside = {norm(identity(row, layer)) for f, v in ids for _, row in frame[frame[f].astype(str) == v].iterrows()}
        return "member", inside
    rs = e["nearest_results"] if "nearest_results" in e else e["nearest_result"]
    if t == "cross_layer_nearest_comparison":  # claim keys count layers in question order
        layers = question_side(qa)[1]
        rs = sorted(rs, key=lambda r: layers.index(stem(r["snapshot_file"])))
    if key == "closer":
        files = {s["dataset_name"]: stem(s["snapshot_file"]) for s in qa["sources"]}
        return "same", files[e["closer_layer"]]
    if key == "gap":
        return "distance", abs(rs[0]["distance_m"] - rs[1]["distance_m"])
    r = rs[int(key[-1]) - 1 if key[-1].isdigit() else 0]
    return ("same", name(r)) if key.startswith("rec") else ("distance", r["distance_m"])


def label(qa: dict, claims: list[tuple], data) -> tuple[str, Label | None]:
    """`abstain`, or the label of the answer under the label rule of `old_claims.py`."""
    keys = {c[0] for c in claims}
    need = asked(qa)
    if not keys & set(need):
        return "abstain", None
    if not set(need) <= keys:
        return "invalid", Label(False, "information")
    layers = question_side(qa)[1]
    for key, _, value in claims:
        if key.startswith(("rec", "removed", "ex")):
            layer = layers[int(key[-1]) - 1 if qa["task_type"] == "cross_layer_nearest_comparison" else 0]
            frame = data._datasets[layer][1]
            if norm(value) not in {norm(identity(row, layer)) for _, row in frame.iterrows()}:
                return "invalid", Label(False, "information")
    wrong = []
    for key, _, value in claims:
        op, ref = reference(qa, key, data)
        wrong.append(norm(value) not in ref if op == "member" else not holds(op, value, ref))
    return ("invalid", Label(False, "knowledge")) if any(wrong) else ("valid", Label(True))


def answer_text(n: int) -> str:
    rows = json.loads((ANSWERS / f"answer_{n}.json").read_text(encoding="utf-8"))
    return [r for r in rows if r["type"] == "answer"][-1]["answer"]


def main(out: Path) -> None:
    data = snapshot_agent()
    rows, results = [], []
    for n, claims in sorted(CLAIMS.items()):
        qa = QA[f"SGGEO-{n:03d}"]
        kind, lab = label(qa, claims, data)
        entry = {"number": n, "id": qa["id"], "task_type": qa["task_type"], "question": qa["question"],
                 "answer": answer_text(n), "label": kind, "label_level": lab.level if lab else None,
                 "claims": [{"claim_id": k, "statement": s, "value": v} for k, s, v in claims]}
        if lab is not None:
            stated = [Stated(k, s, *(lambda kd, at, mi: (kd, v, at, mi))(*position(qa["task_type"], k)))
                      for k, s, v in claims]
            reading = interpret(qa, stated)
            answer = Answer(text=entry["answer"], claims=[Claim(claim_id=k, statement=s, evidence=[]) for k, s, _ in claims])
            report = Validator(data, lambda _, r=reading: r).review(
                ReviewRequest(question=qa["question"], answer=answer, evidence={}))
            row = record(report)
            rows.append((row, lab, qa["task_type"]))
            experiments = [n for n in report.graph if n.node_id.startswith("k_robust")]
            # shortcut: the platform's plots rerun the experiments the review already ran, which doubles their cost
            anchor, targets = queries(qa)
            plots = [experiment(qa, data.query(anchor).frame, data.query(t).frame, i) for i, t in enumerate(targets)]
            entry["plots"] = [p | {"layer": t.dataset, "samples": p["samples"][:200]} for p, t in zip(plots, targets)]
            entry |= {"decision": row["decision"], "root_levels": row["root_levels"],
                      "robust": all(n.status == "TRUE" for n in experiments),
                      "experiments": {n.node_id: n.observed for n in experiments},
                      "report": report.model_dump(mode="json", exclude={"verdicts": {"__all__": {"evidence"}}})}
        results.append(entry)
        print(f"{n:>4} {qa['task_type']:<31} label={kind:<8} decision={entry.get('decision', '-'):<8} "
              f"roots={entry.get('root_levels', '-')}")
    summary = {"overall": metrics([(r, lab) for r, lab, _ in rows])}
    for t in sorted({t for *_, t in rows}):
        summary[t] = metrics([(r, lab) for r, lab, tt in rows if tt == t])
    summary["labels"] = dict(Counter(e["label"] for e in results))
    # Share of reviewed answers whose every anchor experiment holds, per type: how often the answer does not
    # depend on where exactly the place's map point sits.
    reviewed = [e for e in results if "robust" in e]
    summary["robust_share"] = {t: round(sum(e["robust"] for e in reviewed if e["task_type"] == t)
                                        / sum(e["task_type"] == t for e in reviewed), 3)
                               for t in sorted({e["task_type"] for e in reviewed})}
    out.write_text(json.dumps({"summary": summary, "answers": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    keys = ["n", "catch_rate", "false_alarm_rate", "abstain_rate", "selective_accuracy", "level_hit_rate"]
    print(f"{'':<32}" + "".join(f"{k:>18}" for k in keys))
    for name, m in summary.items():
        if name not in ("labels", "robust_share"):
            print(f"{name:<32}" + "".join(f"{str(m[k] if m[k] is None or k == 'n' else round(m[k], 3)):>18}" for k in keys))
    print("labels", summary["labels"])
    print("robust_share", summary["robust_share"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
