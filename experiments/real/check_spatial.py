"""Checks the spatial experiment methods against the reference results of the new200 benchmark.

For every question of the five ranking task types, the anchor, target layers, radius and class
filter come from the question side of the record (`interpret.question_side`), the method runs
on the snapshots, and its records and distances are compared with the reference result. The
reference measures haversine distance between points, the methods straight-line distance between
representative points in SVY21, so the comparison also measures how far the two conventions
differ, against the benchmark's tolerance of 5% or 25 m, whichever is larger.

Usage: python check_spatial.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from interpret import TYPES, asked, question_side, stem  # noqa: E402
from snapshot import SOURCE, snapshot_agent  # noqa: E402

from geoqa.contracts.data import Filter  # noqa: E402
from geoqa.experiment.agent import ExperimentRunner  # noqa: E402

QA = [json.loads(line) for line in (SOURCE.parent / "qa.jsonl").open(encoding="utf-8")]


def tolerance(d: float) -> float:
    return max(25.0, 0.05 * d)


def record_ids(refs: list[dict]) -> list[str]:
    return [r["record_id"].split("=", 1)[1] for r in refs]


def references(qa: dict) -> list[tuple[dict, list[dict]]]:
    """(spec, reference records ranked as the spec ranks them) for each ranking a question's reference holds."""
    e, t = qa["evidence"], qa["task_type"]
    anchor_ref, layers, radius, where = question_side(qa)
    filters = [Filter(field=k, op="==", value=v).model_dump() for k, v in where.items()]
    field, value = anchor_ref["record_id"].split("=", 1)
    anchor = {"dataset": stem(anchor_ref["snapshot_file"]), "label": field,
              "filters": [{"field": field, "op": "==", "value": int(value) if value.isdigit() else value}]}

    def target(i: int, ref: dict) -> dict:
        return {"dataset": layers[i], "label": ref["record_id"].split("=", 1)[0], "filters": filters}

    if t == "nearest_feature":
        r = e["nearest_result"][0]
        return [({"method": "nearest_features", "anchor": anchor, "target": target(0, r), "k": 1}, [r])]
    if t == "top_k_nearest_features":
        rs = e["nearest_results"]
        return [({"method": "nearest_features", "anchor": anchor, "target": target(0, rs[0]), "k": len(rs)}, rs)]
    if t == "radius_count":
        ex = e["examples"]
        # Without examples only the count is compared, so any field names the features.
        label_ref = ex[0] if ex else {"record_id": "feature_index=0"}
        spec = {"method": "within_radius", "anchor": anchor, "target": target(0, label_ref), "radius_m": radius}
        return [(spec, ex)]
    if t == "cross_layer_nearest_comparison":
        rs = sorted(e["nearest_results"], key=lambda r: layers.index(stem(r["snapshot_file"])))
        return [({"method": "nearest_features", "anchor": anchor, "target": target(i, r), "k": 1}, [r])
                for i, r in enumerate(rs)]
    removed, new = e["removed_record"], e["replacement_record"]
    rfield, rvalue = removed["record_id"].split("=", 1)
    exclude = [{"field": rfield, "op": "==", "value": int(rvalue) if rvalue.isdigit() else rvalue}]
    return [({"method": "nearest_features", "anchor": anchor, "target": target(0, removed), "k": 1}, [removed]),
            ({"method": "nearest_features", "anchor": anchor, "target": target(0, new), "k": 1, "exclude": exclude}, [new])]


def main() -> int:
    runner = ExperimentRunner(snapshot_agent())
    rows, failures = [], []
    for qa in [q for q in QA if q["task_type"] in TYPES]:
        assert asked(qa)  # every type the interpreter reads has parts to ask
        for spec, refs in references(qa):
            result = runner.run(spec)
            if spec["method"] == "within_radius":
                got = result.estimates
                count_ok = len(got) == qa["evidence"]["count"]
                if not count_ok:
                    failures.append((qa["id"], "count", len(got), qa["evidence"]["count"]))
                # The reference lists some of the records inside the radius as examples.
                by_id = {x.name: x.value for x in got}
                pairs = [(by_id.get(i), r["distance_m"]) for i, r in zip(record_ids(refs), refs)]
            else:
                got = result.estimates[:len(refs)]
                names_ok = [x.name for x in got] == record_ids(refs)
                if not names_ok:
                    failures.append((qa["id"], "records", [x.name for x in got], record_ids(refs)))
                pairs = [(x.value, r["distance_m"]) for x, r in zip(got, refs)]
            for ours, theirs in pairs:
                if ours is None:
                    failures.append((qa["id"], "example outside the radius", theirs))
                    continue
                rows.append((qa["id"], ours, theirs))
                if abs(ours - theirs) > tolerance(theirs):
                    failures.append((qa["id"], "distance", ours, theirs))
    gaps = [abs(a - b) for _, a, b in rows]
    shares = [abs(a - b) / tolerance(b) for _, a, b in rows]
    print(f"{len({r[0] for r in rows})} questions, {len(rows)} distances compared")
    print(f"largest gap {max(gaps):.2f} m, largest share of the tolerance used {max(shares):.1%}, mean gap {sum(gaps) / len(gaps):.2f} m")
    for f in failures:
        print("FAIL", *f)
    print(f"{len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
