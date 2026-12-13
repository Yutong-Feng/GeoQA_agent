"""Self-test of the interpreters on the benchmark's own reference results.

The reference result of every question of the five types is turned into stated claims,
which the validator must pass, and each claim is then perturbed once, which the
validator must catch. This tests the interpreters only. The reference never reaches an
interpreter during a review of a real answer.

Usage: python check_interpret.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from interpret import TYPES, Stated, identity, interpret, question_side, stem  # noqa: E402
from snapshot import SOURCE, snapshot_agent  # noqa: E402

from geoqa.contracts.answer import Answer, Claim  # noqa: E402
from geoqa.contracts.review import ReviewRequest  # noqa: E402
from geoqa.validation.agent import Validator  # noqa: E402

QA = [json.loads(line) for line in (SOURCE.parent / "qa.jsonl").open(encoding="utf-8")]


def name(ref: dict) -> str:
    """The reference record's identity in the form `interpret.identity` gives."""
    return identity(ref["fields"], stem(ref["snapshot_file"]))


def reference_claims(qa: dict) -> list[Stated]:
    e, t = qa["evidence"], qa["task_type"]
    if t == "nearest_feature":
        r = e["nearest_result"][0]
        return [Stated("c1", "nearest", "record", name(r)), Stated("c2", "distance", "distance", r["distance_m"]),
                Stated("c3", "scope", "scope", "straight-line")]
    if t == "top_k_nearest_features":
        return [s for k, r in enumerate(e["nearest_results"]) for s in (
            Stated(f"r{k}", f"rank {k + 1}", "record", name(r), (0, k)),
            Stated(f"d{k}", f"distance {k + 1}", "distance", r["distance_m"], (0, k)))]
    if t == "radius_count":
        return [Stated("c1", "count", "count", e["count"])] + [
            Stated(f"x{k}", "example", "example", name(r)) for k, r in enumerate(e["examples"])]
    if t == "cross_layer_nearest_comparison":
        files = {s["dataset_name"]: stem(s["snapshot_file"]) for s in qa["sources"]}
        layers = question_side(qa)[1]
        rs = sorted(e["nearest_results"], key=lambda r: layers.index(stem(r["snapshot_file"])))
        return [s for i, r in enumerate(rs) for s in (
            Stated(f"r{i}", f"nearest in layer {i}", "record", name(r), (i, 0)),
            Stated(f"d{i}", f"distance in layer {i}", "distance", r["distance_m"], (i, 0)))] + [
            Stated("closer", "closer layer", "closer", files[e["closer_layer"]]),
            Stated("gap", "gap", "difference", abs(rs[0]["distance_m"] - rs[1]["distance_m"]), (0, 0), (1, 0))]
    removed, new = e["removed_record"], e["replacement_record"]
    return [Stated("c1", "removed", "record", name(removed)),
            Stated("c2", "replacement", "record", name(new), (0, 1)),
            Stated("c3", "replacement distance", "distance", new["distance_m"], (0, 1)),
            Stated("c4", "increase", "difference", e["distance_increase_m"], (0, 1), (0, 0))]


def perturbed(c: Stated) -> Stated:
    """The claim with a value it must not pass with."""
    v = c.value
    if c.kind in ("record", "example", "closer"):
        v = "NOT " + str(v)
    elif c.kind == "count":
        v += 1
    elif c.kind in ("distance", "difference"):
        v = v + max(60.0, 0.2 * v)
    else:
        v = "walking"
    return Stated(c.claim_id, c.statement, c.kind, v, c.at, c.minus)


def review(data, qa: dict, claims: list[Stated]):
    reading = interpret(qa, claims)
    answer = Answer(text="reference", claims=[Claim(claim_id=c.claim_id, statement=c.statement, evidence=[])
                                              for c in claims])
    return Validator(data, lambda _: reading).review(ReviewRequest(question=qa["question"], answer=answer, evidence={}))


def main() -> int:
    data = snapshot_agent()
    passed = caught = mutations = 0
    questions = [q for q in QA if q["task_type"] in TYPES]
    for qa in questions:
        claims = reference_claims(qa)
        report = review(data, qa, claims)
        passed += report.passed
        if not report.passed:
            print("reference fails", qa["id"], [(i.claim_id, i.detail) for i in report.issues])
        for k, c in enumerate(claims):
            mutations += 1
            bad = review(data, qa, claims[:k] + [perturbed(c)] + claims[k + 1:])
            caught += not bad.passed
            if bad.passed:
                print("mutation missed", qa["id"], c.claim_id, c.kind)
    print(f"reference passes {passed} / {len(questions)}, mutations caught {caught} / {mutations}")
    return 0 if passed == len(questions) and caught == mutations else 1


if __name__ == "__main__":
    sys.exit(main())
