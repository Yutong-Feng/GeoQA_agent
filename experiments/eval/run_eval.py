"""Scores the validator on the sampled v2 questions against labels it never saw.

Answers: each reference answer, labelled valid, and mutations of it, labelled invalid at the
level the mutation breaks. Mutations come from fixed rules applied with a fixed seed after the
readings are frozen, so no answer was written to suit the checks.

| Mutation | Rule | Label level |
|---|---|---|
| `D_cite` | the step the claims cite points at a dataset that does not exist | data |
| `I_drop` | one claim answering a part the question asks is removed | information |
| `K_value` | one numeric claim moves by a factor or offset drawn from a fixed menu | knowledge |
| `K_swap` | one name claim takes the value of another name claim of the same answer | knowledge |

Usage: python run_eval.py dev|test <out.json>
"""

import hashlib
import inspect
import json
import math
import random
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd  # noqa: E402

import facts  # noqa: E402
import sample_readings  # noqa: E402
from facts import SOURCE, load, norm  # noqa: E402

# Each split's facts and readings; the test split's were frozen before its answers were decomposed.
import heldout_asks  # noqa: E402
import heldout_facts  # noqa: E402
import heldout_gold  # noqa: E402

MODULES = {"dev": [facts, sample_readings], "test": [heldout_facts, heldout_asks]}  # what the digest covers
SAMPLES = {"dev": "sample.csv", "test": "heldout.csv"}
FACTS = facts.FACTS | heldout_facts.FACTS
INPUTS = facts.INPUTS | heldout_facts.INPUTS
ASKS = sample_readings.ASKS | heldout_asks.ASKS
GOLD = sample_readings.GOLD | heldout_gold.GOLD
PURPOSE = sample_readings.PURPOSE | heldout_asks.PURPOSE

from geoqa.contracts.answer import Answer  # noqa: E402
from geoqa.contracts.data import DataRef, QuerySpec  # noqa: E402
from geoqa.contracts.review import EvidenceResponse, QuestionRecord, ReviewRequest  # noqa: E402
from geoqa.validation.agent import Check, Interpretation, Validator  # noqa: E402
from geoqa.validation.graph import Node  # noqa: E402
from geoqa.validation.scoring import Label, metrics, record  # noqa: E402
from tests.fakes import FakeDataAgent, _schema  # noqa: E402

SEED = 20261204
VALUE_MENU = [0.98, 1.02, 0.95, 1.05, 0.85, 1.15, 0.6, 1.4]  # relative moves for metres and money
COUNT_MENU = [-1, 1, -2, 2, -5, 5]  # offsets for counts


# ---------------------------------------------------------------- comparison of a claimed value with a recomputed fact

def lookup(fs: dict, key: str):
    for part in key.split("."):
        fs = fs[part]
    return fs


def matches(kind: str, value, fact) -> bool:
    """Whether a claimed value states the recomputed fact, by the tolerance its kind allows."""
    if kind == "name":
        return norm(value) in {norm(f) for f in (fact if isinstance(fact, list) else [fact])}
    if kind == "names":
        return {norm(v) for v in value.split("|")} == {norm(f) for f in fact}
    if kind == "contains":
        return norm(value) in norm(fact)
    if kind == "words":  # every word of the record appears in the claim, so articles may be added
        want = set(re.findall(r"\w+", " ".join(fact).lower()))
        return want <= set(re.findall(r"\w+", value.lower()))
    if kind == "times":
        return set(value.split()) <= set(re.findall(r"\d\d:\d\d", " ".join(fact)))
    if kind == "count":
        return int(value) == int(fact)
    if kind == "m":  # the benchmark's distance tolerance: within 5% or 25 m, whichever is larger
        return abs(value - fact) <= max(25.0, 0.05 * abs(fact))
    if kind == "money":
        return math.isclose(value, fact, rel_tol=0.005)
    if kind == "stated":  # a value read or summed from data fields: exact to the precision it is stated with
        decimals = len(str(value).split(".")[1]) if "." in str(value) else 0
        return abs(value - fact) <= 0.5 * 10 ** -decimals + 1e-9 * abs(fact)
    raise ValueError(kind)


def show(fact) -> str:
    if isinstance(fact, float):
        return f"{fact:,.1f}"
    return ", ".join(map(str, fact)) if isinstance(fact, list) else str(fact)


# ---------------------------------------------------------------- the interpreter: a reading plus the answer's claims

def interpreter(qid: str, question: str, claims: list):
    inputs = {k: QuerySpec(dataset=v) for k, v in INPUTS[qid].items()}
    # Contemporary questions measure the target; projection and retrojection can only check the inference (validation.agent.ROUTES).
    route = "target" if PURPOSE.get(qid, "contemporary_inference") == "contemporary_inference" else "inference"
    known = {key for _, _, key, _, _ in claims}

    def compute(e):
        return FACTS[qid]({k: r.frame for k, r in e.items()})

    def reading(_request):
        checks = [Check(None, "data", None, "data", "A cited step cannot be replayed.", {"s": "s1"}, lambda e: True,
                        check_id="k_cite", observe=lambda e: f"{len(e['s'].frame)} rows replayed"),
                  Check(None, "data", None, "data", "An input dataset is empty.", inputs,
                        lambda e: all(len(r.frame) for r in e.values()), check_id="k_read",
                        observe=lambda e: " · ".join(f"{k} {len(r.frame)}" for k, r in e.items())),
                  Check(None, "information", None, "coverage",
                        "The answer leaves a part of the question unanswered: " + ", ".join(ASKS[qid]) + ".",
                        {}, lambda e: set(ASKS[qid]) <= known, check_id="k_cover")]
        for cid, statement, key, value, kind in claims:
            checks.append(Check(cid, "knowledge", route, "data", f"Recomputing {key} does not give {value}.", inputs,
                                lambda e, k=key, v=value, kd=kind: matches(kd, v, lookup(compute(e), k)),
                                check_id=f"k_{cid}", observe=lambda e, k=key: show(lookup(compute(e), k))))
        nodes = [Node("readable", "obligation", "the inputs and the cited steps are readable", ("k_read", "k_cite"),
                      level="data")]
        nodes += [Node(cid, "claim", statement, (f"k_{cid}",), requires=("readable",), claim_id=cid)
                  for cid, statement, *_ in claims]
        q = QuestionRecord(purpose=PURPOSE.get(qid, "contemporary_inference"), measure=", ".join(ASKS[qid]))
        return Interpretation(q, checks, nodes)

    return reading


class Snapshots:
    """Evidence service over the whole v2 data package, so a dataset the agent was not given is still found.

    It cannot reach live sources such as the OpenStreetMap API, and replies `unavailable` for them.
    """

    def __init__(self, data):
        self.data, self.requests = data, []

    def resolve(self, request):
        self.requests.append(request)
        out = [self.data.query(q) if q.dataset in self.data._datasets else None for q in request.queries]
        found = sum(r is not None for r in out)
        return EvidenceResponse(status="unavailable" if not found else "complete" if found == len(out) else "partial",
                                results=out, note="" if found else "not in the data package and no live source")


# ---------------------------------------------------------------- mutations

def mutations(claims: list, rng: random.Random, asks: list[str]) -> dict[str, tuple[list, bool]]:
    """Mutation name -> (claims, whether the step citation is broken). Rules that do not apply to an answer are absent.

    `I_drop` removes only a claim that answers a part the question asks, since dropping a side
    detail leaves a valid answer. The parts come from the question, so this label shares its
    source with the coverage check and measures that the check runs, not how well it judges.
    """
    out = {"D_cite": (claims, True)}
    asked = [i for i, c in enumerate(claims) if c[2] in asks]
    if len(claims) > 1 and asked:
        i = rng.choice(asked)
        out["I_drop"] = (claims[:i] + claims[i + 1:], False)
    numeric = [i for i, c in enumerate(claims) if c[4] in ("count", "m", "money", "stated")]
    if numeric:
        i = rng.choice(numeric)
        cid, st, key, value, kind = claims[i]
        new = max(0, value + rng.choice(COUNT_MENU)) if kind == "count" else round(value * rng.choice(VALUE_MENU), 1)
        out["K_value"] = (claims[:i] + [(cid, st.replace(f"{value:,}", f"{new:,}"), key, new, kind)] + claims[i + 1:], False)
    names = [i for i, c in enumerate(claims) if c[4] == "name"]
    if len(names) > 1:
        i, j = rng.sample(names, 2)
        cid, st, key, value, kind = claims[i]
        other = claims[j][3]
        if norm(other) != norm(value):
            out["K_swap"] = (claims[:i] + [(cid, st.replace(value, other), key, other, kind)] + claims[i + 1:], False)
    return out


def build_agent(inputs: dict) -> FakeDataAgent:
    """Data Agent over the bundled snapshots the given questions read."""
    datasets = {}
    for stem in sorted({v for i in inputs.values() for v in i.values()}):
        if (SOURCE / f"{stem}.geojson").exists() or (SOURCE / f"{stem}.csv").exists():
            f = load(stem)
            datasets[stem] = (_schema(stem, stem, f, {}), f, stem)
    return FakeDataAgent(datasets)


def question_of(qid: str) -> str:
    return json.loads(next(SOURCE.parent.glob(f"*/{qid}.json")).read_text(encoding="utf-8"))["question"]


def review(agent: FakeDataAgent, qid: str, claims: list, broken: bool):
    """Validates one answer, given as claims, whose claims all cite step s1, the query of the question's first input."""
    main_input = next(iter(INPUTS[qid].values()))
    if broken or main_input not in agent._datasets:  # a citation of data the Data Agent never served
        spec = QuerySpec(dataset="answering_scratch_table")
        ref = DataRef(ref_id="missing", spec=spec, source="scratch", queried_at=pd.Timestamp.now(tz="UTC"))
    else:
        ref = agent.query(QuerySpec(dataset=main_input)).ref
    question = question_of(qid)
    answer = Answer(text=" ".join(c[1] for c in claims),
                    claims=[{"claim_id": c[0], "statement": c[1], "evidence": ["s1"]} for c in claims])
    return Validator(agent, interpreter(qid, question, claims), Snapshots(agent)).review(
        ReviewRequest(question=question, answer=answer, evidence={"s1": ref}))


def main(split: str, out_path: str) -> None:
    frozen = hashlib.sha256("".join(inspect.getsource(m) for m in MODULES[split]).encode()).hexdigest()[:12]
    print(split, "readings digest", frozen)
    audit = pd.read_csv(Path(__file__).parent / SAMPLES[split]).set_index("id")
    agent = build_agent({q: INPUTS[q] for q in audit.index})
    rng = random.Random(SEED)
    rows = []
    for qid in [q for q in GOLD if q in audit.index]:
        variants = {"gold": (GOLD[qid], False)} | mutations(GOLD[qid], rng, ASKS[qid])
        for name, (claims, broken) in variants.items():
            report = review(agent, qid, claims, broken)
            label = Label(True) if name == "gold" else Label(False, {"D": "data", "I": "information", "K": "knowledge"}[name[0]])
            rows.append({"qid": qid, "difficulty": audit.loc[qid, "difficulty"], "category": audit.loc[qid, "category"],
                         "variant": name, "label_valid": label.valid, "label_level": label.level, **record(report),
                         "issues": [i.detail for i in report.issues], "graph": report.model_dump(mode="json")["graph"]})
            print(f"{qid[:38]:38} {name:8} {rows[-1]['decision']:8} roots={rows[-1]['root_levels']}")
    lab = lambda r: Label(r["label_valid"], r["label_level"])  # noqa: E731
    summary = {"overall": metrics([(r, lab(r)) for r in rows])}
    for key in ("difficulty", "variant"):
        for v in sorted({r[key] for r in rows}):
            summary[f"{key}={v}"] = metrics([(r, lab(r)) for r in rows if r[key] == v])
    Path(out_path).write_text(json.dumps({"split": split, "digest": frozen, "seed": SEED, "rows": rows, "summary": summary},
                                         ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(pd.DataFrame(summary).T.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
