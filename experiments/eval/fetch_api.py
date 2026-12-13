"""Fetches external answers to the sampled questions from the GeoQA question service, so they can be validated offline.

The service runs QTroute and baseline algorithms, each named by its URL prefix such as
`qtroute` or `bm25`, and an algorithm that does not serve the singapore dataset records its
error instead of an answer. Answers and
reference answers go to separate files, so the claims of an answer can be read and frozen
before anyone looks at the reference it is labelled against.

data/api/answers.jsonl  one line per (question, algorithm): the raw response, or the error
data/api/gold.jsonl     one line per question: the service's reference answer

A rerun skips every (question, algorithm) already answered without error.

Usage: python fetch_api.py answers <algorithm>...  |  python fetch_api.py gold

The service sits on a private network, so its base URL comes from the environment variable
`GEOQA_QUESTION_SERVICE_URL` and is never written into the repository.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

URL = os.environ.get("GEOQA_QUESTION_SERVICE_URL", "").rstrip("/")
# The service allows 5 concurrent requests but aborts a run after about 600 s, and concurrent
# QTroute runs slow each other enough that most of 5 hit that limit.
WORKERS = 2
HERE = Path(__file__).parent
OUT = HERE.parents[2] / "data/api"


def post(path: str, body: dict, timeout: float) -> dict:
    if not URL:
        raise SystemExit("set GEOQA_QUESTION_SERVICE_URL to the question service base URL")
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def sampled() -> list[str]:
    """Ids of the dev and test questions, the only ones with frozen readings."""
    return [*pd.read_csv(HERE / "sample.csv")["id"], *pd.read_csv(HERE / "heldout.csv")["id"]]


def questions(ids: list[str], fields: list[str]) -> dict[str, dict]:
    """Question id -> the requested fields, read page by page from the service."""
    out, offset = {}, 0
    while offset is not None:
        r = post("/v1/data/questions", {"dataset": "singapore", "offset": offset, "limit": 100,
                                        "fields": ["question_id", *fields]}, 120)
        out |= {q["question_id"].split(":", 1)[1]: q for q in r["result"]["questions"]}
        offset = r["other"].get("next_offset") if r["result"]["questions"] else None
    missing = set(ids) - out.keys()
    assert not missing, f"not served: {sorted(missing)}"
    return {i: out[i] for i in ids}


def answer(job: tuple[str, str, str]) -> dict:
    qid, algorithm, question = job
    t = time.time()
    try:
        # The dataset fixes the region, and some algorithms reject an explicit `region` field.
        r = post(f"/v1/{algorithm}/run", {"question": question, "dataset": "singapore", "other": {}}, 1800)
        error = r.get("error") if r.get("status") == "ok" else r.get("error") or r.get("status")
    except urllib.error.HTTPError as e:  # the body says why, such as a field the algorithm does not accept
        r, error = None, f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}"
    except Exception as e:  # recorded and retried on the next run, since one failure must not lose the others
        r, error = None, f"{type(e).__name__}: {e}"
    return {"qid": qid, "algorithm": algorithm, "seconds": round(time.time() - t, 1), "error": error, "response": r}


def fetch_answers(algorithms: list[str]) -> None:
    path = OUT / "answers.jsonl"
    done = set()
    if path.exists():
        done = {(x["qid"], x["algorithm"]) for x in map(json.loads, path.read_text(encoding="utf-8").splitlines())
                if not x["error"]}
    ids = sampled()
    text = {i: q["question"] for i, q in questions(ids, ["question"]).items()}
    jobs = [(q, a, text[q]) for q in ids for a in algorithms if (q, a) not in done]
    print(f"{len(jobs)} to fetch, {len(done)} already done")
    with ThreadPoolExecutor(WORKERS) as pool, path.open("a", encoding="utf-8") as f:
        for row in pool.map(answer, jobs):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{row['qid'][:45]:45} {row['algorithm']:14} {row['seconds']:7}s {row['error'] or 'ok'}")


def fetch_gold() -> None:
    rows = questions(sampled(), ["gold", "gold_record"])
    (OUT / "gold.jsonl").write_text("".join(json.dumps({"qid": i, **q}, ensure_ascii=False) + "\n" for i, q in rows.items()),
                                    encoding="utf-8")
    print(len(rows), "reference answers")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "answers":
        fetch_answers(sys.argv[2:])
    else:
        assert sys.argv[1] == "gold", sys.argv[1]
        fetch_gold()
