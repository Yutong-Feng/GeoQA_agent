"""Runs the model-backed validator on one split of the Singapore or the national questions of the benchmark.

For each question: read the question from its text and the catalog, freeze the reading, draft
one answer with the Answering Agent, then review it. Every question reading of the split is
written and its digest recorded before any answer is drafted. `--repeats m` reviews each answer
m more times with both readings redone from scratch, which measures the stability of the whole
interpreter. `--leak` shows the interpreter the benchmark's solution chain with the question,
the ablation that measures what not seeing it costs.

Usage: python run.py singapore|national dev|test <out_dir> [--leak] [--repeats m] [--limit n]

Writes into <out_dir>: `readings.jsonl` (one frozen question reading per question, with its digest),
`contexts/` (one Answering Agent task context per question), `records.jsonl` (one row per review)
and `lineage.json`.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import national
import singapore
from questions import questions, split

from geoqa.answering.agent import AnsweringAgent, load_prompt
from geoqa.config import load_settings
from geoqa.contracts.task import TaskContext
from geoqa.experiment.agent import ExperimentRunner
from geoqa.llm.config import SessionFactory, load_llm_config
from geoqa.pipeline import DraftFailed
from geoqa.store import save_context
from geoqa.validation.agent import Validator
from geoqa.validation.interpreter import ModelInterpreter, ReadingFailed, digest
from geoqa.validation.reading import QuestionReading
from geoqa.validation.scoring import record

SEED = 20261224
TEST_SHARE = 0.5
REPO = singapore.REPO
ROOT = singapore.ROOT
# Benchmark -> the subset folders it reads and the Data Agent over their snapshots.
BENCHES = {"singapore": ([singapore.SUBSET], singapore.SingaporeSnapshots),
           "national": (national.SUBSETS, national.national_agent)}
ANSWERING_PROMPT = "v3"  # the prompt that offers the spatial experiment methods


def lineage(args: argparse.Namespace, subsets: list[str], prompt_versions: dict[str, str],
            models: dict[str, str]) -> dict:
    """Where the run's outputs come from: code, working-tree changes, data, configuration and seed."""
    def git(*cmd: str) -> str:
        return subprocess.run(["git", *cmd], cwd=REPO, capture_output=True, text=True, check=True).stdout
    diff = git("diff", "HEAD")
    # New files are not in the diff, so their contents are hashed one by one.
    untracked = {name: hashlib.sha256((REPO / name).read_bytes()).hexdigest()
                 for name in git("ls-files", "--others", "--exclude-standard").splitlines()}
    files = hashlib.sha256()
    for path in sorted(p for s in subsets for p in (ROOT / s).rglob("*") if p.is_file()):
        files.update(str(path.relative_to(ROOT)).encode() + path.read_bytes())
    return {"commit": git("rev-parse", "HEAD").strip(), "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
            "diff": diff, "untracked": untracked, "data_sha256": files.hexdigest(), "seed": SEED, "test_share": TEST_SHARE,
            "bench": args.bench, "split": args.split, "leak": args.leak, "repeats": args.repeats, "limit": args.limit,
            "prompts": prompt_versions, "models": models}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bench", choices=sorted(BENCHES))
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--leak", action="store_true")
    parser.add_argument("--repeats", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    settings = load_settings(REPO / "configs" / "settings.toml")
    sessions = SessionFactory(load_llm_config(REPO / "configs" / "llm.toml"), REPO / "secrets" / "api_keys.toml")
    subsets, agent = BENCHES[args.bench]
    data = agent()
    experiments = ExperimentRunner(data)
    interpreter = ModelInterpreter(data, sessions, max_turns=settings.interpreter_max_turns,
                                   max_attempts=settings.interpreter_max_attempts,
                                   max_depth=settings.interpreter_max_depth,
                                   preview_rows=settings.interpreter_preview_rows, experiments=experiments)
    answering = AnsweringAgent(data, experiments, sessions, max_turns=settings.max_turns_per_round,
                               preview_rows=settings.preview_rows, prompt=ANSWERING_PROMPT)
    bank = {q["id"]: q for q in questions(ROOT, subsets)}
    ids = split(list(bank.values()), SEED, TEST_SHARE)[args.split][:args.limit]

    out = args.out_dir
    (out / "contexts").mkdir(parents=True, exist_ok=False)
    roles = sessions.config.roles
    models = {r: sessions.config.profiles[p].model for r, p in roles.items()}
    (out / "lineage.json").write_text(json.dumps(
        lineage(args, subsets, {"interpreter": interpreter.prompt.version, "answering": load_prompt(ANSWERING_PROMPT).version},
                models), indent=1), encoding="utf-8")

    def read(qid: str) -> QuestionReading:
        return interpreter.read_question(bank[qid]["question"], bank[qid]["exploration_chain"] if args.leak else "")

    # Freeze every question reading of the split before any answer exists.
    readings: dict[str, QuestionReading] = {}
    with open(out / "readings.jsonl", "w", encoding="utf-8") as f:
        for qid in ids:
            try:
                readings[qid] = read(qid)
            except ReadingFailed as e:
                f.write(json.dumps({"id": qid, "failed": str(e)}) + "\n")
                print(f"{qid} question reading failed: {e}")
                continue
            f.write(json.dumps({"id": qid, "digest": digest(readings[qid]),
                                "reading": readings[qid].model_dump(mode="json")}) + "\n")
    frozen = hashlib.sha256((out / "readings.jsonl").read_bytes()).hexdigest()
    print(f"question readings frozen, sha256 {frozen}")

    with open(out / "records.jsonl", "w", encoding="utf-8") as f:
        for qid, reading in readings.items():
            ctx = TaskContext(question=bank[qid]["question"])
            try:
                answering.draft(ctx)
            except DraftFailed as e:
                ctx.escalate(f"round 1 produced no draft: {e}")
                save_context(ctx, out / "contexts")
                print(f"{qid} answer failed: {e}")
                continue
            save_context(ctx, out / "contexts")
            for repeat in range(args.repeats + 1):
                try:
                    current = reading if repeat == 0 else read(qid)
                    report = Validator(data, interpreter.for_question(current), experiments=experiments).review(
                        ctx.review_request())
                except ReadingFailed as e:
                    f.write(json.dumps({"id": qid, "repeat": repeat, "failed": str(e)}) + "\n")
                    continue
                f.write(json.dumps({"id": qid, "task_id": ctx.task_id, "repeat": repeat,
                                    "subset": bank[qid]["subset"], "category": bank[qid].get("category"),
                                    "difficulty": bank[qid]["difficulty"],
                                    "label": bank[qid]["label"], "reading_digest": digest(current),
                                    **record(report), "report": report.model_dump(mode="json")},
                                   ensure_ascii=False, default=str) + "\n")
                f.flush()
                print(f"{qid} repeat {repeat}: {record(report)['decision']}")


if __name__ == "__main__":
    main()
