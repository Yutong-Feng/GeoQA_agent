# Experiments

`experiments/` evaluates the Validate Agent on the Singapore, World Bank and Our World in Data questions of the geoanswer benchmark. It is separate from `geoqa/` because it reads benchmark files, frozen hand readings and external answers that the agents never see at run time. The scripts import `geoqa` and `tests/fakes.py` from the repository root.

## Evidence comes from the question's own data source

Every benchmark question names the files its answer is computed from, in `data_source` for the current release and in `sources` and `evidence` for the older new200 bank. The experiments load exactly those files from the pinned benchmark snapshot into an in-memory Data Agent (`experiments/real/snapshot.py:snapshot_agent` and the agent `experiments/eval/run_eval.py` builds, both on `tests/fakes.py:FakeDataAgent`) and pass it to `Validator` as its `DataAgent` and `EvidenceService`.

The Data Agents of `experiments/bench/` instead hold every snapshot of their subsets, since the model-backed interpreter must find the measures in the catalog rather than in the files a question names. `singapore.py:SingaporeSnapshots` loads each file on first use, reshapes SingStat tables to one row per series and period, flattens KML attributes and lists the values of low-cardinality text fields in their descriptions.

No retrieval Data Agent sits between the validator and the data. A verdict then depends only on the claims, the interpreter and the named files, so the validator's catch rate and false alarm rate carry no retrieval errors, and a run is reproducible from the snapshot alone. The cost is that the experiments do not test whether a Data Agent finds the right files. A claim that cites a file outside the named ones fails its data-level check, because the in-memory agent does not hold that file.

The Data Agent interface stays the integration point. `geoqa/contracts/data.py:DataAgent` and `geoqa/contracts/review.py:EvidenceService` are what `Validator` depends on, and `geoqa/data_agent/service.py:SingaporeDataAgent` implements `DataAgent` over the same Singapore files through a TOML catalog, so it can replace the in-memory agent without changes to the validator. The QTroute `/ask` proxy in `geoqa/data_agent/ask.py` answers questions, so it is a system under test rather than an evidence source.

## LLM access

The interpreters in `experiments/cases/`, `experiments/eval/` and `experiments/real/` are hand-written readings and rules, which serve as reference readings. `experiments/bench/run.py` runs the model-backed interpreter of [interpreter.md](interpreter.md) and the Answering Agent. Model-backed steps open sessions through `geoqa/llm/config.py:SessionFactory` under a role of their own in `configs/llm.toml`, which keeps the vendor and model a configuration choice and lets an ablation reroute one role. Keys stay in the gitignored `secrets/api_keys.toml`, as [llm.md](llm.md) describes.

## Layout

| Directory | What it holds | Writes |
|---|---|---|
| `experiments/get_data.py` | Downloads the benchmark at a pinned Hugging Face revision into the gitignored `data/` | `data/geoanswer_v2/`, `data/geoanswer_main/`, `data/geoanswer_bench/` |
| `experiments/cases/` | 28 hand-built cases across the five purposes, each with an independent expected verdict, including the validator's own experiments | `catalog_results.json`, `cases_results.json` |
| `experiments/eval/` | Validator evaluation on the current release: question audit (purpose from the benchmark label, else the question form, else `other`) and sampling, frozen readings of a development and a held-out split, rule-based error injection, the error-size curve, and claims of external answers | `eval_dev.json`, `eval_test.json`, `curve_dev.json` |
| `experiments/eval/run_old.py` | Validator evaluation on the stored QTroute answers to the new200 bank, scored against the bank's reference results | `data/old_eval.json` |
| `experiments/real/` | The new200 snapshot Data Agent, the interpreter of its five task types, and `check_spatial.py`, which compares the spatial experiment methods with the bank's reference results | `real_results.json` |
| `experiments/bench/` | The three subsets of the paper's benchmark: Data Agents over the Singapore (`singapore.py`) and national (`national.py`) snapshots, question loading and a split per data source, difficulty and purpose (`questions.py`), the routed Singapore questions (`routing.py`), and a run of the model-backed interpreter and the Answering Agent that freezes every question reading of a split before drafting answers, with a leakage ablation (`--leak`) and repeated readings (`--repeats`) | `readings.jsonl`, `contexts/`, `records.jsonl`, `lineage.json` in the given directory |
| `experiments/platform/` | The review browser page built from the results above | `validation_platform.html`, gitignored |
| `experiments/figure/` | The framework figure | `*.svg` |

## Freezing

Labels never come from the validator, and every reading is fixed before the answers it is scored on are read.

| What | How it is frozen |
|---|---|
| Benchmark files | `get_data.py:REVISION` and `BENCH_REVISION` pin the Hugging Face commits, because the benchmark edits question wording and adds questions over time |
| Model readings | `bench/run.py` writes every question reading of a split with its digest and prints the file's digest before any answer is drafted. `lineage.json` records the commit, the diff, the untracked files, the data hash, the seed, the prompt version and the models |
| Sample | `sample.py` draws a fixed number of bundled questions per difficulty with a fixed seed, before any reading is written |
| Readings | `run_eval.py` prints a digest of the reading modules of a split, and `heldout_frozen.txt` records when the held-out digest was fixed |
| External claims | `api_frozen.txt` records the digests of the splitting rules and of the claims of `api_claims.py` and `old_claims.py` |
| Errors | `run_eval.py` applies its mutation rules with a fixed seed after the readings are frozen |

A frozen module is never edited, because its digest covers its whole source text.

## Run

From `experiments/`, after `pip install -e ".[dev]"` and `pip install scipy huggingface_hub` at the repository root:

| Command | Result |
|---|---|
| `python get_data.py` | benchmark under `data/` |
| `cd cases && python run_catalog.py catalog_results.json` | 28 of 28 cases match their expected verdict |
| `cd eval && python run_eval.py dev eval_dev.json` | development split metrics per mutation |
| `cd eval && python run_eval.py test eval_test.json` | held-out split metrics, run once per frozen digest |
| `cd eval && python curve.py dev curve_dev.json` | catch rate against relative error size |
| `cd eval && python run_old.py ../../data/old_eval.json` | new200 external answers, metrics per task type |
| `cd platform && python build.py` | review browser page |
| `cd eval && python fetch_api.py gold` | reference answers from the question service, which needs `GEOQA_QUESTION_SERVICE_URL` |

## Known limits

- Readings and claim splits are written by hand, so the interpreter and the label rule share an author. The 20% independent re-split drawn by `old_resplit.py` measures how much the verdicts depend on that split.
- The in-memory Data Agent serves only the files a question names, so a correct answer that uses another file is judged at the data level as unreadable.
