# Framework

The framework layer defines how the four agents talk to each other and runs the online quality gate between drafting and delivery. The agents are owned by different teams, and their roles are described in [architecture.md](architecture.md). Agents that use a language model open sessions through the LLM layer described in [llm.md](llm.md), the Answering Agent in [answering.md](answering.md), the Experiment Agent in [experiment.md](experiment.md) and the Validate Agent in [validation.md](validation.md).

## Contracts

Every message between agents is a type in `geoqa/contracts/`, and every agent interface is a `typing.Protocol` there. Implementations satisfy a protocol structurally and do not inherit from it. A change to a module needs review from every team that co-owns it.

| Module | Defines | Co-owned by |
|---|---|---|
| `data.py` | `QuerySpec`, `DataRef`, `QueryResult`, catalog types, `DataAgent` | framework, Data team |
| `experiment.py` | `SpecBase`, `spec_adapter`, `ExperimentResult`, `ExperimentAgent` | framework, which also owns the Experiment Agent, and Validate team, which receives `ExperimentResult` through `ReviewRequest` |
| `answer.py` | `Claim`, `Answer` | framework, Validate team |
| `review.py` | `QuestionRecord`, `Condition`, `Issue`, `ClaimVerdict`, `EvidenceRequest`, `EvidenceResponse`, `EvidenceService`, `GraphNode`, `ValidationReport`, `ReviewRequest`, `ValidateAgent` | framework, Validate team, and the Data Agent team for `EvidenceService` |
| `task.py` | `Step`, `ModelRun`, `TaskContext`, `Delivered`, `Escalated` | framework |

## Data flow

question → `answer_question` → [Answering appends steps and a draft → Validate reviews a `ReviewRequest` → context saved] × ≤ `max_rounds` → `Delivered` | `Escalated`

`geoqa/pipeline.py:answer_question` runs the loop. In each round a `geoqa/pipeline.py:Answering` implementation records its queries and experiments as steps and adds one draft to the `TaskContext`, the Validate Agent reviews the draft, and `geoqa/store.py:save_context` writes the context as one JSON file per task under the runs directory. A passing review ends the task with `Delivered`. Reaching the round limit without a pass, a round whose Answering raises `geoqa/pipeline.py:DraftFailed`, or a revision round that records no new step and draws the same issues as the round before ends it with `Escalated`, which hands the full record to human review. The reason goes into `TaskContext.escalation` and the context is saved once more. `geoqa/store.py:load_context` reads a saved context back.

## Configuration

`geoqa/config.py:load_settings` reads `configs/settings.toml`.

| Key | Default | Meaning |
|---|---|---|
| `max_rounds` | `3` | Draft and review rounds allowed before a task escalates |
| `max_turns_per_round` | `20` | Model calls the Answering Agent may make in one round before the task escalates |
| `preview_rows` | `20` | Rows of a query result the Answering Agent shows its model |
| `runs_dir` | `"runs"` | Directory that holds one saved `TaskContext` per task, as `<task_id>.json`, relative to the working directory |

## Design decisions

**Contracts are immutable and reject unknown fields** (`geoqa/contracts/base.py:Contract`). Messages come from other teams and from model output, so a misspelled field fails at the boundary instead of being dropped, and a message cannot change after another agent has read it. The same reasoning rejects inputs whose meaning would otherwise be guessed downstream, such as invalid GeoJSON in a `SpatialFilter` or a `QuerySpec` that sets both `fields` and `aggregate`.

**Only the Data Agent touches raw data.** Other agents pass a `QuerySpec` or a `DataRef` and fetch data themselves. Provenance therefore always ends at one Data Agent call, and the Validate Agent can re-fetch exactly what an answer cites.

**File formats stay inside the Data Agent.** Callers receive a `DataFrame` for tables and a `GeoDataFrame` with a CRS for vector data, whatever the source file was, so storage can change without touching any caller.

**`catalog` and `describe` come before `query`.** A caller can only write a valid `QuerySpec` once it knows the dataset names, fields, units, time field, coverage and CRS.

**Experiment specs cross the boundary as JSON.** Each method subclasses `SpecBase` with its own `method` literal, and `geoqa/contracts/experiment.py:spec_adapter` builds the validator and JSON Schema over the registered subclasses. Adding a method changes neither the contracts nor any caller.

**Answers are claims that cite step ids.** Every `Claim` lists the steps behind it, so review checks cited data and results rather than wording, which leaves less room for an answer to win by persuasion alone.

**`ReviewRequest` is narrower than `TaskContext`.** The Validate Agent receives the question, the draft, the evidence the claims cite and the earlier reports, and never the drafting process.

**`TaskContext` is append-only and saved every round.** Its `add_*` methods allow one draft and one review per round and reject claims that cite unknown steps. The saved file is the complete record for human review and for offline analysis of past tasks, including the model runs behind each round and the reason for any escalation.

**The quality gate is deterministic code.** The round limit and escalation live in `answer_question`, outside any agent, so no drafting strategy can bypass them. An Answering implementation that cannot draft raises `DraftFailed` rather than retrying without bound, and the gate escalates.

**Agents are stateless and called in-process and synchronously.** Teams deliver Python packages into this repository, and every call carries its full input, so any instance can serve any call and replaying an input reproduces its result.

**`DataAgent` reports bad requests with `KeyError` and `ValueError`.** An unknown dataset raises `KeyError` and an invalid spec raises `ValueError`, so a caller can return the error to whoever wrote the spec and treat any other exception as an infrastructure failure.

**The conformance suite is the acceptance test for Data Agent implementations.** `tests/contract/` checks that `catalog` and `describe` agree, that the same spec returns the same data, that fetching a returned `DataRef` reproduces it, the `KeyError` and `ValueError` convention, the declared CRS on vector results, and that time and spatial filters restrict rows. It reads datasets from the implementation's own catalog, and an implementation joins by adding a factory to `IMPLEMENTATIONS` in `tests/contract/conftest.py`.

## Test stand-ins

`tests/fakes.py:FakeDataAgent` serves the small csv and geojson datasets in `tests/fixtures/` from memory. `urban_chunks.csv` is synthetic and reproduces the label counts of the kindergarten review case. `kindergartens.geojson` and `planning_areas.geojson` are data.gov.sg snapshots under the Singapore Open Data Licence, trimmed to the fields and areas the tests use, with the Jurong East boundary repaired by `shapely.make_valid`. `tests/fakes_scripted.py` holds scripted Answering and Validate stand-ins that return preset drafts and verdicts, so the gate runs end to end without a model or another team's code. The Answering Agent's own stand-ins are listed in [answering.md](answering.md#testing).

## Known limitations

- Payloads are tables and vector data only. Raster grids and text documents have no `QueryResult` form.
- A `QuerySpec` filters and aggregates a single dataset, so spatial joins across datasets cannot be expressed.
- `FakeDataAgent` keeps no snapshots, so its `DataRef`s reproduce data only because its fixtures never change.
