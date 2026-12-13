# Answering Agent

`geoqa/answering/agent.py:AnsweringAgent` implements `geoqa/pipeline.py:Answering` with a tool-calling model. It is the only agent that calls a model, and it reaches data only through the Data Agent and the Experiment Agent. The quality gate around it is described in [framework.md](framework.md), and the model sessions in [llm.md](llm.md).

## One round

`draft(ctx)` → open a session for role `answering` → opening message → [model turn → tool calls → results] × ≤ `max_turns_per_round` → `submit_answer` adds the draft

Every round opens a fresh session. The opening message holds the question and one line per step of earlier rounds, from `geoqa/answering/preview.py:summarize`. On a revision round it also holds the previous draft, the latest review's reading of the question, its issues with their validity level and route, and its open evidence requests with the Data Agent's reply where the reviewer asked it, and new claims may cite the earlier steps. `TaskContext` is the record of the task, so the opening rebuilds what a round needs from it, and no transcript grows across rounds.

## Tools

| Tool | Arguments | Effect |
|---|---|---|
| `list_datasets` | none | `DataAgent.catalog` |
| `describe_dataset` | `dataset` | `DataAgent.describe` |
| `query_data` | a `QuerySpec` | `DataAgent.query`, records the `DataRef` as a step, returns the step id and a preview |
| `run_experiment` | `spec`, any spec in `ExperimentAgent.spec_schema()` | `ExperimentAgent.run`, records the `ExperimentResult` as a step, returns the step id and a preview |
| `submit_answer` | an `Answer` | `TaskContext.add_draft`, which ends the round |

Argument schemas come from the contracts and from `spec_schema`, so a new experiment method or `QuerySpec` field reaches the model without a change here. The experiment spec sits under a `spec` property because vendors require an object at the root of a tool schema, and a schema over several methods is a `oneOf` (`geoqa/answering/agent.py:experiment_parameters`).

Arguments are validated with pydantic. A `KeyError` or `ValueError` from validation, the Data Agent, the Experiment Agent or `add_draft` goes back to the model as a `ToolResult` with `is_error=True`, so it can correct the call. Pydantic validation errors and JSON decoding errors are `ValueError`s. Any other exception is an infrastructure failure and propagates.

## Previews

Data reaches the model only as text from `geoqa/answering/preview.py`.

| Output | Preview |
|---|---|
| Table | row and column counts, dtypes, the first `preview_rows` rows |
| Vector data | the same, with geometry types, CRS and bounds in place of the geometry column |
| Experiment | estimates, CI level, diagnostics and methodology as JSON |

Coordinates are left out because they cost many tokens and claims rarely cite them. A result longer than `preview_rows` says so, and the system prompt steers the model toward filters and aggregates whose results fit.

## Ending a round

| The model | Outcome |
|---|---|
| calls `submit_answer` and the draft is accepted | the round ends, even when the turn hit the token limit |
| ends a turn with text only | it is told to call `submit_answer`, which costs a turn |
| refuses | `DraftFailed` |
| hits the token limit without an accepted answer | `DraftFailed` |
| makes `max_turns_per_round` calls without an accepted answer | `DraftFailed` |

`answer_question` turns `DraftFailed` into `Escalated`, with `round <r> produced no draft: <reason>` in `TaskContext.escalation`. A failed round keeps its steps in the saved context.

## Records

Each round appends a `ModelRun` to `TaskContext.model_runs`, also when the round fails. It holds the profile that served the `answering` role, the model ID of that profile, the prompt version, the number of model calls and the summed input and output tokens.

## Prompts

`geoqa/answering/prompts/<name>.toml` holds every instruction the model reads, and `AnsweringAgent(prompt=<name>)` selects one file, `v2` by default. `v2` adds the reviewer's reading, its evidence requests and how to revise for each validity level to `v1`.

| Key | Content |
|---|---|
| `system` | system prompt |
| `round` | template that opens every round, with `$question` and `$steps` |
| `revision` | template appended on revision rounds, with `$draft`, `$issues`, `$reading` and `$requests` |
| `nudge` | message sent after a text-only turn |
| `tools` | one description per tool |

The recorded version is the file stem and the first 8 hex digits of the SHA-256 of the file, such as `v1@1a2b3c4d`, so a run can always be traced to the exact text. A changed prompt goes into a new file, which keeps old versions available for comparison. `tests/answering/test_agent.py:test_every_prompt_file_builds_an_agent` renders every file.

## Configuration

`max_turns_per_round` and `preview_rows` live in `configs/settings.toml` and are listed in [framework.md](framework.md#configuration). The profile comes from the `answering` role in `configs/llm.toml`, and `SessionFactory.with_roles({"answering": ...})` reroutes it for an ablation.

## Testing

`tests/answering/scripted.py` holds `ScriptedSession`, which plays preset model replies and records every turn it receives, `ScriptedSessions`, which stands in for `SessionFactory`, and `FakeExperimentAgent`, a one-method Experiment Agent over the Data Agent. `tests/answering/test_live.py` runs one real round per profile under the `live` marker, which `pyproject.toml` deselects by default because it costs money.

```bash
.venv/bin/python -m pytest -m live tests/answering -k claude-flagship
```

## Known limitations

- A revision round sees earlier query results only through their specs and the claims of the previous draft. Seeing the rows again takes a new query.
- Previews bound rows, not columns or cell length, so a query selecting every field of a wide table gives a wide preview.
- The turn budget bounds model calls, not tool calls, and one turn may make any number of calls.
- `pyproject.toml` declares no package data, so the prompt files are found only from the source tree or an editable install.
