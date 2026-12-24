# Model-backed interpreter

`geoqa/validation/interpreter.py:ModelInterpreter` writes the readings that `Validator` evaluates. It splits review into a part that depends on wording, which a model writes as JSON, and a part that does not, which code checks, assembles and evaluates. [validation.md](validation.md) describes the graph, levels and routes it produces.

## Data flow

question + catalog → question reading (frozen, `digest`) → for each answer: question reading + answer + previews of its cited steps → answer reading → `answer_problems` → `assemble` → `Interpretation` → `Validator`

| File | Holds |
|---|---|
| `geoqa/validation/criteria.py` | The closed expression language of atomic criteria, its evaluation and the reads (`slices`) an expression makes |
| `geoqa/validation/reading.py` | `QuestionReading`, `AnswerReading`, their static checks and `assemble` |
| `geoqa/validation/interpreter.py` | The model sessions, retries on problems, and `for_question`, the `Interpreter` a `Validator` calls |
| `geoqa/validation/prompts/v1.toml` | The instructions both readings follow |

## Two readings

The question reading is written from the question text and the catalog alone, before any answer exists, and never sees a reference answer or solution chain. It holds what any valid answer must meet.

| Field | Meaning |
|---|---|
| `question` | The `QuestionRecord`, the question as an experiment with a purpose |
| `asks` | The parts an answer must address, nested at most `interpreter_max_depth` levels. A part may fix the unit its value is stated in (`expected_unit`) |
| `measures` | For each measure a valid answer reads, the dataset fields that report it as the question means it, and the `scope` of rows it may be read for, field by field. A place the question names is a measure scoped to its name |
| `parameters` | The experiment parameters the question fixes, `radius_m` and `k` (`reading.py:PARAMETERS`) |

The answer reading decomposes each claim into a tree over the claim's own cited steps. A leaf is an atomic criterion, an inner node joins its parts with `all`, `any` or `not`. Review thus recomputes along the path the answer took, so any method the question leaves open can pass, while the question reading constrains the measures, scope and units every path must respect.

## Atomic criteria

A criterion compares the value a claim states with a value computed from cited steps, under one of the comparison rules of `geoqa/validation/compare.py` (`same`, `set`, `count`, `distance`, `stated`). The model writes the computation in the operations of `criteria.py:Expr` only, so it cannot run code of its own. It reads rows only of fields its cited query steps returned, and estimates only of its cited experiments, which the validator reruns.

A criterion may also run experiments of its own (`Leaf.experiments`), specs of the registered methods on datasets the claim's steps read, and read them like steps. This checks what an answer's own steps cannot show, such as that the feature an answer removed was the nearest before removal. The validator runs them as `geoqa/validation/agent.py:OwnExperiment` inputs through its Experiment Agent.

| Operation | Value |
|---|---|
| `const` | A literal, such as a posited growth rate |
| `cell` | The value of one field in the single row a filter selects |
| `sum`, `mean`, `count` | One field over the selected rows |
| `linfit_at` | An ordinary least squares line over the selected rows, evaluated at one point |
| `add`, `sub`, `mul`, `div`, `pow`, `min`, `max`, `abs` | Arithmetic |
| `gt`, `ge`, `lt`, `le`, `count_true` | Conditions and how many hold |
| `argmax`, `argmin`, `labels_where` | The label with the extreme value, or the labels whose condition holds |
| `estimate`, `estimate_count` | One estimate of an experiment by its rank or name, and how many it reports |

A read that finds no single row, a missing field or a missing value raises `Unavailable`, a data-level gap in the evidence. Arithmetic without a value, such as a division by zero, raises `Uncheckable`, a fault of the reading that leaves the check UNKNOWN without a level.

## Termination

Decomposition stops where code says it can. A reading is parsed with pydantic and checked by `question_problems` or `answer_problems`: depth within `interpreter_max_depth`, ids unique, sources in the catalog, reads within the cited steps' fields, filter values of the fields' dtypes. Problems go back to the model as a tool error, and each reading may be submitted `interpreter_max_attempts` times. A question reading that keeps problems raises `ReadingFailed`, since nothing can be checked against it. An answer reading keeps its problems, and each affected claim becomes one UNKNOWN check that names them.

## Assembly

`assemble` builds the graph in [validation.md](validation.md#the-validation-graph) from both readings.

| Node or check | From | Level |
|---|---|---|
| `ask:<id>` | every leaf ask, TRUE when some claim answers it | information |
| `<claim>:unit:<ask>` | a claim answering an ask that fixes a unit | information |
| `<claim>:source:<n>` | every field a criterion takes values of, which must be a source of a measure or a field a measure scopes | information |
| `<claim>:scope:<n>` | every read of a measure's source, whose rows must lie within the measure's scope | information |
| `<claim>:source:<n>`, `<claim>:scope:<n>` for layers | every layer of an experiment a criterion reads, whose dataset and label field must be a measure's source and whose selected features must lie within its scope | information |
| `<claim>:parameter:<n>` | every parameter of such an experiment that the question fixes | information |
| `<claim>:measure` | the AND of the claim's information checks | information |
| `<claim>/<node>` | the claim's tree, criteria as checks | knowledge |
| `<claim>:value` | the claim's tree, requiring `<claim>:measure` | knowledge |
| `<claim>` | the AND of `<claim>:measure` and `<claim>:value` | claim |

A claim that reads the wrong measure thus fails at the information level while its recomputation is BLOCKED, and the answer is refuted with the information level as root cause. A criterion that derives a value takes the inference route. One that reads a recorded cell takes the target route for contemporary and other questions, the condition route for predictions and retrodictions, and the inference route where the purpose leaves only that one (`reading.py:READ_ROUTE`). A coverage check is UNKNOWN rather than FALSE while some claim could not be read, since that claim may answer the part.

## Configuration

| Setting in `configs/settings.toml` | Meaning |
|---|---|
| `interpreter_max_turns` | Model calls per reading |
| `interpreter_max_attempts` | Submissions per reading before its problems stand |
| `interpreter_max_depth` | Deepest nesting of asks and claim trees, leaves included |
| `interpreter_preview_rows` | Rows of each cited step shown to the model |

The `interpreter` role in `configs/llm.toml` chooses the model.

## Known limitations

- Criteria read the estimates of an experiment but not its diagnostics, so a claim about a pre-trend test or a sample size gets no criterion.
- No registered method routes on a network, so the 11 Singapore questions whose reference routes (`experiments/bench/routing.py`) stay UNKNOWN on their routed claims.
- Spatial methods measure lines and polygons at a representative point, so a distance to the nearest point of a long path is not measured.
- An answer must arrive as claims with cited steps. Free text is not split into claims, so answers of agents that record no steps are out of scope.
- Units are compared as words, so a model that names the same unit differently on the two sides produces a false information-level failure.
- `cell` and filters match values exactly, so a year stored as a date does not match a number.
