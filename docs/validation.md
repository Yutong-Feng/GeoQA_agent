# Validate Agent

`geoqa/validation/agent.py:Validator` implements `geoqa/contracts/review.py:ValidateAgent`. It reads the question as a spatio-temporal experiment with a purpose, checks each claim at the data, information and knowledge levels from evidence it obtains itself through the Data Agent, and passes the answer only when every claim is shown to be TRUE. Its place in the quality gate is described in [framework.md](framework.md) and its role in [architecture.md](architecture.md#validate-agent).

The framework follows Scheider and Verstegen, "What Is a Spatio-Temporal Model Good For?" (COSIT 2024, doi:10.4230/LIPIcs.COSIT.2024.7). An answer stands in for an experiment, so whether it is valid depends on the question it answers and what that question is for.

## Layers

`geoqa/validation/` sits beside `geoqa/answering/` and `geoqa/experiment/` and holds the agent itself. Everything that depends on a particular benchmark or on how a question is read lives outside it and is passed in.

| Layer | Where | Holds |
|---|---|---|
| Contract | `geoqa/contracts/review.py` | `QuestionRecord`, `GraphNode`, `ValidationReport`, the `EvidenceService` protocol, shared with the Answering Agent |
| Validation graph | `geoqa/validation/graph.py` | nodes, three-valued composition, gating by requirements, roles, cycle detection |
| Agent | `geoqa/validation/agent.py` | `Check`, `Interpretation`, `Validator`: route rules, building and evaluating the graph, obtaining evidence, reuse across rounds |
| Comparison and scoring | `geoqa/validation/compare.py`, `geoqa/validation/scoring.py` | tolerance rules for stated against computed values, and metrics of the validator against external labels |
| Interpreters | passed to `Validator`: the model-backed `geoqa/validation/interpreter.py:ModelInterpreter` ([interpreter.md](interpreter.md)), or the hand-written readings in `experiments/` | the reading of a question and its claims into checks and nodes |
| Evidence | `geoqa/contracts/data.py:DataAgent`, `EvidenceService`, both passed in | any Data Agent, such as `geoqa/data_agent/service.py:SingaporeDataAgent` or an in-memory one |

An interpreter backed by a model opens its session through `geoqa/llm/config.py:SessionFactory`, so the agent itself imports no vendor SDK.

## Data flow

`ReviewRequest` → interpreter → `QuestionRecord` + `Check`s + `Node`s → reject checks on routes the purpose leaves unavailable → complete the validation graph → evaluate it from the answer down, reusing the previous review's verdict for every unchanged check and obtaining each distinct input once (`DataAgent.fetch` for a cited step, `DataAgent.query` for the validator's own query, `EvidenceService.resolve` when that query fails) for the checks it reaches → `ValidationReport` with the graph

The interpreter is a function from the request to an `Interpretation`, passed to `Validator` as an argument. It holds the semantic part of review, reading the question as an experiment, each claim as what it states and measures, and how the obligations depend on each other. The validator holds the part that must not depend on wording, which is enforcing the routes, evaluating the graph, obtaining evidence and running the tests.

## The validation graph

`geoqa/validation/graph.py` defines the graph and its evaluation, and `ValidationReport.graph` returns it with a status per node, root first. A check node also carries its `inputs`, as dataset names or cited steps, its `observed` text and, for a comparison, its `predicate`, so the graph shows what each leaf measured, from which data and against what.

| Kind | Stands for | Made of |
|---|---|---|
| answer | Whether the answer is valid for the question, the root | every node and answer-level check that nothing contains or requires |
| obligation | What the question requires, such as an unambiguous anchor or a computed objective for every candidate | checks or other nodes |
| claim | One claim of the answer | its checks, or the nodes the interpreter gives it |
| check | One atomic `Check` | nothing |

An inner node joins its children with three-valued AND (`all`, also read as for-all over a set of children), OR (`any`, there-exists) or NOT. A node may require other nodes. When a requirement is not TRUE the node is BLOCKED, its children are never evaluated and no evidence is fetched for them, so the report names the failed requirement as the root cause. A node named only as a requirement is a precondition of what requires it, so it reaches the answer only through those nodes.

| Status | Meaning | Counts for the parent as |
|---|---|---|
| TRUE, FALSE, UNKNOWN | The three-valued verdict | itself |
| BLOCKED | A requirement is not TRUE | UNKNOWN |
| DEFERRED | The node cannot be observed at review, such as a prediction's target | not counted |

A diagnostic node or check is evaluated and reported but not counted, such as a backtest of a forecast or the number of treated units of an experiment. A deferred check records what to verify once the target exists, so it may name a route the purpose leaves unavailable at review. Without nodes from the interpreter, every claim is the AND of its checks and the answer the AND of its claims and answer-level checks.

## The question as an experiment

`geoqa/contracts/review.py:QuestionRecord` holds the interpreter's reading, and the report returns it so the Answering Agent and a human reviewer see what the review rests on.

| Field | Meaning | Kindergarten example |
|---|---|---|
| `measure` | What the question asks to be measured | number of kindergartens |
| `controls` | What the measure is taken for or from | Jurong West planning area |
| `extent` | Spatial extent | Singapore |
| `time` | Time of the target experiment | now |
| `conditions` | Experiments the question conditions on, each factual, counterfactual or projected | none |
| `purpose` | One of five purposes, from the time of the target relative to its conditions and whether they are observed or posited | contemporary inference |

## Validity levels and routes

Every check and every issue belongs to one level.

| Level | Holds when | Typical failure |
|---|---|---|
| data | The cited symbols can be read and interpreted | A cited step cannot be replayed, a field has no shared definition |
| information | The answer reports the measure the question asks for | Listings reported for a question about kindergartens |
| knowledge | The claim is justified by experiment or inference | The stated figure differs from the data, or the data measures something other than what the claim states |

A knowledge-level check takes one of three routes, numbered as in section 4 of the paper.

| Route | Paper | What the check does |
|---|---|---|
| `target` | 3.1 | Measures the target experiment the answer stands in for, such as counting distinct kindergarten sites directly |
| `condition` | 3.2 | Checks the experiment that supplies the conditions, such as replaying the cited query and comparing the stated figures |
| `inference` | 3.3 | Checks the step from conditions to claim, such as whether a count of listings supports a count of kindergartens |

The purpose decides which routes can be checked when the answer is reviewed (`geoqa/validation/agent.py:ROUTES`). The validator rejects a check on any other route, since its verdict would rest on evidence that cannot exist yet.

| Purpose | Question form | Routes available at review |
|---|---|---|
| contemporary inference | What is E now, given that C is now | target, condition, inference |
| prediction | What will be E, given that C is now | condition, inference. The target can be measured once it has happened |
| retrodiction | What could have been E, given that C is now | condition, inference. A past experiment cannot be rerun |
| projection | What would be E, if C were | inference. The condition is posited, and the target exists only if it is realised |
| retrojection | What should be E now, so that G will be | inference, including the objective and the search |
| other | None of the five forms, such as a yes/no check of one record | target, condition, inference. Nothing in the question is unobservable or posited |

## Checks

A `geoqa/validation/agent.py:Check` is one atomic test that a claim implies, or that the answer as a whole must meet when its `claim_id` is None.

| Field | Meaning |
|---|---|
| `level`, `route` | Where the test sits in the framework. Only knowledge checks take a route |
| `inputs` | Name → a cited step id, which the validator replays, or a `QuerySpec` or `OwnExperiment`, which it runs itself |
| `test` | Maps the obtained evidence, keyed like `inputs`, to whether the claim holds |
| `comparison` | In place of `test`, a `geoqa/validation/compare.py:Comparison` of the stated value with one computed from the evidence |
| `category`, `detail` | The `Issue` reported when the test is FALSE, with the check's level and route |
| `check_id`, `role` | The check's node id in the graph, and whether it is required, diagnostic or deferred |
| `observe` | Optional. Maps the obtained evidence to a short text of what it showed, reported as the node's `observed` |

A comparison writes the test as data, so the report's `GraphNode.predicate` shows the stated value, the computed value and the rule beside the verdict. Its rules are the tolerances fixed on the development sample.

| Op | Holds when |
|---|---|
| `same` | Both name the same record or code, ignoring case, spaces and punctuation |
| `set` | Both list the same records or codes, in any order |
| `subset` | Every computed record or code is among the stated ones, and at least one is computed |
| `count` | The counts are equal |
| `distance` | The distances differ by at most 5% or 25 m, whichever is larger, which absorbs projection and point placement |
| `stated` | A value read or summed from data fields matches to the precision it is stated with |

A step's `DataRef` is replayed through `fetch` rather than trusted, so a claim is checked against what the Data Agent returns now for the same reference. An `ExperimentResult` is rerun from its recorded spec by the `ExperimentAgent` passed to `Validator`, and without one every check on it is UNKNOWN. A check with no inputs tests the reading itself, as information checks usually do.

A comparison's compute function raises `Unavailable` when the replayed evidence lacks what it reads, which counts as missing evidence, and `Uncheckable` when it has no value on the evidence, which leaves the check UNKNOWN with an issue that has no level.

## Verdicts

| Verdict | When |
|---|---|
| TRUE | Every check on the claim ran and held |
| FALSE | At least one check ran and failed |
| UNKNOWN | No check failed, but an input could not be obtained or no check covers the claim |

Verdicts join with three-valued AND (`geoqa/validation/agent.py:combine`). The report passes only when every claim and every answer-level check is TRUE, and `ValidationReport` rejects a passing report that holds a FALSE or UNKNOWN claim. Each `ClaimVerdict` lists the `DataRef`s the validator obtained for that claim, so a reader can replay the review.

## Missing evidence

How a Data Agent failure is classified decides whether review can continue.

| Outcome | Classified as | Effect |
|---|---|---|
| The query runs and returns no rows | data | The test sees an empty frame and decides |
| The Data Agent or Experiment Agent raises `KeyError` or `ValueError`, a step is not cited, or a comparison finds no row it reads | missing evidence | The check is UNKNOWN, with one data-level `Issue` and one `EvidenceRequest` per claim and gap |
| Any other exception | infrastructure failure | Propagates out of `review` |

## Asking for evidence

The validator asks before it gives up. When one of its own queries fails and `Validator` holds an `EvidenceService`, it sends an `EvidenceRequest` naming the check, the gap and the failed queries, and waits for an `EvidenceResponse` within the same review.

`EvidenceService` → `EvidenceResponse(status, results)` → each found result enters the review's evidence → the check runs on it

| Reply | Meaning | Effect |
|---|---|---|
| `complete` | every query answered | the check runs, and no request stays open |
| `partial` | some answered | the check runs if nothing else is missing, otherwise it is UNKNOWN |
| `unavailable` | none answered | the check is UNKNOWN |

A check that stays UNKNOWN leaves its request in the report, with the reply in `status`, so the Answering Agent sees which gaps the Data Agent already could not close and can cite other data or narrow the claim instead of querying again. A cited step that cannot be replayed is the answer's own evidence, so its request goes to the Answering Agent alone, with `status` None. Each failed input is asked for once per review, and `request_budget` caps the requests one review sends.

The service is a protocol, so the Data Agent that owns the data lake implements it. A Data Agent that can find a dataset under another name, load a table its catalog lacks or recompute a field settles what the validator's fixed query could not.

## Re-checking a revision

A check's verdict depends on what it tests, on the claim it tests and on its inputs, and `GraphNode.key` is a digest of those, a comparison entering by its rule, stated value and formula. A cited step enters by its recorded output, since a `DataRef` reproduces its data exactly. On a revision round the validator reads the previous report from `ReviewRequest.history`, and a check whose key matches a TRUE or FALSE check there keeps that verdict, with `reused` set, without obtaining any evidence. A reworded claim or a new citation changes the key, so exactly the checks a revision touches run again, and the graph above them is re-evaluated as usual. An UNKNOWN check always runs again, since its evidence may now exist.

## The revision loop

`geoqa/pipeline.py:answer_question` runs the loop within one task. The Answering Agent's revision message holds the reading, each issue with its level and route, and the open evidence requests with the Data Agent's reply, and prompt `v2` says how to revise at each level. Narrowing a claim to what its evidence measures counts as a revision, as when "15 kindergartens" becomes "15 records holding the label".

| Stop | Outcome |
|---|---|
| The review passes | `Delivered` |
| A revision records no new step and draws the same issues as the round before | `Escalated` |
| `max_rounds` drafts fail | `Escalated` |
| The Answering Agent cannot draft | `Escalated` |

## Scoring the validator

`geoqa/validation/scoring.py:record` reduces a report to one row: the decision, each level's three-valued AND of its required checks, the levels and routes of the root causes, the number of checks per status and the open evidence requests. The decision keeps three values, `pass`, `refute` and `abstain`, since an answer held for missing evidence has not been shown wrong.

`metrics` compares rows with a `Label` per answer that comes from outside the validator, such as the benchmark's reference answer or a mutation whose broken level is known by construction.

| Metric | Definition | Better |
|---|---|---|
| `catch_rate` | P(not pass \| invalid) | higher |
| `refute_rate` | P(refute \| invalid) | higher |
| `false_alarm_rate` | P(not pass \| valid) | lower |
| `abstain_rate` | P(abstain) | lower, at equal catch rate |
| `selective_accuracy` | P(decision agrees with the label \| pass or refute) | higher |
| `level_hit_rate` | P(the label's level is a root-cause level \| invalid, level known, not pass) | higher |

The labels decide the score, so they must not come from the validator or from whoever wrote its readings after seeing the answers. Readings are fixed before the answers they judge are generated, and thresholds are tuned on one split and reported on another.

## Design decisions

**Requirements gate rather than join.** A claim that rests on a failed precondition is BLOCKED instead of FALSE. Its own figures may well be right, as when an answer computes the nearest exit correctly from one of two candidate map points, and the report then names the precondition as the shortfall instead of refuting the claim.

**The question is read before the claims.** The information level compares the answer with the question, so a claim that is true of its data can still fail because it answers a different measure. A reading of the question is also what decides which knowledge routes exist.

**Evidence is obtained per review, not per check.** Several checks usually read the same step. Obtaining each distinct input once keeps the Data Agent calls proportional to the evidence and records each ref once per claim.

**The validator asks the Data Agent, and the Answering Agent repairs its citations.** A failed query of the validator's own is a gap in the review, which the service that owns the data can close at once. A citation that cannot be replayed is a gap in the answer, which only its author can repair.

**Verdicts are reused by what they depend on, not by node id.** A node id is the interpreter's name for a check and may survive a change in what it tests, while the key changes with the claim and the inputs.

**Infrastructure failures are not verdicts.** A Data Agent outage says nothing about whether a claim is true, so it propagates instead of turning claims UNKNOWN, as with every other agent in the repository.

**A claim no check covers is UNKNOWN.** Passing an answer requires positive evidence for each claim, so an interpreter that skips a claim cannot pass it by omission.

## Testing

`tests/validation/scripted.py` holds a scripted interpreter for the kindergarten case in `tests/fixtures/kindergarten_review_cases.json`, whose question is the SQL itself and so asks for labelled chunks. Calling the chunk counts kindergartens fails at the information level, since the question asks for chunks, and on the inference route, since the query counts chunks. `tests/validation/test_scoring.py` checks the metrics against a hand count. `tests/validation/test_compare.py` covers each comparison rule and what a comparison shows and reuses in the report. `tests/validation/test_evidence.py` covers the three replies of the evidence service, the request budget and the reuse of unchanged verdicts. `tests/validation/test_agent.py` covers both review cases, a revision that passes in the second round, unreplayable evidence that escalates and the route rules.

`tests/validation/test_criteria.py` compares each operation of the criteria language with a naive computation. `tests/validation/test_reading.py` assembles readings over the small national tables of `tests/validation/national.py` and covers a measure at purchasing power parity refuted at the information level, two valid population methods that both pass, a fit outside the fixed years, a value the cited steps lack, a unit the question does not ask for, an unanswered part, a claim that could not be read, and the static problems of both readings. `tests/validation/test_spatial_reading.py` covers criteria over experiment steps, the wrong layer, anchor and parameter, and a removal checked by an experiment of the validator's own. `tests/validation/test_interpreter.py` drives `ModelInterpreter` with scripted sessions, `tests/validation/test_rerun.py` covers rerunning experiments, and `tests/validation/test_national_snapshots.py` runs the teaser question on the real snapshots when they are downloaded. `tests/validation/test_live.py` runs the interpreter on real models and is deselected by default.

`tests/validation/sites.py` runs the same mechanism on the data.gov.sg kindergarten listings in `tests/fixtures/kindergartens.geojson`, inside the URA Master Plan 2019 planning areas in `tests/fixtures/planning_areas.geojson`. The question asks for kindergartens, and the interpreter takes a site, one postal code, as their indicator. Jurong West has 29 listings at 25 sites. `tests/validation/test_sites.py` covers a claim of 29 kindergartens that the target route refutes and a revision citing a new site-level step fixes, a count of 8 in Jurong East that is right only because it has as many sites as listings, and a true count of listings that does not answer the question.

## Known limitations

- The model-backed interpreter has its own limitations, listed in [interpreter.md](interpreter.md#known-limitations).
- Sites are counted by postal code, which merges two kindergartens at one address and splits none.
- A check's test, and the compute function of a comparison, are Python callables, so they cannot cross a process boundary. A comparison logs its rule and both values, a free-form test only its verdict and `observed` text.
- The reuse key hashes a check's id, `detail`, inputs and comparison rule, stated value and formula, but not a test function or a compute function without a formula, so an interpreter that keeps all of those and changes such a function reuses a stale verdict.
- The repository has no `EvidenceService` beyond the protocol and the test double in `tests/validation/test_evidence.py`.
- The stall rule compares issues as written, so a validator that rewords the same issue keeps the loop going until `max_rounds`.
- Issues list root causes only. A BLOCKED claim appears in the graph and as an UNKNOWN verdict, and a failed diagnostic only in the graph, not as issues of their own.
