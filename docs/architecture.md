# Architecture

GeoQA answers questions that city decision makers ask about urban issues, such as how a policy affects traffic flow or how the population structure of a district changes. It looks up existing datasets, runs statistical or logical analysis where a question needs it, and returns answers that are grounded and checkable.

This document fixes the responsibilities of the four agents, how they call each other and where state lives. Each agent's internal algorithms belong to the team that implements it. The contracts that put these boundaries into code are described in [framework.md](framework.md).

## Agents

| Agent | Role |
|---|---|
| Data Agent | The only gateway to the data lake. Every other agent reaches data through it, and it hides storage and query engines from them. |
| Experiment Agent | Runs spatiotemporal statistical experiments, such as difference in differences and regression, and returns results with their methodology. |
| Answering Agent | The orchestrator. Turns a natural-language question into a workflow, calls the Data and Experiment Agents and assembles the answer. |
| Validate Agent | The quality gate. Scores or reviews each answer, and only answers that pass reach the user. |

## Call flow

The Answering Agent receives the question, fetches data through the Data Agent, has the Experiment Agent run analyses, drafts an answer and sends it to the Validate Agent. The Validate Agent may check data with the Data Agent on its own and may send the draft back for revision over several rounds. The Answering Agent delivers only an answer that passes review. If no draft passes within the round limit, the question goes to human review instead of further self-correction, as described in [Answering Agent](#answering-agent) and [Quality assurance loops](#quality-assurance-loops).

```mermaid
flowchart LR
    Q[User question] --> A[Answering Agent]
    A -->|query spec| D[Data Agent]
    A -->|experiment spec| E[Experiment Agent]
    E -->|query spec| D
    A -->|draft| V[Validate Agent]
    V -->|verification query| D
    V -->|review| A
    A -->|passed answer| U[User]
    A -->|round limit reached| H[Human review]
```

## Data Agent

The Data Agent is the only component allowed to read the underlying databases, and it acts as the single instance of the data lake. The Answering, Experiment and Validate Agents never connect to a database directly. The storage scheme or query engine can therefore change without touching any other agent, and every data access passes through one point, where access control, audit logs and caching apply uniformly.

The Data Agent is strictly stateless, for three reasons.

- **Scaling and concurrency.** Three agents call it concurrently. Session memory inside the process would let callers pollute each other's state and would have to be synchronized when instances scale out. Without it, any instance serves any request, so instances can scale out, restart and roll out gradually.
- **Auditability and reproducibility.** Any number in an answer may be questioned. When a query depends only on its explicit arguments, replaying the same query spec at any time gives an explainable, checkable result. The data itself may be updated over time, but what a query means is fixed.
- **Caching.** Agents often issue overlapping queries, such as the Validate Agent rechecking data the Experiment Agent used. Stateless calls with explicit query specs make caching by query content natural.

Its interface has three properties.

- The input is a complete, explicit query spec that names the dataset, fields, filters, time window and aggregation. Every call is independent and idempotent and relies on no context left by an earlier call.
- The output is the data together with provenance metadata, such as the source, the query time and a reference that retrieves the same data again. [Communication and provenance](#communication-and-provenance) explains how this metadata travels.
- A caller that drills down over several queries, such as a total first and then a breakdown by one dimension, carries the context itself in each request, for example the reference returned by the previous query plus the extra filters. The Data Agent does not remember earlier questions.

## Experiment Agent

The Experiment Agent runs spatiotemporal statistical experiments on the data, such as difference in differences and regression, and returns conclusions with their methodology.

It fetches its own data from the Data Agent instead of receiving data from the Answering Agent, for three reasons.

- **One data path.** Every data lake query goes through the Data Agent. If the Answering Agent fetched data and forwarded it, a second access path would open, and later changes would blur which path to use and whether both return the same data.
- **Method knowledge stays inside the method.** The fields a difference in differences needs, such as the treated and control group definitions, the pre and post windows and the covariates, follow from the method itself, so the Experiment Agent knows what to ask the Data Agent for. If the Answering Agent chose the data, statistical knowledge would leak into the orchestration layer, and every new method would require changes there.
- **Freshness and consistency.** Data that the Answering Agent fetches and forwards later may already be outdated, so the analysis would no longer match the Data Agent's authoritative data and could not be reproduced.

The Answering Agent therefore sends an experiment spec, never raw data. A spec holds at least the analysis goal, the treated and control group definitions, the time windows, the hypothesis to test, the required or suggested method and the covariates to control for. The Experiment Agent then queries the Data Agent for the data it needs.

Sometimes the Answering Agent already holds a data snapshot, for example from an exploratory query, and wants the experiment to run on exactly that snapshot so the result can be reproduced. It then passes the Data Agent's snapshot reference instead of the data, and the Experiment Agent exchanges the reference at the Data Agent for the same data. Provenance thus always ends at the Data Agent, and data never changes hands between agents.

The Experiment Agent is stateless as well. Each call is a pure computation from data reference, experiment spec and method to result, and it does not remember earlier experiments. Each result carries its methodology and data sources so that the Validate Agent can check it.

## Answering Agent

The Answering Agent is the orchestrator. It turns a natural-language question about the city into an executable workflow. It decides which data the question needs and whether an experiment is needed, assembles the findings into an answer, and revises the answer when the Validate Agent rejects it.

Unlike the other three agents, it owns the task context, which covers one question from start to delivery.

- The user's original question.
- The workflow steps run so far and their intermediate results, meaning the Data Agent queries issued and the experiments run with their conclusions.
- The current draft.
- Every score or review the Validate Agent has returned.

The Answering Agent holds this context explicitly and passes what each call needs in full, instead of scattering it across the agents it calls. [State management](#state-management) explains why.

**Revision loop.** When the Validate Agent judges a draft inadequate, it returns its review together with the question. The Answering Agent adjusts the workflow to the review, for example by adding queries, rerunning experiments or changing how the answer argues, and submits the new draft for review. This can take several rounds.

**Round limit and human escalation.** The Answering and Validate Agents must not play against each other indefinitely until some draft happens to pass. When the number of revision rounds reaches the limit without a pass, the question goes to human review with the full record of attempts, and no further automatic retry happens. A revision that records no new evidence and draws the same issues as the round before also goes to human review at once, since another round would see the same evidence and feedback. For a system whose answers must be explainable, an answer that passes review but is wrong costs far more than an honest request for human help. The limit is `max_rounds` in `configs/settings.toml`.

## Validate Agent

The Validate Agent is the quality gate. It takes a question and the Answering Agent's answer and returns a score or a review report. Only answers that meet the score threshold, or that the report passes, reach the user.

Its input is the question, the current draft and, during revision rounds, the earlier review reports. Its output is a structured score or report that names each shortfall and the evidence for it, so the Answering Agent can revise accordingly.

It may call the Data Agent. To check independently that the data an answer cites is real and that the data supports the conclusion, the Validate Agent queries the Data Agent itself instead of relying on the Answering Agent's summary of the data. When a draft fails, it returns its review with the question and reviews the revised draft in the next round.

It is stateless. It keeps no session memory, and every call receives the question, the current draft and the earlier feedback as explicit arguments. The Answering Agent passes this context on every call, so the Validate Agent never needs to know which round it is in.

Scoring rests on verifiable facts rather than on persuasive language.

- Every data value the answer cites exists in the Data Agent and matches it.
- The reasoning is consistent, and the data and method support the conclusion without leaps or overreach.
- No important dimension or counterexample is missing.

This matters most when the Validate Agent scores with a language model. If the criteria lean on tone and confident wording, the Answering Agent can learn over time to please the reviewer's style instead of improving its answers. Anchoring scores on checkable facts and reasoning chains is the first defense against this, and [Risks and governance](#risks-and-governance) covers the rest.

## State management

Whether an agent is stateless is two separate questions.

- Does a service instance keep state inside its process? This decides whether instances can scale out, restart or be replaced freely, and whether many callers can call it concurrently and safely.
- Does a task carry context across calls and support several rounds? This decides whether the interaction behaves like a conversation.

The two do not conflict. The Data, Experiment and Validate Agents are stateless services with function-like interfaces. Every call maps inputs to outputs, and no instance remembers earlier rounds. The context that several rounds need, such as the review history between the Validate and Answering Agents, still exists, but it lives outside them as an object the caller passes in full on every call, just as a chat client sends the whole history with every request.

The Answering Agent is the only owner of the task context. On every call to the Data, Experiment or Validate Agent it passes the context that call needs, and none of them remembers what happened before. The stateless services get the scaling and auditability described for the Data Agent, and keeping context in one place means state never has to be synchronized across four components.

## Communication and provenance

Agents pass intents, specs and data references to each other, never raw data. Raw data flows only on the edge between an agent and the Data Agent and never passes through a third agent. Two call relations show the rule.

- The Answering Agent sends the Experiment Agent an experiment spec, and the Experiment Agent fetches its own data, as described in [Experiment Agent](#experiment-agent).
- When the Answering Agent holds a snapshot that later analysis must reuse, it passes the Data Agent's snapshot reference, not the data.

Every Data Agent result carries provenance metadata, at least the source, the query time and a reference that retrieves the same data. The metadata travels upward with the analysis. Experiment results list the data references they used, the Answering Agent keeps these references in the final answer, and the Validate Agent exchanges them at the Data Agent for the same data to check independently. However many agents process or restate the data, it can still be traced to the query it came from.

The rule also enforces the agent boundaries. As long as agents pass intents instead of data, engineering convenience cannot route around the Data Agent as the single data gateway.

## Quality assurance loops

Two loops with different goals assure quality, and neither can replace the other. The online gate decides whether one answer is good enough to deliver. The offline loop makes the system as a whole reach that bar in fewer rounds over time.

The online gate runs before every delivery, whether or not any offline optimization has happened.

question → [draft → review] × at most `max_rounds` → delivered answer, or human review when no draft passes

The offline loop runs on past production records.

- Periodically, such as weekly or after enough records accumulate, it samples past questions, answers and review reports, focusing on failures and borderline cases.
- A reflection process finds systematic failure modes, for example cross-region comparisons that keep skipping normalization, and proposes changes to the Answering Agent's prompts, few-shot examples and workflow templates.
- Each change is validated on a fixed benchmark question set kept apart from production traffic and approved by a person before release. Every release stays versioned, traceable and reversible.
- Its purpose is to build recurring online failures into the Answering Agent itself, so similar future questions need fewer revision rounds on average.

Online revision alone cannot keep lessons for future questions, and offline optimization alone cannot check each answer before delivery.

## Risks and governance

**Reward hacking.** If the Validate Agent scores with a language model and offline optimization targets its score directly, the Answering Agent can learn to please the reviewer's wording preferences instead of improving its answers. The mitigations are scoring criteria anchored on verifiable facts, such as whether cited data exists and whether the reasoning is consistent, regular human spot checks, and human-judged reference answers in the offline benchmark set for calibration. The Validate Agent is then never both the judge and the optimization target.

**Consistency and reproducibility.** The same query replayed at different times gives explainable, checkable results. This requires deterministic query semantics in the Data Agent and complete retention of the provenance metadata (source, query time, snapshot reference), above all when an answer is questioned after delivery.

**Human escalation.** Reaching the round limit always escalates to human review. Who takes over, how the record of attempts is presented and how quickly a person responds are agreed with the business side.

## Decisions owned by each team

Each team settles the details inside its boundary without changing the responsibilities and call relations above.

| Decision | Owner | Contract in code |
|---|---|---|
| Query spec format | Data team with the framework team | `geoqa/contracts/data.py:QuerySpec` |
| Lifetime and invalidation of snapshot references and cache keys | Data team | `geoqa/contracts/data.py:DataRef` |
| Standard fields of experiment specs, including covariates and the treated and control groups | Framework team, which owns the Experiment Agent | `geoqa/contracts/experiment.py:SpecBase`, extended per method as in `geoqa/experiment/methods/did.py:DidSpec` |
| How scores are quantified, and how a review avoids rejecting the same issue repeatedly in similar terms | Validate team | `geoqa/contracts/review.py:ValidationReport` |
| Structure of the task context | Framework team, which owns the Answering Agent | `geoqa/contracts/task.py:TaskContext` |
| Round limit | Framework team | `max_rounds` in `configs/settings.toml` |
| Handling after escalation | Business side with the framework team | `geoqa/pipeline.py:answer_question` returns `Escalated` with the saved `TaskContext` |
