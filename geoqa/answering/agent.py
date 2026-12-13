"""Answering Agent: one tool-calling model session per round over the Data and Experiment Agents."""

import hashlib
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Any

from geoqa.answering.preview import preview_experiment, preview_frame, summarize
from geoqa.contracts.answer import Answer
from geoqa.contracts.base import Contract
from geoqa.contracts.data import DataAgent, QuerySpec
from geoqa.contracts.experiment import ExperimentAgent
from geoqa.contracts.task import ModelRun, TaskContext
from geoqa.llm.base import ToolCall, ToolResult, ToolSpec
from geoqa.llm.config import SessionFactory
from geoqa.pipeline import DraftFailed

ROLE = "answering"
PROMPTS = Path(__file__).parent / "prompts"


@dataclass(frozen=True)
class Prompt:
    """The instructions the model reads, from one file in `PROMPTS`.

    Attributes:
        version: File stem and the first 8 hex digits of the SHA-256 of its bytes.
        system: System prompt.
        round: Template that opens every round, with `$question` and `$steps`.
        revision: Template appended on revision rounds, with `$draft`, `$issues`, `$reading`
            and `$requests`.
        nudge: Sent when the model ends a turn without calling a tool.
        tools: Tool name -> description.
    """

    version: str
    system: str
    round: str
    revision: str
    nudge: str
    tools: dict[str, str]


def load_prompt(name: str) -> Prompt:
    """Reads `PROMPTS/<name>.toml`."""
    raw = (PROMPTS / f"{name}.toml").read_bytes()
    return Prompt(version=f"{name}@{hashlib.sha256(raw).hexdigest()[:8]}", **tomllib.loads(raw.decode("utf-8")))


class NoArguments(Contract):
    """Arguments of a tool that takes none."""


class DatasetName(Contract):
    dataset: str


class ExperimentCall(Contract):
    spec: dict[str, Any]  # validated by the Experiment Agent


def experiment_parameters(spec_schema: dict[str, Any]) -> dict[str, Any]:
    """Wraps the Experiment Agent's spec schema as the `spec` property of an object schema.

    Vendors require an object at the root of a tool schema, and a schema over several
    methods is a `oneOf`. Its `$defs` move to the root, where its `$ref`s point.
    """
    spec = {k: v for k, v in spec_schema.items() if k != "$defs"}
    wrapped = {"type": "object", "properties": {"spec": spec}, "required": ["spec"], "additionalProperties": False}
    if "$defs" in spec_schema:
        wrapped["$defs"] = spec_schema["$defs"]
    return wrapped


class AnsweringAgent:
    """`geoqa.pipeline.Answering` driven by the model routed to the `answering` role.

    Each round opens a fresh session whose first message holds the question, the steps
    of earlier rounds and, on a revision round, the previous draft and the issues of its
    review. Successful queries and experiments become steps, and the round ends when
    `submit_answer` adds a draft. Tool calls that the agents or the context reject go
    back to the model as error results, so it can correct them.
    """

    def __init__(
        self,
        data: DataAgent,
        experiments: ExperimentAgent,
        sessions: SessionFactory,
        *,
        max_turns: int,
        preview_rows: int,
        prompt: str = "v2",
    ):
        """Args:
            data: Serves the catalog, schemas and queries.
            experiments: Runs experiment specs, which fetch their own data.
            sessions: Opens the model session for the `answering` role.
            max_turns: Model calls allowed per round.
            preview_rows: Rows of a query result shown to the model.
            prompt: Stem of the prompt file in `PROMPTS`.
        """
        self._data = data
        self._experiments = experiments
        self._sessions = sessions
        self._max_turns = max_turns
        self._preview_rows = preview_rows
        self._prompt = load_prompt(prompt)
        tools: dict[str, tuple[dict[str, Any], Callable[[TaskContext, str], str]]] = {
            "list_datasets": (NoArguments.model_json_schema(), self._list_datasets),
            "describe_dataset": (DatasetName.model_json_schema(), self._describe_dataset),
            "query_data": (QuerySpec.model_json_schema(), self._query_data),
            "run_experiment": (experiment_parameters(experiments.spec_schema()), self._run_experiment),
            "submit_answer": (Answer.model_json_schema(), self._submit_answer),
        }
        self._tools = [ToolSpec(name, self._prompt.tools[name], params) for name, (params, _) in tools.items()]
        self._handlers = {name: handler for name, (_, handler) in tools.items()}

    def draft(self, ctx: TaskContext) -> None:
        """Runs model turns until `submit_answer` adds a draft, recording the round's model run either way.

        Raises:
            DraftFailed: The model refused, its output hit the token limit without an
                accepted answer, or `max_turns` calls passed without one.
        """
        session = self._sessions.open_session(ROLE, self._prompt.system, self._tools)
        profile = self._sessions.config.roles[ROLE]
        drafts_before = len(ctx.drafts)
        turns = input_tokens = output_tokens = 0
        text: str | None = self._opening(ctx)
        results: list[ToolResult] = []
        try:
            while turns < self._max_turns:
                reply = session.send(text, results)
                turns += 1
                input_tokens += reply.input_tokens
                output_tokens += reply.output_tokens
                if reply.stop == "refusal":
                    raise DraftFailed("the model refused to answer")
                results = [self._call(ctx, call) for call in reply.tool_calls]
                if len(ctx.drafts) > drafts_before:
                    return
                if reply.stop == "max_tokens":
                    raise DraftFailed("the model's output hit its token limit before an answer was accepted")
                text = None if results else self._prompt.nudge
            raise DraftFailed(f"no answer was accepted within {self._max_turns} model calls")
        finally:
            ctx.add_model_run(ModelRun(
                round=ctx.round, profile=profile, model=self._sessions.config.profiles[profile].model,
                prompt_version=self._prompt.version, turns=turns,
                input_tokens=input_tokens, output_tokens=output_tokens,
            ))

    def _opening(self, ctx: TaskContext) -> str:
        steps = "\n".join(f"{s.step_id} (round {s.round}): {summarize(s.output)}" for s in ctx.steps)
        text = Template(self._prompt.round).substitute(question=ctx.question, steps=steps or "none")
        if not ctx.reviews:
            return text
        review = ctx.reviews[-1]
        issues = "\n".join(
            f"- [{'/'.join(t for t in (i.level, i.route, i.category) if t)}] "
            f"{f'claim {i.claim_id}' if i.claim_id else 'the answer as a whole'}: {i.detail}"
            for i in review.issues
        )
        reply = {"unavailable": " (the reviewer asked the Data Agent, which has none of it)",
                 "partial": " (the reviewer asked the Data Agent, which has only part of it)"}
        requests = "\n".join(
            f"- {f'claim {r.claim_id}' if r.claim_id else 'the answer as a whole'}: {r.gap}{reply.get(r.status, '')}"
            for r in review.requests
        )
        reading = review.question.model_dump_json(exclude_defaults=True) if review.question else "not given"
        # Templates that lack $reading or $requests ignore them.
        return text + Template(self._prompt.revision).substitute(
            draft=ctx.drafts[-1].model_dump_json(indent=2), issues=issues, reading=reading,
            requests=requests or "none",
        )

    def _call(self, ctx: TaskContext, call: ToolCall) -> ToolResult:
        handler = self._handlers.get(call.name)
        if handler is None:
            return ToolResult(call.id, f"unknown tool {call.name!r}", is_error=True)
        try:
            return ToolResult(call.id, handler(ctx, call.arguments))
        except (KeyError, ValueError) as e:
            # Malformed arguments, requests the Data or Experiment Agent rejects and drafts
            # citing unknown steps all raise these, and the model can correct each of them.
            return ToolResult(call.id, f"{type(e).__name__}: {e}", is_error=True)

    def _list_datasets(self, ctx: TaskContext, arguments: str) -> str:
        NoArguments.model_validate_json(arguments)
        return "\n".join(d.model_dump_json() for d in self._data.catalog())

    def _describe_dataset(self, ctx: TaskContext, arguments: str) -> str:
        return self._data.describe(DatasetName.model_validate_json(arguments).dataset).model_dump_json()

    def _query_data(self, ctx: TaskContext, arguments: str) -> str:
        result = self._data.query(QuerySpec.model_validate_json(arguments))
        step = ctx.add_step(result.ref)
        return f"Recorded as step {step.step_id}.\n{preview_frame(result.frame, self._preview_rows)}"

    def _run_experiment(self, ctx: TaskContext, arguments: str) -> str:
        result = self._experiments.run(ExperimentCall.model_validate_json(arguments).spec)
        step = ctx.add_step(result)
        return f"Recorded as step {step.step_id}.\n{preview_experiment(result)}"

    def _submit_answer(self, ctx: TaskContext, arguments: str) -> str:
        ctx.add_draft(Answer.model_validate_json(arguments))
        return "Answer accepted for review."
