"""Model-backed interpreter: reads the question once, before any answer, and then each answer against that frozen reading.

Each reading is one tool-calling session. The model may list and describe datasets, and
submits its reading as JSON, which is parsed and checked in code. A reading with problems
goes back to the model as a tool error until `max_attempts` submissions are spent. A
question reading that still has problems raises, since nothing can be checked against it,
while an answer reading keeps its problems, which leave the affected claims UNKNOWN.
"""

import hashlib
import json
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import TypeVar

from pydantic import ValidationError

from geoqa.answering.preview import preview_experiment, preview_frame
from geoqa.contracts.base import Contract
from geoqa.contracts.data import DataAgent, DataRef, DatasetSchema
from geoqa.contracts.review import ReviewRequest
from geoqa.experiment.agent import ExperimentRunner
from geoqa.llm.base import ToolCall, ToolResult, ToolSpec
from geoqa.llm.config import SessionFactory
from geoqa.validation.agent import Interpretation, Interpreter
from geoqa.validation.reading import (
    AnswerReading, Problems, QuestionReading, answer_problems, assemble, question_problems,
)

ROLE = "interpreter"
PROMPTS = Path(__file__).parent / "prompts"
Reading = TypeVar("Reading", QuestionReading, AnswerReading)


class ReadingFailed(Exception):
    """The model gave no usable reading, with the reason as message."""


@dataclass(frozen=True)
class Prompt:
    """The interpreter's instructions, from one file in `PROMPTS`.

    Attributes:
        version: File stem and the first 8 hex digits of the SHA-256 of its bytes.
        question_system: System prompt of the question reading.
        question: Template opening the question reading, with `$question` and `$context`.
        answer_system: System prompt of the answer reading.
        answer: Template opening the answer reading, with `$question`, `$reading`, `$answer` and `$steps`.
        retry: Template returned with a submission that has problems, with `$problems`.
        nudge: Sent when the model ends a turn without calling a tool.
        tools: Tool name -> description.
    """

    version: str
    question_system: str
    question: str
    answer_system: str
    answer: str
    retry: str
    nudge: str
    tools: dict[str, str]


def load_prompt(name: str) -> Prompt:
    """Reads `PROMPTS/<name>.toml`."""
    raw = (PROMPTS / f"{name}.toml").read_bytes()
    return Prompt(version=f"{name}@{hashlib.sha256(raw).hexdigest()[:8]}", **tomllib.loads(raw.decode("utf-8")))


def digest(reading: QuestionReading) -> str:
    """SHA-256 of the reading's canonical JSON, recorded when the reading is frozen."""
    return hashlib.sha256(reading.model_dump_json().encode()).hexdigest()


class _DatasetName(Contract):
    dataset: str


class _NoArguments(Contract):
    pass


def _problem_text(problems: Problems) -> str:
    return "\n".join(f"- {f'claim {k}' if k else 'reading'}: {p}" for k, ps in problems.items() for p in ps)


class ModelInterpreter:
    """Reads questions and answers with the model routed to the `interpreter` role."""

    def __init__(self, data: DataAgent, sessions: SessionFactory, *, max_turns: int, max_attempts: int,
                 max_depth: int, preview_rows: int, experiments: ExperimentRunner | None = None, prompt: str = "v1"):
        """Args:
            data: Serves the catalog and schemas the readings name, and replays cited steps for previews.
            experiments: Checks the specs of experiments a reading runs itself, None to allow none.
                The `Validator` that evaluates the readings needs the same agent to run them.
            sessions: Opens the model session for the `interpreter` role.
            max_turns: Model calls allowed per reading.
            max_attempts: Submissions allowed per reading before its problems stand.
            max_depth: Deepest nesting of asks and of claim trees, leaves included.
            preview_rows: Rows of each cited step shown to the model.
            prompt: Stem of the prompt file in `PROMPTS`.
        """
        self._data = data
        self._sessions = sessions
        self._max_turns = max_turns
        self._max_attempts = max_attempts
        self._max_depth = max_depth
        self._preview_rows = preview_rows
        self._experiments = experiments
        self.prompt = load_prompt(prompt)

    def read_question(self, question: str, context: str = "") -> QuestionReading:
        """Reads the question from its text and the catalog alone.

        Args:
            question: The question as asked.
            context: Extra material shown with the question, empty in every review. The leakage
                ablation passes the benchmark's solution chain here to measure what it is worth.

        Raises:
            ReadingFailed: No reading without problems within the attempts and turns allowed.
        """
        opening = Template(self.prompt.question).substitute(question=question, context=context or "none")
        reading, problems = self._converse(
            self.prompt.question_system, opening, QuestionReading,
            lambda r: question_problems(r, self._describe, self._max_depth))
        if problems:
            raise ReadingFailed(f"the question reading still has problems:\n{_problem_text(problems)}")
        return reading

    def read_answer(self, question: QuestionReading, request: ReviewRequest) -> tuple[AnswerReading, Problems]:
        """Decomposes each claim of the answer into criteria over its cited steps.

        Raises:
            ReadingFailed: The model submitted no parseable reading within the turns allowed.
        """
        opening = Template(self.prompt.answer).substitute(
            question=request.question, reading=question.model_dump_json(indent=1),
            answer=request.answer.model_dump_json(indent=1), steps=self._steps(request))
        return self._converse(
            self.prompt.answer_system, opening, AnswerReading,
            lambda r: answer_problems(question, r, request, self._describe, self._max_depth,
                                      self._experiments.queries if self._experiments else None))

    def for_question(self, question: QuestionReading) -> Interpreter:
        """The interpreter a `Validator` calls for every answer to the question that `question` reads."""
        def interpret(request: ReviewRequest) -> Interpretation:
            reading, problems = self.read_answer(question, request)
            return assemble(question, reading, problems, request)
        return interpret

    def _describe(self, dataset: str) -> DatasetSchema:
        return self._data.describe(dataset)

    def _steps(self, request: ReviewRequest) -> str:
        parts = []
        for step_id, output in request.evidence.items():
            if isinstance(output, DataRef):
                frame = self._data.fetch(output).frame
                parts.append(f"{step_id}: query {output.spec.model_dump_json(exclude_defaults=True)}\n"
                             f"{preview_frame(frame, self._preview_rows)}")
            else:
                parts.append(f"{step_id}: experiment {json.dumps(output.spec, ensure_ascii=False)}\n"
                             f"{preview_experiment(output)}")
        return "\n\n".join(parts) or "none"

    def _converse(self, system: str, opening: str, model: type[Reading],
                  problems_of: Callable[[Reading], Problems]) -> tuple[Reading, Problems]:
        submit = ToolSpec("submit_reading", self.prompt.tools["submit_reading"], model.model_json_schema())
        tools = [ToolSpec("list_datasets", self.prompt.tools["list_datasets"], _NoArguments.model_json_schema()),
                 ToolSpec("describe_dataset", self.prompt.tools["describe_dataset"], _DatasetName.model_json_schema()),
                 submit]
        session = self._sessions.open_session(ROLE, system, tools)
        text: str | None = opening
        results: list[ToolResult] = []
        attempts = 0
        for _ in range(self._max_turns):
            reply = session.send(text, results)
            if reply.stop == "refusal":
                raise ReadingFailed("the model refused to read")
            results = []
            for call in reply.tool_calls:
                if call.name != "submit_reading":
                    results.append(self._lookup(call))
                    continue
                try:
                    reading = model.model_validate_json(call.arguments)
                except ValidationError as e:
                    results.append(ToolResult(call.id, Template(self.prompt.retry).substitute(problems=str(e)), is_error=True))
                    continue
                attempts += 1
                problems = problems_of(reading)
                if not problems or attempts >= self._max_attempts:
                    return reading, problems
                results.append(ToolResult(call.id, Template(self.prompt.retry).substitute(
                    problems=_problem_text(problems)), is_error=True))
            if reply.stop == "max_tokens" and not results:
                raise ReadingFailed("the model's output hit its token limit before a reading was submitted")
            text = None if results else self.prompt.nudge
        raise ReadingFailed(f"no reading was accepted within {self._max_turns} model calls")

    def _lookup(self, call: ToolCall) -> ToolResult:
        try:
            if call.name == "list_datasets":
                _NoArguments.model_validate_json(call.arguments)
                return ToolResult(call.id, "\n".join(d.model_dump_json() for d in self._data.catalog()))
            if call.name == "describe_dataset":
                return ToolResult(call.id, self._describe(_DatasetName.model_validate_json(call.arguments).dataset)
                                  .model_dump_json())
        except (KeyError, ValueError) as e:
            # An unknown dataset or malformed arguments, which the model can correct.
            return ToolResult(call.id, f"{type(e).__name__}: {e}", is_error=True)
        return ToolResult(call.id, f"unknown tool {call.name!r}", is_error=True)
