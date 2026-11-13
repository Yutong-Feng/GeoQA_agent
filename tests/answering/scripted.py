"""Stand-ins for testing the Answering Agent: a scripted model session and a small Experiment Agent."""

import itertools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from geoqa.contracts.data import DataAgent, QuerySpec, TimeWindow
from geoqa.contracts.experiment import Estimate, ExperimentResult, SpecBase, spec_adapter
from geoqa.llm.base import Reply, StopReason, ToolCall, ToolResult, ToolSpec, check_turn
from geoqa.llm.config import LLMConfig, load_llm_config

REPO = Path(__file__).resolve().parents[2]
LLM_CONFIG = load_llm_config(REPO / "configs" / "llm.toml")
TOKENS = (100, 10)  # (input, output) tokens of every scripted reply

_ids = itertools.count(1)


def call(name: str, arguments: str | None = None, /, **fields: Any) -> ToolCall:
    """A tool call whose arguments are `arguments` verbatim, or `fields` as JSON."""
    return ToolCall(id=f"call-{next(_ids)}", name=name, arguments=arguments if arguments is not None else json.dumps(fields))


def turn(*calls: ToolCall, stop: StopReason | None = None, text: str = "") -> Reply:
    """A model reply making `calls`, which stops on `tool_use` when it has calls and on `end` otherwise."""
    return Reply(text=text, tool_calls=list(calls), stop=stop or ("tool_use" if calls else "end"),
                 input_tokens=TOKENS[0], output_tokens=TOKENS[1])


def submit(*claims: tuple[str, list[str]], text: str = "answer") -> ToolCall:
    """A `submit_answer` call with one claim per (statement, evidence) pair."""
    return call("submit_answer", text=text, claims=[
        {"claim_id": f"c{i}", "statement": statement, "evidence": evidence}
        for i, (statement, evidence) in enumerate(claims, 1)
    ])


class ScriptedSession:
    """`ChatSession` that plays preset replies in order and records every turn it receives."""

    def __init__(self, role: str, system: str, tools: Sequence[ToolSpec], replies: list[Reply]):
        self.role = role
        self.system = system
        self.tools = list(tools)
        self.replies = replies
        self.received: list[tuple[str | None, list[ToolResult]]] = []
        self._pending: list[str] = []

    def send(self, text: str | None = None, results: Sequence[ToolResult] = ()) -> Reply:
        check_turn(self._pending, text, results)
        self.received.append((text, list(results)))
        reply = self.replies[len(self.received) - 1]
        self._pending = [c.id for c in reply.tool_calls]
        return reply


@dataclass
class ScriptedSessions:
    """Stand-in for `SessionFactory` that opens one `ScriptedSession` per script, in order."""

    scripts: list[list[Reply]]
    config: LLMConfig = LLM_CONFIG
    opened: list[ScriptedSession] = field(default_factory=list)

    def open_session(self, role: str, system: str, tools: Sequence[ToolSpec]) -> ScriptedSession:
        session = ScriptedSession(role, system, tools, self.scripts[len(self.opened)])
        self.opened.append(session)
        return session


class MeanShiftSpec(SpecBase):
    """Change in the mean of one field between two time windows."""

    method: Literal["mean_shift"] = "mean_shift"
    dataset: str
    field: str
    before: TimeWindow
    after: TimeWindow


class FakeExperimentAgent:
    """`ExperimentAgent` with one method, `mean_shift`, that queries the Data Agent itself."""

    def __init__(self, data: DataAgent):
        self._data = data
        self._adapter = spec_adapter([MeanShiftSpec])

    def spec_schema(self) -> dict[str, Any]:
        return self._adapter.json_schema()

    def run(self, spec: Mapping[str, Any]) -> ExperimentResult:
        parsed = self._adapter.validate_python(spec)
        before, after = (
            self._data.query(QuerySpec(dataset=parsed.dataset, time_window=w, aggregate={parsed.field: "mean"}))
            for w in (parsed.before, parsed.after)
        )
        shift = float(after.frame[parsed.field].iloc[0] - before.frame[parsed.field].iloc[0])
        return ExperimentResult(
            method=parsed.method, spec=parsed.model_dump(mode="json"),
            estimates=[Estimate(name="shift", value=shift)], diagnostics={"windows": 2.0},
            methodology="Difference between the field's mean in the after window and in the before window.",
            data_refs=[before.ref, after.ref],
        )
