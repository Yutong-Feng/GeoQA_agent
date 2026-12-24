"""Vendor-neutral types for a tool-calling chat loop.

Only the per-turn input (user text and tool results) and output (`Reply`) are neutral.
Each session keeps its transcript in the vendor's native format, because vendors attach
blocks that must be replayed exactly as they require, such as Claude thinking blocks or
DeepSeek reasoning content, and a neutral transcript would drop them silently.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

# end: the model finished its turn. tool_use: run `Reply.tool_calls` and send the results.
# max_tokens: output was cut off by a token limit. refusal: the vendor declined to answer.
StopReason = Literal["end", "tool_use", "max_tokens", "refusal"]


@dataclass(frozen=True)
class ToolSpec:
    """A tool the model may call.

    Attributes:
        name: Tool name the model calls it by.
        description: When and why to call the tool.
        parameters: JSON Schema of the arguments, usually `Model.model_json_schema()`.
    """

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """One tool call requested by the model.

    `arguments` stays the raw JSON text, because OpenAI-compatible vendors can return
    malformed JSON. The caller validates it, for example with `Model.model_validate_json`,
    and reports a failure back to the model as an error result.
    """

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ToolResult:
    """The outcome of one `ToolCall`, sent back on the next turn."""

    call_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class Reply:
    """One model turn.

    Attributes:
        text: Visible text, empty when the turn only calls tools.
        tool_calls: Calls to run before the next turn, in the order the model made them.
        stop: Why the turn ended. `tool_use` implies a non-empty `tool_calls`.
        input_tokens: Total prompt tokens, cached and uncached.
        cached_input_tokens: Prompt tokens served from cache; excluded from token budgets.
        output_tokens: Generated tokens of this turn, reasoning included.
    """

    text: str
    tool_calls: list[ToolCall]
    stop: StopReason
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0


class ChatSession(Protocol):
    """One conversation with one model and a fixed system prompt and tool set."""

    def send(self, text: str | None = None, results: Sequence[ToolResult] = ()) -> Reply:
        """Appends one user turn, tool results first and then text, and returns the reply.

        Raises:
            ValueError: The turn has neither text nor results, or the results do not
                answer exactly the tool calls of the previous reply.
        """
        ...


def check_turn(pending: Sequence[str], text: str | None, results: Sequence[ToolResult]) -> None:
    """Raises `ValueError` unless a user turn answers exactly the pending tool call ids.

    Vendors reject a turn that leaves a call unanswered or answers an unknown one, so the
    mismatch is caught before the request with a clearer message.
    """
    if text is None and not results:
        raise ValueError("a turn needs text, tool results or both")
    answered = [r.call_id for r in results]
    if sorted(answered) != sorted(pending):
        raise ValueError(f"tool results {answered} must answer exactly the pending calls {list(pending)}")
