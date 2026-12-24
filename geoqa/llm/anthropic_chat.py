"""Chat session on the Claude Messages API through the official `anthropic` SDK."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

import anthropic

from geoqa.llm.base import Reply, StopReason, ToolCall, ToolResult, ToolSpec, check_turn

_STOPS: dict[str, StopReason] = {
    "end_turn": "end",
    "stop_sequence": "end",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "model_context_window_exceeded": "max_tokens",
    "refusal": "refusal",
}

# Strict tool use rejects these keywords, and needs `additionalProperties: false` on every object.
_CONSTRAINTS = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength", "maxLength"}
_SCHEMA_MAPS = {"properties", "$defs", "definitions"}  # name -> subschema, so keys are not keywords
_DATA = {"default", "enum", "const", "examples"}  # literal values, not subschemas


def _enforceable(node: Any) -> bool:
    """Whether strict tool use can enforce a JSON Schema.

    Open dicts such as `dict[str, Any]` cannot be enforced. A tool with such a schema is
    sent without `strict`, and the caller's own validation of the arguments still applies.
    """
    if isinstance(node, list):
        return all(_enforceable(n) for n in node)
    if not isinstance(node, dict):
        return True
    if _CONSTRAINTS & node.keys():
        return False
    if (node.get("type") == "object" or "properties" in node) and node.get("additionalProperties") is not False:
        return False
    for key, value in node.items():
        if key in _SCHEMA_MAPS:
            if not all(_enforceable(v) for v in value.values()):
                return False
        elif key not in _DATA and not _enforceable(value):
            return False
    return True


class AnthropicSession:
    """One conversation on the beta Messages endpoint, which accepts the `betas` and
    `fallbacks` a profile may set.

    The transcript is the list of messages sent on every request. Each response's content
    blocks are appended unchanged, so thinking blocks keep their signatures and the history
    stays append-only, as preserved thinking requires. A tool is strict when strict mode
    can enforce its schema, and the API then only returns arguments that match it.

    Args:
        client: SDK client with the API key and endpoint.
        model: Model ID, such as `claude-opus-5-5`.
        system: System prompt for every turn.
        tools: Tools the model may call.
        options: Extra keyword arguments for `client.beta.messages.create`, such as
            `max_tokens`, `thinking`, `output_config`, `betas` and `fallbacks`.
    """

    def __init__(
        self,
        client: anthropic.Anthropic,
        model: str,
        system: str,
        tools: Sequence[ToolSpec],
        options: Mapping[str, Any],
    ):
        self._client = client
        self._request: dict[str, Any] = {"model": model, **options}
        if system:
            self._request["system"] = system
        if tools:
            self._request["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                    "strict": _enforceable(t.parameters),
                }
                for t in tools
            ]
            # Opus 5.5 rejects forced tool choice, so the prompt steers tool use instead.
            self._request["tool_choice"] = {"type": "auto"}
        self._messages: list[dict[str, Any]] = []
        self._pending: list[str] = []

    def send(self, text: str | None = None, results: Sequence[ToolResult] = ()) -> Reply:
        """Sends one user turn and returns the reply. See `geoqa.llm.base.ChatSession`.

        A failed request or an unexpected stop reason leaves the transcript unchanged, so
        the same turn can be sent again.

        Raises:
            ValueError: The turn does not answer exactly the pending tool calls.
            RuntimeError: The API stopped for a reason this session does not handle, such
                as `pause_turn` from server tools.
        """
        check_turn(self._pending, text, results)
        content: list[dict[str, Any]] = [
            {"type": "tool_result", "tool_use_id": r.call_id, "content": r.content, "is_error": r.is_error}
            for r in results
        ]
        if text is not None:
            content.append({"type": "text", "text": text})
        user = {"role": "user", "content": content}

        response = self._client.beta.messages.create(**self._request, messages=[*self._messages, user])
        if response.stop_reason not in _STOPS:
            raise RuntimeError(f"unhandled stop reason {response.stop_reason!r}")

        self._messages.append(user)
        # A refusal can arrive with no content, and an empty assistant message is invalid.
        if response.content:
            self._messages.append({"role": "assistant", "content": response.content})
        calls = [
            ToolCall(id=b.id, name=b.name, arguments=json.dumps(b.input, ensure_ascii=False))
            for b in response.content
            if b.type == "tool_use"
        ]
        # Every tool_use block needs a result next turn, even one cut off by max_tokens.
        self._pending = [c.id for c in calls]
        usage = response.usage
        return Reply(
            text="\n".join(b.text for b in response.content if b.type == "text"),
            tool_calls=calls,
            stop=_STOPS[response.stop_reason],
            input_tokens=usage.input_tokens + (usage.cache_read_input_tokens or 0)
            + (usage.cache_creation_input_tokens or 0),
            cached_input_tokens=usage.cache_read_input_tokens or 0,
            output_tokens=usage.output_tokens,
        )
