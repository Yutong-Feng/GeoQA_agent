"""Chat session on the OpenAI Responses API through the official `openai` SDK.

OpenAI's current reasoning models call tools only through Responses, and only Responses
carries their reasoning across turns. The session is stateless on the server side: it
replays every earlier output item, reasoning items with their encrypted content included,
instead of pointing at a stored response.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import openai
from openai.types.responses import Response

from geoqa.llm.base import Reply, StopReason, ToolCall, ToolResult, ToolSpec, check_turn

# Strict mode rejects these keywords. Lengths are not on its supported list.
_UNSUPPORTED = {
    "allOf", "not", "if", "then", "else", "dependentRequired", "dependentSchemas",
    "patternProperties", "minLength", "maxLength",
}
_FORMATS = {"date-time", "time", "date", "duration", "email", "hostname", "ipv4", "ipv6", "uuid"}
_SCHEMA_MAPS = {"properties", "$defs", "definitions"}  # name -> subschema, so keys are not keywords
_DATA = {"default", "enum", "const", "examples"}  # literal values, not subschemas


def _is_object(node: dict[str, Any]) -> bool:
    kind = node.get("type")
    return kind == "object" or (isinstance(kind, list) and "object" in kind) or "properties" in node


def _strict_node(node: Any) -> bool:
    if isinstance(node, list):
        return all(_strict_node(n) for n in node)
    if not isinstance(node, dict):
        return True
    if _UNSUPPORTED & node.keys():
        return False
    if isinstance(node.get("format"), str) and node["format"] not in _FORMATS:
        return False
    if _is_object(node):
        if node.get("additionalProperties") is not False:
            return False
        if set(node.get("required", [])) != set(node.get("properties", {})):
            return False
    for key, value in node.items():
        if key in _SCHEMA_MAPS:
            if not all(_strict_node(v) for v in value.values()):
                return False
        elif key not in _DATA and not _strict_node(value):
            return False
    return True


def _enforceable(schema: dict[str, Any]) -> bool:
    """Whether OpenAI strict mode accepts a function's parameter schema.

    The root must be an object rather than `anyOf`, every object must set
    `additionalProperties: false` and list all its properties as required, and only the
    supported keywords and string formats may appear. Pydantic schemas with defaulted
    fields therefore fail, since defaulted fields are not required.
    """
    return schema.get("type") == "object" and "anyOf" not in schema and _strict_node(schema)


def _tool_param(tool: ToolSpec) -> dict[str, Any]:
    """Converts a tool to the Responses function format with an explicit `strict`.

    Leaving `strict` out would let the API rewrite a non-conforming schema into strict
    form, which turns defaulted fields into required nullable ones, and the caller's
    validation would then reject the nulls the model sends.
    """
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters,
        "strict": _enforceable(tool.parameters),
    }


def _stop(response: Response, calls: Sequence[ToolCall], refused: bool) -> StopReason:
    """Maps a response's status to `StopReason`.

    A token cutoff wins over tool calls, because their arguments may be truncated.

    Raises:
        RuntimeError: The response failed, or ended in a state this session does not handle.
    """
    if response.status == "completed":
        if refused:
            return "refusal"
        return "tool_use" if calls else "end"
    if response.status == "incomplete":
        reason = response.incomplete_details.reason if response.incomplete_details else None
        if reason == "max_output_tokens":
            return "max_tokens"
        if reason == "content_filter":
            return "refusal"
        raise RuntimeError(f"unhandled incomplete reason {reason!r}")
    detail = f": {response.error.code}: {response.error.message}" if response.error else ""
    raise RuntimeError(f"unhandled response status {response.status!r}{detail}")


class OpenAIResponsesSession:
    """One conversation on the OpenAI Responses API.

    The transcript is the input item list sent on every request. Each response's output
    items are appended exactly as the API returned them, in order, so reasoning items,
    function calls and message phases replay unchanged.

    Args:
        client: SDK client with the API key.
        model: Model ID, such as `gpt-6.1-sol`.
        system: System prompt, sent as `instructions` on every request.
        tools: Tools the model may call.
        options: Extra keyword arguments for `client.responses.create`, such as `store`,
            `max_output_tokens` and `reasoning`.
    """

    def __init__(
        self,
        client: openai.OpenAI,
        model: str,
        system: str,
        tools: Sequence[ToolSpec],
        options: Mapping[str, Any],
    ):
        self._client = client
        self._request: dict[str, Any] = {"model": model, **options}
        if system:
            self._request["instructions"] = system
        if tools:
            self._request["tools"] = [_tool_param(t) for t in tools]
        self._items: list[dict[str, Any]] = []
        self._pending: list[str] = []

    def send(self, text: str | None = None, results: Sequence[ToolResult] = ()) -> Reply:
        """Sends one user turn and returns the reply. See `geoqa.llm.base.ChatSession`.

        A failed request or an unexpected response leaves the transcript unchanged, so the
        same turn can be sent again.

        Raises:
            ValueError: The turn does not answer exactly the pending tool calls.
            RuntimeError: The response failed, has no usage, or ended in a state this
                session does not handle.
        """
        check_turn(self._pending, text, results)
        # Function outputs have no error flag, so the text carries it.
        turn: list[dict[str, Any]] = [
            {
                "type": "function_call_output",
                "call_id": r.call_id,
                "output": f"ERROR: {r.content}" if r.is_error else r.content,
            }
            for r in results
        ]
        if text is not None:
            turn.append({"role": "user", "content": text})

        response = self._client.responses.create(**self._request, input=[*self._items, *turn])
        calls = [
            ToolCall(id=item.call_id, name=item.name, arguments=item.arguments)
            for item in response.output
            if item.type == "function_call"
        ]
        parts = [part for item in response.output if item.type == "message" for part in item.content]
        stop = _stop(response, calls, refused=any(p.type == "refusal" for p in parts))
        if response.usage is None:
            raise RuntimeError("response has no usage")

        # Exactly the fields the API returned, under the names it used (`async`, not `async_`).
        output = [item.to_dict(mode="json") for item in response.output]
        self._items.extend([*turn, *output])
        # Every function call needs an output next turn, even one cut off by the token limit.
        self._pending = [c.id for c in calls]
        cached_input_tokens = int(getattr(getattr(response.usage, "input_tokens_details", None), "cached_tokens", 0) or 0)
        return Reply(
            text="\n".join(p.text for p in parts if p.type == "output_text"),
            tool_calls=calls,
            stop=stop,
            input_tokens=response.usage.input_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=response.usage.output_tokens,
        )
