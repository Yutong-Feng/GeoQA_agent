"""Chat session on OpenAI-compatible Chat Completions APIs through the official `openai` SDK.

One adapter serves every vendor that speaks Chat Completions, selected by the client's
`base_url`. Vendor-specific request fields travel in the profile `options`, for example
`extra_body`.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import openai
from openai.types.chat import ChatCompletionMessage

from geoqa.llm.base import Reply, StopReason, ToolCall, ToolResult, ToolSpec, check_turn

_STOPS: dict[str, StopReason] = {
    "stop": "end",
    "end_turn": "end",  # xAI
    "tool_calls": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


def _tool_param(tool: ToolSpec) -> dict[str, Any]:
    """Converts a tool to the Chat Completions function format.

    No vendor gets `strict`. OpenAI strict mode needs every property in `required`, which
    pydantic schemas with defaults break, DeepSeek supports it only on its beta endpoint,
    and Qwen does not document it. Callers validate the arguments themselves.
    """
    return {
        "type": "function",
        "function": {"name": tool.name, "description": tool.description, "parameters": tool.parameters},
    }


def _replayed_reasoning(message: ChatCompletionMessage) -> dict[str, Any]:
    """Returns the reasoning fields to send back with an assistant message.

    A `reasoning_content` the vendor returned goes back unchanged under the same key, and
    nothing is added when it is absent. DeepSeek rejects a tool-using request whose history
    drops earlier reasoning, Qwen with preserved thinking expects it in that field, and
    vendors that return none receive none.
    """
    reasoning = (message.model_extra or {}).get("reasoning_content")  # not a typed SDK field
    return {} if reasoning is None else {"reasoning_content": reasoning}


def _stop(finish_reason: str, message: ChatCompletionMessage) -> StopReason:
    """Maps a finish reason to `StopReason`.

    A refusal wins over everything, and a token cutoff wins over tool calls, because its
    arguments may be truncated. Some vendors finish a tool-calling reply with `stop`, so
    any reply carrying tool calls counts as `tool_use`.

    Raises:
        RuntimeError: The finish reason is not one this session handles, or it reports
            tool calls that the message does not carry.
    """
    if finish_reason not in _STOPS:
        raise RuntimeError(f"unhandled finish reason {finish_reason!r}")
    if message.refusal is not None:
        return "refusal"
    stop = _STOPS[finish_reason]
    if stop == "end" and message.tool_calls:
        return "tool_use"
    if stop == "tool_use" and not message.tool_calls:
        raise RuntimeError("finish reason 'tool_calls' without any tool call")
    return stop


class OpenAICompatSession:
    """One conversation on a Chat Completions endpoint.

    The transcript is the list of message dicts sent on every request, starting with the
    system message. Assistant replies are rebuilt field by field rather than dumped from
    the SDK object, so a field one vendor adds never reaches another.

    Args:
        client: SDK client with the API key and the vendor's `base_url`.
        model: Model ID on that vendor.
        system: System prompt, sent as the first message.
        tools: Tools the model may call.
        options: Extra keyword arguments for `client.chat.completions.create`, such as
            `max_completion_tokens`, `reasoning_effort` or `extra_body`.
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
        if tools:
            # Some vendors reject an empty tool list, so the key is left out without tools.
            self._request["tools"] = [_tool_param(t) for t in tools]
        self._messages: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
        self._pending: list[str] = []

    def send(self, text: str | None = None, results: Sequence[ToolResult] = ()) -> Reply:
        """Sends one user turn and returns the reply. See `geoqa.llm.base.ChatSession`.

        A failed request or an unexpected response leaves the transcript unchanged, so the
        same turn can be sent again.

        Raises:
            ValueError: The turn does not answer exactly the pending tool calls.
            RuntimeError: The response has no choice, no usage, a non-function tool call
                or a finish reason this session does not handle.
        """
        check_turn(self._pending, text, results)
        # Chat Completions has no error flag on tool messages, so the content carries it.
        turn: list[dict[str, Any]] = [
            {"role": "tool", "tool_call_id": r.call_id, "content": f"ERROR: {r.content}" if r.is_error else r.content}
            for r in results
        ]
        if text is not None:
            turn.append({"role": "user", "content": text})

        response = self._client.chat.completions.create(**self._request, messages=[*self._messages, *turn])
        if not response.choices:
            raise RuntimeError("response has no choices")
        if response.usage is None:
            raise RuntimeError("response has no usage")
        choice = response.choices[0]
        message = choice.message
        stop = _stop(choice.finish_reason, message)
        tool_calls = message.tool_calls or []
        if any(c.type != "function" for c in tool_calls):
            raise RuntimeError(f"unexpected tool call types {[c.type for c in tool_calls]}")
        calls = [ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments) for c in tool_calls]

        assistant: dict[str, Any] = {"role": "assistant", "content": message.content}
        if message.refusal is not None:
            assistant["refusal"] = message.refusal
        if tool_calls:
            assistant["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}} for c in calls
            ]
        assistant.update(_replayed_reasoning(message))
        self._messages.extend([*turn, assistant])
        # Every tool call needs a result next turn, even one cut off by the token limit.
        self._pending = [c.id for c in calls]
        cached_input_tokens = int(getattr(getattr(response.usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0)
        return Reply(
            text=message.content or "",
            tool_calls=calls,
            stop=stop,
            input_tokens=response.usage.prompt_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=response.usage.completion_tokens,
        )
