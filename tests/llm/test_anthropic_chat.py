import json

import anthropic
import httpx2
import pytest

from geoqa.contracts.data import QuerySpec, TimeWindow
from geoqa.llm.anthropic_chat import AnthropicSession
from geoqa.llm.base import ToolResult, ToolSpec

OPTIONS = {
    "max_tokens": 16000,
    "thinking": {"type": "adaptive"},
    "output_config": {"effort": "high"},
    "betas": ["server-side-fallback-2026-07-01"],
    "fallbacks": "default",
}
TOOL = ToolSpec("query_data", "Query one dataset.", QuerySpec.model_json_schema())
THINKING = {"type": "thinking", "thinking": "", "signature": "sig-abc123"}
TOOL_USE = {"type": "tool_use", "id": "toolu_1", "name": "query_data", "input": {"dataset": "traffic", "fields": ["volume"]}}


def _message(content, stop_reason, **usage):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5, **usage},
    }


class FakeAPI:
    """Serves canned Messages API responses and records every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(200, json=self.responses.pop(0))

    def body(self, i: int) -> dict:
        return json.loads(self.requests[i].content)

    def session(self, tools=(TOOL,), system="You answer urban questions.", options=OPTIONS) -> AnthropicSession:
        client = anthropic.Anthropic(
            api_key="test", max_retries=0, http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(self))
        )
        return AnthropicSession(client, "claude-opus-5-5", system, tools, options)


def test_tool_loop_builds_requests_and_replays_thinking_verbatim():
    api = FakeAPI(
        _message(
            [THINKING, {"type": "text", "text": "Checking the data."}, TOOL_USE],
            "tool_use",
            cache_read_input_tokens=100,
            cache_creation_input_tokens=7,
        ),
        _message([{"type": "text", "text": "Traffic fell 12%."}], "end_turn"),
    )
    session = api.session()

    reply = session.send("Did traffic fall?")
    assert reply.stop == "tool_use"
    assert reply.text == "Checking the data."
    assert reply.cached_input_tokens == 100
    (call,) = reply.tool_calls
    assert (call.id, call.name, json.loads(call.arguments)) == ("toolu_1", "query_data", TOOL_USE["input"])
    assert (reply.input_tokens, reply.cached_input_tokens, reply.output_tokens) == (117, 100, 5)

    first = api.body(0)
    assert first["model"] == "claude-opus-5-5"
    assert first["system"] == "You answer urban questions."
    assert first["tools"] == [
        # QuerySpec has open dicts (aggregate, geometry), which strict mode cannot enforce.
        {"name": "query_data", "description": "Query one dataset.", "input_schema": TOOL.parameters, "strict": False}
    ]
    assert first["tool_choice"] == {"type": "auto"}
    for key in ("max_tokens", "thinking", "output_config", "fallbacks"):
        assert first[key] == OPTIONS[key]
    assert "betas" not in first  # betas travel as a header
    assert "server-side-fallback-2026-07-01" in api.requests[0].headers["anthropic-beta"]
    assert api.requests[0].url.path == "/v1/messages"
    assert first["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Did traffic fall?"}]}]

    reply = session.send(results=[ToolResult("toolu_1", "unknown field 'volume'", is_error=True)])
    assert (reply.stop, reply.text, reply.tool_calls) == ("end", "Traffic fell 12%.", [])

    messages = api.body(1)["messages"]
    assert len(messages) == 3
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"][0] == THINKING
    assert messages[1]["content"][2] == TOOL_USE
    assert messages[2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "unknown field 'volume'", "is_error": True}
        ],
    }


def test_tool_results_come_before_text():
    api = FakeAPI(_message([TOOL_USE], "tool_use"), _message([{"type": "text", "text": "ok"}], "end_turn"))
    session = api.session()
    session.send("q")
    session.send("Also consider weekends.", results=[ToolResult("toolu_1", "rows: 3")])
    content = api.body(1)["messages"][2]["content"]
    assert [b["type"] for b in content] == ["tool_result", "text"]
    assert content[0]["is_error"] is False


def test_fallback_block_is_echoed_with_its_wire_name():
    fallback = {"type": "fallback", "from": {"model": "claude-opus-5-5"}, "to": {"model": "claude-opus-4-8"}}
    api = FakeAPI(
        _message([fallback, {"type": "text", "text": "a"}], "end_turn"),
        _message([{"type": "text", "text": "b"}], "end_turn"),
    )
    session = api.session()
    session.send("q1")
    session.send("q2")
    assert api.body(1)["messages"][1]["content"][0] == fallback


@pytest.mark.parametrize(
    ("api_stop", "stop"),
    [
        ("end_turn", "end"),
        ("stop_sequence", "end"),
        ("tool_use", "tool_use"),
        ("max_tokens", "max_tokens"),
        ("model_context_window_exceeded", "max_tokens"),
        ("refusal", "refusal"),
    ],
)
def test_stop_reasons_map(api_stop, stop):
    content = [TOOL_USE] if api_stop == "tool_use" else [{"type": "text", "text": "x"}]
    api = FakeAPI(_message(content, api_stop))
    assert api.session().send("q").stop == stop


def test_empty_refusal_is_not_appended():
    api = FakeAPI(
        {**_message([], "refusal"), "stop_details": {"type": "refusal", "category": None, "explanation": None}},
        _message([{"type": "text", "text": "ok"}], "end_turn"),
    )
    session = api.session()
    reply = session.send("q1")
    assert (reply.stop, reply.text, reply.tool_calls) == ("refusal", "", [])
    session.send("q2")
    assert [m["role"] for m in api.body(1)["messages"]] == ["user", "user"]


@pytest.mark.parametrize("api_stop", ["pause_turn", "compaction"])
def test_unhandled_stop_raises_and_keeps_transcript(api_stop):
    api = FakeAPI(_message([{"type": "text", "text": "x"}], api_stop), _message([{"type": "text", "text": "ok"}], "end_turn"))
    session = api.session()
    with pytest.raises(RuntimeError, match=api_stop):
        session.send("q")
    session.send("q")
    assert len(api.body(1)["messages"]) == 1


def test_turn_must_answer_exactly_the_pending_calls():
    api = FakeAPI(_message([TOOL_USE], "tool_use"))
    session = api.session()
    with pytest.raises(ValueError, match="needs text"):
        session.send()
    session.send("q")
    with pytest.raises(ValueError, match="pending"):
        session.send("no results")
    with pytest.raises(ValueError, match="pending"):
        session.send(results=[ToolResult("toolu_other", "x")])
    assert len(api.requests) == 1


def test_no_tools_and_no_system_are_omitted():
    api = FakeAPI(_message([{"type": "text", "text": "hi"}], "end_turn"))
    api.session(tools=(), system="", options={"max_tokens": 1000}).send("hello")
    body = api.body(0)
    assert not {"tools", "tool_choice", "system"} & body.keys()
    assert body["max_tokens"] == 1000


CLOSED = {
    "type": "object",
    "properties": {"minimum": {"type": "integer"}},
    "required": ["minimum"],
    "additionalProperties": False,
}


@pytest.mark.parametrize(
    "schema, strict",
    [
        (CLOSED, True),  # a property named like a keyword is still enforceable
        (TimeWindow.model_json_schema(), True),
        ({"type": "object", "properties": {"r": {"$ref": "#/$defs/R"}}, "additionalProperties": False, "$defs": {"R": CLOSED}}, True),
        ({**CLOSED, "additionalProperties": True}, False),
        ({**CLOSED, "properties": {"n": {"type": "integer", "minimum": 0}}}, False),
        (QuerySpec.model_json_schema(), False),
    ],
)
def test_strict_only_where_enforceable(schema, strict):
    api = FakeAPI(_message([{"type": "text", "text": "ok"}], "end_turn"))
    api.session(tools=(ToolSpec("t", "d", schema),)).send("hi")
    assert api.body(0)["tools"][0]["strict"] is strict
