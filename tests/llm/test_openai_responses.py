import json

import httpx2
import openai
import pytest

from geoqa.contracts.data import QuerySpec, TimeWindow
from geoqa.llm.base import ToolResult, ToolSpec
from geoqa.llm.openai_responses import OpenAIResponsesSession

OPTIONS = {"store": False, "max_output_tokens": 32000, "reasoning": {"effort": "high"}, "parallel_tool_calls": False}
TOOL = ToolSpec("query_data", "Query one dataset.", QuerySpec.model_json_schema())
REASONING = {"id": "rs_1", "type": "reasoning", "summary": [], "encrypted_content": "enc-abc123"}
COMMENTARY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "status": "completed",
    "phase": "commentary",
    "content": [{"type": "output_text", "text": "Checking.", "annotations": []}],
}
CALL = {
    "id": "fc_1",
    "type": "function_call",
    "call_id": "call_1",
    "name": "query_data",
    "arguments": '{"dataset": "traffic"}',
    "status": "completed",
    "async": False,
}
USAGE = {
    "input_tokens": 30,
    "input_tokens_details": {"cached_tokens": 10, "cache_write_tokens": 0},
    "output_tokens": 7,
    "output_tokens_details": {"reasoning_tokens": 4},
    "total_tokens": 37,
}


def _message(text, phase="final_answer"):
    return {
        "id": "msg_2",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "phase": phase,
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _response(output, status="completed", incomplete=None, error=None, usage=USAGE):
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "gpt-6.1-sol",
        "status": status,
        "output": output,
        "incomplete_details": {"reason": incomplete} if incomplete else None,
        "error": error,
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
        "usage": usage,
    }


class FakeAPI:
    """Serves canned Responses API responses and records every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(200, json=self.responses.pop(0))

    def body(self, i: int) -> dict:
        return json.loads(self.requests[i].content)

    def session(self, tools=(TOOL,), system="You answer urban questions.", options=OPTIONS) -> OpenAIResponsesSession:
        client = openai.OpenAI(
            api_key="test",
            max_retries=0,
            http_client=openai.DefaultHttpxClient(transport=httpx2.MockTransport(self)),
        )
        return OpenAIResponsesSession(client, "gpt-6.1-sol", system, tools, options)


def test_tool_loop_replays_output_items_verbatim():
    api = FakeAPI(
        _response([REASONING, COMMENTARY, CALL]),
        _response([_message("Traffic fell 12%.")]),
    )
    session = api.session()

    reply = session.send("Did traffic fall?")
    assert (reply.stop, reply.text) == ("tool_use", "Checking.")
    assert reply.cached_input_tokens == 10
    (call,) = reply.tool_calls
    assert (call.id, call.name, call.arguments) == ("call_1", "query_data", '{"dataset": "traffic"}')
    assert (reply.input_tokens, reply.cached_input_tokens, reply.output_tokens) == (30, 10, 7)

    first = api.body(0)
    assert api.requests[0].url.path == "/v1/responses"
    assert first["model"] == "gpt-6.1-sol"
    assert first["instructions"] == "You answer urban questions."
    for key, value in OPTIONS.items():
        assert first[key] == value
    assert "previous_response_id" not in first
    assert first["tools"] == [
        # QuerySpec has defaulted fields and open dicts, so strict mode cannot accept it.
        {"type": "function", "name": "query_data", "description": "Query one dataset.", "parameters": TOOL.parameters, "strict": False}
    ]
    assert first["input"] == [{"role": "user", "content": "Did traffic fall?"}]

    reply = session.send(results=[ToolResult("call_1", "unknown field 'volume'", is_error=True)])
    assert (reply.stop, reply.text, reply.tool_calls) == ("end", "Traffic fell 12%.", [])
    assert api.body(1)["input"] == [
        {"role": "user", "content": "Did traffic fall?"},
        REASONING,  # encrypted content travels back unchanged
        COMMENTARY,  # phase is kept
        CALL,  # API field names, so `async` rather than `async_`
        {"type": "function_call_output", "call_id": "call_1", "output": "ERROR: unknown field 'volume'"},
    ]


def test_tool_results_come_before_text():
    api = FakeAPI(_response([CALL]), _response([_message("ok")]))
    session = api.session()
    session.send("go")
    session.send("and summarize", results=[ToolResult("call_1", "42 rows")])
    assert api.body(1)["input"][-2:] == [
        {"type": "function_call_output", "call_id": "call_1", "output": "42 rows"},
        {"role": "user", "content": "and summarize"},
    ]


CLOSED = {
    "type": "object",
    "properties": {"maxLength": {"type": "integer"}, "when": {"type": "string", "format": "date-time"}},
    "required": ["maxLength", "when"],
    "additionalProperties": False,
}


@pytest.mark.parametrize(
    "schema, strict",
    [
        (CLOSED, True),  # property names that look like keywords are not keywords
        (TimeWindow.model_json_schema(), True),
        ({"type": "object", "properties": {"r": {"$ref": "#/$defs/R"}}, "required": ["r"], "additionalProperties": False, "$defs": {"R": CLOSED}}, True),
        ({**CLOSED, "required": ["when"]}, False),  # an optional property
        ({**CLOSED, "additionalProperties": True}, False),
        ({**CLOSED, "properties": {**CLOSED["properties"], "when": {"type": "string", "format": "uri"}}}, False),
        ({**CLOSED, "properties": {**CLOSED["properties"], "when": {"type": "string", "minLength": 1}}}, False),
        ({"anyOf": [CLOSED, {"type": "null"}]}, False),
        (QuerySpec.model_json_schema(), False),
    ],
)
def test_strict_only_where_enforceable(schema, strict):
    api = FakeAPI(_response([_message("ok")]))
    api.session(tools=(ToolSpec("t", "d", schema),)).send("hi")
    assert api.body(0)["tools"][0]["strict"] is strict


def test_cutoff_with_call_maps_to_max_tokens_and_keeps_the_call_pending():
    api = FakeAPI(_response([REASONING, CALL], status="incomplete", incomplete="max_output_tokens"), _response([_message("ok")]))
    session = api.session()
    reply = session.send("go")
    assert reply.stop == "max_tokens"
    assert [c.id for c in reply.tool_calls] == ["call_1"]
    with pytest.raises(ValueError, match="pending"):
        session.send("continue")
    session.send(results=[ToolResult("call_1", "not run, arguments may be truncated", is_error=True)])


@pytest.mark.parametrize(
    "response",
    [
        _response([], status="incomplete", incomplete="content_filter"),
        _response(
            [{**_message(""), "content": [{"type": "refusal", "refusal": "I can't help with that."}]}]
        ),
    ],
)
def test_refusals_map_to_refusal(response):
    reply = FakeAPI(response).session().send("hi")
    assert (reply.stop, reply.text, reply.tool_calls) == ("refusal", "", [])


@pytest.mark.parametrize(
    "response, match",
    [
        (_response([], status="failed", error={"code": "server_error", "message": "boom"}), "failed.*server_error"),
        (_response([], status="cancelled"), "cancelled"),
        (_response([], status="incomplete", incomplete="max_messages"), "max_messages"),
        (_response([_message("ok")], usage=None), "usage"),
    ],
)
def test_unhandled_response_raises_and_keeps_transcript(response, match):
    api = FakeAPI(_response([_message("first")]), response, _response([_message("again")]))
    session = api.session()
    session.send("one")
    with pytest.raises(RuntimeError, match=match):
        session.send("two")
    session.send("two")
    assert api.body(2)["input"] == api.body(1)["input"]


def test_turn_must_answer_exactly_the_pending_calls():
    api = FakeAPI(_response([CALL]))
    session = api.session()
    with pytest.raises(ValueError, match="text, tool results or both"):
        session.send()
    session.send("go")
    with pytest.raises(ValueError, match="pending"):
        session.send(results=[ToolResult("call_9", "x")])
    assert len(api.requests) == 1


def test_no_tools_and_no_system_are_omitted():
    api = FakeAPI(_response([_message("hi")]))
    api.session(tools=(), system="", options={}).send("hello")
    body = api.body(0)
    assert "tools" not in body and "instructions" not in body
