import json

import httpx2
import openai
import pytest

from geoqa.contracts.data import QuerySpec
from geoqa.llm.base import ToolResult, ToolSpec
from geoqa.llm.openai_chat import OpenAICompatSession

OPTIONS = {"max_completion_tokens": 4000, "extra_body": {"enable_thinking": True}}
TOOL = ToolSpec("query_data", "Query one dataset.", QuerySpec.model_json_schema())
CALL = {"id": "call_1", "type": "function", "function": {"name": "query_data", "arguments": '{"dataset": "traffic"}'}}


def _completion(message, finish_reason, usage=None):
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "vendor-model",
        "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish_reason}],
        "usage": usage if usage is not None else {"prompt_tokens": 30, "completion_tokens": 7, "total_tokens": 37},
    }


class FakeAPI:
    """Serves canned Chat Completions responses and records every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(200, json=self.responses.pop(0))

    def body(self, i: int) -> dict:
        return json.loads(self.requests[i].content)

    def session(self, tools=(TOOL,), system="You answer urban questions.", options=OPTIONS) -> OpenAICompatSession:
        client = openai.OpenAI(
            api_key="test",
            base_url="https://vendor.example/v1",
            max_retries=0,
            http_client=openai.DefaultHttpxClient(transport=httpx2.MockTransport(self)),
        )
        return OpenAICompatSession(client, "vendor-model", system, tools, options)


def test_tool_loop_builds_requests_and_replays_explicitly():
    api = FakeAPI(
        _completion(
            {"content": "Checking.", "tool_calls": [CALL], "reasoning_content": "private chain", "audio": None},
            "tool_calls",
        ),
        _completion({"content": "Traffic fell 12%."}, "stop"),
    )
    session = api.session()

    reply = session.send("Did traffic fall?")
    assert (reply.stop, reply.text) == ("tool_use", "Checking.")
    assert reply.cached_input_tokens == 0
    (call,) = reply.tool_calls
    assert (call.id, call.name, call.arguments) == ("call_1", "query_data", '{"dataset": "traffic"}')
    assert (reply.input_tokens, reply.output_tokens) == (30, 7)

    first = api.body(0)
    assert api.requests[0].url.path == "/v1/chat/completions"
    assert first["model"] == "vendor-model"
    assert first["max_completion_tokens"] == 4000
    assert first["enable_thinking"] is True  # extra_body fields are merged into the body
    assert first["tools"] == [
        {
            "type": "function",
            "function": {"name": "query_data", "description": "Query one dataset.", "parameters": TOOL.parameters},
        }
    ]
    assert first["messages"] == [
        {"role": "system", "content": "You answer urban questions."},
        {"role": "user", "content": "Did traffic fall?"},
    ]

    reply = session.send(results=[ToolResult("call_1", "1200 rows")], text="Summarise briefly.")
    assert (reply.stop, reply.text, reply.tool_calls) == ("end", "Traffic fell 12%.", [])

    messages = api.body(1)["messages"]
    # Reasoning goes back verbatim in its own field, and other vendor extras never do.
    assert messages[2] == {
        "role": "assistant",
        "content": "Checking.",
        "tool_calls": [CALL],
        "reasoning_content": "private chain",
    }
    assert messages[3:] == [
        {"role": "tool", "tool_call_id": "call_1", "content": "1200 rows"},
        {"role": "user", "content": "Summarise briefly."},
    ]


def test_tool_messages_keep_order_and_mark_errors():
    second = {**CALL, "id": "call_2"}
    api = FakeAPI(
        _completion({"content": None, "tool_calls": [CALL, second]}, "tool_calls"),
        _completion({"content": "done"}, "stop"),
    )
    session = api.session()
    session.send("q")
    session.send(results=[ToolResult("call_2", "bad spec", is_error=True), ToolResult("call_1", "ok")])
    messages = api.body(1)["messages"]
    assert messages[2] == {"role": "assistant", "content": None, "tool_calls": [CALL, second]}
    assert messages[3:] == [
        {"role": "tool", "tool_call_id": "call_2", "content": "ERROR: bad spec"},
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]


def test_cached_input_usage_is_reported_separately():
    usage = {"prompt_tokens": 30, "completion_tokens": 7, "total_tokens": 37,
             "prompt_tokens_details": {"cached_tokens": 12}}
    reply = FakeAPI(_completion({"content": "cached"}, "stop", usage=usage)).session().send("q")
    assert (reply.input_tokens, reply.cached_input_tokens, reply.output_tokens) == (30, 12, 7)


def test_malformed_arguments_pass_through_raw():
    broken = {**CALL, "function": {"name": "query_data", "arguments": '{"dataset": "traf'}}
    api = FakeAPI(_completion({"content": None, "tool_calls": [broken]}, "tool_calls"))
    (call,) = api.session().send("q").tool_calls
    assert call.arguments == '{"dataset": "traf'


@pytest.mark.parametrize(
    "message, finish_reason, stop",
    [
        ({"content": "hi"}, "stop", "end"),
        ({"content": "hi"}, "end_turn", "end"),  # xAI
        ({"content": None, "tool_calls": [CALL]}, "stop", "tool_use"),  # vendors that finish tool calls with stop
        ({"content": "cut"}, "length", "max_tokens"),
        ({"content": None, "tool_calls": [CALL]}, "length", "max_tokens"),
        ({"content": None}, "content_filter", "refusal"),
        ({"content": None, "refusal": "I can't help with that."}, "stop", "refusal"),
    ],
)
def test_stop_reasons_map(message, finish_reason, stop):
    api = FakeAPI(_completion(message, finish_reason))
    assert api.session().send("q").stop == stop


def test_refusal_is_replayed():
    api = FakeAPI(
        _completion({"content": None, "refusal": "No."}, "stop"),
        _completion({"content": "ok"}, "stop"),
    )
    session = api.session()
    session.send("q")
    session.send("another question")
    assert api.body(1)["messages"][2] == {"role": "assistant", "content": None, "refusal": "No."}


@pytest.mark.parametrize(
    "response",
    [
        _completion({"content": "partial"}, "insufficient_system_resource"),  # DeepSeek
        _completion({"content": "partial"}, "aborted"),  # DeepSeek
        _completion({"content": None}, "function_call"),  # deprecated
        _completion({"content": None}, "tool_calls"),
        _completion({"content": "hi"}, "stop", usage={}) | {"usage": None},
        _completion({"content": "hi"}, "stop") | {"choices": []},
        _completion({"content": None, "tool_calls": [{"id": "c", "type": "custom", "custom": {"name": "x", "input": ""}}]}, "tool_calls"),
    ],
)
def test_unexpected_response_raises_and_keeps_transcript(response):
    api = FakeAPI(response, _completion({"content": "hi"}, "stop"))
    session = api.session()
    with pytest.raises(RuntimeError):
        session.send("q")
    session.send("q")  # the same turn can be resent
    assert api.body(1)["messages"] == api.body(0)["messages"]


def test_turn_must_answer_exactly_the_pending_calls():
    api = FakeAPI(_completion({"content": None, "tool_calls": [CALL]}, "tool_calls"))
    session = api.session()
    with pytest.raises(ValueError):
        session.send()
    session.send("q")
    with pytest.raises(ValueError, match="pending"):
        session.send("ignore the tool")
    with pytest.raises(ValueError, match="pending"):
        session.send(results=[ToolResult("call_9", "x")])
    assert len(api.requests) == 1


def test_no_tools_and_no_system_are_omitted():
    api = FakeAPI(_completion({"content": "hi"}, "stop"))
    api.session(tools=(), system="", options={}).send("q")
    body = api.body(0)
    assert "tools" not in body
    assert body["messages"] == [{"role": "user", "content": "q"}]


def test_reasoning_is_echoed_across_user_turns_and_omitted_when_absent():
    api = FakeAPI(
        _completion({"content": "a", "reasoning_content": ""}, "stop"),
        _completion({"content": "b"}, "stop"),
        _completion({"content": "c"}, "stop"),
    )
    session = api.session()
    for question in ("q1", "q2", "q3"):
        session.send(question)
    messages = api.body(2)["messages"]
    assert messages[2] == {"role": "assistant", "content": "a", "reasoning_content": ""}
    assert messages[4] == {"role": "assistant", "content": "b"}
