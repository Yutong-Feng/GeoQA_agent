"""One real tool-call round trip per profile in `configs/llm.toml`.

These tests call vendor APIs, cost money and need `secrets/api_keys.toml`, so they are
deselected by default. Run them with `pytest -m live`, optionally narrowed with `-k <profile>`.
A profile whose key is missing is skipped.
"""

import json
from pathlib import Path

import pytest

from geoqa.llm.base import ToolResult, ToolSpec
from geoqa.llm.config import LLMConfig, SessionFactory, load_key, load_llm_config

CONFIG = load_llm_config(Path("configs/llm.toml"))
KEYS = Path("secrets/api_keys.toml")

TOOL = ToolSpec(
    name="get_population",
    description="Returns the resident population of a city district.",
    parameters={
        "type": "object",
        "properties": {"district": {"type": "string"}},
        "required": ["district"],
        "additionalProperties": False,
    },
)


@pytest.mark.live
@pytest.mark.parametrize("profile", sorted(CONFIG.profiles))
def test_tool_round_trip(profile):
    try:
        load_key(KEYS, CONFIG.profiles[profile].key)
    except (FileNotFoundError, KeyError) as e:
        pytest.skip(str(e))
    factory = SessionFactory(LLMConfig(profiles=CONFIG.profiles, roles={"smoke": profile}), KEYS)
    session = factory.open_session("smoke", "Answer questions with the tools provided.", [TOOL])

    reply = session.send("What is the resident population of Haidian district? Use the tool.")
    assert reply.stop == "tool_use"
    assert all(json.loads(c.arguments)["district"] for c in reply.tool_calls)

    # The second turn replays the first, so vendor-specific blocks must survive the round trip.
    reply = session.send(results=[ToolResult(c.id, "3130000") for c in reply.tool_calls])
    assert reply.stop == "end"
    assert "313" in "".join(ch for ch in reply.text if ch.isdigit())
    assert reply.input_tokens > 0 and reply.output_tokens > 0
