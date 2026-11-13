from pathlib import Path

import pytest
from pydantic import ValidationError

from geoqa.llm import config
from geoqa.llm.base import ToolSpec
from geoqa.llm.config import LLMConfig, SessionFactory, load_key, load_llm_config

CONFIG_TOML = """
[profiles.claude]
provider = "anthropic"
model = "claude-opus-5-5"
key = "anthropic"
options = { max_tokens = 1000 }

[profiles.deepseek]
provider = "openai_compat"
model = "deepseek-x"
key = "deepseek"
base_url = "https://api.deepseek.example"

[profiles.gpt]
provider = "openai_responses"
model = "gpt-x"
key = "openai"

[roles]
answering = "claude"
"""

TOOLS = [ToolSpec(name="t", description="d", parameters={"type": "object", "properties": {}})]


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


class _Recorder:
    """Stands in for an adapter class and records how the factory built it."""

    def __init__(self, client, model, system, tools, options):
        self.client, self.model, self.system, self.tools, self.options = client, model, system, tools, options


@pytest.fixture
def factory(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "AnthropicSession", type("A", (_Recorder,), {}))
    monkeypatch.setattr(config, "OpenAICompatSession", type("O", (_Recorder,), {}))
    monkeypatch.setattr(config, "OpenAIResponsesSession", type("R", (_Recorder,), {}))
    keys = _write(tmp_path, "keys.toml", 'anthropic = "sk-a"\ndeepseek = "sk-d"\nopenai = "sk-o"\n')
    return SessionFactory(load_llm_config(_write(tmp_path, "llm.toml", CONFIG_TOML)), keys)


def test_role_opens_its_profile(factory):
    session = factory.open_session("answering", "sys", TOOLS)
    assert type(session).__name__ == "A"
    assert (session.model, session.system, session.tools) == ("claude-opus-5-5", "sys", TOOLS)
    assert session.options == {"max_tokens": 1000}
    assert session.client.api_key == "sk-a"


def test_role_override_switches_vendor(factory):
    session = factory.with_roles({"answering": "deepseek"}).open_session("answering", "sys", TOOLS)
    assert type(session).__name__ == "O"
    assert session.model == "deepseek-x"
    assert str(session.client.base_url).rstrip("/") == "https://api.deepseek.example"
    assert factory.config.roles["answering"] == "claude"  # the original factory is unchanged


def test_responses_provider_opens_responses_session(factory):
    session = factory.with_roles({"answering": "gpt"}).open_session("answering", "sys", TOOLS)
    assert type(session).__name__ == "R"
    assert (session.model, session.client.api_key) == ("gpt-x", "sk-o")


def test_override_rejects_unknown_role_or_profile(factory):
    with pytest.raises(ValueError, match="unconfigured roles"):
        factory.with_roles({"answerin": "deepseek"})
    with pytest.raises(ValidationError, match="unknown profiles"):
        factory.with_roles({"answering": "nope"})


def test_unknown_role_raises(factory):
    with pytest.raises(KeyError, match="planner"):
        factory.open_session("planner", "sys", TOOLS)


def test_misspelled_profile_field_is_rejected(tmp_path):
    with pytest.raises(ValidationError, match="base_ulr"):
        load_llm_config(_write(tmp_path, "llm.toml", CONFIG_TOML.replace("base_url", "base_ulr")))


def test_role_naming_missing_profile_is_rejected():
    with pytest.raises(ValidationError, match="unknown profiles"):
        LLMConfig(profiles={}, roles={"answering": "claude"})


def test_missing_key_file_points_to_template(tmp_path):
    with pytest.raises(FileNotFoundError, match="api_keys.example.toml"):
        load_key(tmp_path / "absent.toml", "anthropic")


@pytest.mark.parametrize("content", ['openai = "sk-o"\n', 'anthropic = ""\n'])
def test_missing_or_empty_key_names_file_and_key(tmp_path, content):
    path = _write(tmp_path, "keys.toml", content)
    with pytest.raises(KeyError, match=r"'anthropic'.*keys\.toml"):
        load_key(path, "anthropic")


def test_project_config_loads():
    cfg = load_llm_config(Path("configs/llm.toml"))
    assert "answering" in cfg.roles
