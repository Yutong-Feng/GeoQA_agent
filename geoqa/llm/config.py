"""LLM profiles and role routing from `configs/llm.toml`, API keys from `secrets/api_keys.toml`."""

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import anthropic
import openai
import httpx2
from pydantic import BaseModel, ConfigDict, model_validator

from geoqa.llm.anthropic_chat import AnthropicSession
from geoqa.llm.base import ChatSession, ToolSpec
from geoqa.llm.openai_chat import OpenAICompatSession
from geoqa.llm.openai_responses import OpenAIResponsesSession


class Profile(BaseModel):
    """One model on one vendor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: Literal["anthropic", "openai_responses", "openai_compat"]
    model: str
    key: str  # entry name in the API key file
    base_url: str | None = None  # None uses the SDK's default endpoint
    client_max_retries: int | None = None  # None keeps the SDK default
    options: dict[str, Any] = {}  # passed verbatim as keyword arguments to every SDK call


class LLMConfig(BaseModel):
    """Named profiles and the profile each role uses."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    profiles: dict[str, Profile]
    roles: dict[str, str]  # role (module name) -> profile name

    @model_validator(mode="after")
    def _roles_name_known_profiles(self) -> "LLMConfig":
        unknown = {role: name for role, name in self.roles.items() if name not in self.profiles}
        if unknown:
            raise ValueError(f"roles name unknown profiles: {unknown}")
        return self

    def with_roles(self, overrides: Mapping[str, str]) -> "LLMConfig":
        """Returns a copy with some roles routed to other profiles, for ablations.

        Raises:
            ValueError: An override names a role that is not configured, which is usually a
                typo, or a profile that does not exist.
        """
        unknown = sorted(set(overrides) - set(self.roles))
        if unknown:
            raise ValueError(f"cannot override unconfigured roles {unknown}, known roles are {sorted(self.roles)}")
        return LLMConfig(profiles=self.profiles, roles={**self.roles, **overrides})


def load_llm_config(path: Path) -> LLMConfig:
    """Reads and validates an LLM config TOML file with `profiles` and `roles` tables."""
    with open(path, "rb") as f:
        return LLMConfig.model_validate(tomllib.load(f))


def load_key(path: Path, name: str) -> str:
    """Returns the API key `name` from a TOML file of `name = "key"` entries.

    Raises:
        FileNotFoundError: The key file does not exist.
        KeyError: The entry is missing or empty.
    """
    try:
        with open(path, "rb") as f:
            keys = tomllib.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"API key file {path} not found, copy configs/api_keys.example.toml there and fill in the keys"
        ) from None
    key = keys.get(name)
    if not isinstance(key, str) or not key:
        raise KeyError(f"API key {name!r} is missing or empty in {path}")
    return key


@dataclass(frozen=True)
class SessionFactory:
    """Opens chat sessions by role, the one place where config and keys become SDK clients."""

    config: LLMConfig
    keys_path: Path

    def open_session(self, role: str, system: str, tools: Sequence[ToolSpec]) -> ChatSession:
        """Opens a session on the profile configured for `role`.

        The key is read only for the profile in use, so running one vendor needs only
        that vendor's key.

        Raises:
            KeyError: `role` is not configured, or its API key is missing.
        """
        if role not in self.config.roles:
            raise KeyError(f"no profile configured for role {role!r}")
        profile = self.config.profiles[self.config.roles[role]]
        key = load_key(self.keys_path, profile.key)
        if profile.provider == "anthropic":
            client = anthropic.Anthropic(api_key=key, base_url=profile.base_url)
            return AnthropicSession(client, profile.model, system, tools, profile.options)
        # Baseline reviews can wait in the shared model-center queue for tens of
        # minutes. Keep a finite connection-establishment deadline, but do not
        # discard an already-dispatched model request because the queue/read took
        # longer than the SDK's 10-minute default.
        client_args = {
            "api_key": key,
            "base_url": profile.base_url,
            "timeout": httpx2.Timeout(None, connect=30.0),
        }
        if profile.client_max_retries is not None:
            client_args["max_retries"] = profile.client_max_retries
        client = openai.OpenAI(**client_args)
        if profile.provider == "openai_responses":
            return OpenAIResponsesSession(client, profile.model, system, tools, profile.options)
        return OpenAICompatSession(client, profile.model, system, tools, profile.options)

    def with_roles(self, overrides: Mapping[str, str]) -> "SessionFactory":
        """Returns a factory with some roles routed to other profiles, for ablations."""
        return SessionFactory(self.config.with_roles(overrides), self.keys_path)
