# LLM layer

`geoqa/llm/` gives any module a tool-calling chat session on Claude, OpenAI or an OpenAI-compatible vendor, and configuration decides which model serves which module. Per-vendor behavior and the source of every model ID are in [llm-vendors.md](llm-vendors.md).

## Neutral turns, native transcripts

Vendors differ less in how a request is sent than in how a conversation is stored. Claude returns thinking blocks whose signatures must come back unchanged, and reasoning vendors attach items or fields with their own replay rules. A vendor-neutral transcript would drop these silently and weaken tool loops on some vendors only, which would skew every comparison between them.

Each session therefore keeps its transcript in the vendor's native format, and only the turn is neutral. The caller sends user text and `ToolResult`s and receives a `Reply` with text, `ToolCall`s, a normalized stop reason and token counts.

caller → `SessionFactory.open_session(role, system, tools)` → `ChatSession.send(text)` → `Reply` → caller runs the tool calls → `ChatSession.send(results=...)` → ... → `Reply` with stop `end`

## Modules

| Module | Responsibility |
|---|---|
| `geoqa/llm/base.py` | `ToolSpec`, `ToolCall`, `ToolResult`, `Reply`, the `ChatSession` protocol, and `check_turn`, which rejects a turn that does not answer exactly the pending tool calls |
| `geoqa/llm/config.py` | `Profile` and `LLMConfig` validate `configs/llm.toml`, `load_key` reads one API key, and `SessionFactory` turns a role into a session |
| `geoqa/llm/anthropic_chat.py` | `AnthropicSession` on the official `anthropic` SDK, provider `anthropic` |
| `geoqa/llm/openai_responses.py` | `OpenAIResponsesSession` on the official `openai` SDK and the Responses API, provider `openai_responses` |
| `geoqa/llm/openai_chat.py` | `OpenAICompatSession` on the official `openai` SDK and the Chat Completions API, provider `openai_compat`, which reaches xAI Grok, DeepSeek and Qwen through `base_url` |

`ToolCall.arguments` stays raw JSON text. OpenAI-compatible vendors can return malformed JSON, so the caller validates the text with the tool's pydantic model and sends any failure back as a `ToolResult` with `is_error=True`.

Each adapter maps its vendor's stop reasons onto `end`, `tool_use`, `max_tokens` and `refusal`, and raises on any other, so an unfamiliar stop reason fails loudly instead of being mistaken for a finished turn. A failed request or an unhandled stop leaves the transcript as it was, so the same turn can be sent again.

## Configuration

`configs/llm.toml` holds named profiles and the profile each role uses. Profiles are named `<vendor>-flagship` and `<vendor>-cheap` for `claude`, `openai`, `grok`, `deepseek` and `qwen`.

```toml
[profiles.deepseek-flagship]
provider = "openai_compat"
model = "deepseek-v4-pro"
key = "deepseek"
base_url = "https://api.deepseek.com"
options = { max_tokens = 16000 }
```

| Profile key | Meaning |
|---|---|
| `provider` | `anthropic`, `openai_responses` or `openai_compat`, which selects the adapter |
| `model` | Model ID sent to the vendor |
| `key` | Entry name in `secrets/api_keys.toml` |
| `base_url` | Vendor endpoint, omitted for the SDK default |
| `options` | Keyword arguments passed verbatim to every SDK call, such as `max_tokens`, `reasoning` or vendor fields under `extra_body` |

The `[roles]` table maps a module name to a profile name, and `answering` and `interpreter` route to `claude-flagship`. A role that names an unknown profile, or a misspelled profile key, fails when the file loads.

There is no shared temperature or effort field. Vendors disagree on which sampling and reasoning parameters a model accepts, and Claude Opus 5.5 and OpenAI reasoning models reject `temperature` outright, so a shared field would break some profiles. Each profile states its parameters in `options`, in its vendor's own terms.

## Secrets

Keys live in `secrets/api_keys.toml` as one `name = "key"` entry per vendor. The `secrets/` folder is gitignored, and `configs/api_keys.example.toml` is the template to copy. `SessionFactory.open_session` reads only the key of the profile it opens, so running one vendor needs only that vendor's key. A missing file raises `FileNotFoundError` that points to the template, and a missing or empty entry raises `KeyError` that names the entry and the file.

## Ablations

A role moves to another profile without editing the config. `SessionFactory.with_roles` returns a factory with the role rerouted, and `LLMConfig.with_roles` does the same for a config. Both reject a role that is not configured, which catches typos, and a profile that does not exist.

```python
factory = SessionFactory(load_llm_config(Path("configs/llm.toml")), Path("secrets/api_keys.toml"))
session = factory.with_roles({"answering": "deepseek-flagship"}).open_session("answering", system, tools)
```

`tests/llm/test_live.py` runs one real tool-call round trip per profile. The second turn replays the first, so the test also checks that vendor-specific blocks survive a replay. These tests call vendor APIs and cost money, so `addopts` in `pyproject.toml` deselects the `live` marker by default.

```bash
.venv/bin/python -m pytest -m live
.venv/bin/python -m pytest -m live -k deepseek-flagship
```

A profile whose key is missing is skipped.

## Strict tool use

An adapter sends a tool as strict only when its vendor's strict mode can enforce the tool's schema. Otherwise the caller's pydantic validation of `ToolCall.arguments` is the only check.

| Adapter | A tool is strict when |
|---|---|
| `geoqa/llm/anthropic_chat.py:_enforceable` | every object sets `additionalProperties: false` and no numeric or string-length constraint appears |
| `geoqa/llm/openai_responses.py:_enforceable` | the root is an object, every object is closed and lists all its properties as required, and only supported keywords and formats appear |
| `geoqa/llm/openai_chat.py` | never |

`QuerySpec` holds two open dicts, `aggregate` and `SpatialFilter.geometry`, so a tool built from it is never strict. Closed schemas whose fields are all required, such as `TimeWindow`, are strict on both Claude and OpenAI.

## Known limits

- Bare model IDs may move to newer snapshots on the vendor's side unless the vendor documents otherwise, so a rerun can reach different weights than the original run.
- Requests are not streamed, so output limits stay at levels the SDKs accept without streaming.
