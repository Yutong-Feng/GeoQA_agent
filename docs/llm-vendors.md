# LLM vendors

How each adapter in `geoqa/llm/` meets its vendor's rules, and where every configured model ID comes from. The vendor-neutral design, configuration and ablations are in [llm.md](llm.md).

## Models

Each vendor has a `<vendor>-flagship` and a `<vendor>-cheap` profile in `configs/llm.toml`.

| Vendor | Flagship | Cheap | Source |
|---|---|---|---|
| Claude | `claude-opus-5-5` | `claude-haiku-5-5` | [models overview](https://platform.claude.com/docs/en/about-claude/models/overview) |
| OpenAI | `gpt-6.1-sol` | `gpt-5.6-luna` | [models](https://developers.openai.com/api/docs/models), [gpt-5.6-luna](https://developers.openai.com/api/docs/models/gpt-5.6-luna) |
| xAI | `grok-4.7` | `grok-4.3` | [models](https://docs.x.ai/developers/models) |
| DeepSeek | `deepseek-v4-pro` | `deepseek-flash` | [models and pricing](https://api-docs.deepseek.com/quick_start/pricing) |
| Qwen | `qwen3.8-max` | `qwen3.8-flash` | [text generation models](https://www.alibabacloud.com/help/en/model-studio/text-generation-model) |

## Claude

`geoqa/llm/anthropic_chat.py:AnthropicSession` calls the beta Messages endpoint, which accepts the `betas` and `fallbacks` a profile sets. Profiles state adaptive thinking and an explicit effort in `options`, since effort sets both thinking depth and token spend. `claude-flagship` turns on server-side refusal fallbacks with `fallbacks = "default"` and the `server-side-fallback-2026-07-01` beta, so the API retries a declined request on a fallback model it picks by refusal category. `claude-haiku-5-5` has no server-side fallback.

Every response's content blocks are appended to the transcript unchanged, so thinking blocks keep their signatures and the history stays append-only. Tool choice stays `auto`, because Opus 5.5 rejects forced tool choice, and the system prompt steers tool use instead. A refusal with no content adds no assistant message, since an empty one would invalidate the next request.

## OpenAI

Both OpenAI profiles use `geoqa/llm/openai_responses.py:OpenAIResponsesSession` on `client.responses.create`. GPT-6 models do not support tool calls on Chat Completions, and only the Responses API carries reasoning across the turns of a tool loop ([reasoning guide](https://developers.openai.com/api/docs/guides/reasoning)).

The session replays its transcript rather than pointing at a stored response, so profiles set `store = false` and no `previous_response_id` is sent. The system prompt goes in `instructions`. Each response's output items are appended exactly as returned and in order, through `item.to_dict(mode="json")`, which keeps wire names such as `async`. Reasoning items arrive with their encrypted content by default and are replayed with it, which meets OpenAI's requirement that reasoning items preceding a function call travel back with that call's output, so profiles set no `include`.

Tool results go back as `function_call_output` items. These have no error flag, so an error result is sent with its content prefixed by `ERROR: `.

Every function sets `strict` explicitly, and it is true only when `_enforceable` accepts the schema under OpenAI's strict rules ([structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs)). Leaving `strict` out would let the API rewrite the schema into strict form, which turns defaulted fields into required nullable ones that the caller's pydantic validation then rejects.

A completed response maps to `tool_use` when it holds function calls and to `end` otherwise, and a refusal content part maps to `refusal`. An incomplete response maps to `max_tokens` when it hit `max_output_tokens`, and its function calls still need answers, or to `refusal` when content filtering stopped it.

`gpt-6.1-sol` accepts effort from `low` to `max`, with no `none` or `minimal`, and runs at `high`. `gpt-5.6-luna` runs at `medium`. Both set `max_output_tokens = 32000`, because the limit counts reasoning tokens and OpenAI suggests leaving at least 25000 ([gpt-6.1-sol](https://developers.openai.com/api/docs/models/gpt-6.1-sol), [gpt-5.6-luna](https://developers.openai.com/api/docs/models/gpt-5.6-luna)).

## OpenAI-compatible vendors

`geoqa/llm/openai_chat.py:OpenAICompatSession` serves xAI, DeepSeek and Qwen over Chat Completions.

| Vendor | `base_url` | Key entry |
|---|---|---|
| xAI | `https://api.x.ai/v1` | `xai` |
| DeepSeek | `https://api.deepseek.com` | `deepseek` |
| Qwen, Singapore | `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` | `dashscope` |

Model Studio keys are bound to their region, and a key used on another region's endpoint returns 401 ([base URLs](https://www.alibabacloud.com/help/en/model-studio/base-url)).

- **No `strict`, default `tool_choice`.** xAI already treats function schemas as strict, DeepSeek's strict mode needs its `/beta` base URL, and Qwen documents no strict mode for functions.
- **`reasoning_content` goes back unchanged, and only when the vendor returned it.** DeepSeek returns 400 when a tool-using request drops earlier reasoning ([thinking mode](https://api-docs.deepseek.com/guides/thinking_mode)), and Qwen 3.8 preserves thinking by default and expects it in that field ([Qwen on Chat Completions](https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions)).
- **Stop reasons.** `stop` and xAI's `end_turn` map to `end`, and `content_filter` or a `message.refusal` maps to `refusal`. A token cutoff maps to `max_tokens` even when the turn carries tool calls, since those calls may be truncated. DeepSeek's `insufficient_system_resource` and `aborted` raise, because the turn did not complete.
- **Error results.** Chat Completions tool messages have no error flag, so a `ToolResult` with `is_error=True` is sent with its content prefixed by `ERROR: `.
- **Vendor request fields go in `options`**, such as Qwen's `extra_body = { enable_thinking = true }`.

## Known limits

- Chat Completions carries no reasoning across turns, so Grok reasoning starts afresh on each turn of a tool loop, as OpenAI reasoning would for a profile that routes OpenAI through `openai_compat`.
- xAI labels Chat Completions as legacy, with no sunset date ([legacy Chat Completions](https://docs.x.ai/developers/model-capabilities/legacy/chat-completions)).
- Stateless replay of OpenAI reasoning items under `store = false`, and the effect of replayed message `phase` values, are verified only by unit tests until the live tests run.
- Whether Claude token counts include every attempt when a server-side fallback fires is unverified.
