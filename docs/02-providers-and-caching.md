# 02 — Pluggable Providers & Prompt Caching

## Making Providers Pluggable (Ports & Adapters)

Every LLM vendor uses slightly different wire formats for system prompts, tool calls, tool results, and stop reasons. To keep `src/loop.ts` clean, **provider SDK types stop at the adapter boundary**:

```mermaid
flowchart LR
    Loop["src/loop.ts<br/>(Canonical Message[])"] --> Port["LLMProvider interface<br/>streamTurn()"]
    Port --> Anthropic["providers/anthropic.ts<br/>Anthropic Messages API"]
    Port --> OpenAI["providers/openai-compatible.ts<br/>OpenAI Chat Completions API"]
    OpenAI --> OR["OpenRouter preset"]
    OpenAI --> OAI["OpenAI preset"]
    OpenAI --> Ollama["Ollama preset"]
```

Three design rules keep this maintainable:

1. **Canonical `Message` type (`src/types.ts`):** Conversation history is stored as our own `user` / `assistant` / `tool_results` union — never raw SDK objects. That lets you switch providers mid-conversation (`/use openrouter openai/gpt-4.1`) while keeping full history.
2. **One adapter per *wire protocol*, not per vendor:** `src/providers/anthropic.ts` speaks the Anthropic Messages API, while `src/providers/openai-compatible.ts` speaks OpenAI Chat Completions with a configurable `baseURL`. OpenRouter, OpenAI, and Ollama are just small presets in `src/providers/registry.ts`.
3. **Pure wire builders:** Each adapter isolates request serialization in a pure function (`buildAnthropicRequest`, `buildOpenAIRequest`), making wire formats and cache markers easy to verify offline.

---

## Prompt Caching Without Spaghetti

Coding loops resend the same prefix (tools + system prompt + prior turns) on every single tool iteration, so prompt caching is critical for both latency and cost.

We keep caching out of `src/loop.ts` by splitting responsibilities in two:

### 1. Universal Rule (Core Loop)
All LLM prompt caches are **exact prefix caches**. The core loop only needs to obey one rule:
- Keep `tools`, `system`, and earlier `messages` **immutable and append-only** (never inject changing timestamps into the system prompt or rewrite old turns).

The loop passes a single boolean `promptCaching: true` to the active provider.

### 2. Provider-Specific Activation (Inside Each Adapter)

| Provider / Route | How Caching Is Activated | Usage Field Mapped to `TokenUsage` |
| --- | --- | --- |
| **Anthropic** (`anthropic.ts`) | **Explicit (`cache_control: { type: "ephemeral" }`)** on 3 breakpoints: (1) last tool, (2) system block, (3) rolling tail of the last user/tool_result message | `cache_read_input_tokens`, `cache_creation_input_tokens` |
| **OpenAI** (`openai-compatible.ts`) | **Automatic** prefix caching (≥ 1024 tokens) — no markers needed | `prompt_tokens_details.cached_tokens` (via `stream_options.include_usage`) |
| **OpenRouter → `anthropic/*` or `google/*`** | **Explicit (`cache_control: { type: "ephemeral" }`)** on system + rolling tail multipart text blocks | `prompt_tokens_details.cached_tokens`, `cache_write_tokens` |
| **OpenRouter → `openai/*`, `deepseek/*`, etc.** | **Automatic** prefix caching — plain string messages, no extra fields | `prompt_tokens_details.cached_tokens` |
| **Local (Ollama)** | Handled by local KV-cache prefix reuse | Standard prompt/completion counts |

Because every adapter normalizes metrics back into `{ inputTokens, outputTokens, cacheReadTokens, cacheWriteTokens }`, the loop and REPL remain completely provider-blind while still showing live cache hits on every turn.
