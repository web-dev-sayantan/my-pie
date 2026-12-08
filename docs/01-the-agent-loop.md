# 01 — The Core Agent Loop

At the heart of every coding harness (Claude Code, Codex, Pi, etc.) is one simple idea: **an LLM is stateless and can only produce text or structured tool calls — the harness is the `while` loop that turns those tool calls into real actions and feeds the results back.**

## How the Loop Works

```mermaid
flowchart TD
    A[User message] --> B[Append to messages history]
    B --> C[Call LLM with messages + tool schemas]
    C --> D[Stream text deltas to UI]
    D --> E[Append assistant message to history]
    E --> F{stop_reason == 'tool_use'?}
    F -- Yes --> G[Validate & execute each tool call]
    G --> H[Append tool_result blocks as user message]
    H --> I{Under maxIterations?}
    I -- Yes --> C
    I -- No --> J[Stop & yield max_iterations event]
    F -- No --> K[Turn complete — wait for next user prompt]
```

Every turn follows the same cycle:

1. **Send state:** Pass the full `messages` array, a `system` prompt, and the available `tools` (JSON Schemas) to the model.
2. **Stream output:** Forward text chunks (`text_delta`) to the UI as they arrive, and assemble the final assistant message (which may contain both `text` and `tool_use` content blocks).
3. **Check `stop_reason`:**
   - If `"end_turn"` (or anything other than `"tool_use"`), the model is done. Exit the loop and return control to the user.
   - If `"tool_use"`, execute every requested tool, collect the outputs into `tool_result` blocks, append them to `messages`, and **loop again**.
4. **Recover from tool errors:** If a tool throws or receives invalid arguments, return the error text with `is_error: true` instead of crashing. That lets the model see what went wrong and self-correct on the next iteration.

## Why the Loop Is an `AsyncGenerator`

`runAgentLoop()` in `src/loop.ts` never prints to `stdout` or reads from `stdin`. Instead, it **yields typed `LoopEvent` objects** (`text_delta`, `tool_start`, `tool_end`, `turn_end`, `max_iterations`).

Because the engine only emits events:
- Today, `src/index.ts` is a tiny Node `readline` terminal REPL that subscribes to those events.
- Later, you can swap in a rich TUI (e.g., Ink) or a desktop/web GUI without touching a single line of the harness core.

## File Map

| File | Responsibility |
| --- | --- |
| `src/types.ts` | Core contracts: canonical `Message`, `ToolDefinition`, `LLMProvider`, `LoopEvent` |
| `src/tools.ts` | Eager core coding tools (`list_files`, `read_file`, `grep`, `write_file`, `edit_file`) and deferred git tools |
| `src/tool-registry.ts` | Hybrid `ToolRegistry` exposing eager tools + `tool_search`/`tool_call` (see `03-hybrid-tool-loading.md`) |
| `src/loop.ts` | The provider-agnostic `while` loop driving `LLMProvider.streamTurn()` |
| `src/providers/` | Wire-protocol adapters (`anthropic.ts`, `openai-compatible.ts`) and `registry.ts` (see `02-providers-and-caching.md`) |
| `src/index.ts` | Thin terminal REPL that feeds user prompts into the loop and renders events |
| `src/verify.ts` | Offline verification script testing the loop, adapters, and prompt caching |

## What Comes Next (Intentionally Omitted Here)

To keep step 1 focused strictly on the loop itself, we left out later harness layers:
- Write/edit & shell execution tools
- Permission / approval gates before destructive tool calls
- Context window tracking & compaction
- Persistent sessions and subagents
