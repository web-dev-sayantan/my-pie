# 01 — The Core Agent Loop

At the heart of every coding harness (Claude Code, Codex, Pi, etc.) is one simple idea: **an LLM is stateless and can only produce text or structured tool calls — the harness is the `while` loop that turns those tool calls into real actions and feeds the results back.**

## How the Loop Works

```mermaid
flowchart TD
    A[User message] --> B[Append to messages history]
    B --> C[Call LLM with messages + tool schemas]
    C --> D[Stream text deltas to UI]
    D --> E[Append assistant message to history]
    E --> F{Provider stop reason}
    F -- tool_use --> G[Validate & execute each tool call]
    G --> H[Append tool_result blocks as user message]
    H --> I{Under maxIterations?}
    I -- Yes --> C
    I -- No --> J[Stop & yield max_iterations event]
    F -- end_turn --> K[Turn complete — wait for next user prompt]
    F -- max_tokens --> L[Keep partial text and report incomplete]
    F -- unusable response --> M[Roll back and report failure]
```

Every turn follows the same cycle:

1. **Send state:** Pass the full `messages` array, a `system` prompt, and the available `tools` (JSON Schemas) to the model.
2. **Stream output:** Forward text chunks (`text_delta`) to the UI as they arrive, and assemble the final assistant message (which may contain both `text` and `tool_use` content blocks).
3. **Check `stop_reason`:**
   - If `"end_turn"`, the model is done. Exit the loop and return control to the user.
   - If `"tool_use"`, execute every requested tool, collect the outputs into `tool_result` blocks, append them to `messages`, and **loop again**.
   - If `"max_tokens"`, keep any partial text and discard unexecuted tool calls. The session records `turn_incomplete` with `cause: "max_tokens"`. The iteration cap records `cause: "max_iterations"` after preserving the last paired tool batch.
   - An unusable provider response rolls back the turn and records `turn_failed`. A provider timeout remains distinguishable from a user cancellation.
4. **Recover from tool errors:** If a tool throws or receives invalid arguments, return the error text with `is_error: true` instead of crashing. That lets the model see what went wrong and self-correct on the next iteration.

## Why the Loop Is an `AsyncGenerator`

`runAgentLoop()` in `src/loop.ts` never prints to `stdout` or reads from `stdin`. Instead, it **yields typed `LoopEvent` objects** (`text_delta`, `tool_start`, `tool_end`, `turn_end`, `max_iterations`).

Because the engine only emits events:
- Today, `src/index.ts` is a tiny Node `readline` terminal REPL that subscribes to those events.
- Later, you can swap in a rich TUI (e.g., Ink) or a desktop/web GUI without touching a single line of the harness core.

## File Map

| File | Responsibility |
| --- | --- |
| `src/types.ts` | Core contracts: canonical `Message`, multimodal `ToolOutput`/`ToolContentBlock`, `ToolDefinition`, `LLMProvider`, `LoopEvent` |
| `src/tools.ts` | Minimal 5-tool coding core (`read_file`, `write_file`, `edit_file`, `grep`, `bash`) — see `06-minimal-tools-and-multimodal.md` |
| `src/tool-registry.ts` | Hybrid `ToolRegistry` exposing eager core tools + optional `tool_search`/`tool_call` for deferred MCP/external tools (see `03-hybrid-tool-loading.md`) |
| `src/loop.ts` | The provider-agnostic `while` loop driving `LLMProvider.streamTurn()` |
| `src/context.ts` | Live context tracking and two-stage compaction (see `04-context-and-compaction.md`) |
| `src/session.ts` & `src/store.ts` | Headless `AgentSession`/`SessionManager` and hybrid SQLite persistence (see `05-sessions-and-persistence.md`) |
| `src/providers/` | Wire-protocol adapters (`anthropic.ts`, `openai-compatible.ts`) and `registry.ts` (see `02-providers-and-caching.md`) |
| `src/index.ts` | Thin terminal REPL subscribing to session events and forwarding commands |
| `src/verify.ts` | Offline verification and adversarial regression suite |

Run `pnpm check` to type-check and run all verification cases. The cases use Node's built-in test runner, so you can rerun a case by name from the project root.

```bash
node --import tsx --test-name-pattern='SQLite rolls back' src/verify.ts
```

## Harness Layers (Built in Later Steps)

Keeping `src/loop.ts` focused strictly on the core loop lets higher layers compose cleanly around it:
- Pluggable providers & prompt caching (`02-providers-and-caching.md`)
- Hybrid deferred tool loading (`03-hybrid-tool-loading.md`)
- Context window tracking & two-stage compaction (`04-context-and-compaction.md`)
- Headless sessions, parallel threads & SQLite persistence (`05-sessions-and-persistence.md`)
- Minimal 5-tool core (`bash` + multimodal `read_file`) (`06-minimal-tools-and-multimodal.md`)
- Upcoming: local HTTP + SSE daemon, permission/approval gates, and MCP/Code Mode integration
