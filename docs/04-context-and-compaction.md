# 04 — Context Window Tracking & Two-Stage Compaction

A coding session grows quickly because every turn resends the full prefix (`system + tools + messages`). Managing that window cleanly requires solving two problems without fighting prompt caching: **accurate occupancy tracking** and **high-signal compaction**.

## 1. Accurate Context Tracking

Current context occupancy is **not** a cumulative sum of `inputTokens` across turns — it is the latest turn's **total prompt size + output tokens**:

- **Anthropic:** `usage.input_tokens` only reports uncached tokens, so true prompt size is `input_tokens + cache_read_input_tokens + cache_creation_input_tokens`.
- **OpenAI / OpenRouter / oMLX:** `usage.prompt_tokens` already includes cached tokens.

Both adapters normalize this into `usage.promptTokens` (`src/types.ts`). Between turns, `ContextTracker` (`src/context.ts`) anchors to the last exact `promptTokens + outputTokens` and adds a fast `Math.ceil(chars / 4)` delta for any newly appended messages or tool outputs.

Use `/context` in the REPL to inspect the breakdown, or `/context 32768` (or `CONTEXT_WINDOW=32768`) to override the window for local models.

## 2. Why High-Water-Mark Compaction Preserves Prompt Caches

A sliding window that mutates old messages on every turn busts your prompt cache on every call. Instead, `runAgentLoop` stays strictly **append-only** until utilization crosses the high-water threshold (default **80%**), then compacts in a single jump so subsequent turns enjoy a fresh streak of cache hits.

## 3. Brave Two-Stage Escalation

```mermaid
flowchart TD
    A["Context ≥ 80% (or /compact)"] --> B["Stage 1: Mask interim tool outputs<br/>Replace bulky tool_results with 1-line stubs<br/>Keep all user/assistant text + tool call args"]
    B --> C{"Now ≤ 55% of window<br/>(and not --summarize)?"}
    C -- Yes --> D["Done! Zero LLM cost, zero summary drift"]
    C -- No --> E["Stage 2: Structured LLM summary<br/>Split on safe user boundary<br/>Summarize already-masked head, keep ~20% tail verbatim"]
```

### Stage 1 — Observation Masking (Default, Zero LLM Cost)
In coding harnesses, 70–90% of context bloat comes from stale `read_file`, `grep`, `bash`, and image tool outputs whose signal was already distilled in the assistant's subsequent reply.

Stage 1 (`maskToolOutputs`) replaces bulky text tool outputs **and** older multimodal image outputs with clean 1-line stubs while preserving exact `toolCallId` pairing required by Anthropic and OpenAI:

```text
[cleared: bash("git diff") — 162 lines, 4,820 chars; retrieve with read_file({"path":"tool-output:out_550e8400-e29b-41d4-a716-446655440000"})]
[cleared: read_file("assets/diagram.png") — 1 image (image/png, 48.2 KB); original capture unavailable]
```

Vision blocks use a realistic vision token heuristic (`IMAGE_TOKEN_ESTIMATE = 1,600` tokens per image, rather than `base64.length / 4`) so reading a screenshot never falsely triggers emergency compaction, while Stage 1 masking ensures old base64 payloads are dropped cleanly once no longer needed. Stage 2 summarization also strips base64 via `formatToolOutputText()` before calling the summary model.

- **Auto-compaction** keeps the latest 2 `tool_results` turns intact (`keepRecentToolMessages: 2`) so an in-flight multi-step tool chain doesn't lose what it just read.
- **Manual `/compact`** clears all interim tool outputs (`keepRecentToolMessages: 0`) and stops immediately if context is comfortably below target.
- **Safe undo (`/restore`)**: every compaction (auto or manual) saves a 1-slot pre-compaction snapshot on `ContextTracker`, so `/restore` instantly rolls back if a model ever loses its thread.
- **Atomic turn rollback**: before each turn starts, the REPL snapshots both `messages` and `ContextTracker` state (`snapshotState()` / `restoreState()`). If an auto-compacted turn is cancelled or errors mid-flight, both history and tracker metrics/snapshots roll back together so `/restore` never resurrects a failed turn.

### Captured output

A session retains its latest 128 captured tool results, including results recorded before a cancellation. A stored `tool_end` event keeps a preview of up to 2,048 characters and an `outputRef`. SQLite writes the capture and the event in the same transaction, so a subscriber can look it up as soon as the event arrives. The archive survives restart with a SQLite store and is deleted with the session.

Pass the reference to `AgentSession.getToolOutput(ref)` or call `read_file({"path":"tool-output:<ref>"})` in the same session. Retrieval reads the original capture. An evicted, unknown, or foreign reference reports that the output is unavailable. Use a leading `./` to read a workspace file whose name starts with `tool-output:`.

The archive stores up to 128 KiB of serialized output per result. Larger results retain a text preview marked as truncated. Tool-specific limits still apply. For example, a Bash result may already include an abbreviated head and tail and the tool's original truncation notice. Replay keeps the reference even after eviction.

### Stage 2 — Structured LLM Summary (Fallback / Explicit `/compact --summarize [focus]`)
When dialogue text itself still exceeds target (e.g., marathon sessions or small 32k local windows), or when you pass `--summarize` / a focus topic:

1. `findSafeSplitIndex()` finds a split point that keeps ~20% of the window verbatim at the tail and **only splits on a `role === "user"` boundary** — guaranteeing an `assistant(toolCalls)` and its paired `tool_results` are never separated.
2. The LLM summarizes the **already-masked** head into a structured 5-part handoff (Goal, Decisions, Files, Verification/Errors, Next Steps).
3. The head is replaced with `[user summary, assistant ack, ...tail]` to keep strict `user`/`assistant` alternation valid across all providers.
