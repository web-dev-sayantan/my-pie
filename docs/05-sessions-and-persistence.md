# 05 — Headless Sessions, Parallel Threads & Hybrid Persistence

Up through Step 4, the core loop (`src/loop.ts`), providers, hybrid tool registry, and compaction engine were already stateless and composable — **except** that all per-conversation state (`provider`, `model`, `messages`, `ContextTracker`, `AbortController`, and atomic rollback) lived as local variables inside `main()` in `src/index.ts`.

To support **persistent threads that survive restarts**, **multiple threads running in parallel**, and a **local client–server daemon** (Step 6, where a CLI, web UI, or desktop app can attach to the exact same live thread), we need to lift conversation state out of the REPL into a headless session layer backed by a durable store.

## 1. Architecture Overview

```mermaid
flowchart TB
    CLI["CLI REPL (src/index.ts)"] --> SM
    Daemon["Future HTTP + SSE Daemon (Step 6)"] -.-> SM
    SM["SessionManager (src/session.ts)<br/>Live session cache · prefix lookup · startup crash recovery"] --> S1["AgentSession #1<br/>cwd: /repo-a · single-flight lock · pub/sub"]
    SM --> S2["AgentSession #2<br/>cwd: /repo-b · single-flight lock · pub/sub"]
    S1 --> Loop["runAgentLoop (src/loop.ts)<br/>passes ToolContext { cwd, signal, sessionId }"]
    S2 --> Loop
    S1 --> Port["SessionStore Port (src/store.ts)"]
    S2 --> Port
    Port --> SQLite["SqliteSessionStore (node:sqlite WAL)<br/>sessions metadata + state_json checkpoint + session_events log"]
    Port --> Mem["InMemorySessionStore (tests / ephemeral)"]
```

Four architectural seams were tightened in this step:

1. **Headless `AgentSession` (`src/session.ts`):** Owns one thread's identity (`id`, `cwd`, `title`), model/provider config, `messages`, `ContextTracker`, single-flight turn execution, atomic rollback, and multi-consumer event fan-out. Zero UI or transport imports.
2. **Multi-thread `SessionManager` (`src/session.ts`):** Manages session creation, unique-prefix ID resolution (`/resume a1b2`), live in-memory instance caching (so two clients attaching to the same session share one live `AgentSession`), and automatic startup crash recovery.
3. **`ToolContext` on `ToolDefinition.execute(input, ctx)` (`src/types.ts`, `src/tools.ts`, `src/tool-registry.ts`, `src/loop.ts`):** Every tool call now receives `{ cwd, signal, sessionId }`. Tools no longer depend on process-global `process.cwd()`, child processes (`git`, future `bash`) cancel cleanly on `AbortSignal`, and aborts inside tools are re-thrown rather than swallowed as recoverable `isError` tool results.
4. **Hybrid Event-Sourced `SessionStore` (`src/store.ts`):** Durable persistence built on Node's built-in `node:sqlite` (`DatabaseSync`, zero npm dependencies) behind a narrow `SessionStore` port.

---

## 2. Persistence Rationale: Why a Hybrid Event-Sourced SQLite Store?

When designing local persistence for a coding harness, there are two classic choices — **per-session JSONL files** or a **normalized SQLite database** — and each has a clear blind spot when used alone:

| Dimension | Per-Session JSONL (`<id>.jsonl`) | Pure Normalized SQLite | **Hybrid Event-Sourced SQLite (Chosen)** |
| :--- | :--- | :--- | :--- |
| **Sidebar listing & sorting** | Slow / requires a separate `index.json` that can drift out of sync | Instant indexed `ORDER BY updated_at DESC` | **Instant indexed `sessions` table** |
| **Schema evolution** (e.g. adding `approval_requested` later) | Zero migrations (just append new JSON objects) | Requires `ALTER TABLE` / new tables per event shape | **Zero migrations** (`session_events.payload_json`) |
| **Reconnect catch-up (`afterSeq=N`)** | O(N) file scan + line parsing | Indexed `WHERE session_id = ? AND seq > ?` | **Indexed `PRIMARY KEY (session_id, seq)`** |
| **Fast cold resume + `/restore` + rollback** | Must replay full log and reconstruct compactions/rollbacks | Requires complex relational message/snapshot tables | **O(1) `sessions.state_json` atomic checkpoint** |
| **Crash safety & parallel threads** | Torn last line on kill; manual file locking | WAL mode atomic transactions | **WAL mode + `BEGIN IMMEDIATE` transactions** |
| **Dependencies** | None | Often native C++ addons (`better-sqlite3`) | **Zero npm deps** (Node built-in `node:sqlite`) |

### The Hybrid Schema

1. **`sessions` table (Relational Metadata + Atomic Checkpoint)**
   - Stores indexed queryable metadata: `id`, `title`, `cwd`, `provider_id`, `model`, `prompt_caching`, `context_window_override`, `status`, `owner_pid`, `active_turn_id`, `message_count`, `last_seq`, `created_at`, `updated_at`.
   - Stores a single `state_json` column holding `{ messages, contextTracker }` — the exact last **committed** state (including compaction stats and the 1-slot `/restore` snapshot!).
   - Sidebar listing (`listSessions()`) never reads `state_json` or touches `session_events`. Resuming a 500-turn thread (`getSession()`) is a single O(1) primary-key read.

2. **`session_events` table (Append-Only JSON Event Log)**
   - Columns: `(session_id, seq, type, created_at, payload_json)` with `PRIMARY KEY (session_id, seq)` and `ON DELETE CASCADE`.
   - Every committed event gets a strictly monotonic `seq` allocated inside a `BEGIN IMMEDIATE` transaction alongside `sessions.last_seq`.
   - Gives JSONL-like schema flexibility for future event types (`approval_requested`, `approval_resolved`, sub-agent events) while supporting indexed `WHERE session_id = ? AND seq > ? ORDER BY seq ASC` replay for HTTP/SSE reconnects in Step 6.

---

## 3. Committed vs. Ephemeral Events & Zero-Race `afterSeq` Replay

Not every event belongs in SQLite:

- **Committed (`StoredSessionEvent`, `seq: number`):** `user_message`, `iteration_start`, `tool_start`, `tool_end`, `compaction`, `assistant_message`, `turn_end`, `max_iterations`, `turn_completed`, `turn_incomplete`, `turn_failed`, `session_updated`. Persisted atomically in `session_events`, assigned monotonic `seq`, and broadcast to live subscribers.
- **Ephemeral (`EphemeralSessionEvent`, `seq: null`):** `text_delta`. Broadcast live in memory to all attached subscribers so terminals and web UIs stream token-by-token, without writing thousands of SQLite rows per reply. Once the model finishes an iteration, the complete `assistant_message` is persisted with a real `seq`.

### Why Synchronous `SessionStore` Eliminates the Catch-Up Race

A subtle bug in async pub/sub systems happens when a client reconnects mid-turn with `afterSeq = 12`:
1. Client awaits `db.getEvents(id, { afterSeq: 12 })` (returns `13, 14`).
2. While that Promise is awaiting, event `15` fires to live subscribers.
3. Client registers its live listener and permanently misses `15` (or needs a complex temporary buffer + deduplicator).

Because Node's built-in `DatabaseSync` (and `InMemorySessionStore`) executes **synchronously** on the JS event loop, `session.subscribe(listener, { afterSeq })` replays `seq > afterSeq` and registers `listener` in `subscribers` in the **same synchronous tick** — zero race window, zero missed events, zero duplicates.

---

## 4. Concurrency, Atomic Rollback & Crash Recovery

- **Parallel across sessions, single-flight within a session (in-process & cross-process):** `SessionManager` can run any number of `AgentSession`s concurrently via `Promise.all(...)`, each isolated to its own `cwd`, `messages`, `ContextTracker`, and `AbortController`. `store.beginRun()` atomically checks `status` and records `owner_pid` + `active_turn_id` inside a `BEGIN IMMEDIATE` transaction, rejecting concurrent turns on the same session both within a process and across multiple CLI processes (mapping cleanly to HTTP `409 Conflict` in Step 6).
- **Atomic checkpoint + event commits:** Turn start (`beginRun`), turn completion/rollback, compaction, and metadata updates (`commitCheckpoint`) write both the `sessions` row update and the corresponding `session_events` entry in a **single** SQLite transaction so crashes can never leave a committed checkpoint without its terminal event.
- **Atomic rollback on error / timeout / cancel:** Before a turn starts, `AgentSession` snapshots `messages`, `ContextTrackerState`, and `title`. `beginRun()` marks `status = 'running'` **without** overwriting `state_json` or persisting tentative auto-derived titles. If the turn fails, times out, or is cancelled (even late during `turn_end`), both memory and SQLite restore to the pre-turn checkpoint, and a `turn_failed { aborted, rolledBack: true }` event is appended atomically.
- **PID-aware crash recovery on restart:** If a process is killed (`SIGKILL` / power loss) mid-turn, `sessions.state_json` still holds the last clean pre-turn checkpoint (never a half-written `tool_use` without `tool_results`). On next startup, `SessionManager` calls `store.recoverInterruptedSessions()`, which checks `owner_pid` liveness so another live CLI terminal is never clobbered, flips only dead-process `running` sessions back to `idle`, and appends `turn_failed` using the recorded `active_turn_id`.
- **Graceful async shutdown:** `await manager.close()` marks sessions as closing, cancels active runs, and waits for rollback before closing SQLite. If the deadline expires, it records the interruption atomically against the owned claim and fences late provider or tool callbacks. If that write fails, the manager leaves SQLite open so shutdown can be retried.

---

### Workspace write ownership

A write-capable turn claims its physical Git worktree root before starting. Outside Git it claims the physical working directory. Separate processes using different session databases still coordinate. Symlink aliases and overlapping workspace roots share the guard, while separate worktrees and read-only sessions can run concurrently.

When another turn holds the workspace, retry after it settles or use a separate worktree. The daemon returns `409 Conflict`. The lease covers the turn's reads, writes, and terminal checkpoint. It stays held until any tool still unwinding during forced shutdown returns or the process exits. The guard coordinates My Pie turns. External editors and commands can still change the same files.

On Unix, the coordination files live in `/tmp/my-pie-workspace-locks-<uid>` and their timestamps refresh on use. Old files can accumulate. Exclude this directory from live temporary-file cleanup and remove it only when all My Pie processes for that user are stopped.

### Steering a live turn

Call `session.steer({ expectedTurnId, requestId, content })` on the process that owns the active turn. A retry of the same request ID and content receives a duplicate receipt without writing another event. The caller must submit a new message after a turn has settled.

`steering_accepted` records the request before it enters the in-memory input queue. `steering_delivered` identifies when the input joins a model request batch after the preceding tool results. A correction pending at a normal stop gets another model call within the existing iteration budget. A correction queued while delivery callbacks run waits for the next batch.

If a limit, failure, cancellation, or crash leaves accepted requests undelivered, the terminal event includes `discardedSteering` with the affected request IDs and reason. Recovery writes that disposition in the same transaction that releases ownership. A delivery event records the local request batch. The provider may still miss that input if cancellation happens before the call, and a failed turn rolls back its conversation checkpoint.

### Workspace effects

The dispatcher records `tool_effect_intent` after authorizing a resolved effectful tool and before executing it. It records `tool_effect_result` when the executor returns or throws, including when cancellation follows the executor's return. These records share the session and turn IDs. An invocation ID is unique within its turn even when a provider repeats a tool call ID.

- A returned `write_file` or `edit_file` is **confirmed** at the requested workspace-relative path.
- An attempted shell command, another tool with unknown effects, or a failed file operation may have changed state. These results are **possible** effects.
- An intent without a recorded result is **uncertain**.

`TurnOutcome.workspaceEffects` reports these observations when present. After reopening a session, `getWorkspaceEffects(turnId)` reconstructs them from its event log. Older turns without effect records return an empty list. A failed or cancelled turn rolls back the conversation checkpoint. Effect reports describe what tools may have changed on disk.

### Queued follow-ups

`enqueueFollowUp({ requestId, content })` records a new queue entry. Repeating its request ID with the same content returns the existing entry. `getFollowUps()` lists entries in submission order and `removeFollowUp(requestId)` removes an unstarted entry. Clients receive `follow_up_queued`, `follow_up_removed`, and `user_message` with a `followUpId` when the entry starts.

The store claims the first queued entry in the same transaction that starts its turn. While a run is active, queue changes must go through its owning session. The store checks ownership and the active turn ID in the same transaction as the queue change. A live session drains accepted entries after the current run settles, including after failure or user cancellation. Closing stops the drain before starting any more entries. Reopening exposes the saved queue for inspection. `resumeFollowUps()` starts processing it, and finishing a new run also resumes the drain. An entry already marked started is never automatically retried, including after a process crash. If a claim write fails, the queue remains available for retry.

## 5. CLI Usage

Sessions load regular `AGENTS.md` files from the nearest Git root through their working directory, using the working directory alone outside Git. A worktree's `.git` file counts as a Git root. The model sees root guidance first and more specific guidance last. Each file contributes up to 8 KiB of UTF-8 text and the combined budget is 24 KiB, allocated to the most specific files first. `/instructions` lists the sources and flags truncation or skipped files.

The system prefix takes a snapshot of project instructions when a session is opened. It stays stable through the turn and across compaction. Reopen or `/resume` the session to pick up edits. Tool access stays with the session's policy.

`src/index.ts` is now a thin subscriber/command client over `SessionManager`:

- **CLI flags:**
  - `pnpm start` — create a new persisted session in the current directory
  - `pnpm start --resume <id|prefix>` (or `-r`) — resume a saved session
  - `pnpm start --continue` (or `-c`) — resume the most recently updated session
  - `pnpm start --cwd <dir>` — bind a new session to a specific working directory
  - `pnpm start --db <path>` — override SQLite database path (default `~/.my-pie/sessions.db` or `MY_PIE_DB_PATH`)
- **New REPL commands:** `/sessions`, `/new [cwd]`, `/resume <id|prefix>`, `/title <text>`.
