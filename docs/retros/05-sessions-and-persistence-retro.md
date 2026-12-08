# Retro — Step 05: Sessions, Persistence & Multi-Thread Lifecycle

## Summary

Step 05 passed all initial happy-path verification tests (SQLite restart survival, `/restore` persistence, `afterSeq` replay, parallel sessions, basic cancel, and simulated crash recovery), yet an adversarial code review immediately surfaced **7 real correctness/lifecycle bugs** (plus 1 latent `AbortSignal` bug in `src/loop.ts` discovered while writing regression tests).

Every single miss traced back to five recurring root causes — all preventable in future phases (especially Step 06: local HTTP + SSE daemon).

---

## What We Missed & Root Causes

| # | Bug Found in Review | Root Cause | Fix Applied |
| :--- | :--- | :--- | :--- |
| 1 | **Multi-CLI startup clobbered live turns (P1)** — Opening a second `pnpm start` ran `recoverInterruptedSessions()` unconditionally, flipping Terminal 1's live `running` row to `idle` and injecting a bogus `turn_failed`. A competing resume could then overwrite Terminal 1's checkpoint. | **In-memory locking for a shared persistent resource.** `assertIdle()` only checked `this.status` in memory; SQLite had no owner lease or compare-and-set on `running`. | Added `owner_pid` + `active_turn_id` columns (with automatic schema migration), `store.beginRun()` atomic claim inside `BEGIN IMMEDIATE`, and PID-liveness checks (`process.kill(pid, 0)`) during recovery. |
| 2 | **Crash split checkpoint from terminal event** — `saveCheckpoint({ status: "idle", state })` and `appendEvent(turn_completed / turn_failed)` ran in two separate transactions. Killing the process between them left saved messages with no terminal event. | **Thin store API pushed transaction orchestration into caller.** `SessionStore` exposed two separate write methods for one logical state transition. | Added `store.commitCheckpoint(id, patch, event)` executing both the `sessions` update and `session_events` insert in one `BEGIN IMMEDIATE` transaction. |
| 3 | **Failed initial write wedged session permanently** — `sendMessage()` and `compact()` mutated `this.status = "running"`, `this.activeTurnController`, and `this.messages` *before* entering `try/catch/finally`. | **State mutation outside error/cleanup boundary.** Initial store writes were treated as infallible. | Moved `beginRun()` inside `try`, deferred in-memory mutations until after `beginRun()` succeeds, and gated rollback DB writes on `runClaimed`. |
| 4 | **Accepted `cancel()` during `turn_end` still committed** (plus `runAgentLoop` calling `provider.streamTurn` after a post-`iteration_start` abort). | **Missing post-`await` / pre-commit abort checks.** Treated `AbortController.abort()` as instantaneous instead of re-checking before irreversible commits or external I/O. | Re-check `controller.signal.aborted` immediately before committing in `sendMessage()` and `compact()`, and re-check `signal?.throwIfAborted()` after `yield iteration_start` and before `provider.streamTurn()` in `src/loop.ts`. |
| 5 | **Crash recovery lost `turnId` & leaked tentative auto-title** — Recovery emitted `turnId: "recovery"`, and Turn 1 persisted its auto-derived title at turn *start* even when `messageCount` rolled back to `0`. | **Persisting speculative state at turn start** and not storing `active_turn_id` with the run claim. | Recorded `active_turn_id` in `beginRun()`, kept auto-derived title in memory until the turn commits, and emitted recovery `turn_failed` with the recorded `active_turn_id`. |
| 6 | **Chained turn in `turn_completed` became uncancellable** — `finally` unconditionally ran `this.activeTurnController = null` after `turn_completed` had already fired and allowed a subscriber to start Turn 2. | **Unguarded `finally` cleanup after releasing lock/emitting terminal events.** | Clear `activeTurnController` & `activeRunPromise` *before* emitting terminal events, and guard all cleanup by identity (`=== controller`, `=== runToken`). |
| 7 | **`SessionManager.close()` closed SQLite mid-rollback** — `close()` called `session.cancel()` and immediately closed `DatabaseSync` before async turn unwinds wrote their rollback (`ERR_SQLITE_ERROR: database is not open`). | **Synchronous teardown of asynchronous work.** | Tracked `activeRunPromise` + `closing` flag on `AgentSession`; made `SessionManager.close()` `async` so it stops new runs, cancels active runs, awaits settlement (with timeout), and only then closes SQLite. |
| 8 | **World-readable store directory (`0755`)** | Default umask on `fs.mkdirSync`. | Passed `{ recursive: true, mode: 0o700 }` when creating the DB directory. |

---

## Meta-Lesson: Why Happy-Path Tests Missed All 7 Bugs

The initial Step 05 test suite verified *happy paths* (create → turn → compact → restart → resume → basic cancel). It never tested:
- **Two connections / two processes** hitting the same SQLite DB simultaneously.
- **Fault injection** (throwing inside the first DB write or between write steps).
- **Callback timing edges** (cancelling during `turn_end`, starting a new turn inside `turn_completed`).
- **Real `SIGKILL` crash** + restart inspection of `title`, `messageCount`, and `turnId` correlation.
- **Graceful `close()`** while an async turn is actively running.

---

## Engineering Rules for Future Phases (Step 06+)

1. **One logical state transition = one atomic store method.** Never make a caller stitch together two store calls (`updateRow` + `appendEvent`) that must survive a crash together.
2. **Enforce concurrency at the shared boundary, not just in memory.** Any shared artifact (SQLite DB, Unix socket, daemon lockfile, git worktree) must enforce ownership at the shared persistence/OS layer.
3. **Mutate memory inside the rollback scope, and guard `finally` by token.** Clear active controllers/locks *before* emitting terminal events, and never unconditionally null out a handle in `finally` without an identity check.
4. **Re-check `AbortSignal` before every irreversible commit or I/O boundary.** Never assume `for await` finishing normally means the run wasn't cancelled during the final event callback.
5. **Teardown of anything owning async work must be `async`.** `close()` must reject new work, cancel in-flight work, await settlement (with a bounded timeout), and only then close DBs/sockets/handles.
6. **Never ship persistence/concurrency/network code with happy-path tests alone.** Every new phase must include adversarial fault-injection tests (concurrent callers, injected write failure, late cancel, re-entrant callback, shutdown-while-active).

---

## Hard-Walled Constraints (Preventing Agents From Skipping These)

Prose rules in a retro or `AGENTS.md` are **advisory** — under context pressure, an agent can forget them. Hard-walled constraints make violations **fail to compile or fail automated checks**.

### Implemented Now

1. **Compile-time state-machine walls in `src/store.ts`:**
   - `SessionCheckpointPatch.status` is typed as `Exclude<SessionStatus, "running">`. It is a **TypeScript compile error** to enter `"running"` via `saveCheckpoint()` / `commitCheckpoint()` — callers are forced through `beginRun()`, which enforces `owner_pid`, `active_turn_id`, and `BEGIN IMMEDIATE` locking.
   - Event payloads are split into `RunStartSessionEventPayload` (`user_message`), `MidTurnSessionEventPayload` (streaming/tool events), and `CheckpointSessionEventPayload` (`turn_completed`, `turn_failed`, `session_updated`, `compaction`). `appendEvent()` **only accepts `MidTurnSessionEventPayload`** — making split-transaction terminal/state events a compile error.
2. **Async-only teardown signature:**
   - `SessionManager.close()` returns `Promise<void>`, forcing callers (`src/index.ts`, Step 06 daemon, tests) to `await` drain-before-close.
3. **Single mandatory gate command (`pnpm check`):**
   - Runs `tsc --noEmit && node --import tsx src/verify.ts` (avoiding the `tsx` CLI IPC socket issue in sandboxes) including the full `verifySessionHardeningRegressions()` fault-injection suite.
4. **Root `AGENTS.md`:**
   - Directs every agent to read `docs/retros/` before designing a new step, lists the non-negotiable invariants, and mandates `pnpm check` before completion.

### Recommended Next Hard Walls (Add as Step 06+ Grows)

1. **Reusable Store Adapter Contract Suite (`verifySessionStoreContract(factory)`):**
   - Extract the concurrency, crash-recovery, and fault-injection assertions into a parameterized contract function so any future `SessionStore` adapter (remote HTTP client store, Postgres, encrypted store) must pass the exact same adversarial suite.
2. **Static invariant check script (`scripts/check-invariants.ts` wired into `pnpm check`):**
   - Fail `pnpm check` automatically if:
     - `src/tools.ts` references `process.cwd()` directly (must use `ctx.cwd`).
     - `src/loop.ts` or `src/session.ts` imports UI/HTTP/readline modules.
     - Any `new AbortController()` or `close()` method violates async-drain or identity-guarded cleanup patterns.
3. **Git pre-commit hook (`pnpm check`):**
   - Run `pnpm check` automatically on commit so broken types, contract regressions, or invariant violations cannot be committed even if an agent skips manual verification.
4. **Step 06 (HTTP + SSE Daemon) Pre-Flight Walls:**
   - Single-daemon lockfile / PID-checked socket bind (prevent two daemons fighting over one DB).
   - Integration tests for: `SIGTERM` while a turn is streaming (verifying clean DB rollback), `POST /messages` conflict returning HTTP `409` while running, and SSE disconnect cleaning up listeners without cancelling the background turn.
