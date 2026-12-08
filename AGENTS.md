# Agent Engineering Guidelines (`my-pie`)

This repository is a minimal, first-principles coding agent harness. Before starting any new implementation step, read the architecture docs in `docs/` and past retrospectives in `docs/retros/`.

## Mandatory Verification Gate

Before finishing any code change, you **must** run:

```bash
pnpm check
```

(`pnpm check` runs `tsc --noEmit && node --import tsx src/verify.ts`.) Do not claim a task is complete while `pnpm check` fails or without adding regression tests to `src/verify.ts` for new behavior.

## Non-Negotiable Architecture & Reliability Invariants

1. **Layer boundaries:**
   - `src/loop.ts` and `src/session.ts` must stay headless (zero UI, readline, chalk, or HTTP/transport imports).
   - `src/tools.ts` must resolve paths from `ctx.cwd`, never `process.cwd()`, and must re-throw aborts rather than returning them as recoverable `isError` strings.
2. **Atomic persistence transitions (`src/store.ts`):**
   - Entering `"running"` **must** go through `store.beginRun()` (enforced by TypeScript: `SessionCheckpointPatch.status` excludes `"running"`).
   - Lifecycle/state events (`user_message`, `turn_completed`, `turn_failed`, `session_updated`) **must** be persisted atomically inside `beginRun()` or `commitCheckpoint()` (enforced by TypeScript: `appendEvent()` only accepts `MidTurnSessionEventPayload`).
   - Any new state transition touching both metadata/checkpoints and an event/audit log must be a single atomic store transaction.
3. **Shared-boundary concurrency:**
   - Never rely solely on in-memory flags to protect a shared persistent resource (SQLite DB, lockfile, daemon socket, worktree). Enforce ownership/locking at the shared persistence or OS boundary (e.g., `owner_pid` + `BEGIN IMMEDIATE`).
4. **Lifecycle, rollback & abort safety:**
   - Acquire/claim inside `try`; do not mutate in-memory state outside the rollback scope before a fallible I/O write.
   - Re-check `signal.aborted` immediately before any irreversible commit or external I/O call.
   - Clear active handles (`activeTurnController`, `activeRunPromise`) *before* emitting terminal events, and guard `finally` cleanup by handle/token identity (`===`).
   - Teardown (`close()`) of any coordinator owning async work must be `async`: reject new work, cancel in-flight work, await bounded settlement, then close underlying handles.
5. **Adversarial tests required:**
   - Every new persistence, concurrency, daemon, or protocol feature must include fault-injection tests in `src/verify.ts` (concurrent callers, injected write failure, late cancel, re-entrant callback, and shutdown-while-active — not just happy paths).
