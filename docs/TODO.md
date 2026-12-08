# TODO — Hard-Walled Constraints & Pre-Flight Checks (Step 06+)

Follow-up guardrails from [05-sessions-and-persistence-retro.md](./retros/05-sessions-and-persistence-retro.md) to keep future implementation phases (starting with Step 06: local HTTP + SSE daemon) from regressing into advisory-only rules.

## Store & Contract Guardrails

- [ ] **Reusable `SessionStore` adapter contract suite (`verifySessionStoreContract(factory)`)**
  - Extract the concurrency, multi-connection locking, dead-PID recovery (`turnId` preservation), atomic commit/rollback, and fault-injection assertions from `src/verify.ts` into a parameterized contract function.
  - Require every `SessionStore` implementation (`SqliteSessionStore`, `InMemorySessionStore`, and any future HTTP/remote/Postgres adapter) to pass the exact same adversarial suite.

## Static Invariant Checks (Wired into `pnpm check`)

- [ ] **Automated architecture guardrail script (`scripts/check-invariants.ts`)**
  - Fail `pnpm check` automatically if:
    - `src/tools.ts` references `process.cwd()` directly (must resolve paths from `ctx.cwd`).
    - `src/loop.ts` or `src/session.ts` imports UI, `readline`, `chalk`, or HTTP/transport modules.
    - Any new `SessionStore` write bypasses `beginRun` / `commitCheckpoint` for status or lifecycle transitions.

## Commit-Time Enforcement

- [ ] **Git pre-commit hook running `pnpm check`**
  - Wire `pnpm check` (`tsc --noEmit && node --import tsx src/verify.ts`) into a pre-commit hook (e.g. Husky or `.githooks/pre-commit`) so broken types, contract regressions, or invariant violations cannot be committed even if an agent skips manual verification.

## Step 06 (HTTP + SSE Daemon) Pre-Flight Hard Walls

- [ ] **Single-daemon ownership lock**
  - Enforce a PID-checked lockfile or exclusive Unix domain socket bind so two daemon instances cannot fight over the same SQLite database.
- [ ] **Graceful daemon shutdown (`SIGTERM` / `SIGINT`)**
  - Stop accepting new HTTP requests (`server.close()`), cancel and drain active sessions via `await manager.close()`, and only then exit.
  - Add an integration test sending `SIGTERM` while a turn is actively streaming and asserting clean DB rollback (`status === "idle"`, `turn_failed` persisted, zero `database is not open` errors).
- [ ] **HTTP `409 Conflict` mapping for concurrent turns**
  - Map `beginRun()` / single-flight conflicts on `POST /sessions/:id/messages` to HTTP `409 Conflict` with an integration test.
- [ ] **SSE disconnect leak test**
  - Verify that closing an SSE client response (`res.on("close")`) cleanly calls `unsubscribe()` without cancelling the background turn or leaking listeners.
