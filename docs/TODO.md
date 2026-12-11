# TODO — Hard-Walled Constraints & Pre-Flight Checks (Step 06+)

Follow-up guardrails from [05-sessions-and-persistence-retro.md](./retros/05-sessions-and-persistence-retro.md) to keep future implementation phases (starting with Step 06: local HTTP + SSE daemon) from regressing into advisory-only rules.

## Store & Contract Guardrails

- [x] **Reusable `SessionStore` adapter contract suite (`verifySessionStoreContract(factory)`)**
  - Extract the concurrency, multi-connection locking, dead-PID recovery (`turnId` preservation), atomic commit/rollback, and fault-injection assertions from `src/verify.ts` into a parameterized contract function.
  - Require every `SessionStore` implementation (`SqliteSessionStore`, `InMemorySessionStore`, and any future HTTP/remote/Postgres adapter) to pass the exact same adversarial suite.

## Static Invariant Checks (Wired into `pnpm check`)

- [x] **Automated architecture guardrail script (`scripts/check-invariants.ts`)**
  - Checks direct `process.cwd` access in tools and UI, terminal, transport, and database imports in the headless loop and session.
  - The store types enforce the `beginRun` and `commitCheckpoint` split. The shared adapter suite verifies rollback and ownership at runtime.

## Commit-Time Enforcement

- [x] **Git pre-commit hook running `pnpm check`**
  - Run `git config --local core.hooksPath .githooks` once per checkout to enable the tracked hook.

## Hosted Verification

- [x] Run `pnpm check (macOS)` on pull requests and pushes to `main` using the pinned Node and pnpm versions and a frozen lockfile. The job requires loopback and Seatbelt enforcement to run.

## Step 06 (HTTP + SSE Daemon) Pre-Flight Hard Walls

- [x] **Single-daemon ownership lock**
  - Claim a PID-checked lease in the same SQLite database so different paths and ports still share one owner.
- [x] **Graceful daemon shutdown (`SIGTERM` / `SIGINT`)**
  - Stop accepting new HTTP requests (`server.close()`), cancel and drain active sessions via `await manager.close()`, and only then exit.
  - Add an integration test sending `SIGTERM` while a turn is actively streaming and asserting clean DB rollback (`status === "idle"`, `turn_failed` persisted, zero `database is not open` errors).
- [x] **HTTP `409 Conflict` mapping for concurrent turns**
  - Map `beginRun()` / single-flight conflicts on `POST /sessions/:id/messages` to HTTP `409 Conflict` with an integration test.
- [x] **SSE disconnect leak test**
  - Verify that closing an SSE client response (`res.on("close")`) cleanly calls `unsubscribe()` without cancelling the background turn or leaking listeners.
