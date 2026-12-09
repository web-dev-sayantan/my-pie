# 06. Report workspace effects after cancel and restart

Builds on the terminal result in [01. Explicit run outcomes](01-explicit-run-outcomes.md).

## Problem

An offline fixture cancelled a turn immediately after a successful `write_file`. The conversation returned to its previous checkpoint and the newly written file remained. A crash between a tool effect and its recorded result can also leave the effect uncertain.

## Acceptance criteria

- Record intent before effectful dispatch and record the observed result using a stable turn and tool invocation identity. Report confirmed built-in edits and commands that may have left effects after an error, cancel, or restart.
- A started action without a confirmed result is reported as uncertain. Recovery preserves that record and leaves replay to an explicit decision.
- Expose the effect report with terminal outcomes and after reopening a session. Scope each report to its session and turn, including when sessions share a workspace.
- Fault-injection cases cover a write that succeeds just before cancellation, a process exit or persistence failure between effect and result, and re-opening older sessions with no effect records.

References [Current conversation rollback](../../src/session.ts), [Persistence retrospective](../retros/05-sessions-and-persistence-retro.md), [Pi Durable tool replay](https://github.com/earendil-works/pi/blob/main/packages/durable/README.md).
