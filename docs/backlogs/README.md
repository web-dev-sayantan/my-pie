# Core harness backlog

The first milestone is a bounded coding run with a machine-readable outcome. Each ticket defines its own deliverable and acceptance criteria. The order below puts measurement first so later changes can be evaluated against the same baseline.

## Run outcomes and measurement

1. [Report explicit run outcomes](01-explicit-run-outcomes.md)
2. [Add a one-shot JSONL CLI](02-one-shot-jsonl-cli.md)
3. [Build a coding task evaluation baseline](03-coding-task-evals.md)

## Tool authority and workspace effects

4. [Authorize resolved tool calls](04-tool-execution-policy.md)
5. [Sandbox Bash execution](05-shell-sandbox.md)
6. [Report workspace effects after cancel and restart](06-workspace-effects.md)
7. [Retrieve compacted tool output by reference](07-tool-output-references.md)
8. [Prototype scoped file checkpoints](08-scoped-file-checkpoints.md)

## Project context and user input

9. [Load and inspect project instructions](09-project-instructions.md)
10. [Steer the active turn](10-active-turn-steering.md)
11. [Queue follow-up turns](11-queued-follow-ups.md)

## Follow-on work

12. [Expose the session over local HTTP and SSE](12-local-session-transport.md)
13. [Evaluate a native OpenAI Responses adapter](13-openai-responses-experiment.md)

Each implementation follows the repository [engineering guidelines](../../AGENTS.md). Add regression tests to `src/verify.ts` and run `pnpm check`. For persistence, concurrency, daemon, and protocol changes, cover concurrent callers, injected write failure, late cancellation, re-entrant callbacks, and shutdown while active. Keep state transitions and their lifecycle events atomic.

The [frontier harness research](../frontier-harness-research.md) explains the reference designs. The [existing hardening backlog](../TODO.md) lists the store and daemon guardrails.

Tickets 01–12 have implementations and regression coverage. Ticket 08 remains a standalone [file checkpoint experiment](../scoped-file-restore-experiment.md). Ticket 13 has an opt-in adapter and an offline comparison. The [live model comparison](../openai-responses-experiment.md) is pending.
