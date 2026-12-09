# 02. Add a one-shot JSONL CLI

Depends on [01. Explicit run outcomes](01-explicit-run-outcomes.md).

## Problem

The session is headless, but the CLI exposes it through an interactive prompt. Scripts and evals need a one-shot entry point with predictable input, output, and exit status.

## Acceptance criteria

- The `exec --json` command is available through the existing CLI entry point. It takes a prompt as an argument or from stdin, resolves the working directory and provider configuration, and runs one turn through `AgentSession`.
- Stdout contains only JSON Lines records. Diagnostics go to stderr. Document the event schema, the terminal result, and exit codes for completion, incomplete work, cancellation, and failure.
- An invocation can use an isolated session store for disposable runs. All paths close the session manager, including signal cancellation. Machine mode resolves missing input or configuration without opening the picker.
- A subprocess test drives the actual CLI with a deterministic provider and checks JSON framing, exit status, and cancellation while output is streaming.

References [CLI entry point](../../src/index.ts), [Codex non-interactive mode](https://learn.chatgpt.com/docs/non-interactive-mode).
