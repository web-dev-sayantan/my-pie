# 05. Sandbox Bash execution

Depends on [04. Tool execution policy](04-tool-execution-policy.md).

## Problem

Bash runs with a validated working directory and process-group cancellation. Its subprocess still inherits the harness environment, and the working directory does not constrain filesystem or network access.

## Acceptance criteria

- Use an OS-enforced sandbox for at least one documented platform. Apply the requested filesystem and network policy to the command and its child processes. Report an unavailable sandbox before launch when the selected policy requires one.
- Pass an explicit environment allowlist. Keep provider credentials out of the command environment.
- A workspace-write run can edit its workspace and execute local tests. A read-only run cannot edit the workspace. Both obey the configured limits for external writes and network access.
- Preserve command timeout, process-group cancellation, and bounded output behavior. Verify with temporary paths, a dummy environment marker, and a controlled network fixture.

References [Bash lifecycle](../../src/tools.ts), [Codex sandbox design](https://openai.com/index/inside-the-codex-sandbox/), [Claude Code sandbox enforcement](https://code.claude.com/docs/en/sandboxing#os-level-enforcement).
