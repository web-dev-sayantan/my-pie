# One-shot JSONL runs

Run one prompt through a fresh session and receive its events as JSON Lines.

```sh
node --import tsx src/index.ts exec --json --cwd ./workspace "Run the tests and fix the failure."
printf '%s\n' "Explain the failing test." | node --import tsx src/index.ts exec --json
```

Pass the prompt as one argument or omit it to read piped stdin until EOF. Use `--` before a prompt that starts with a dash. The working directory defaults to the process directory. Provider and model selection use the same environment variables and model catalog as the interactive CLI. Use `--config <path>` to select a catalog.

On macOS, use `--sandbox read-only` or `--sandbox workspace-write` to require [OS enforcement for Bash](06-minimal-tools-and-multimodal.md#4-bash-filesystem-and-network-policies) for the run.

Each invocation uses an in-memory store by default. `--ephemeral` makes that choice explicit. `--db <path>` writes the new session and its event log to SQLite so the session can be resumed later.

## Records and diagnostics

Stdout contains one UTF-8 JSON object per line. Each object has `version: 1`. Diagnostics and `exec --help` go to stderr.

- `type: "event"` wraps a [session event](../src/store.ts) in `event`. The payload includes `sessionId`, `createdAt`, `type`, and `seq`. Stored events have increasing integer sequence numbers. Streaming `text_delta` events have `seq: null`. Turn events include `turnId`. A `turn_end` event reports one model call's `stopReason` and token usage.
- `type: "result"` is the final record of a started run. It includes `sessionId`, `providerId`, `model`, and an `outcome` with `turnId`, `status`, and `ok`. An incomplete outcome includes a `cause` of `max_tokens` or `max_iterations`. Cancelled and failed outcomes include an error message and timeout information.

Errors before the turn starts produce a diagnostic and an empty stdout. If the output pipe fails or pending output exceeds 4 MiB, the CLI cancels active work, closes the session manager, and exits with code `1`. The final record has up to five seconds to flush. Treat a stream that ends without a result as interrupted.

## Exit codes

- **0** Completed.
- **1** Setup, model, storage, or output failure.
- **2** Incomplete because a budget was reached. The checkpoint keeps partial progress.
- **130** Cancelled, including via `SIGINT`.
- **143** Cancelled via `SIGTERM`.

Cancellation rolls back conversation state. Workspace changes already made by tools can still be present.
Signals and output failures begin shutdown immediately. If an active adapter misses the shutdown deadline, the CLI persists the interrupted turn and exits after flushing any remaining result and diagnostics.
If storage rejects the shutdown checkpoint, the CLI reports the error to stderr and exits with status `1`. A later open of a persistent store can recover the interrupted run.
