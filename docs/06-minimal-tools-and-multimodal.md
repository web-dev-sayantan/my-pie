# 06 — Minimal 5-Tool Core (`bash` + Multimodal `read_file`)

## 1. Rationale: Why 5 Tools (Not 1, Not 30)?

When building a coding harness, tool design sits along a spectrum between **pure bash-only** and **dozens of bespoke CLI wrappers** (`git_status`, `git_diff`, `git_log`, `list_files`, `find_files`, `run_tests`, etc.).

In this pass, `my-pie` intentionally converges on a **5-tool minimal core** (`src/tools.ts`):

| Tool | Purpose | Why It Earns a Dedicated Schema |
| :--- | :--- | :--- |
| `read_file` | Read UTF-8 text (with optional 1-based `offset`/`limit` line slicing) **or** images (`PNG`, `JPEG`, `GIF`, `WebP`) | Uniform cross-platform line slicing, workspace symlink containment, and **multimodal vision blocks** that `bash` stdout cannot return |
| `write_file` | Create or overwrite UTF-8 files inside the workspace root | Avoids shell quoting/heredoc bugs and preserves clean write-boundary containment |
| `edit_file` | Exact-match string replacement with uniqueness checks | Dramatically more reliable than `sed`/`awk`/`python -c` patches (especially on local models via `omlx`/`ollama`), with loud failure on ambiguous matches |
| `grep` | Fast read-only substring search across workspace text files | Enables safe, zero-side-effect read-only search without needing bash execution approval and avoids symlink-cycle hangs |
| `bash` | General-purpose shell execution in `ctx.cwd` | Replaces all CLI wrappers (`list_files`, `git_status`, `git_diff`, `git_log`, test runners, linters, scripts) with composable Unix commands the model already knows from pretraining |

### What Was Removed (and Why)
- **`list_files` and `git_status` / `git_diff` / `git_log` (`createDeferredTools`, `runGit`, `createStarterTools`):** Redundant once `bash` exists. Removing them cuts dead code and drops the default tool surface to **strictly 5 schemas** (zero `tool_search`/`tool_call` overhead until external MCP/plugin tools are explicitly registered on `ToolRegistry`).
- **Why not pure bash-only?** File edits through shell quoting/heredocs remain error-prone across models, pure bash collapses read-only vs mutating boundaries into one opaque string, and shell stdout cannot pass vision image blocks back to the LLM.
- **Why not Code Mode yet?** With local `bash`, models can already run one-off `node -e` / `tsx` / `python3 -c` scripts directly against the workspace toolchain. Code Mode (sandboxed JS/TS execution over typed bindings) becomes valuable later when `my-pie` connects to large catalogs of **external/auth-gated MCP tools**, where credentials must not enter the shell and intermediate JSON shouldn't bloat context.

---

## 2. Multimodal `read_file` & Cross-Provider Wire Translation

To keep `src/loop.ts` and `src/session.ts` provider-agnostic while supporting vision models across both Anthropic and OpenAI-compatible endpoints, `src/types.ts` defines a canonical `ToolOutput`:

```ts
export type ToolOutput = string | ToolContentBlock[];
// ToolContentBlock = { type: "text"; text: string }
//                  | { type: "image"; mediaType; data: string; byteLength?; path? }
```

### Magic-Byte Detection & Safety
`read_file` never trusts file extensions alone (`detectImageMediaType` inspects the first 16 bytes for `PNG`, `JPEG`, `GIF87a/89a`, or `RIFF...WEBP` headers):
- A `.png` file accidentally containing plain UTF-8 HTML is returned as text instead of sending broken base64 that triggers provider HTTP 400 errors.
- Corrupt or unsupported binary files (NUL bytes in the first 8 KB) are rejected with a clear message.
- Images larger than **5 MB** (Anthropic's per-image cap) are rejected *before* base64 encoding.

### Provider Wire Translation

```mermaid
flowchart LR
    Tool["read_file('assets/logo.png')<br/>returns ToolContentBlock[]"] --> Loop["src/loop.ts<br/>stores full ToolOutput in messages[]<br/>emits text + metadata on tool_end"]
    Loop --> Anth["providers/anthropic.ts<br/>native image block inside tool_result.content<br/>3-breakpoint prompt cache preserved"]
    Loop --> OAI["providers/openai-compatible.ts<br/>contiguous text-only role:'tool' messages<br/>+ synthetic role:'user' with image_url + trailing text"]
```

- **Anthropic (`src/providers/anthropic.ts`):** Translates `ToolContentBlock[]` natively into `tool_result.content` (`TextBlockParam | ImageBlockParam`). The rolling `cache_control: { type: "ephemeral" }` breakpoint on the final `tool_result` block works unchanged.
- **OpenAI Chat Completions (`src/providers/openai-compatible.ts`):** OpenAI Chat Completions requires all `role: "tool"` messages for a turn to be contiguous and rejects `image_url` inside `role: "tool"`. The adapter therefore emits text-only `role: "tool"` messages for every tool call first, then appends a single synthetic `role: "user"` message containing `image_url` (`data:<mediaType>;base64,<data>`) parts **followed by** a trailing `text` caption. On explicit-cache gateways (OpenRouter → Claude/Gemini), `cache_control: { type: "ephemeral" }` is attached to that trailing `text` part so the image payload itself is cached too.

### Context Accounting, Compaction & SQLite Hygiene
1. **Vision token heuristic (`src/context.ts`):** Image blocks are estimated at `IMAGE_TOKEN_ESTIMATE = 1,600` tokens instead of `base64.length / 4` (which would overestimate a 1 MB image at ~330k tokens and falsely trigger emergency compaction).
2. **Two-stage compaction (`src/context.ts`):** Stage 1 (`maskToolOutputs`) replaces older image-bearing tool results with a compact 1-line string stub (regardless of caption length), immediately freeing both context tokens and `state_json` size while keeping `/restore` intact. Stage 2 (`serializeHistoryForSummary`) formats multimodal blocks via `formatToolOutputText()` so raw base64 never enters summarization prompts.
3. **Zero base64 duplication in `session_events` (`src/loop.ts`, `src/store.ts`):** Full `ToolOutput` lives in `messages` (`sessions.state_json`) so multimodal history survives restarts, while `tool_end` events record compact human-readable `output` plus lightweight `attachments?: ToolAttachmentSummary[]` metadata — keeping `session_events` fast and terminal output clean.

---

## 3. Hardening Applied From Past Retrospectives

Every reliability invariant established in [05-sessions-and-persistence-retro.md](./retros/05-sessions-and-persistence-retro.md) and `AGENTS.md` was designed directly into the 5 tools:

1. **Zero `process.cwd()` in `src/tools.ts`:** `resolveToolRoot()` requires `pinnedRootDir ?? ctx.cwd` so parallel sessions in different directories can never bleed into each other.
2. **Symlink-aware workspace containment:** All path tools (`read_file`, `write_file`, `edit_file`, `grep`, `bash.cwd`) verify `fs.realpath` containment (including dangling symlinks and parent-dir resolution on macOS `/var` → `/private/var`), and `grep` skips symlinks during recursive walks to prevent infinite cycles.
3. **Pre-flight & pre-commit `AbortSignal` checks:** `src/loop.ts` and `src/tools.ts` re-check `ctx.signal?.throwIfAborted()` immediately before irreversible disk writes (`write_file`, `edit_file`) and before spawning `bash`, and re-throw aborts rather than swallowing them as recoverable `isError` strings.
4. **Orphan-free `bash` process-group cancellation:**
   - Spawns with `detached: true` and `stdio: ["ignore", "pipe", "pipe"]` (preventing stdin hangs on interactive tools).
   - On abort or timeout, sends `SIGTERM` to the entire process group (`process.kill(-pid, "SIGTERM")`), escalates to `SIGKILL` after 300ms (catching `SIGTERM`-trapping processes), destroys lingering stdio pipes, and cleans up all timers and `AbortSignal` listeners.
   - Cleanly separates **external user/shutdown abort** (re-throws abort → atomic turn rollback, discards temp spill file) from **per-command `timeoutMs`** (kills process group → recoverable `isError: true` tool result with partial captured output so the model can self-correct).
5. **Bounded memory + head/tail output spill:** When `bash` output exceeds `16,000` chars, capture switches to an 8 KB head + 8 KB tail summary and spills full output (capped at 5 MB) to a `0o700`/`0o600` temp file in `os.tmpdir()/my-pie-bash/`, printing the exact log path so the model can inspect it with `tail`/`rg` if needed.

---

## 4. Bash filesystem and network policies

Use `--sandbox workspace-write` or `--sandbox read-only` in the interactive CLI or with `exec --json`. Both modes require macOS Seatbelt and apply it to Bash and its descendants. If Seatbelt is absent or unavailable inside an enclosing sandbox, the tool reports that it cannot launch the command.

- `workspace-write` permits Bash writes under the physical workspace root and a private per-command scratch directory. Other filesystem writes are denied apart from `/dev/null`.
- `read-only` permits Bash writes only in its private scratch directory and to `/dev/null`. The tool policy also denies direct workspace mutations from `write_file` and `edit_file`.
- Both modes allow files visible to the current user to be read and deny connections, including to localhost. The private scratch directory supplies `HOME` and `TMPDIR` and is cleaned up when the command settles.

Bash receives a fixed environment allowlist in every mode. It inherits `PATH`, locale settings, `TERM`, and `TZ`. The compatibility path without `--sandbox` also inherits `HOME` and `TMPDIR` and runs with the host account's filesystem and network permissions. Provider API keys and shell startup injection variables such as `BASH_ENV` are excluded from the child environment.

The Seatbelt test uses disposable paths and a loopback listener and checks fail-closed behavior when the host prevents nesting. On macOS, the following command requires the enforcement tests to run in full:

```sh
MY_PIE_REQUIRE_SEATBELT_TEST=1 node --import tsx --test-name-pattern='Bash filters' src/verify.ts
```

## 5. Verification Coverage (`src/verify.ts`)

Three new adversarial suites validate this pass alongside all 14 prior suites:
- **`verifyFiveToolCoreSurfaceAndSymlinkContainment`**: asserts exact 5-tool default surface, `read_file` `offset`/`limit` & EOF handling, symlink escape rejection across all tools, valid relative in-workspace symlinks on macOS, symlink-cycle safety in `grep`, binary guards, and pre-write abort.
- **`verifyMultimodalReadFileProvidersCompactionAndPersistence`**: asserts magic-byte detection (PNG/JPEG/GIF/WebP), spoofed `.png` text fallback, corrupt/oversized rejection, Anthropic & OpenAI/OpenRouter wire translation + cache breakpoints, vision token heuristic, Stage 1 image masking, Stage 2 no-base64 summarization, `ChalkRenderer` readability, zero base64 in `session_events`, and SQLite restart survival.
- **`verifyBashToolLifecycleAndAdversarialCases`**: asserts `ctx.cwd` + subdir execution, non-zero exit code recovery, pre-aborted no-spawn guarantee, process-group child PID death (`ESRCH`) on abort, `SIGTERM`-trap escalation to `SIGKILL`, recoverable per-command timeout with partial output, head+tail truncation + spill file verification, and `SessionManager.close()` killing active `bash` while cleanly rolling back SQLite.
