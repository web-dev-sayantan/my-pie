# 03 — Hybrid Tool Loading (Eager Core + Deferred Long Tail)

Exposing every tool upfront doesn't scale once a harness connects to dozens or hundreds of tools (git, MCP servers, databases, issue trackers). On the other hand, hiding everyday file tools behind a discovery step adds an extra round-trip to almost every turn.

`my-pie` solves this with a **two-tier hybrid registry** (`src/tool-registry.ts`):

```mermaid
flowchart LR
    Registry["ToolRegistry"] --> Eager["Eager Core Tools<br/>list_files, read_file, grep,<br/>write_file, edit_file"]
    Registry --> Meta["Meta-Tools (when deferred exist)<br/>tool_search, tool_call"]
    Eager --> Req["Immutable request.tools[]<br/>(cached from turn 1)"]
    Meta --> Req
    Meta -. "lookup & Zod validate" .-> Deferred["Deferred Tools<br/>git_status, git_diff, git_log,<br/>future MCP tools..."]
```

## Two Tiers

| Tier | Tools in `my-pie` | How the Model Uses Them | Trade-off |
| --- | --- | --- | --- |
| **Eager Core** | `list_files`, `read_file`, `grep`, `write_file`, `edit_file` | Declared directly in `request.tools` from turn 1 | Zero discovery latency, native schema enforcement, ~1–2k tokens cached once and read cheaply thereafter |
| **Deferred Long Tail** | `git_status`, `git_diff`, `git_log` (and future MCP/plugin tools) | Discovered via `tool_search(query)` and invoked via `tool_call({ name, arguments })` | Zero upfront schema tokens; scales to hundreds of tools without tool confusion |

## Why `request.tools` Never Mutates (Prompt-Cache Safety)

Provider prompt caches match prefixes in the order `tools → system → messages`.
If discovering a tool dynamically appended its schema into `request.tools`, **every cached token from token #1 would be invalidated**.

Instead:
1. `ToolRegistry.toLoopTools()` produces a **fixed, deterministic** `ToolDefinition[]` once at startup (eager tools + `tool_search` + `tool_call`).
2. `tool_search` returns matching deferred schemas as an ordinary `tool_result` appended to `messages` — leaving the cached prefix untouched.
3. `ToolRegistry.deferredSummary()` appends a short, **static** 1-line-per-category hint to the system prompt so the model knows deferred capabilities exist without paying for full schemas upfront.
4. `tool_call` validates `arguments` against the deferred tool's Zod schema before executing; invalid arguments throw and are returned to the model with `is_error: true` by `src/loop.ts`.

## Zero Changes to the Core Loop

Because `tool_search` and `tool_call` are ordinary `ToolDefinition`s, `src/loop.ts` and `src/providers/*` know nothing about deferred loading. Adding an MCP server or plugin later is just:

```ts
registry.deferred(myTool, "mcp:github");
```
