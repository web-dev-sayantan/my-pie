# 03 — Hybrid Tool Loading (Eager Core + Deferred Long Tail)

Exposing every tool upfront doesn't scale once a harness connects to dozens or hundreds of external tools (MCP servers, issue trackers, databases, SaaS APIs). On the other hand, hiding everyday coding tools behind a discovery step adds an extra round-trip to almost every turn.

`my-pie` solves this with a **two-tier hybrid registry** (`src/tool-registry.ts`):

```mermaid
flowchart LR
    Registry["ToolRegistry"] --> Eager["Eager 5-Tool Core<br/>read_file, write_file, edit_file,<br/>grep, bash"]
    Registry -. "only when deferred > 0" .-> Meta["Meta-Tools<br/>tool_search, tool_call"]
    Eager --> Req["Immutable request.tools[]<br/>(cached from turn 1)"]
    Meta -.-> Req
    Meta -. "resolve · validate · authorize" .-> Deferred["Future Deferred Tools<br/>MCP servers, SaaS APIs,<br/>host plugins..."]
```

## Two Tiers

| Tier | Tools in `my-pie` | How the Model Uses Them | Trade-off |
| --- | --- | --- | --- |
| **Eager Core** | `read_file`, `write_file`, `edit_file`, `grep`, `bash` | Declared directly in `request.tools` from turn 1 | Zero discovery latency, native schema enforcement, tiny static token footprint cached once and read cheaply thereafter |
| **Deferred Long Tail** | None by default (`git_*` and `list_files` were removed in favor of `bash` — see `06-minimal-tools-and-multimodal.md`); reserved for MCP servers and external/auth-gated APIs | Discovered via `tool_search(query)` and invoked via `tool_call({ name, arguments })` | Zero upfront schema tokens; `tool_search` and `tool_call` are **omitted completely** when zero deferred tools are registered |

## Why `request.tools` Never Mutates (Prompt-Cache Safety)

Provider prompt caches match prefixes in the order `tools → system → messages`.
If discovering a tool dynamically appended its schema into `request.tools`, **every cached token from token #1 would be invalidated**.

Instead:
1. `ToolRegistry.toLoopTools()` produces a **fixed, deterministic** `ToolDefinition[]` once at startup. With zero deferred tools (the default), it emits strictly the 5 eager core tools. When deferred tools are registered, it appends `tool_search` and `tool_call`.
2. `tool_search` returns matching deferred schemas as an ordinary `tool_result` appended to `messages` — leaving the cached prefix untouched.
3. `ToolRegistry.deferredSummary()` returns `""` when no deferred tools exist, or a short **static** 1-line-per-category hint for the system prompt when deferred capabilities are present.
4. `tool_call` resolves the deferred capability by name. The shared dispatcher validates its arguments, checks the resolved tool against the session policy, and invokes the executor after checking cancellation. The provider still sees the original tool call ID and name.

## Tool execution policy

Both eager and deferred capabilities use the same dispatcher. Discovery reveals schemas and execution receives its own authorization decision, including a direct `tool_call` for a known name. `SessionManager` accepts a host-selected `toolPolicy`. Workspace-write permits the workspace tools. Read-only permits tools declared as reads by trusted tool definitions. An optional authorizer can further restrict a resolved call based on its validated input and session workspace.

Denied calls surface `tool_end.denial` with the resolved tool name, policy mode, and reason. The paired tool result carries the same denial and a message the model can use to adjust. Provider schema arrays stay fixed throughout the session.

The registry owns the deferred lookup. The loop uses the dispatcher's generic routing support, and provider adapters still serialize the public schemas. To register a deferred capability, use:

```ts
registry.deferred(myTool, "mcp:github");
```
