# 04. Authorize resolved tool calls

## Problem

The loop validates tool arguments and calls the executor. Deferred tools resolve and execute within `tool_call`, so checking just the public tool name would miss the tool that performs the work.

## Acceptance criteria

- Evaluate the actual tool, validated arguments, and session workspace against one headless policy before dispatch. Built-in and deferred tools go through the same check, including registered tools invoked without a preceding search.
- Define read-only and workspace-write policies. Deny file mutations in read-only mode and withhold arbitrary Bash until the shell executor can enforce that mode. Treat discovery as visibility and evaluate execution independently.
- Return a structured denial with the actual tool identity. Recheck cancellation just before execution and preserve abort propagation.
- Test allowed and denied built-in and deferred calls. A denied or cancelled call produces zero executor invocations.

References [Tool dispatch](../../src/loop.ts), [Deferred tool registry](../../src/tool-registry.ts), [Codex sandbox design](https://openai.com/index/inside-the-codex-sandbox/).
