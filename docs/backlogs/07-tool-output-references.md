# 07. Retrieve compacted tool output by reference

## Problem

Observation masking currently advises the model to rerun the tool to recover exact output. For Bash or another effectful tool, that can repeat the work. Even a read can return different data later.

## Acceptance criteria

- Compacted observations refer to the original captured result when it is retained. Provide read-only, bounded retrieval scoped to the owning session. Captured results remain accessible after reopening for their documented retention period.
- State when capture was truncated or a reference is unavailable. A missing reference never invokes the originating tool.
- Preserve tool call and result pairing and keep large payloads out of replay events. Document output size limits, retention, and cleanup on session deletion.
- Test compaction and retrieval of a Bash result with a fixture invocation counter. The counter stays at one after compaction, restart, and retrieval.

References [Observation masking](../../src/context.ts), [Bash output capture](../../src/tools.ts), [Context and compaction](../04-context-and-compaction.md).
