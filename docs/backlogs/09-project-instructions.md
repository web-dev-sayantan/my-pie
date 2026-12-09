# 09. Load and inspect project instructions

## Problem

The default session prompt combines a generic coding prompt and the tool registry hint. Repository guidance such as My Pie's own `AGENTS.md` reaches the model only if it happens to read the file.

## Acceptance criteria

- Discover `AGENTS.md` from the workspace root through the session working directory. Define precedence for nested files, a size cap, and how sessions outside Git select a root. Constrain instruction discovery to the workspace.
- Show the effective instruction sources in order and indicate any truncation. Keep the instruction prefix stable for unchanged sources and define how edits to guidance are picked up.
- Effective instructions survive transcript compaction and are applied when resuming a session. Instruction content cannot grant tool permissions.
- Test conflicting nested guidance, two separate workspaces, a missing file, a size limit, and compaction.

References [Session prompt assembly](../../src/session.ts), [Codex instruction discovery](https://learn.chatgpt.com/docs/agent-configuration/agents-md).
