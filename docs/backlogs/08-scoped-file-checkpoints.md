# 08. Prototype scoped file checkpoints

Depends on [06. Workspace effects](06-workspace-effects.md). This ticket is an experiment.

## Question

Can My Pie restore known changes from `write_file` and `edit_file` without losing user edits made after the checkpoint?

## Acceptance criteria

- Prototype an explicit restore for the known files in one turn. Show the affected paths and expected changes before restoring. Detect intervening modifications and surface conflicts without overwriting the current bytes.
- Exercise a newly created file, a file modified by the agent, a file subsequently modified by the user, and a file touched only by Bash. Document which cases can be restored and how partial failure is surfaced.
- Record the proposed ownership and crash-recovery guarantees and a recommendation on whether the prototype belongs in the core.

References [My Pie session checkpoints](../05-sessions-and-persistence.md), [Claude Code checkpointing](https://code.claude.com/docs/en/checkpointing), [Codex worktree lifecycle](https://learn.chatgpt.com/docs/environments/git-worktrees).
