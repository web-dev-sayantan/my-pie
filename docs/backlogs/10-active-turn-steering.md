# 10. Steer the active turn

## Problem

The session can accept a new prompt when idle or cancel active work. A user correcting the current task needs a way to supply new input while preserving the progress already made.

## Acceptance criteria

- Add a headless steering command with an expected turn ID and request identity. Reject a stale or idle target. Repeated submission of the same request yields one delivery.
- Deliver accepted input between model calls after the current tool batch has produced its results. Preserve valid message ordering and keep the turn ID. Define what happens if the model reaches its normal stop while steering is pending.
- Distinguish acceptance, delivery, and cancellation of pending input in the event stream. On restart, an accepted item that was never delivered has an explicit disposition.
- Test steering during streamed text, during a tool call, and near completion. Verify that a late request cannot attach to a subsequent turn.

References [Session single-flight execution](../../src/session.ts), [Codex turn steering](https://learn.chatgpt.com/docs/app-server#steer-an-active-turn), [Pi steering](https://github.com/earendil-works/pi/blob/main/packages/agent/README.md#steering-and-follow-up).
