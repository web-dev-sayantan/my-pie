# 12. Expose the session over local HTTP and SSE

Follow-on work after the run outcome, tool policy, and session input contracts are stable. Carry forward the [existing daemon guardrails](../TODO.md#step-06-http--sse-daemon-pre-flight-hard-walls).

## Problem

The current event stream is available to in-process subscribers. Local clients need to submit a turn, disconnect, and later resume observing the same work.

## Acceptance criteria

- Add a local-only adapter over the headless session. Expose turn submission, observation, and cancellation using the existing session and turn identities. Return HTTP 409 for a second immediate turn submitted to an already active session.
- Replay stored events after the client's last sequence and transition to live SSE delivery in order. Disconnecting releases subscriptions and leaves the turn running. Bound buffering for slow clients.
- Enforce a single daemon owner at the OS or persistence boundary. On shutdown, stop accepting work, cancel and await active runs, then release underlying handles.
- Exercise two competing clients, reconnect during streaming, a dropped or slow subscriber, and process termination while a tool or provider call is active.

References [Headless session and replay](../05-sessions-and-persistence.md), [Codex App Server](https://openai.com/index/unlocking-the-codex-harness/).
