# 11. Queue follow-up turns

Builds on the input identity and delivery conventions in [10. Active-turn steering](10-active-turn-steering.md).

## Problem

A user may want to submit another task while work is running. Queued work needs predictable ordering and a visible disposition when the active turn is cancelled or the process restarts.

## Acceptance criteria

- Accept a follow-up as a durable FIFO entry scoped to its session. Give accepted entries stable IDs and deduplicate retries.
- Once preceding work settles, start the next entry as a new turn through `beginRun()`. Claim the entry and record the turn start atomically at the store boundary.
- Report queued, started, and removed entries to clients. Document queue behavior after cancellation, failure, restart, and shutdown. Unstarted entries remain inspectable until processed or removed.
- Verify two competing consumers cannot run the same entry twice. Include restart before claim, failed start persistence, cancellation, and a re-entrant submission.

References [Session ownership](../05-sessions-and-persistence.md), [Pi follow-up behavior](https://github.com/earendil-works/pi/blob/main/packages/agent/README.md#steering-and-follow-up).
