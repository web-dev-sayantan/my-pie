# 01. Report explicit run outcomes

## Problem

A provider response ending with `max_tokens` and a run reaching the iteration cap both resolve as `ok: true` and persist `turn_completed`. An offline fixture reproduced both paths. Callers need to distinguish a finished assistant response from incomplete work and runtime failures.

## Acceptance criteria

- The loop reports why it stopped. The session exposes typed outcomes for completion, budget exhaustion with its cause, cancellation, and failure. Provider timeouts remain identifiable.
- A token-capped response and an iteration-capped run expose partial progress and a budget-exhausted result. Any history kept for continuation has valid tool call and result pairing.
- Commit the terminal outcome and checkpoint in one transaction. Existing persisted event payloads remain readable, and subscribers see the terminal event after active handles clear.
- Fixture tests exercise both caps, normal completion, provider failure, and late cancellation. The interactive CLI displays the resulting status.

References [Loop termination](../../src/loop.ts), [Session completion](../../src/session.ts), [Store event contracts](../../src/store.ts).
