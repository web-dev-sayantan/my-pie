export interface FollowUpEntry {
  requestId: string;
  content: string;
  status: "queued" | "started" | "removed";
  turnId?: string;
}

export function readFollowUpQueue(events: Iterable<PersistedSessionEventPayload>): FollowUpEntry[] {
  const entries = new Map<string, FollowUpEntry>();
  for (const event of events) {
    if (event.type === "follow_up_queued") {
      entries.set(event.requestId, { requestId: event.requestId, content: event.content, status: "queued" });
    } else if (event.type === "follow_up_removed") {
      const entry = entries.get(event.requestId);
      if (entry) entry.status = "removed";
    } else if (event.type === "user_message" && event.followUpId !== undefined) {
      const entry = entries.get(event.followUpId);
      if (entry) {
        entry.status = "started";
        entry.turnId = event.turnId;
      }
    }
  }
  return [...entries.values()];
}
import type { PersistedSessionEventPayload } from "./store.js";
