import { once } from "node:events";
import type { ServerResponse } from "node:http";
import type { AgentSession } from "../session.js";
import type { SessionEvent } from "../store.js";

const replayPageSize = 16;
const replayChunkBytes = 64 * 1024;
const bufferLimit = 1024 * 1024;

function encode(event: SessionEvent): string {
  const id = event.seq === null ? "" : `id: ${event.seq}\n`;
  return `${id}data: ${JSON.stringify(event)}\n\n`;
}

export function streamSessionEvents(
  source: Pick<AgentSession, "subscribe" | "getEvents">,
  response: ServerResponse,
  activeStreams: Set<ServerResponse>,
  afterSeq: number,
  throughSeq: number,
  reportFailure: (error: unknown) => void,
): void {
  const closed = new AbortController();
  let replaying = true;
  let lastSentSeq = afterSeq;
  let queuedBytes = 0;
  const queue: { event: SessionEvent; frame: string; bytes: number }[] = [];

  const writeLive = (event: SessionEvent, frame: string): boolean => {
    if (event.seq !== null && event.seq <= lastSentSeq) return true;
    if (event.seq !== null) lastSentSeq = event.seq;
    return response.write(frame);
  };

  const replayThrough = async (targetSeq: number) => {
    while (lastSentSeq < targetSeq && !response.destroyed) {
      const page = source.getEvents({ afterSeq: lastSentSeq, limit: replayPageSize });
      if (page.length === 0) break;
      for (const event of page) {
        if (event.seq > targetSeq || response.destroyed) return;
        const frame = Buffer.from(encode(event));
        for (let offset = 0; offset < frame.length; offset += replayChunkBytes) {
          if (response.destroyed) return;
          if (!response.write(frame.subarray(offset, offset + replayChunkBytes)) && !response.destroyed) {
            await once(response, "drain", { signal: closed.signal });
          }
        }
        lastSentSeq = event.seq;
      }
    }
  };

  const replay = async (targetSeq: number) => {
    replaying = true;
    try {
      await replayThrough(targetSeq);
      while (queue.length > 0 && !response.destroyed) {
        const next = queue.shift()!;
        if (next.event.seq !== null && next.event.seq > lastSentSeq + 1) {
          await replayThrough(next.event.seq - 1);
        }
        queuedBytes -= next.bytes;
        if (response.destroyed) return;
        if (!writeLive(next.event, next.frame) && !response.destroyed) {
          await once(response, "drain", { signal: closed.signal });
        }
      }
    } catch (error) {
      if (!closed.signal.aborted && !response.destroyed) reportFailure(error);
      response.destroy();
    } finally {
      replaying = false;
    }
  };

  // Subscribe in the same synchronous tick as the replay watermark. Any gap
  // in local notifications is filled from persisted events before writing live.
  const unsubscribe = source.subscribe((event) => {
    if (closed.signal.aborted || response.destroyed) return;
    if (event.seq !== null && event.seq <= lastSentSeq) return;
    const frame = encode(event);
    const bytes = Buffer.byteLength(frame);
    if (queuedBytes + response.writableLength + bytes > bufferLimit) {
      response.destroy();
      return;
    }
    const hasGap = event.seq !== null && event.seq > lastSentSeq + 1;
    if (!replaying && !hasGap) {
      writeLive(event, frame);
      return;
    }
    queue.push({ event, frame, bytes });
    queuedBytes += bytes;
    if (!replaying) void replay(lastSentSeq);
  });

  activeStreams.add(response);
  response.once("close", () => {
    closed.abort();
    unsubscribe();
    activeStreams.delete(response);
    queue.length = 0;
  });
  response.on("error", () => response.destroy());
  response.writeHead(200, {
    "Content-Type": "text/event-stream; charset=utf-8",
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
  });
  response.flushHeaders();

  void replay(throughSeq);
}
