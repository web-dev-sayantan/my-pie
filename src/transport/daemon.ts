import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { z } from "zod";
import type { AgentSession, SessionEventListener, SessionManager } from "../session.js";
import { SessionRunConflictError } from "../store.js";
import { acquireDaemonLease } from "./daemon-lease.js";
import { streamSessionEvents } from "./session-events.js";

const host = "127.0.0.1";
const bodyLimit = 64 * 1024;
export const defaultDaemonPort = 8747;

class HttpError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

function writeJson(response: ServerResponse, status: number, value: unknown): void {
  if (response.destroyed || response.writableEnded) return;
  response.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
  });
  response.end(JSON.stringify(value));
}

async function readBody<T>(request: IncomingMessage, schema: z.ZodType<T>): Promise<T> {
  if (request.headers["content-type"]?.split(";", 1)[0]?.trim().toLowerCase() !== "application/json") {
    throw new HttpError(415, "Send an application/json request body.");
  }
  if (Number(request.headers["content-length"]) > bodyLimit) {
    throw new HttpError(413, "Request body is too large.");
  }
  let length = 0;
  const chunks: Buffer[] = [];
  for await (const chunk of request.iterator({ destroyOnReturn: false })) {
    length += chunk.length;
    if (length > bodyLimit) throw new HttpError(413, "Request body is too large.");
    chunks.push(chunk);
  }

  let input: unknown;
  try {
    input = JSON.parse(Buffer.concat(chunks, length).toString("utf8"));
  } catch {
    throw new HttpError(400, "Request body is invalid JSON.");
  }
  const parsed = schema.safeParse(input);
  if (!parsed.success) throw new HttpError(400, "Request body is invalid for this route.");
  return parsed.data;
}

const sessionInput = z.strictObject({ cwd: z.string().trim().min(1).optional() });
const messageInput = z.strictObject({ content: z.string().trim().min(1) });
const cancelInput = z.strictObject({ turnId: z.string().min(1) });

interface DaemonOptions {
  dbPath: string;
  port?: number;
  signal?: AbortSignal;
  createManager: (dbPath: string) => SessionManager;
  createSession: (manager: SessionManager, cwd?: string) => AgentSession;
  onError?: (error: unknown) => void;
}

export interface LocalDaemon {
  url: string;
  readonly didForceClose: boolean;
  close(): Promise<void>;
}

export async function startLocalDaemon(options: DaemonOptions): Promise<LocalDaemon> {
  options.signal?.throwIfAborted();
  let lease: ReturnType<typeof acquireDaemonLease> | undefined;
  let manager: SessionManager | undefined;
  try {
    lease = acquireDaemonLease(options.dbPath);
    options.signal?.throwIfAborted();
    manager = options.createManager(lease.dbPath);
    return await listen(manager, options, lease);
  } catch (error) {
    if (!lease) throw error;
    try {
      await manager?.close();
      lease.release();
    } catch (cleanupError) {
      throw new AggregateError([error, cleanupError], "Daemon startup and cleanup both failed.");
    }
    throw error;
  }
}

async function listen(
  manager: SessionManager,
  options: DaemonOptions,
  lease: ReturnType<typeof acquireDaemonLease>,
): Promise<LocalDaemon> {
  const streams = new Set<ServerResponse>();
  const subscriptions = new Map<string, Set<{ listener: SessionEventListener; unsubscribe: () => void }>>();
  const reportError = options.onError ?? ((err) => console.error("my-pie daemon:", err));
  let stopListening: Promise<void> | undefined;
  let closePromise: Promise<void> | undefined;
  let port: number;

  const assertOpen = () => {
    if (stopListening || closePromise) throw new HttpError(503, "Daemon is shutting down.");
  };

  const currentSession = (id: string) => {
    const persisted = manager.store.getSessionRecord(id);
    if (!persisted) throw new HttpError(404, "Session not found.");
    let session = manager.getSession(id);
    if (!session || session.id !== id) throw new HttpError(404, "Session not found.");
    const local = session.getRecord();
    if (!session.hasOwnedRun && (local.lastSeq !== persisted.lastSeq || local.status !== persisted.status)) {
      session = manager.getSession(id, { reload: true });
      if (!session || session.id !== id) throw new HttpError(404, "Session not found.");
      for (const subscription of subscriptions.get(id) ?? []) {
        subscription.unsubscribe();
        subscription.unsubscribe = session.subscribe(subscription.listener);
      }
    }
    return { session, lastSeq: Math.max(persisted.lastSeq, session.getRecord().lastSeq) };
  };

  const subscribe = (session: AgentSession, listener: SessionEventListener) => {
    const subscription = { listener, unsubscribe: session.subscribe(listener) };
    const listeners = subscriptions.get(session.id) ?? new Set<typeof subscription>();
    listeners.add(subscription);
    subscriptions.set(session.id, listeners);
    return () => {
      subscription.unsubscribe();
      listeners.delete(subscription);
      if (!listeners.size) subscriptions.delete(session.id);
    };
  };

  const handle = async (request: IncomingMessage, response: ServerResponse) => {
    assertOpen();
    const requestHost = request.headers.host;
    if (requestHost !== `${host}:${port}` && requestHost !== `localhost:${port}`) {
      throw new HttpError(403, "Use the loopback daemon address.");
    }
    if (request.headers.origin !== undefined && request.headers.origin !== `http://${requestHost}`) {
      throw new HttpError(403, "Cross-origin daemon requests are forbidden.");
    }
    const target = request.url ?? "";
    if (!target.startsWith("/") || target.startsWith("//")) throw new HttpError(400, "Invalid request target.");
    const url = new URL(target, `http://${requestHost}`);
    if (url.pathname === "/sessions" && request.method === "GET") {
      writeJson(response, 200, { sessions: manager.listSessions() });
      return;
    }
    if (url.pathname === "/sessions" && request.method === "POST") {
      const { cwd } = await readBody(request, sessionInput);
      assertOpen();
      writeJson(response, 201, { session: options.createSession(manager, cwd).getRecord() });
      return;
    }

    const match = /^\/sessions\/(ses_[a-f\d]+)\/(events|messages|cancel)$/.exec(url.pathname);
    if (!match) throw new HttpError(404, "Unknown daemon route.");
    const id = match[1]!;
    const action = match[2];
    if (action === "events" && request.method === "GET") {
      const rawCursor = request.headers["last-event-id"] ?? url.searchParams.get("afterSeq") ?? "0";
      const afterSeq = Number(rawCursor);
      if (typeof rawCursor !== "string" || !/^\d+$/.test(rawCursor) || !Number.isSafeInteger(afterSeq)) {
        throw new HttpError(400, "The event cursor must be a non-negative sequence number.");
      }
      const { session, lastSeq } = currentSession(id);
      streamSessionEvents({
        getEvents: (options) => {
          if (stopListening || closePromise) {
            response.destroy();
            return [];
          }
          return manager.store.getEvents(id, options);
        },
        subscribe: (listener) => subscribe(session, listener),
      }, response, streams, afterSeq, lastSeq, reportError);
      return;
    }
    if (action === "messages" && request.method === "POST") {
      const { content } = await readBody(request, messageInput);
      assertOpen();
      const { session } = currentSession(id);
      if (session.hasOwnedRun) throw new HttpError(409, "Session already holds a run claim.");
      const result = session.sendMessage(content);
      const turnId = session.activeTurnId;
      if (!turnId) {
        // A rejected beginRun is delivered by the promise before a turn ID exists.
        const outcome = await result;
        writeJson(response, 202, { sessionId: id, turnId: outcome.turnId });
      } else {
        void result.catch(reportError);
        writeJson(response, 202, { sessionId: id, turnId });
      }
      return;
    }
    if (action === "cancel" && request.method === "POST") {
      const { turnId } = await readBody(request, cancelInput);
      assertOpen();
      const { session } = currentSession(id);
      if (session.activeTurnId !== turnId || !session.cancel()) {
        throw new HttpError(409, "The requested turn is no longer active.");
      }
      writeJson(response, 202, { sessionId: id, turnId });
      return;
    }
    throw new HttpError(405, "Method is unsupported on this route.");
  };

  const server = createServer({
    headersTimeout: 5_000,
    requestTimeout: 10_000,
    connectionsCheckingInterval: 1_000,
  }, (request, response) => {
    void handle(request, response).catch((err: unknown) => {
      if (response.headersSent) {
        reportError(err);
        response.destroy();
      } else if (err instanceof HttpError) {
        if (!request.complete) response.setHeader("Connection", "close");
        writeJson(response, err.status, { error: err.message });
      } else if (err instanceof SessionRunConflictError) {
        writeJson(response, 409, { error: err.message });
      } else if (!response.destroyed) {
        reportError(err);
        writeJson(response, 500, { error: "The daemon could not complete the request." });
      }
    });
  });
  server.maxConnections = 64;

  options.signal?.throwIfAborted();
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(options.port ?? defaultDaemonPort, host, () => {
      const address = server.address();
      if (address === null || typeof address === "string") {
        server.close(() => reject(new Error("Could not resolve the daemon address.")));
        return;
      }
      port = address.port;
      server.removeListener("error", reject);
      resolve();
    });
  });

  const close = (): Promise<void> => {
    if (closePromise) return closePromise;
    // Assign the handle before manager.close() can re-enter via an abort callback.
    const attempt = Promise.resolve().then(async () => {
      stopListening ??= new Promise<void>((resolve, reject) => {
        server.close((error) => error ? reject(error) : resolve());
      });
      const closeManager = manager.close().finally(() => {
        for (const stream of streams) stream.destroy();
        server.closeAllConnections();
      });
      await Promise.all([stopListening, closeManager]);
      lease.release();
    });
    closePromise = attempt;
    void attempt.catch(() => {
      // The HTTP listener stays closed while a later call retries cleanup.
      if (closePromise === attempt) closePromise = undefined;
    });
    return attempt;
  };
  server.on("error", reportError);
  return {
    url: `http://${host}:${port!}`,
    get didForceClose() { return manager.didForceClose; },
    close,
  };
}
