import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DatabaseSync, type SQLInputValue } from "node:sqlite";
import type { ContextTrackerState } from "./context.js";
import type {
  ContextSnapshot,
  Message,
  StopReason,
  TokenUsage,
  ToolAttachmentSummary,
} from "./types.js";

export type SessionStatus = "idle" | "running" | "error";

export interface SessionRecord {
  id: string;
  title: string;
  cwd: string;
  providerId: string;
  model: string;
  promptCaching: boolean;
  contextWindowOverride: number | null;
  status: SessionStatus;
  messageCount: number;
  lastSeq: number;
  createdAt: string;
  updatedAt: string;
}

export interface SessionStateSnapshot {
  messages: Message[];
  contextTracker: ContextTrackerState;
}

export interface PersistedSession {
  record: SessionRecord;
  state: SessionStateSnapshot;
}

export type SessionUpdateAction =
  | "provider_changed"
  | "model_changed"
  | "cache_changed"
  | "context_window_changed"
  | "cleared"
  | "restored"
  | "title_changed";

/**
 * Events written mid-turn via `appendEvent` (do not transition session status).
 */
export type MidTurnSessionEventPayload =
  | { type: "iteration_start"; turnId: string; iteration: number }
  | {
      type: "tool_start";
      turnId: string;
      id: string;
      name: string;
      input: unknown;
    }
  | {
      type: "tool_end";
      turnId: string;
      id: string;
      name: string;
      output: string;
      isError: boolean;
      attachments?: ToolAttachmentSummary[];
    }
  | {
      type: "compaction";
      turnId?: string;
      stage: "mask_tools" | "llm_summary";
      beforeTokens: number;
      afterTokens: number;
      clearedToolResults: number;
      summarizedMessages: number;
    }
  | {
      type: "assistant_message";
      turnId: string;
      message: Extract<Message, { role: "assistant" }>;
    }
  | {
      type: "turn_end";
      turnId: string;
      stopReason: StopReason;
      usage: TokenUsage;
      context?: ContextSnapshot;
    }
  | { type: "max_iterations"; turnId: string; iterations: number };

/** Opening event paired atomically with `beginRun()`. */
export type RunStartSessionEventPayload = {
  type: "user_message";
  turnId: string;
  content: string;
};

/**
 * State/lifecycle events that MUST be paired atomically with `commitCheckpoint()`
 * so a crash can never split a checkpoint write from its corresponding event.
 */
export type CheckpointSessionEventPayload =
  | { type: "turn_completed"; turnId: string }
  | {
      type: "turn_failed";
      turnId: string;
      error: string;
      aborted: boolean;
      rolledBack: boolean;
    }
  | {
      type: "session_updated";
      action: SessionUpdateAction;
      detail: string;
    }
  | Extract<MidTurnSessionEventPayload, { type: "compaction" }>;

/**
 * Durable, committed session events stored in the append-only event log.
 * Every persisted event gets a strictly monotonic per-session `seq` (1, 2, 3...)
 * so any client (CLI, web, desktop) can reconnect and replay `afterSeq = N`.
 */
export type PersistedSessionEventPayload =
  | RunStartSessionEventPayload
  | MidTurnSessionEventPayload
  | CheckpointSessionEventPayload;

export type StoredSessionEvent = PersistedSessionEventPayload & {
  seq: number;
  sessionId: string;
  createdAt: string;
};

/**
 * High-frequency token streaming delta emitted live to attached subscribers
 * without writing a SQLite row per token. Once the iteration completes, the
 * full `assistant_message` is persisted with a monotonic `seq`.
 */
export interface EphemeralSessionEvent {
  type: "text_delta";
  turnId: string;
  text: string;
  seq: null;
  sessionId: string;
  createdAt: string;
}

export type SessionEvent = StoredSessionEvent | EphemeralSessionEvent;

export interface CreateSessionInput {
  id: string;
  title: string;
  cwd: string;
  providerId: string;
  model: string;
  promptCaching: boolean;
  contextWindowOverride: number | null;
  state: SessionStateSnapshot;
}

export interface SessionCheckpointPatch {
  title?: string;
  providerId?: string;
  model?: string;
  promptCaching?: boolean;
  contextWindowOverride?: number | null;
  /** Only non-running statuses; entering `'running'` must go through `beginRun()`. */
  status?: Exclude<SessionStatus, "running">;
  state?: SessionStateSnapshot;
}

export interface BeginRunOptions {
  /** Active turn ID while running (`null` for non-turn runs like compaction). */
  turnId?: string | null;
  /** Optional initial event (`user_message`) written in the same transaction. */
  event?: RunStartSessionEventPayload;
  /** Optimistic concurrency guard: reject if persisted `last_seq` differs. */
  expectedLastSeq?: number;
}

export interface CommitCheckpointOptions {
  /** Reject if the session is currently `running` (e.g. another terminal holds an active turn). */
  requireIdle?: boolean;
  /** Optimistic concurrency guard: reject if persisted `last_seq` differs. */
  expectedLastSeq?: number;
}

export interface CommitResult {
  record: SessionRecord;
  event?: StoredSessionEvent;
}

export interface SessionStoreRuntimeOptions {
  /** PID recorded as the owner of active runs (defaults to `process.pid`). */
  ownerPid?: number;
  /** Process-liveness predicate used for crash recovery & multi-process locking. */
  isProcessAlive?: (pid: number) => boolean;
}

/**
 * Narrow persistence port for multi-thread sessions.
 *
 * Notice that all methods are synchronous: both Node's built-in `DatabaseSync`
 * and `InMemorySessionStore` execute synchronously, which eliminates the async
 * catch-up race window when a client subscribes with `{ afterSeq }` while a
 * turn is actively emitting events.
 */
export interface SessionStore {
  createSession(input: CreateSessionInput): SessionRecord;
  getSession(id: string): PersistedSession | null;
  listSessions(options?: { cwd?: string; limit?: number }): SessionRecord[];
  saveCheckpoint(id: string, patch: SessionCheckpointPatch): SessionRecord;
  /**
   * Atomically claim a session as `running` (recording `owner_pid` and
   * `active_turn_id`) and optionally append its opening event in one transaction.
   * Rejects if the session is already running in a live process.
   */
  beginRun(id: string, options?: BeginRunOptions): CommitResult;
  /**
   * Atomically update the session checkpoint and optionally append an event
   * (e.g. `turn_completed`, `turn_failed`, `compaction`, `session_updated`)
   * in a single transaction so crashes cannot split state from its event log.
   */
  commitCheckpoint(
    id: string,
    patch: SessionCheckpointPatch,
    event?: CheckpointSessionEventPayload,
    options?: CommitCheckpointOptions,
  ): CommitResult;
  appendEvent(
    sessionId: string,
    payload: MidTurnSessionEventPayload,
  ): StoredSessionEvent;
  getEvents(
    sessionId: string,
    options?: { afterSeq?: number; limit?: number },
  ): StoredSessionEvent[];
  recoverInterruptedSessions(): number;
  /**
   * Atomically delete an idle session and its event log.
   * Rejects if the session is currently `running`.
   */
  deleteSession(id: string): boolean;
  close(): void;
}

export function defaultSessionDbPath(
  env: NodeJS.ProcessEnv = process.env,
): string {
  return env.MY_PIE_DB_PATH || path.join(os.homedir(), ".my-pie", "sessions.db");
}

function nowIso(): string {
  return new Date().toISOString();
}

function defaultIsProcessAlive(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code;
    // EPERM means the process exists, we just lack permission to signal it.
    return code === "EPERM";
  }
}

interface SessionRow {
  id: string;
  title: string;
  cwd: string;
  provider_id: string;
  model: string;
  prompt_caching: number;
  context_window_override: number | null;
  status: SessionStatus;
  owner_pid?: number | null;
  active_turn_id?: string | null;
  message_count: number;
  last_seq: number;
  state_json?: string;
  created_at: string;
  updated_at: string;
}

interface EventRow {
  session_id: string;
  seq: number;
  type: string;
  created_at: string;
  payload_json: string;
}

function rowToRecord(row: SessionRow): SessionRecord {
  return {
    id: row.id,
    title: row.title,
    cwd: row.cwd,
    providerId: row.provider_id,
    model: row.model,
    promptCaching: row.prompt_caching === 1,
    contextWindowOverride:
      row.context_window_override === null
        ? null
        : Number(row.context_window_override),
    status: row.status,
    messageCount: Number(row.message_count),
    lastSeq: Number(row.last_seq),
    createdAt: row.created_at,
    updatedAt: row.updated_at,
  };
}

function rowToEvent(row: EventRow): StoredSessionEvent {
  const payload = JSON.parse(row.payload_json) as PersistedSessionEventPayload;
  return {
    ...payload,
    seq: Number(row.seq),
    sessionId: row.session_id,
    createdAt: row.created_at,
  };
}

/**
 * Hybrid Event-Sourced SQLite SessionStore built on Node's built-in `node:sqlite`.
 *
 * Combines the best of relational storage and append-only JSON logs:
 *   1. `sessions` table — indexed metadata for instant sidebar listing plus an
 *      atomic `state_json` checkpoint (`messages + ContextTrackerState`) for O(1)
 *      resume and crash-safe rollback.
 *   2. `session_events` table — append-only `(session_id, seq, type, payload_json)`
 *      log with JSONL-like schema flexibility and indexed `seq > ?` replay for
 *      live clients and HTTP/SSE reconnects.
 *   3. SQLite WAL mode — atomic transactions and safe concurrent access across
 *      parallel threads with zero external npm dependencies.
 */
export class SqliteSessionStore implements SessionStore {
  private readonly db: DatabaseSync;
  private readonly ownerPid: number;
  private readonly isProcessAlive: (pid: number) => boolean;

  constructor(
    dbPath: string = defaultSessionDbPath(),
    options: SessionStoreRuntimeOptions = {},
  ) {
    this.ownerPid = options.ownerPid ?? process.pid;
    this.isProcessAlive = options.isProcessAlive ?? defaultIsProcessAlive;

    if (dbPath !== ":memory:") {
      fs.mkdirSync(path.dirname(path.resolve(dbPath)), {
        recursive: true,
        mode: 0o700,
      });
    }

    this.db = new DatabaseSync(dbPath);
    this.db.exec(`
      PRAGMA journal_mode = WAL;
      PRAGMA synchronous = NORMAL;
      PRAGMA foreign_keys = ON;
      PRAGMA busy_timeout = 5000;

      CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        cwd TEXT NOT NULL,
        provider_id TEXT NOT NULL,
        model TEXT NOT NULL,
        prompt_caching INTEGER NOT NULL DEFAULT 1,
        context_window_override INTEGER,
        status TEXT NOT NULL DEFAULT 'idle',
        owner_pid INTEGER,
        active_turn_id TEXT,
        message_count INTEGER NOT NULL DEFAULT 0,
        last_seq INTEGER NOT NULL DEFAULT 0,
        state_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
      );

      CREATE INDEX IF NOT EXISTS idx_sessions_updated_at
        ON sessions (updated_at DESC);

      CREATE INDEX IF NOT EXISTS idx_sessions_cwd_updated_at
        ON sessions (cwd, updated_at DESC);

      CREATE TABLE IF NOT EXISTS session_events (
        session_id TEXT NOT NULL,
        seq INTEGER NOT NULL,
        type TEXT NOT NULL,
        created_at TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        PRIMARY KEY (session_id, seq),
        FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
      );
    `);

    this.ensureSchemaMigrations();
  }

  private ensureSchemaMigrations(): void {
    const columns = this.db
      .prepare("PRAGMA table_info(sessions)")
      .all() as unknown as Array<{ name: string }>;
    const existing = new Set(columns.map((c) => c.name));
    if (!existing.has("owner_pid")) {
      this.db.exec("ALTER TABLE sessions ADD COLUMN owner_pid INTEGER");
    }
    if (!existing.has("active_turn_id")) {
      this.db.exec("ALTER TABLE sessions ADD COLUMN active_turn_id TEXT");
    }
  }

  private inTransaction<T>(fn: () => T): T {
    this.db.exec("BEGIN IMMEDIATE");
    try {
      const result = fn();
      this.db.exec("COMMIT");
      return result;
    } catch (err) {
      this.db.exec("ROLLBACK");
      throw err;
    }
  }

  createSession(input: CreateSessionInput): SessionRecord {
    const timestamp = nowIso();
    const stateJson = JSON.stringify(input.state);
    const messageCount = input.state.messages.length;

    this.db
      .prepare(
        `
        INSERT INTO sessions (
          id, title, cwd, provider_id, model, prompt_caching,
          context_window_override, status, message_count, last_seq,
          state_json, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'idle', ?, 0, ?, ?, ?)
        `,
      )
      .run(
        input.id,
        input.title,
        input.cwd,
        input.providerId,
        input.model,
        input.promptCaching ? 1 : 0,
        input.contextWindowOverride,
        messageCount,
        stateJson,
        timestamp,
        timestamp,
      );

    return {
      id: input.id,
      title: input.title,
      cwd: input.cwd,
      providerId: input.providerId,
      model: input.model,
      promptCaching: input.promptCaching,
      contextWindowOverride: input.contextWindowOverride,
      status: "idle",
      messageCount,
      lastSeq: 0,
      createdAt: timestamp,
      updatedAt: timestamp,
    };
  }

  getSession(id: string): PersistedSession | null {
    const row = this.db
      .prepare(
        `
        SELECT
          id, title, cwd, provider_id, model, prompt_caching,
          context_window_override, status, message_count, last_seq,
          state_json, created_at, updated_at
        FROM sessions
        WHERE id = ?
        `,
      )
      .get(id) as SessionRow | undefined;

    if (!row || typeof row.state_json !== "string") {
      return null;
    }

    return {
      record: rowToRecord(row),
      state: JSON.parse(row.state_json) as SessionStateSnapshot,
    };
  }

  listSessions(options: { cwd?: string; limit?: number } = {}): SessionRecord[] {
    const clauses: string[] = [];
    const params: SQLInputValue[] = [];

    if (options.cwd) {
      clauses.push("cwd = ?");
      params.push(options.cwd);
    }

    const whereSql = clauses.length > 0 ? `WHERE ${clauses.join(" AND ")}` : "";
    const limitSql =
      options.limit !== undefined && options.limit > 0
        ? `LIMIT ${Math.floor(options.limit)}`
        : "";

    const rows = this.db
      .prepare(
        `
        SELECT
          id, title, cwd, provider_id, model, prompt_caching,
          context_window_override, status, message_count, last_seq,
          created_at, updated_at
        FROM sessions
        ${whereSql}
        ORDER BY updated_at DESC, rowid DESC
        ${limitSql}
        `,
      )
      .all(...params) as unknown as SessionRow[];

    return rows.map(rowToRecord);
  }

  saveCheckpoint(id: string, patch: SessionCheckpointPatch): SessionRecord {
    return this.commitCheckpoint(id, patch).record;
  }

  beginRun(id: string, options: BeginRunOptions = {}): CommitResult {
    return this.inTransaction(() => {
      const existing = this.db
        .prepare(
          `
          SELECT
            id, status, owner_pid, active_turn_id, last_seq
          FROM sessions
          WHERE id = ?
          `,
        )
        .get(id) as
        | {
            id: string;
            status: SessionStatus;
            owner_pid: number | null;
            active_turn_id: string | null;
            last_seq: number;
          }
        | undefined;

      if (!existing) {
        throw new Error(`Session "${id}" not found.`);
      }

      let currentSeq = Number(existing.last_seq);

      if (existing.status === "running") {
        const ownerPid =
          existing.owner_pid === null ? null : Number(existing.owner_pid);
        if (ownerPid !== null && !this.isProcessAlive(ownerPid)) {
          if (
            options.expectedLastSeq !== undefined &&
            currentSeq !== options.expectedLastSeq
          ) {
            throw new Error(
              `Session "${id}" changed in another process (expected seq ${options.expectedLastSeq}, found ${currentSeq}). Reload the session before continuing.`,
            );
          }
          // Owner process died after our startup — recover the stale run inline before claiming.
          currentSeq += 1;
          const recoveryAt = nowIso();
          const recoveryPayload: PersistedSessionEventPayload = {
            type: "turn_failed",
            turnId: existing.active_turn_id || "recovery",
            error:
              "Previous process exited mid-turn; recovered to last committed checkpoint.",
            aborted: true,
            rolledBack: true,
          };
          this.db
            .prepare(
              `
              INSERT INTO session_events (session_id, seq, type, created_at, payload_json)
              VALUES (?, ?, 'turn_failed', ?, ?)
              `,
            )
            .run(id, currentSeq, recoveryAt, JSON.stringify(recoveryPayload));
        } else {
          throw new Error(
            `Session "${id}" is already running${ownerPid !== null ? ` in process ${ownerPid}` : ""}. Cancel or wait for it to finish.`,
          );
        }
      } else if (
        options.expectedLastSeq !== undefined &&
        currentSeq !== options.expectedLastSeq
      ) {
        throw new Error(
          `Session "${id}" changed in another process (expected seq ${options.expectedLastSeq}, found ${currentSeq}). Reload the session before continuing.`,
        );
      }

      const timestamp = nowIso();
      let storedEvent: StoredSessionEvent | undefined;
      if (options.event) {
        currentSeq += 1;
        this.db
          .prepare(
            `
            INSERT INTO session_events (session_id, seq, type, created_at, payload_json)
            VALUES (?, ?, ?, ?, ?)
            `,
          )
          .run(
            id,
            currentSeq,
            options.event.type,
            timestamp,
            JSON.stringify(options.event),
          );
        storedEvent = {
          ...options.event,
          seq: currentSeq,
          sessionId: id,
          createdAt: timestamp,
        };
      }

      this.db
        .prepare(
          `
          UPDATE sessions
          SET status = 'running',
              owner_pid = ?,
              active_turn_id = ?,
              last_seq = ?,
              updated_at = ?
          WHERE id = ?
          `,
        )
        .run(
          this.ownerPid,
          options.turnId ?? null,
          currentSeq,
          timestamp,
          id,
        );

      const updated = this.db
        .prepare(
          `
          SELECT
            id, title, cwd, provider_id, model, prompt_caching,
            context_window_override, status, message_count, last_seq,
            created_at, updated_at
          FROM sessions
          WHERE id = ?
          `,
        )
        .get(id) as unknown as SessionRow;

      return {
        record: rowToRecord(updated),
        ...(storedEvent ? { event: storedEvent } : {}),
      };
    });
  }

  commitCheckpoint(
    id: string,
    patch: SessionCheckpointPatch,
    event?: CheckpointSessionEventPayload,
    options?: CommitCheckpointOptions,
  ): CommitResult {
    return this.inTransaction(() => {
      const existing = this.db
        .prepare(
          `
          SELECT
            id, title, cwd, provider_id, model, prompt_caching,
            context_window_override, status, owner_pid, message_count, last_seq,
            created_at, updated_at
          FROM sessions
          WHERE id = ?
          `,
        )
        .get(id) as (SessionRow & { owner_pid: number | null }) | undefined;

      if (!existing) {
        throw new Error(`Session "${id}" not found.`);
      }

      if (options?.requireIdle && existing.status === "running") {
        const ownerPid =
          existing.owner_pid === null ? null : Number(existing.owner_pid);
        throw new Error(
          `Session "${id}" is currently running${ownerPid !== null ? ` in process ${ownerPid}` : ""}. Wait for it to finish before modifying it.`,
        );
      }

      if (
        options?.expectedLastSeq !== undefined &&
        Number(existing.last_seq) !== options.expectedLastSeq
      ) {
        throw new Error(
          `Session "${id}" changed in another process (expected seq ${options.expectedLastSeq}, found ${existing.last_seq}). Reload the session before continuing.`,
        );
      }

      const sets: string[] = [];
      const params: SQLInputValue[] = [];

      if (patch.title !== undefined) {
        sets.push("title = ?");
        params.push(patch.title);
      }
      if (patch.providerId !== undefined) {
        sets.push("provider_id = ?");
        params.push(patch.providerId);
      }
      if (patch.model !== undefined) {
        sets.push("model = ?");
        params.push(patch.model);
      }
      if (patch.promptCaching !== undefined) {
        sets.push("prompt_caching = ?");
        params.push(patch.promptCaching ? 1 : 0);
      }
      if (patch.contextWindowOverride !== undefined) {
        sets.push("context_window_override = ?");
        params.push(patch.contextWindowOverride);
      }
      if (patch.status !== undefined) {
        sets.push("status = ?");
        params.push(patch.status);
        sets.push("owner_pid = NULL");
        sets.push("active_turn_id = NULL");
      }
      if (patch.state !== undefined) {
        sets.push("state_json = ?");
        params.push(JSON.stringify(patch.state));
        sets.push("message_count = ?");
        params.push(patch.state.messages.length);
      }

      const updatedAt = nowIso();
      let storedEvent: StoredSessionEvent | undefined;

      if (event) {
        const nextSeq = Number(existing.last_seq) + 1;
        this.db
          .prepare(
            `
            INSERT INTO session_events (session_id, seq, type, created_at, payload_json)
            VALUES (?, ?, ?, ?, ?)
            `,
          )
          .run(id, nextSeq, event.type, updatedAt, JSON.stringify(event));
        sets.push("last_seq = ?");
        params.push(nextSeq);
        storedEvent = {
          ...event,
          seq: nextSeq,
          sessionId: id,
          createdAt: updatedAt,
        };
      }

      sets.push("updated_at = ?");
      params.push(updatedAt);
      params.push(id);

      this.db
        .prepare(`UPDATE sessions SET ${sets.join(", ")} WHERE id = ?`)
        .run(...params);

      const updated = this.db
        .prepare(
          `
          SELECT
            id, title, cwd, provider_id, model, prompt_caching,
            context_window_override, status, message_count, last_seq,
            created_at, updated_at
          FROM sessions
          WHERE id = ?
          `,
        )
        .get(id) as unknown as SessionRow;

      return {
        record: rowToRecord(updated),
        ...(storedEvent ? { event: storedEvent } : {}),
      };
    });
  }

  appendEvent(
    sessionId: string,
    payload: MidTurnSessionEventPayload,
  ): StoredSessionEvent {
    return this.inTransaction(() => {
      const row = this.db
        .prepare("SELECT last_seq FROM sessions WHERE id = ?")
        .get(sessionId) as { last_seq: number } | undefined;

      if (!row) {
        throw new Error(`Session "${sessionId}" not found.`);
      }

      const nextSeq = Number(row.last_seq) + 1;
      const createdAt = nowIso();

      this.db
        .prepare(
          `
          INSERT INTO session_events (session_id, seq, type, created_at, payload_json)
          VALUES (?, ?, ?, ?, ?)
          `,
        )
        .run(sessionId, nextSeq, payload.type, createdAt, JSON.stringify(payload));

      this.db
        .prepare(
          `
          UPDATE sessions
          SET last_seq = ?, updated_at = ?
          WHERE id = ?
          `,
        )
        .run(nextSeq, createdAt, sessionId);

      return {
        ...payload,
        seq: nextSeq,
        sessionId,
        createdAt,
      };
    });
  }

  getEvents(
    sessionId: string,
    options: { afterSeq?: number; limit?: number } = {},
  ): StoredSessionEvent[] {
    const afterSeq = options.afterSeq ?? 0;
    const limitSql =
      options.limit !== undefined && options.limit > 0
        ? `LIMIT ${Math.floor(options.limit)}`
        : "";

    const rows = this.db
      .prepare(
        `
        SELECT session_id, seq, type, created_at, payload_json
        FROM session_events
        WHERE session_id = ? AND seq > ?
        ORDER BY seq ASC
        ${limitSql}
        `,
      )
      .all(sessionId, afterSeq) as unknown as EventRow[];

    return rows.map(rowToEvent);
  }

  recoverInterruptedSessions(): number {
    return this.inTransaction(() => {
      const running = this.db
        .prepare(
          "SELECT id, last_seq, owner_pid, active_turn_id FROM sessions WHERE status = 'running'",
        )
        .all() as unknown as Array<{
        id: string;
        last_seq: number;
        owner_pid: number | null;
        active_turn_id: string | null;
      }>;

      if (running.length === 0) return 0;

      const timestamp = nowIso();
      const insertEvent = this.db.prepare(
        `
        INSERT INTO session_events (session_id, seq, type, created_at, payload_json)
        VALUES (?, ?, 'turn_failed', ?, ?)
        `,
      );
      const updateSession = this.db.prepare(
        `
        UPDATE sessions
        SET status = 'idle',
            owner_pid = NULL,
            active_turn_id = NULL,
            last_seq = ?,
            updated_at = ?
        WHERE id = ?
        `,
      );

      let recoveredCount = 0;
      for (const row of running) {
        const ownerPid = row.owner_pid === null ? null : Number(row.owner_pid);
        if (ownerPid !== null && this.isProcessAlive(ownerPid)) {
          // Owned by a live process (e.g. another open CLI terminal) — leave untouched.
          continue;
        }

        const nextSeq = Number(row.last_seq) + 1;
        const payload: PersistedSessionEventPayload = {
          type: "turn_failed",
          turnId: row.active_turn_id || "recovery",
          error:
            "Previous process exited mid-turn; recovered to last committed checkpoint.",
          aborted: true,
          rolledBack: true,
        };
        insertEvent.run(row.id, nextSeq, timestamp, JSON.stringify(payload));
        updateSession.run(nextSeq, timestamp, row.id);
        recoveredCount++;
      }

      return recoveredCount;
    });
  }

  deleteSession(id: string): boolean {
    return this.inTransaction(() => {
      const existing = this.db
        .prepare("SELECT status, owner_pid FROM sessions WHERE id = ?")
        .get(id) as
        | { status: SessionStatus; owner_pid: number | null }
        | undefined;

      if (!existing) {
        return false;
      }

      if (existing.status === "running") {
        const ownerPid =
          existing.owner_pid === null ? null : Number(existing.owner_pid);
        if (ownerPid === null || this.isProcessAlive(ownerPid)) {
          throw new Error(
            `Cannot delete running session "${id}"${ownerPid !== null ? ` (running in process ${ownerPid})` : ""}. Cancel or wait for it to finish.`,
          );
        }
      }

      const result = this.db
        .prepare("DELETE FROM sessions WHERE id = ?")
        .run(id);
      return Number(result.changes) > 0;
    });
  }

  close(): void {
    this.db.close();
  }
}

/**
 * Ephemeral in-memory SessionStore adapter.
 * Implements the exact same `SessionStore` port for fast unit tests or
 * non-persistent runs without touching SQLite.
 */
export class InMemorySessionStore implements SessionStore {
  private readonly sessions = new Map<
    string,
    {
      record: SessionRecord;
      state: SessionStateSnapshot;
      ownerPid: number | null;
      activeTurnId: string | null;
      order: number;
    }
  >();
  private readonly events = new Map<string, StoredSessionEvent[]>();
  private readonly ownerPid: number;
  private readonly isProcessAlive: (pid: number) => boolean;
  private nextOrder = 1;

  constructor(options: SessionStoreRuntimeOptions = {}) {
    this.ownerPid = options.ownerPid ?? process.pid;
    this.isProcessAlive = options.isProcessAlive ?? defaultIsProcessAlive;
  }

  createSession(input: CreateSessionInput): SessionRecord {
    const timestamp = nowIso();
    const record: SessionRecord = {
      id: input.id,
      title: input.title,
      cwd: input.cwd,
      providerId: input.providerId,
      model: input.model,
      promptCaching: input.promptCaching,
      contextWindowOverride: input.contextWindowOverride,
      status: "idle",
      messageCount: input.state.messages.length,
      lastSeq: 0,
      createdAt: timestamp,
      updatedAt: timestamp,
    };
    this.sessions.set(input.id, {
      record,
      state: structuredClone(input.state),
      ownerPid: null,
      activeTurnId: null,
      order: this.nextOrder++,
    });
    this.events.set(input.id, []);
    return { ...record };
  }

  getSession(id: string): PersistedSession | null {
    const entry = this.sessions.get(id);
    if (!entry) return null;
    return {
      record: { ...entry.record },
      state: structuredClone(entry.state),
    };
  }

  listSessions(options: { cwd?: string; limit?: number } = {}): SessionRecord[] {
    let entries = [...this.sessions.values()];
    if (options.cwd) {
      entries = entries.filter((e) => e.record.cwd === options.cwd);
    }
    entries.sort((a, b) => {
      const cmp = b.record.updatedAt.localeCompare(a.record.updatedAt);
      return cmp !== 0 ? cmp : b.order - a.order;
    });
    if (options.limit !== undefined && options.limit > 0) {
      entries = entries.slice(0, Math.floor(options.limit));
    }
    return entries.map((e) => ({ ...e.record }));
  }

  saveCheckpoint(id: string, patch: SessionCheckpointPatch): SessionRecord {
    return this.commitCheckpoint(id, patch).record;
  }

  beginRun(id: string, options: BeginRunOptions = {}): CommitResult {
    const entry = this.sessions.get(id);
    const list = this.events.get(id);
    if (!entry || !list) {
      throw new Error(`Session "${id}" not found.`);
    }

    if (entry.record.status === "running") {
      if (entry.ownerPid !== null && !this.isProcessAlive(entry.ownerPid)) {
        if (
          options.expectedLastSeq !== undefined &&
          entry.record.lastSeq !== options.expectedLastSeq
        ) {
          throw new Error(
            `Session "${id}" changed in another process (expected seq ${options.expectedLastSeq}, found ${entry.record.lastSeq}). Reload the session before continuing.`,
          );
        }
        const recoveryAt = nowIso();
        const recoverySeq = entry.record.lastSeq + 1;
        entry.record.lastSeq = recoverySeq;
        list.push({
          type: "turn_failed",
          turnId: entry.activeTurnId || "recovery",
          error:
            "Previous process exited mid-turn; recovered to last committed checkpoint.",
          aborted: true,
          rolledBack: true,
          seq: recoverySeq,
          sessionId: id,
          createdAt: recoveryAt,
        });
      } else {
        throw new Error(
          `Session "${id}" is already running${entry.ownerPid !== null ? ` in process ${entry.ownerPid}` : ""}. Cancel or wait for it to finish.`,
        );
      }
    } else if (
      options.expectedLastSeq !== undefined &&
      entry.record.lastSeq !== options.expectedLastSeq
    ) {
      throw new Error(
        `Session "${id}" changed in another process (expected seq ${options.expectedLastSeq}, found ${entry.record.lastSeq}). Reload the session before continuing.`,
      );
    }

    const timestamp = nowIso();
    let storedEvent: StoredSessionEvent | undefined;
    if (options.event) {
      const seq = entry.record.lastSeq + 1;
      entry.record.lastSeq = seq;
      const stored: StoredSessionEvent = {
        ...structuredClone(options.event),
        seq,
        sessionId: id,
        createdAt: timestamp,
      };
      list.push(stored);
      storedEvent = structuredClone(stored);
    }

    entry.record.status = "running";
    entry.ownerPid = this.ownerPid;
    entry.activeTurnId = options.turnId ?? null;
    entry.record.updatedAt = timestamp;
    entry.order = this.nextOrder++;

    return {
      record: { ...entry.record },
      ...(storedEvent ? { event: storedEvent } : {}),
    };
  }

  commitCheckpoint(
    id: string,
    patch: SessionCheckpointPatch,
    event?: CheckpointSessionEventPayload,
    options?: CommitCheckpointOptions,
  ): CommitResult {
    const entry = this.sessions.get(id);
    const list = this.events.get(id);
    if (!entry || !list) {
      throw new Error(`Session "${id}" not found.`);
    }
    if (options?.requireIdle && entry.record.status === "running") {
      throw new Error(
        `Session "${id}" is currently running${entry.ownerPid !== null ? ` in process ${entry.ownerPid}` : ""}. Wait for it to finish before modifying it.`,
      );
    }
    if (
      options?.expectedLastSeq !== undefined &&
      entry.record.lastSeq !== options.expectedLastSeq
    ) {
      throw new Error(
        `Session "${id}" changed in another process (expected seq ${options.expectedLastSeq}, found ${entry.record.lastSeq}). Reload the session before continuing.`,
      );
    }
    if (patch.title !== undefined) entry.record.title = patch.title;
    if (patch.providerId !== undefined) entry.record.providerId = patch.providerId;
    if (patch.model !== undefined) entry.record.model = patch.model;
    if (patch.promptCaching !== undefined) {
      entry.record.promptCaching = patch.promptCaching;
    }
    if (patch.contextWindowOverride !== undefined) {
      entry.record.contextWindowOverride = patch.contextWindowOverride;
    }
    if (patch.status !== undefined) {
      entry.record.status = patch.status;
      entry.ownerPid = null;
      entry.activeTurnId = null;
    }
    if (patch.state !== undefined) {
      entry.state = structuredClone(patch.state);
      entry.record.messageCount = entry.state.messages.length;
    }

    const updatedAt = nowIso();
    let storedEvent: StoredSessionEvent | undefined;
    if (event) {
      const seq = entry.record.lastSeq + 1;
      entry.record.lastSeq = seq;
      const stored: StoredSessionEvent = {
        ...structuredClone(event),
        seq,
        sessionId: id,
        createdAt: updatedAt,
      };
      list.push(stored);
      storedEvent = structuredClone(stored);
    }

    entry.record.updatedAt = updatedAt;
    entry.order = this.nextOrder++;

    return {
      record: { ...entry.record },
      ...(storedEvent ? { event: storedEvent } : {}),
    };
  }

  appendEvent(
    sessionId: string,
    payload: MidTurnSessionEventPayload,
  ): StoredSessionEvent {
    const entry = this.sessions.get(sessionId);
    const list = this.events.get(sessionId);
    if (!entry || !list) {
      throw new Error(`Session "${sessionId}" not found.`);
    }
    const createdAt = nowIso();
    const seq = entry.record.lastSeq + 1;
    entry.record.lastSeq = seq;
    entry.record.updatedAt = createdAt;
    entry.order = this.nextOrder++;

    const stored: StoredSessionEvent = {
      ...structuredClone(payload),
      seq,
      sessionId,
      createdAt,
    };
    list.push(stored);
    return structuredClone(stored);
  }

  getEvents(
    sessionId: string,
    options: { afterSeq?: number; limit?: number } = {},
  ): StoredSessionEvent[] {
    const afterSeq = options.afterSeq ?? 0;
    const list = this.events.get(sessionId) ?? [];
    let filtered = list.filter((e) => e.seq > afterSeq);
    if (options.limit !== undefined && options.limit > 0) {
      filtered = filtered.slice(0, Math.floor(options.limit));
    }
    return filtered.map((e) => structuredClone(e));
  }

  recoverInterruptedSessions(): number {
    let count = 0;
    for (const [id, entry] of this.sessions.entries()) {
      if (entry.record.status === "running") {
        if (entry.ownerPid !== null && this.isProcessAlive(entry.ownerPid)) {
          continue;
        }
        const turnId = entry.activeTurnId || "recovery";
        this.commitCheckpoint(
          id,
          { status: "idle" },
          {
            type: "turn_failed",
            turnId,
            error:
              "Previous process exited mid-turn; recovered to last committed checkpoint.",
            aborted: true,
            rolledBack: true,
          },
        );
        count++;
      }
    }
    return count;
  }

  deleteSession(id: string): boolean {
    const entry = this.sessions.get(id);
    if (!entry) return false;
    if (entry.record.status === "running") {
      if (entry.ownerPid === null || this.isProcessAlive(entry.ownerPid)) {
        throw new Error(
          `Cannot delete running session "${id}"${entry.ownerPid !== null ? ` (running in process ${entry.ownerPid})` : ""}. Cancel or wait for it to finish.`,
        );
      }
    }
    this.events.delete(id);
    return this.sessions.delete(id);
  }

  close(): void {
    // nothing to close
  }
}
