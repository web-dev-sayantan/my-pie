import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DatabaseSync, type SQLInputValue } from "node:sqlite";
import type { ContextTrackerState } from "./context.js";
import { readFollowUpQueue, type FollowUpEntry } from "./follow-ups.js";
import {
  MAX_CAPTURED_TOOL_OUTPUT_BYTES,
  MAX_CAPTURED_TOOL_OUTPUTS_PER_SESSION,
  type CapturedToolOutput,
} from "./tool-output.js";
import type {
  ContextSnapshot,
  Message,
  RunBudgetCause,
  StopReason,
  TokenUsage,
  ToolAttachmentSummary,
  ToolDenial,
  ToolOutput,
} from "./types.js";
import type { WorkspaceEffectEvent } from "./workspace-effects.js";

export type SessionStatus = "idle" | "running" | "error";
export class SessionRunConflictError extends Error {}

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

type SteeringEventPayload =
  | { type: "steering_accepted"; turnId: string; requestId: string; content: string }
  | { type: "steering_delivered"; turnId: string; requestId: string; iteration: number };

export interface SteeringDisposition {
  requestIds: string[];
  reason: "cancelled" | "failed" | "budget_exhausted" | "interrupted";
}

/**
 * Events written mid-turn via `appendEvent` (do not transition session status).
 */
export type MidTurnSessionEventPayload =
  | WorkspaceEffectEvent
  | SteeringEventPayload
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
      outputRef?: string;
      denial?: ToolDenial;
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
  /** A queued request is claimed in the same transaction as this event. */
  followUpId?: string;
};

/**
 * State/lifecycle events that MUST be paired atomically with `commitCheckpoint()`
 * so a crash can never split a checkpoint write from its corresponding event.
 */
type TurnTerminalSessionEventPayload = (
  | { type: "turn_completed"; turnId: string }
  | { type: "turn_incomplete"; turnId: string; cause: RunBudgetCause }
  | {
      type: "turn_failed";
      turnId: string;
      error: string;
      aborted: boolean;
      timedOut?: boolean;
      rolledBack: boolean;
    }
  ) & { discardedSteering?: SteeringDisposition };

export type CheckpointSessionEventPayload =
  | { type: "follow_up_queued"; requestId: string; content: string }
  | { type: "follow_up_removed"; requestId: string }
  | TurnTerminalSessionEventPayload
  | {
      type: "session_updated";
      action: SessionUpdateAction;
      detail: string;
    }
  | Extract<MidTurnSessionEventPayload, { type: "compaction" }>;

function isSteeringEvent(payload: PersistedSessionEventPayload): payload is SteeringEventPayload {
  return payload.type === "steering_accepted" || payload.type === "steering_delivered";
}

function isRunBoundEvent(
  payload: MidTurnSessionEventPayload,
): payload is SteeringEventPayload | WorkspaceEffectEvent {
  return isSteeringEvent(payload) || payload.type === "tool_effect_intent" || payload.type === "tool_effect_result";
}

function interruptedTurn(
  activeTurnId: string | null,
  events: Iterable<PersistedSessionEventPayload>,
): Extract<TurnTerminalSessionEventPayload, { type: "turn_failed" }> {
  const requestIds = new Set<string>();
  if (activeTurnId !== null) {
    for (const event of events) {
      if (!isSteeringEvent(event) || event.turnId !== activeTurnId) continue;
      if (event.type === "steering_accepted") requestIds.add(event.requestId);
      else requestIds.delete(event.requestId);
    }
  }
  return {
    type: "turn_failed",
    turnId: activeTurnId || "recovery",
    error: "Previous process exited mid-turn; recovered to last committed checkpoint.",
    aborted: true,
    rolledBack: true,
    ...(requestIds.size > 0
      ? { discardedSteering: { requestIds: [...requestIds], reason: "interrupted" } }
      : {}),
  };
}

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
  /** Require the active run to match this store's owner and the given turn identity. */
  expectedRun?: { turnId: string | null };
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
  getSessionRecord(id: string): SessionRecord | null;
  listSessions(options?: { cwd?: string; limit?: number }): SessionRecord[];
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
    capture?: CapturedToolOutput,
  ): StoredSessionEvent;
  getToolOutput(sessionId: string, ref: string): CapturedToolOutput | null;
  getEvents(
    sessionId: string,
    options?: { afterSeq?: number; limit?: number },
  ): StoredSessionEvent[];
  getFollowUps(sessionId: string): FollowUpEntry[];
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

function checkFollowUpClaim(queue: FollowUpEntry[], event: RunStartSessionEventPayload): void {
  const next = queue.find(({ status }) => status === "queued");
  if (next?.requestId !== event.followUpId || next?.content !== event.content) {
    throw new Error(`Follow-up "${event.followUpId}" is no longer next in the queue.`);
  }
}

function checkFollowUpUpdate(
  queue: FollowUpEntry[],
  event: Extract<CheckpointSessionEventPayload, { type: "follow_up_queued" | "follow_up_removed" }>,
): void {
  const entry = queue.find(({ requestId }) => requestId === event.requestId);
  if (event.type === "follow_up_queued" ? entry : entry?.status !== "queued") {
    throw new Error(`Follow-up "${event.requestId}" cannot be ${event.type === "follow_up_queued" ? "queued" : "removed"}.`);
  }
}

function requireFollowUpClaim(id: string, status: SessionStatus, options?: CommitCheckpointOptions): void {
  if (status === "running" && !options?.expectedRun) {
    throw new SessionRunConflictError(`Follow-up writes during a run require its active claim for session "${id}".`);
  }
}

function nowIso(): string {
  return new Date().toISOString();
}

function serializeCapture(
  payload: MidTurnSessionEventPayload,
  capture: CapturedToolOutput,
  ownerTurnId: string | null,
): string {
  if (payload.type !== "tool_end" ||
      payload.outputRef !== capture.ref ||
      payload.turnId !== ownerTurnId) {
    throw new Error("Captured output must match the active turn's tool result.");
  }
  const json = JSON.stringify(capture.output);
  if (Buffer.byteLength(json) > MAX_CAPTURED_TOOL_OUTPUT_BYTES) {
    throw new Error("Captured tool output exceeds the archive byte limit.");
  }
  return json;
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

      CREATE TABLE IF NOT EXISTS session_tool_outputs (
        session_id TEXT NOT NULL,
        seq INTEGER NOT NULL,
        ref TEXT NOT NULL,
        output_json TEXT NOT NULL,
        truncated INTEGER NOT NULL,
        PRIMARY KEY (session_id, seq),
        UNIQUE (session_id, ref),
        FOREIGN KEY (session_id, seq) REFERENCES session_events(session_id, seq) ON DELETE CASCADE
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

  getSessionRecord(id: string): SessionRecord | null {
    const row = this.db.prepare(`
      SELECT id, title, cwd, provider_id, model, prompt_caching,
        context_window_override, status, message_count, last_seq, created_at, updated_at
      FROM sessions WHERE id = ?
    `).get(id) as SessionRow | undefined;
    return row ? rowToRecord(row) : null;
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
            throw new SessionRunConflictError(
              `Session "${id}" changed in another process (expected seq ${options.expectedLastSeq}, found ${currentSeq}). Reload the session before continuing.`,
            );
          }
          // Owner process died after our startup — recover the stale run inline before claiming.
          currentSeq += 1;
          const recoveryAt = nowIso();
          const recoveryPayload = this.interruptedTurn(id, existing.active_turn_id);
          this.db
            .prepare(
              `
              INSERT INTO session_events (session_id, seq, type, created_at, payload_json)
              VALUES (?, ?, 'turn_failed', ?, ?)
              `,
            )
            .run(id, currentSeq, recoveryAt, JSON.stringify(recoveryPayload));
        } else {
          throw new SessionRunConflictError(
            `Session "${id}" is already running${ownerPid !== null ? ` in process ${ownerPid}` : ""}. Cancel or wait for it to finish.`,
          );
        }
      } else if (
        options.expectedLastSeq !== undefined &&
        currentSeq !== options.expectedLastSeq
      ) {
        throw new SessionRunConflictError(
          `Session "${id}" changed in another process (expected seq ${options.expectedLastSeq}, found ${currentSeq}). Reload the session before continuing.`,
        );
      }

      const timestamp = nowIso();
      let storedEvent: StoredSessionEvent | undefined;
      if (options.event) {
        if (options.event.followUpId !== undefined) checkFollowUpClaim(this.getFollowUps(id), options.event);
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
            context_window_override, status, owner_pid, active_turn_id, message_count, last_seq,
            created_at, updated_at
          FROM sessions
          WHERE id = ?
          `,
        )
        .get(id) as (SessionRow & { owner_pid: number | null }) | undefined;

      if (!existing) {
        throw new Error(`Session "${id}" not found.`);
      }

      if (options?.expectedRun && (
        existing.status !== "running" || existing.owner_pid !== this.ownerPid ||
        existing.active_turn_id !== options.expectedRun.turnId
      )) {
        throw new SessionRunConflictError(`The expected run is no longer owned for session "${id}".`);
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

      if (event?.type === "follow_up_queued" || event?.type === "follow_up_removed") {
        requireFollowUpClaim(id, existing.status, options);
        checkFollowUpUpdate(this.getFollowUps(id), event);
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
    capture?: CapturedToolOutput,
  ): StoredSessionEvent {
    return this.inTransaction(() => {
      const row = this.db
        .prepare("SELECT last_seq, owner_pid, active_turn_id FROM sessions WHERE id = ?")
        .get(sessionId) as {
          last_seq: number;
          owner_pid: number | null;
          active_turn_id: string | null;
        } | undefined;

      if (!row) {
        throw new Error(`Session "${sessionId}" not found.`);
      }
      if (isRunBoundEvent(payload) && (
        row.owner_pid !== this.ownerPid || row.active_turn_id !== payload.turnId
      )) {
        throw new Error(`Turn "${payload.turnId}" is not active in this session.`);
      }

      const nextSeq = Number(row.last_seq) + 1;
      const createdAt = nowIso();
      const captureJson = capture
        ? serializeCapture(payload, capture, row.owner_pid === this.ownerPid ? row.active_turn_id : null)
        : undefined;

      this.db
        .prepare(
          `
          INSERT INTO session_events (session_id, seq, type, created_at, payload_json)
          VALUES (?, ?, ?, ?, ?)
          `,
        )
        .run(sessionId, nextSeq, payload.type, createdAt, JSON.stringify(payload));

      if (capture && captureJson !== undefined) {
        this.db.prepare(
          `
          INSERT INTO session_tool_outputs (session_id, seq, ref, output_json, truncated)
          VALUES (?, ?, ?, ?, ?)
          `,
        ).run(sessionId, nextSeq, capture.ref, captureJson, capture.truncated ? 1 : 0);
        this.db.prepare(
          `
          DELETE FROM session_tool_outputs
          WHERE session_id = ? AND seq <= (
            SELECT seq FROM session_tool_outputs WHERE session_id = ?
            ORDER BY seq DESC LIMIT 1 OFFSET ?
          )
          `,
        ).run(sessionId, sessionId, MAX_CAPTURED_TOOL_OUTPUTS_PER_SESSION);
      }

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

  getToolOutput(sessionId: string, ref: string): CapturedToolOutput | null {
    const row = this.db.prepare(
      "SELECT output_json, truncated FROM session_tool_outputs WHERE session_id = ? AND ref = ?",
    ).get(sessionId, ref) as { output_json: string; truncated: number } | undefined;
    return row
      ? { ref, output: JSON.parse(row.output_json) as ToolOutput, truncated: row.truncated === 1 }
      : null;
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

  getFollowUps(sessionId: string): FollowUpEntry[] {
    const events = this.db.prepare(
      `SELECT payload_json FROM session_events
       WHERE session_id = ? AND (type IN ('follow_up_queued', 'follow_up_removed')
         OR (type = 'user_message' AND json_type(payload_json, '$.followUpId') = 'text'))
       ORDER BY seq`,
    ).all(sessionId) as { payload_json: string }[];
    return readFollowUpQueue(events.map(({ payload_json }) => JSON.parse(payload_json)));
  }

  private interruptedTurn(id: string, activeTurnId: string | null) {
    const events = activeTurnId === null ? [] : this.db.prepare(
      `SELECT payload_json FROM session_events
       WHERE session_id = ? AND type IN ('steering_accepted', 'steering_delivered')
       AND json_extract(payload_json, '$.turnId') = ?
       ORDER BY seq`,
    ).all(id, activeTurnId) as { payload_json: string }[];
    return interruptedTurn(activeTurnId, events.map(
      (event) => JSON.parse(event.payload_json) as PersistedSessionEventPayload,
    ));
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
        const payload = this.interruptedTurn(row.id, row.active_turn_id);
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
  private readonly toolOutputs = new Map<string, Map<string, CapturedToolOutput>>();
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

  getSessionRecord(id: string): SessionRecord | null {
    const entry = this.sessions.get(id);
    return entry ? { ...entry.record } : null;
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

  beginRun(id: string, options: BeginRunOptions = {}): CommitResult {
    const entry = this.sessions.get(id);
    const list = this.events.get(id);
    if (!entry || !list) {
      throw new Error(`Session "${id}" not found.`);
    }

    let lastSeq = entry.record.lastSeq;
    let recoveryEvent: StoredSessionEvent | undefined;
    if (entry.record.status === "running") {
      if (entry.ownerPid !== null && !this.isProcessAlive(entry.ownerPid)) {
        if (
          options.expectedLastSeq !== undefined &&
          lastSeq !== options.expectedLastSeq
        ) {
          throw new SessionRunConflictError(
            `Session "${id}" changed in another process (expected seq ${options.expectedLastSeq}, found ${lastSeq}). Reload the session before continuing.`,
          );
        }
        recoveryEvent = {
          ...interruptedTurn(entry.activeTurnId, list),
          seq: ++lastSeq,
          sessionId: id,
          createdAt: nowIso(),
        };
      } else {
        throw new SessionRunConflictError(
          `Session "${id}" is already running${entry.ownerPid !== null ? ` in process ${entry.ownerPid}` : ""}. Cancel or wait for it to finish.`,
        );
      }
    } else if (
      options.expectedLastSeq !== undefined &&
      entry.record.lastSeq !== options.expectedLastSeq
    ) {
      throw new SessionRunConflictError(
        `Session "${id}" changed in another process (expected seq ${options.expectedLastSeq}, found ${entry.record.lastSeq}). Reload the session before continuing.`,
      );
    }

    const timestamp = nowIso();
    const turnId = options.turnId ?? null;
    if (options.event?.followUpId !== undefined) checkFollowUpClaim(this.getFollowUps(id), options.event);
    const openingEvent: StoredSessionEvent | undefined = options.event
      ? {
          ...structuredClone(options.event),
          seq: ++lastSeq,
          sessionId: id,
          createdAt: timestamp,
        }
      : undefined;
    const storedEvent = openingEvent ? structuredClone(openingEvent) : undefined;

    // Publish the claim and its events only after preparing fallible input data.
    if (recoveryEvent) list.push(recoveryEvent);
    if (openingEvent) list.push(openingEvent);
    entry.record.status = "running";
    entry.record.lastSeq = lastSeq;
    entry.ownerPid = this.ownerPid;
    entry.activeTurnId = turnId;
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
    if (options?.expectedRun && (
      entry.record.status !== "running" || entry.ownerPid !== this.ownerPid ||
      entry.activeTurnId !== options.expectedRun.turnId
    )) {
      throw new SessionRunConflictError(`The expected run is no longer owned for session "${id}".`);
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
    if (event?.type === "follow_up_queued" || event?.type === "follow_up_removed") {
      requireFollowUpClaim(id, entry.record.status, options);
      checkFollowUpUpdate(this.getFollowUps(id), event);
    }
    const next = { ...entry, record: { ...entry.record } };
    if (patch.title !== undefined) next.record.title = patch.title;
    if (patch.providerId !== undefined) next.record.providerId = patch.providerId;
    if (patch.model !== undefined) next.record.model = patch.model;
    if (patch.promptCaching !== undefined) {
      next.record.promptCaching = patch.promptCaching;
    }
    if (patch.contextWindowOverride !== undefined) {
      next.record.contextWindowOverride = patch.contextWindowOverride;
    }
    if (patch.status !== undefined) {
      next.record.status = patch.status;
      next.ownerPid = null;
      next.activeTurnId = null;
    }
    if (patch.state !== undefined) {
      next.state = structuredClone(patch.state);
      next.record.messageCount = next.state.messages.length;
    }

    const updatedAt = nowIso();
    const checkpointEvent: StoredSessionEvent | undefined = event
      ? {
          ...structuredClone(event),
          seq: ++next.record.lastSeq,
          sessionId: id,
          createdAt: updatedAt,
        }
      : undefined;
    const storedEvent = checkpointEvent ? structuredClone(checkpointEvent) : undefined;

    next.record.updatedAt = updatedAt;
    next.order = this.nextOrder++;
    if (checkpointEvent) list.push(checkpointEvent);
    this.sessions.set(id, next);

    return {
      record: { ...next.record },
      ...(storedEvent ? { event: storedEvent } : {}),
    };
  }

  appendEvent(
    sessionId: string,
    payload: MidTurnSessionEventPayload,
    capture?: CapturedToolOutput,
  ): StoredSessionEvent {
    const entry = this.sessions.get(sessionId);
    const list = this.events.get(sessionId);
    if (!entry || !list) {
      throw new Error(`Session "${sessionId}" not found.`);
    }
    if (isRunBoundEvent(payload) && (
      entry.ownerPid !== this.ownerPid || entry.activeTurnId !== payload.turnId
    )) {
      throw new Error(`Turn "${payload.turnId}" is not active in this session.`);
    }
    const createdAt = nowIso();
    const seq = entry.record.lastSeq + 1;
    const stored: StoredSessionEvent = {
      ...structuredClone(payload),
      seq,
      sessionId,
      createdAt,
    };
    const result = structuredClone(stored);
    if (capture) {
      const json = serializeCapture(payload, capture, entry.ownerPid === this.ownerPid ? entry.activeTurnId : null);
      const retained = this.toolOutputs.get(sessionId) ?? new Map<string, CapturedToolOutput>();
      if (retained.has(capture.ref)) throw new Error("Captured output reference already exists.");
      retained.set(capture.ref, { ...capture, output: JSON.parse(json) as ToolOutput });
      if (retained.size > MAX_CAPTURED_TOOL_OUTPUTS_PER_SESSION) {
        retained.delete(retained.keys().next().value!);
      }
      this.toolOutputs.set(sessionId, retained);
    }
    entry.record.lastSeq = seq;
    entry.record.updatedAt = createdAt;
    entry.order = this.nextOrder++;
    list.push(stored);
    return result;
  }

  getToolOutput(sessionId: string, ref: string): CapturedToolOutput | null {
    const capture = this.toolOutputs.get(sessionId)?.get(ref);
    return capture ? structuredClone(capture) : null;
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

  getFollowUps(sessionId: string): FollowUpEntry[] {
    return readFollowUpQueue(this.events.get(sessionId) ?? []);
  }

  recoverInterruptedSessions(): number {
    let count = 0;
    for (const [id, entry] of this.sessions.entries()) {
      if (entry.record.status === "running") {
        if (entry.ownerPid !== null && this.isProcessAlive(entry.ownerPid)) {
          continue;
        }
        this.commitCheckpoint(
          id,
          { status: "idle" },
          interruptedTurn(entry.activeTurnId, this.events.get(id) ?? []),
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
    this.toolOutputs.delete(id);
    return this.sessions.delete(id);
  }

  close(): void {
    // nothing to close
  }
}
