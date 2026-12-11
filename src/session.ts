import crypto from "node:crypto";
import path from "node:path";
import {
  ContextTracker,
  DEFAULT_COMPACT_THRESHOLD,
  cloneCompactedHistory,
  compactMessages,
  resolveContextWindow,
  type CompactionResult,
  type ContextBreakdown,
} from "./context.js";
import { runAgentLoop } from "./loop.js";
import {
  assertAllowedSelection,
  isModelAllowed,
  resolveCatalogContextWindow,
  type ModelCatalog,
} from "./model-catalog.js";
import { createProviderById } from "./providers/registry.js";
import { SessionRunConflictError } from "./store.js";
import type {
  CheckpointSessionEventPayload,
  MidTurnSessionEventPayload,
  PersistedSession,
  SessionCheckpointPatch,
  SessionEvent,
  SessionRecord,
  SessionStateSnapshot,
  SessionStatus,
  SessionStore,
  SteeringDisposition,
  StoredSessionEvent,
} from "./store.js";
import { createDefaultToolRegistry } from "./tool-registry.js";
import type { CapturedToolOutput } from "./tool-output.js";
import { loadProjectInstructions } from "./project-instructions.js";
import { acquireWorkspaceLease } from "./workspace-lease.js";
import type { FollowUpEntry } from "./follow-ups.js";
import type { LLMProvider, Message, RunBudgetCause, ToolDefinition, ToolPolicy } from "./types.js";
import {
  summarizeWorkspaceEffects,
  type WorkspaceEffect,
  type WorkspaceEffectEvent,
} from "./workspace-effects.js";

export const DEFAULT_BASE_SYSTEM_PROMPT = [
  "You are a concise, helpful coding assistant running inside a minimal first-principles agent harness.",
  "Use your 5 core tools (read_file, write_file, edit_file, grep, bash) rather than guessing.",
  "read_file supports both text files (with optional offset/limit line ranges) and images (PNG, JPEG, GIF, WebP); use bash for directory listings, git, tests, builds, CLI utilities & anything else.",
].join(" ");

export const DEFAULT_SESSION_TITLE = "New session";

export type SessionEventListener = (event: SessionEvent) => void;

export interface SteeringInput {
  expectedTurnId: string;
  requestId: string;
  content: string;
}

export class TurnSteeringConflictError extends Error {}

interface ActiveTurnSteering {
  turnId: string;
  accepting: boolean;
  requests: Map<string, { content: string; delivered: boolean }>;
}

interface SessionRun {
  turnId: string | null;
  controller: AbortController;
  settled: Promise<void>;
  settle: () => void;
  interrupt: () => void;
}

function createSessionRun(turnId: string | null, interrupt: () => void): SessionRun {
  let settle!: () => void;
  const settled = new Promise<void>((resolve) => { settle = resolve; });
  return { turnId, controller: new AbortController(), settled, settle, interrupt };
}

function pendingSteeringRequests(steering: ActiveTurnSteering) {
  return [...steering.requests].filter(([, request]) => !request.delivered);
}

function discardSteering(
  steering: ActiveTurnSteering,
  reason: SteeringDisposition["reason"],
): { discardedSteering?: SteeringDisposition } {
  const requestIds = pendingSteeringRequests(steering).map(([requestId]) => requestId);
  return requestIds.length > 0 ? { discardedSteering: { requestIds, reason } } : {};
}

export type TurnOutcome = TurnDisposition & { workspaceEffects?: WorkspaceEffect[] };

type TurnDisposition =
  | { status: "completed"; ok: true; turnId: string }
  | {
      status: "incomplete";
      ok: false;
      turnId: string;
      cause: RunBudgetCause;
      aborted: false;
      timedOut: false;
    }
  | {
      status: "cancelled" | "failed";
      ok: false;
      turnId: string;
      error: string;
      aborted: boolean;
      timedOut: boolean;
    };

export interface ToolsetBundle {
  tools: ToolDefinition<any>[];
  deferredHint: string;
}

export interface AgentSessionRuntimeConfig {
  store: SessionStore;
  provider: LLMProvider;
  toolset: ToolsetBundle;
  toolPolicy?: ToolPolicy;
  baseSystemPrompt: string;
  turnTimeoutMs?: number;
  compactThreshold?: number;
  modelCatalog?: ModelCatalog;
}

function generateId(prefix: string): string {
  return `${prefix}_${crypto.randomBytes(6).toString("hex")}`;
}

function deriveTitleFromPrompt(content: string): string {
  const firstLine = content.trim().split(/\r?\n/)[0] ?? "";
  const collapsed = firstLine.replace(/\s+/g, " ").trim();
  if (!collapsed) return DEFAULT_SESSION_TITLE;
  return collapsed.length > 60 ? `${collapsed.slice(0, 57)}...` : collapsed;
}

function isAbortError(err: unknown): boolean {
  return (
    err instanceof Error &&
    (err.name === "AbortError" || err.name === "APIUserAbortError")
  );
}

function isTimeoutError(err: unknown): boolean {
  return err instanceof Error && err.name === "TimeoutError";
}

const UNAVAILABLE_PROVIDER_ERROR = Symbol("unavailableProviderError");

type PossiblyUnavailableProvider = LLMProvider & {
  [UNAVAILABLE_PROVIDER_ERROR]?: Error;
};

/**
 * Fallback adapter used when resuming a persisted session whose saved provider
 * cannot be instantiated right now (e.g. API key removed from `.env`).
 * Allows reading history and switching via `setProvider()` while surfacing the
 * original credential error if any operation tries to invoke the provider.
 */
function createUnavailableProvider(
  providerId: string,
  cause: unknown,
): PossiblyUnavailableProvider {
  const error = cause instanceof Error ? cause : new Error(String(cause));
  return {
    id: providerId,
    [UNAVAILABLE_PROVIDER_ERROR]: error,
    async *streamTurn() {
      throw error;
    },
    async listModels() {
      throw error;
    },
  };
}

/**
 * Headless runtime for a single persistent conversation thread.
 *
 * `AgentSession` owns:
 *   - Per-thread identity (`id`, `cwd`) and model/provider configuration
 *   - Conversation `messages` + `ContextTracker` state
 *   - Single-flight turn execution with atomic rollback on error/cancel/timeout
 *   - Durable persistence via `SessionStore` (checkpoint + monotonic event log)
 *   - Multi-consumer pub/sub fan-out with race-free `afterSeq` replay
 *
 * Notice what this file does NOT know:
 *   - No readline, terminal, chalk, HTTP, or UI code
 *   - CLI, web, and desktop clients are all just subscribers + command callers
 */
export class AgentSession {
  readonly id: string;
  readonly cwd: string;
  readonly createdAt: string;

  private readonly store: SessionStore;
  private readonly tools: ToolDefinition<any>[];
  private readonly toolPolicy?: ToolPolicy;
  private readonly projectInstructions: ReturnType<typeof loadProjectInstructions>;
  private readonly systemPrompt: string;
  private readonly turnTimeoutMs?: number;
  private readonly compactThreshold: number;
  private readonly modelCatalog?: ModelCatalog;
  private readonly subscribers = new Map<
    symbol,
    { listener: SessionEventListener; lastDeliveredSeq: number }
  >();
  private readonly pendingEvents: SessionEvent[] = [];
  private isDispatching = false;

  private provider: LLMProvider;
  private model: string;
  private title: string;
  private promptCaching: boolean;
  private contextWindowOverride: number | null;
  private status: SessionStatus;
  private lastSeq: number;
  private updatedAt: string;

  private readonly messages: Message[];
  private readonly contextTracker: ContextTracker;
  private activeRun: SessionRun | null = null;
  // A failed rollback can settle the local task while SQLite still owns its claim.
  private ownedRun: SessionRun | null = null;
  private activeSteering: ActiveTurnSteering | null = null;
  private followUpDrain: Promise<void> | null = null;
  private closing = false;

  constructor(
    persisted: PersistedSession,
    config: AgentSessionRuntimeConfig,
  ) {
    this.id = persisted.record.id;
    this.cwd = persisted.record.cwd;
    this.createdAt = persisted.record.createdAt;
    this.store = config.store;
    this.provider = config.provider;
    this.model = persisted.record.model;
    this.title = persisted.record.title;
    this.promptCaching = persisted.record.promptCaching;
    this.contextWindowOverride = persisted.record.contextWindowOverride;
    this.status = persisted.record.status;
    this.lastSeq = persisted.record.lastSeq;
    this.updatedAt = persisted.record.updatedAt;
    this.tools = config.toolset.tools;
    this.toolPolicy = config.toolPolicy ? { ...config.toolPolicy } : undefined;
    this.projectInstructions = loadProjectInstructions(this.cwd);
    this.systemPrompt = [config.baseSystemPrompt, config.toolset.deferredHint, this.projectInstructions.prompt]
      .filter(Boolean)
      .join("\n\n");
    this.turnTimeoutMs = config.turnTimeoutMs;
    this.compactThreshold = config.compactThreshold ?? DEFAULT_COMPACT_THRESHOLD;
    this.modelCatalog = config.modelCatalog;

    this.messages = cloneCompactedHistory(persisted.state.messages);
    const limit = resolveContextWindow(
      this.provider.id,
      this.model,
      this.contextWindowOverride ??
        resolveCatalogContextWindow(this.modelCatalog, this.provider.id, this.model),
    );
    this.contextTracker = new ContextTracker(limit);
    this.contextTracker.restoreState(persisted.state.contextTracker);
  }

  get exposedToolCount(): number {
    return this.tools.length;
  }

  get contextLimit(): number {
    return this.contextTracker.limit;
  }

  get compactionThreshold(): number {
    return this.compactThreshold;
  }

  get isRunning(): boolean {
    return this.status === "running";
  }

  /**
   * Whether *this* in-memory `AgentSession` instance currently owns an
   * in-flight turn or compaction (as opposed to having loaded a snapshot whose
   * `status` was `"running"` in another process).
   */
  get hasActiveRun(): boolean {
    return this.activeRun !== null;
  }

  /** Includes claims whose worker settled before its terminal checkpoint could be written. */
  get hasOwnedRun(): boolean {
    return this.ownedRun !== null;
  }

  get activeTurnId(): string | null {
    return this.activeSteering?.turnId ?? null;
  }

  steer({ expectedTurnId, requestId, content }: SteeringInput) {
    this.assertNotClosing();
    const steering = this.activeSteering;
    const signal = this.activeRun?.controller.signal;
    if (!steering?.accepting || steering.turnId !== expectedTurnId || !signal || signal.aborted) {
      throw new TurnSteeringConflictError(`Turn "${expectedTurnId}" is not accepting steering.`);
    }
    if (!requestId.trim() || requestId.length > 128) {
      throw new Error("Steering request ID must contain between 1 and 128 characters.");
    }
    const text = content.trim();
    if (!text) throw new Error("Steering content cannot be empty.");
    const existing = steering.requests.get(requestId);
    if (existing) {
      if (existing.content !== text) {
        throw new TurnSteeringConflictError(`Steering request "${requestId}" was already used for different content.`);
      }
      return { turnId: steering.turnId, requestId, duplicate: true };
    }

    signal.throwIfAborted();
    const stored = this.store.appendEvent(this.id, {
      type: "steering_accepted",
      turnId: steering.turnId,
      requestId,
      content: text,
    });
    steering.requests.set(requestId, { content: text, delivered: false });
    this.publishStoredEvent(stored);
    return { turnId: steering.turnId, requestId, duplicate: false };
  }

  /**
   * Returns whether this session's current `(provider, model)` pair is permitted
   * by the active `ModelCatalog` (always `true` when no catalog is configured).
   */
  isCurrentModelAllowed(): boolean {
    if (!this.modelCatalog) return true;
    return isModelAllowed(this.modelCatalog, this.provider.id, this.model);
  }

  /**
   * If this session was resumed while its saved provider could not be initialized
   * (e.g. missing API key), returns the reason; otherwise `null`.
   */
  get providerUnavailableReason(): string | null {
    const err = (this.provider as PossiblyUnavailableProvider)[
      UNAVAILABLE_PROVIDER_ERROR
    ];
    return err ? err.message : null;
  }

  getRecord(): SessionRecord {
    return {
      id: this.id,
      title: this.title,
      cwd: this.cwd,
      providerId: this.provider.id,
      model: this.model,
      promptCaching: this.promptCaching,
      contextWindowOverride: this.contextWindowOverride,
      status: this.status,
      messageCount: this.messages.length,
      lastSeq: this.lastSeq,
      createdAt: this.createdAt,
      updatedAt: this.updatedAt,
    };
  }

  getMessages(): Message[] {
    return structuredClone(this.messages);
  }

  getProjectInstructions() {
    return {
      root: this.projectInstructions.root,
      sources: structuredClone(this.projectInstructions.sources),
    };
  }

  getContextBreakdown(): ContextBreakdown {
    return this.contextTracker.breakdown({
      system: this.systemPrompt,
      tools: this.tools,
      messages: this.messages,
    });
  }

  getEvents(options?: { afterSeq?: number; limit?: number }): StoredSessionEvent[] {
    this.assertNotClosing();
    return this.store.getEvents(this.id, options);
  }

  getToolOutput(ref: string): CapturedToolOutput | null {
    this.assertNotClosing();
    return this.store.getToolOutput(this.id, ref);
  }

  getWorkspaceEffects(turnId: string): WorkspaceEffect[] {
    const effectEvents = this.getEvents().filter((event) =>
      event.type === "tool_effect_intent" || event.type === "tool_effect_result",
    );
    return summarizeWorkspaceEffects(effectEvents, turnId);
  }

  getFollowUps(): FollowUpEntry[] {
    this.assertNotClosing();
    return this.store.getFollowUps(this.id);
  }

  enqueueFollowUp({ requestId, content }: { requestId: string; content: string }): FollowUpEntry {
    this.assertNotClosing();
    const id = requestId.trim();
    const prompt = content.trim();
    if (!id || !prompt) throw new Error("A follow-up requires a request ID and content.");
    const existing = this.getFollowUps().find((entry) => entry.requestId === id);
    if (existing) {
      if (existing.content !== prompt) throw new Error(`Follow-up "${id}" already has different content.`);
      return existing;
    }
    const { record, event } = this.store.commitCheckpoint(
      this.id,
      {},
      { type: "follow_up_queued", requestId: id, content: prompt },
      this.followUpWriteOptions(),
    );
    this.syncRecordMeta(record);
    if (event) this.emitEvent(event);
    this.kickFollowUpDrain();
    return { requestId: id, content: prompt, status: "queued" };
  }

  removeFollowUp(requestId: string): void {
    this.assertNotClosing();
    const { record, event } = this.store.commitCheckpoint(
      this.id,
      {},
      { type: "follow_up_removed", requestId: requestId.trim() },
      this.followUpWriteOptions(),
    );
    this.syncRecordMeta(record);
    if (event) this.emitEvent(event);
  }

  resumeFollowUps(): Promise<void> {
    this.assertNotClosing();
    return this.startFollowUpDrain() ?? Promise.resolve();
  }

  private followUpWriteOptions() {
    return {
      expectedLastSeq: this.lastSeq,
      ...(this.activeRun ? { expectedRun: { turnId: this.activeRun.turnId } } : { requireIdle: true }),
    };
  }

  private kickFollowUpDrain(): void {
    // A failed claim leaves the queue intact. Explicit resume can retry it.
    void this.startFollowUpDrain()?.catch(() => {});
  }

  private startFollowUpDrain(): Promise<void> | null {
    if (this.followUpDrain || this.isRunning || this.closing) return this.followUpDrain;
    this.followUpDrain = (async () => {
      await Promise.resolve();
      try {
        while (!this.closing && !this.isRunning) {
          const next = this.getFollowUps().find(({ status }) => status === "queued");
          if (!next) return;
          await this.runTurn(next.content, next.requestId);
        }
      } finally {
        this.followUpDrain = null;
      }
    })();
    return this.followUpDrain;
  }

  /**
   * Attach a live listener to this session's event stream.
   *
   * When `afterSeq` is provided, every persisted event with `seq > afterSeq`
   * is synchronously replayed to `listener` before live subscription begins.
   * Because `SessionStore` is synchronous, there is zero race window where
   * events can be missed or duplicated between replay and live delivery.
   */
  subscribe(
    listener: SessionEventListener,
    options?: { afterSeq?: number },
  ): () => void {
    this.assertNotClosing();
    let lastDeliveredSeq = this.lastSeq;
    if (options?.afterSeq !== undefined) {
      let cursor =
        Number.isFinite(options.afterSeq) && options.afterSeq >= 0
          ? Math.floor(options.afterSeq)
          : 0;
      while (true) {
        const backlog = this.store.getEvents(this.id, { afterSeq: cursor });
        if (backlog.length === 0) break;
        for (const event of backlog) {
          cursor = event.seq;
          this.deliver(listener, event);
        }
      }
      lastDeliveredSeq = Math.min(cursor, this.lastSeq);
    }

    const token = Symbol("subscription");
    this.subscribers.set(token, { listener, lastDeliveredSeq });
    return () => {
      this.subscribers.delete(token);
    };
  }

  /** Abort the currently running turn or compaction, if any. */
  cancel(): boolean {
    if (!this.activeRun) return false;
    this.activeRun.controller.abort(new Error("Cancelled by user"));
    return true;
  }

  /** Wait for any active turn or compaction to finish committing or rolling back. */
  async waitForIdle(): Promise<void> {
    while (this.activeRun) {
      await this.activeRun.settled;
    }
  }

  /** Prevent new runs from starting and cancel any active run during shutdown. */
  beginClose(): void {
    this.closing = true;
    this.cancel();
  }

  /** Fence a cancelled run whose task or rollback has failed to settle cleanly. */
  interruptClosingRun(): boolean {
    if (!this.closing || !this.ownedRun) return false;
    this.ownedRun.interrupt();
    return true;
  }

  async listModels(options?: { signal?: AbortSignal }): Promise<string[] | null> {
    if (!this.provider.listModels) return null;
    return this.provider.listModels(options);
  }

  setTitle(nextTitle: string): SessionRecord {
    this.assertNotClosing();
    this.assertIdle();
    const cleaned = nextTitle.trim();
    if (!cleaned) {
      throw new Error("Session title cannot be empty.");
    }
    const { record, event } = this.store.commitCheckpoint(
      this.id,
      { title: cleaned },
      {
        type: "session_updated",
        action: "title_changed",
        detail: `Renamed session → "${cleaned}"`,
      },
      { requireIdle: true, expectedLastSeq: this.lastSeq },
    );
    this.title = cleaned;
    this.syncRecordMeta(record);
    if (event) this.emitEvent(event);
    return this.getRecord();
  }

  setPromptCaching(enabled: boolean): SessionRecord {
    this.assertNotClosing();
    this.assertIdle();
    const { record, event } = this.store.commitCheckpoint(
      this.id,
      { promptCaching: enabled },
      {
        type: "session_updated",
        action: "cache_changed",
        detail: `Prompt caching: ${enabled ? "on" : "off"}`,
      },
      { requireIdle: true, expectedLastSeq: this.lastSeq },
    );
    this.promptCaching = enabled;
    this.syncRecordMeta(record);
    if (event) this.emitEvent(event);
    return this.getRecord();
  }

  setContextWindow(limitTokens: number): SessionRecord {
    this.assertNotClosing();
    this.assertIdle();
    if (!Number.isFinite(limitTokens) || limitTokens < 1024) {
      throw new Error("Context window must be a number >= 1024.");
    }
    const normalized = Math.floor(limitTokens);
    const prevOverride = this.contextWindowOverride;
    const prevLimit = this.contextTracker.limit;
    const prevTracker = this.contextTracker.snapshotState();
    try {
      this.contextWindowOverride = normalized;
      this.contextTracker.setLimit(normalized);
      const { record, event } = this.store.commitCheckpoint(
        this.id,
        {
          contextWindowOverride: this.contextWindowOverride,
          state: this.snapshotState(),
        },
        {
          type: "session_updated",
          action: "context_window_changed",
          detail: `Context window set to ${normalized} tokens`,
        },
        { requireIdle: true, expectedLastSeq: this.lastSeq },
      );
      this.syncRecordMeta(record);
      if (event) this.emitEvent(event);
      return this.getRecord();
    } catch (err) {
      this.contextWindowOverride = prevOverride;
      this.contextTracker.setLimit(prevLimit);
      this.contextTracker.restoreState(prevTracker);
      throw err;
    }
  }

  setModel(nextModel: string): SessionRecord {
    this.assertNotClosing();
    this.assertIdle();
    const cleaned = nextModel.trim();
    if (!cleaned) {
      throw new Error("Model name cannot be empty.");
    }
    if (this.modelCatalog) {
      assertAllowedSelection(this.modelCatalog, this.provider.id, cleaned);
    }
    const prevModel = this.model;
    const prevLimit = this.contextTracker.limit;
    const prevTracker = this.contextTracker.snapshotState();
    try {
      this.model = cleaned;
      this.contextTracker.setLimit(
        resolveContextWindow(
          this.provider.id,
          this.model,
          this.contextWindowOverride ??
            resolveCatalogContextWindow(this.modelCatalog, this.provider.id, this.model),
        ),
      );
      this.contextTracker.invalidateExact();
      const { record, event } = this.store.commitCheckpoint(
        this.id,
        {
          model: this.model,
          state: this.snapshotState(),
        },
        {
          type: "session_updated",
          action: "model_changed",
          detail: `Switched model → ${this.provider.id}:${this.model}`,
        },
        { requireIdle: true, expectedLastSeq: this.lastSeq },
      );
      this.syncRecordMeta(record);
      if (event) this.emitEvent(event);
      return this.getRecord();
    } catch (err) {
      this.model = prevModel;
      this.contextTracker.setLimit(prevLimit);
      this.contextTracker.restoreState(prevTracker);
      throw err;
    }
  }

  setProvider(nextProvider: LLMProvider, nextModel: string): SessionRecord {
    this.assertNotClosing();
    this.assertIdle();
    const cleaned = nextModel.trim();
    if (!cleaned) {
      throw new Error("Model name cannot be empty.");
    }
    if (this.modelCatalog) {
      assertAllowedSelection(this.modelCatalog, nextProvider.id, cleaned);
    }
    const prevProvider = this.provider;
    const prevModel = this.model;
    const prevLimit = this.contextTracker.limit;
    const prevTracker = this.contextTracker.snapshotState();
    try {
      this.provider = nextProvider;
      this.model = cleaned;
      this.contextTracker.setLimit(
        resolveContextWindow(
          this.provider.id,
          this.model,
          this.contextWindowOverride ??
            resolveCatalogContextWindow(this.modelCatalog, this.provider.id, this.model),
        ),
      );
      this.contextTracker.invalidateExact();
      const { record, event } = this.store.commitCheckpoint(
        this.id,
        {
          providerId: this.provider.id,
          model: this.model,
          state: this.snapshotState(),
        },
        {
          type: "session_updated",
          action: "provider_changed",
          detail: `Switched → ${this.provider.id}:${this.model} (kept ${this.messages.length} history messages)`,
        },
        { requireIdle: true, expectedLastSeq: this.lastSeq },
      );
      this.syncRecordMeta(record);
      if (event) this.emitEvent(event);
      return this.getRecord();
    } catch (err) {
      this.provider = prevProvider;
      this.model = prevModel;
      this.contextTracker.setLimit(prevLimit);
      this.contextTracker.restoreState(prevTracker);
      throw err;
    }
  }

  clear(): SessionRecord {
    this.assertNotClosing();
    this.assertIdle();
    const prevMessages = structuredClone(this.messages);
    const prevTracker = this.contextTracker.snapshotState();
    try {
      this.messages.length = 0;
      this.contextTracker.resetSession();
      const { record, event } = this.store.commitCheckpoint(
        this.id,
        { state: this.snapshotState() },
        {
          type: "session_updated",
          action: "cleared",
          detail: "Conversation cleared.",
        },
        { requireIdle: true, expectedLastSeq: this.lastSeq },
      );
      this.syncRecordMeta(record);
      if (event) this.emitEvent(event);
      return this.getRecord();
    } catch (err) {
      this.messages.splice(0, this.messages.length, ...prevMessages);
      this.contextTracker.restoreState(prevTracker);
      throw err;
    }
  }

  restoreLastCompaction(): { restored: boolean; messageCount: number } {
    this.assertNotClosing();
    this.assertIdle();
    const prevMessages = structuredClone(this.messages);
    const prevTracker = this.contextTracker.snapshotState();
    try {
      const restored = this.contextTracker.restoreLastCompaction();
      if (!restored) {
        return { restored: false, messageCount: this.messages.length };
      }
      this.messages.splice(0, this.messages.length, ...restored);
      const { record, event } = this.store.commitCheckpoint(
        this.id,
        { state: this.snapshotState() },
        {
          type: "session_updated",
          action: "restored",
          detail: `Restored pre-compaction history (${this.messages.length} messages).`,
        },
        { requireIdle: true, expectedLastSeq: this.lastSeq },
      );
      this.syncRecordMeta(record);
      if (event) this.emitEvent(event);
      return { restored: true, messageCount: this.messages.length };
    } catch (err) {
      this.messages.splice(0, this.messages.length, ...prevMessages);
      this.contextTracker.restoreState(prevTracker);
      throw err;
    }
  }

  compact(options: {
    forceSummarize?: boolean;
    focus?: string;
    keepRecentToolMessages?: number;
  } = {}): Promise<CompactionResult> {
    return new Promise((resolve, reject) => {
      void this.runCompaction(options, reject).then(resolve, reject);
    });
  }

  private async runCompaction(
    options: { forceSummarize?: boolean; focus?: string; keepRecentToolMessages?: number },
    interrupt: (error: Error) => void,
  ): Promise<CompactionResult> {
    this.assertNotClosing();
    if (this.hasOwnedRun) this.assertIdle();
    if (this.modelCatalog) {
      assertAllowedSelection(this.modelCatalog, this.provider.id, this.model);
    }

    const preMessages = structuredClone(this.messages);
    const preTrackerState = this.contextTracker.snapshotState();
    const rollback = () => {
      this.messages.splice(0, this.messages.length, ...preMessages);
      this.contextTracker.restoreState(preTrackerState);
    };
    const run = createSessionRun(null, () => {
      this.finishRun(run, { status: "idle" });
      rollback();
      interrupt(new DOMException("Compaction cancelled during session shutdown.", "AbortError"));
    });
    const signal = run.controller.signal;

    try {
      const { record: startRecord } = this.store.beginRun(this.id, {
        turnId: null,
        expectedLastSeq: this.lastSeq,
      });
      this.activateRun(run);
      this.syncRecordMeta(startRecord);

      const result = await compactMessages({
        provider: this.provider,
        model: this.model,
        system: this.systemPrompt,
        tools: this.tools,
        messages: this.messages,
        limitTokens: this.contextTracker.limit,
        keepRecentToolMessages: options.keepRecentToolMessages ?? 0,
        forceSummarize: options.forceSummarize,
        focus: options.focus,
        signal,
      });

      signal.throwIfAborted();

      if (result.changed) {
        this.contextTracker.recordCompaction(this.messages, result);
        this.messages.splice(0, this.messages.length, ...result.messages);
        const compactionEvent = this.finishRun(run, {
          status: "idle",
          state: this.snapshotState(),
        }, {
          type: "compaction",
          stage: result.stage,
          beforeTokens: result.beforeTokens,
          afterTokens: result.afterTokens,
          clearedToolResults: result.clearedToolResults,
          summarizedMessages: result.summarizedMessages,
        });
        if (compactionEvent) this.emitEvent(compactionEvent);
      } else {
        this.finishRun(run, { status: "idle" });
      }

      return result;
    } catch (err) {
      if (this.ownedRun === run) {
        rollback();
        this.finishRun(run, { status: "idle" });
      }
      throw err;
    } finally {
      this.clearActiveRun(run);
    }
  }

  /**
   * Run one full agent turn on this session.
   *
   * - Single-flight per session: throws if a turn is already active (in-process or across processes).
   * - Atomic rollback: if the turn errors, times out, or is cancelled, both
   *   `messages` and `ContextTracker` state roll back to the pre-turn checkpoint.
   * - Durable event log: every committed event is persisted with a monotonic
   *   `seq`; `text_delta` streams ephemerally (`seq: null`) to live subscribers.
   */
  async sendMessage(content: string): Promise<TurnOutcome> {
    return this.runTurn(content);
  }

  private runTurn(content: string, followUpId?: string): Promise<TurnOutcome> {
    return new Promise((resolve, reject) => {
      void this.executeTurn(content, followUpId, resolve).then(resolve, reject);
    });
  }

  private async executeTurn(
    content: string,
    followUpId: string | undefined,
    interrupt: (outcome: TurnOutcome) => void,
  ): Promise<TurnOutcome> {
    this.assertNotClosing();
    // Foreign ownership may have expired since this snapshot was loaded.
    // Let beginRun check it and recover the old claim in the same transaction.
    if (this.hasOwnedRun) this.assertIdle();
    const userText = content.trim();
    if (!userText) {
      throw new Error("Message content cannot be empty.");
    }
    if (this.modelCatalog) {
      assertAllowedSelection(this.modelCatalog, this.provider.id, this.model);
    }

    const turnId = generateId("turn");
    const steering: ActiveTurnSteering = { turnId, accepting: true, requests: new Map() };
    const preTurnMessages = structuredClone(this.messages);
    const preTurnTrackerState = this.contextTracker.snapshotState();
    const preTurnTitle = this.title;
    let autoDerivedTitle: string | null = null;
    const workspaceEffectEvents: WorkspaceEffectEvent[] = [];
    const summarizeEffects = () => workspaceEffectEvents.length > 0
      ? { workspaceEffects: summarizeWorkspaceEffects(workspaceEffectEvents, turnId) }
      : {};

    const rollback = () => {
      this.messages.splice(0, this.messages.length, ...preTurnMessages);
      this.contextTracker.restoreState(preTurnTrackerState);
      if (autoDerivedTitle !== null && this.title === autoDerivedTitle) {
        this.title = preTurnTitle;
      }
    };

    let interrupted: TurnOutcome | undefined;
    const run = createSessionRun(turnId, () => {
      const error = "Turn cancelled during session shutdown.";
      const terminalEvent = this.finishRun(run, { status: "idle" }, {
        type: "turn_failed", turnId, error, aborted: true, rolledBack: true,
        ...discardSteering(steering, "cancelled"),
      });
      rollback();
      interrupted = { status: "cancelled", ok: false, turnId, error, aborted: true, timedOut: false, ...summarizeEffects() };
      if (terminalEvent) this.emitEvent(terminalEvent);
      interrupt(interrupted);
    });
    const controller = run.controller;
    let workspaceLease: ReturnType<typeof acquireWorkspaceLease> | undefined;
    const publishTerminal = (event: StoredSessionEvent | undefined) => {
      try {
        workspaceLease?.release();
      } finally {
        if (event) this.emitEvent(event);
      }
    };

    try {
      if (this.toolPolicy?.mode !== "read-only" && this.tools.some((tool) => !("access" in tool) || tool.access !== "read")) {
        workspaceLease = acquireWorkspaceLease(this.cwd);
      }
      // Atomically claim `status = 'running'` + `owner_pid` + `active_turn_id`
      // and append `user_message` WITHOUT overwriting `state_json` or tentative
      // auto-derived title so crash recovery cleanly restores pre-turn state.
      const { record: startRecord, event: userMsgEvent } = this.store.beginRun(
        this.id,
        {
          turnId,
          expectedLastSeq: this.lastSeq,
          event: {
            type: "user_message",
            turnId,
            content: userText,
            ...(followUpId !== undefined ? { followUpId } : {}),
          },
        },
      );
      this.activateRun(run);

      this.activeSteering = steering;
      if (this.title === DEFAULT_SESSION_TITLE) {
        autoDerivedTitle = deriveTitleFromPrompt(userText);
        this.title = autoDerivedTitle;
      }
      this.messages.push({ role: "user", content: userText });

      this.syncRecordMeta(startRecord);
      if (userMsgEvent) this.emitEvent(userMsgEvent);

      if (controller.signal.aborted) {
        throw (
          controller.signal.reason ??
          new DOMException("Turn cancelled by user", "AbortError")
        );
      }

      let budgetCause: RunBudgetCause | undefined;
      for await (const event of runAgentLoop({
        provider: this.provider,
        model: this.model,
        system: this.systemPrompt,
        messages: this.messages,
        tools: this.tools,
        toolPolicy: this.toolPolicy,
        steering: {
          deliverPending: (iteration) => {
            // New submissions made by a delivery subscriber wait for the next batch.
            for (const [requestId, request] of pendingSteeringRequests(steering)) {
              controller.signal.throwIfAborted();
              const stored = this.store.appendEvent(this.id, {
                type: "steering_delivered", turnId, requestId, iteration,
              });
              request.delivered = true;
              this.messages.push({ role: "user", content: request.content });
              this.publishStoredEvent(stored);
            }
          },
          continueAfterResponse: () => {
            const pending = pendingSteeringRequests(steering).length > 0;
            // Close input synchronously before returning a normal stop to the session.
            if (!pending) steering.accepting = false;
            return pending;
          },
        },
        getToolOutput: (ref) => this.getToolOutput(ref),
        recordWorkspaceEffect: (effect) => {
          // A tool that returns after shutdown cannot write against a released claim.
          if (interrupted) return;
          const payload = { ...effect, turnId };
          const observed = structuredClone(payload);
          this.persistAndEmit(payload);
          workspaceEffectEvents.push(observed);
        },
        promptCaching: this.promptCaching,
        signal: controller.signal,
        turnTimeoutMs: this.turnTimeoutMs,
        contextTracker: this.contextTracker,
        autoCompact: { thresholdRatio: this.compactThreshold },
        cwd: workspaceLease?.cwd ?? this.cwd,
        sessionId: this.id,
      })) {
        if (controller.signal.aborted) {
          throw (
            controller.signal.reason ??
            new DOMException("Turn cancelled by user", "AbortError")
          );
        }

        if (event.type === "text_delta") {
          this.emitEphemeral({
            type: "text_delta",
            turnId,
            text: event.text,
            seq: null,
            sessionId: this.id,
            createdAt: new Date().toISOString(),
          });
          continue;
        }

        if (event.type === "turn_end") {
          if (event.stopReason === "max_tokens") budgetCause = "max_tokens";
          const lastMsg = this.messages.at(-1);
          if (lastMsg?.role === "assistant") {
            const { providerMeta: _providerMeta, ...publicMessage } = lastMsg;
            this.persistAndEmit({
              type: "assistant_message",
              turnId,
              message: structuredClone(publicMessage),
            });
            if (controller.signal.aborted) {
              throw (
                controller.signal.reason ??
                new DOMException("Turn cancelled by user", "AbortError")
              );
            }
          }
          this.persistAndEmit({
            type: "turn_end",
            turnId,
            stopReason: event.stopReason,
            usage: event.usage,
            ...(event.context ? { context: event.context } : {}),
          });
          continue;
        }

        if (event.type === "max_iterations") budgetCause = "max_iterations";
        if (event.type === "tool_end") {
          const { capture, ...payload } = event;
          this.persistAndEmit({
            ...payload,
            turnId,
            ...(capture ? { outputRef: capture.ref } : {}),
          }, capture);
          continue;
        }
        this.persistAndEmit({
          ...event,
          turnId,
        });
      }

      steering.accepting = false;
      // Honour any late cancellation (e.g. triggered during `turn_end` delivery)
      // before committing the turn checkpoint.
      if (controller.signal.aborted) {
        throw (
          controller.signal.reason ??
          new DOMException("Turn cancelled by user", "AbortError")
        );
      }

      const terminalEvent = this.finishRun(run, {
        status: "idle",
        title: this.title,
        state: this.snapshotState(),
      }, budgetCause
        ? {
            type: "turn_incomplete",
            turnId,
            cause: budgetCause,
            ...discardSteering(steering, "budget_exhausted"),
          }
        : { type: "turn_completed", turnId });
      publishTerminal(terminalEvent);
      return budgetCause
        ? { status: "incomplete", ok: false, turnId, cause: budgetCause, aborted: false, timedOut: false, ...summarizeEffects() }
        : { status: "completed", ok: true, turnId, ...summarizeEffects() };
    } catch (err) {
      if (interrupted) return interrupted;
      if (this.ownedRun !== run) throw err;

      steering.accepting = false;
      rollback();

      const aborted = controller.signal.aborted || isAbortError(err);
      const timedOut = !aborted && isTimeoutError(err);
      const errorMessage = aborted
        ? "Turn cancelled by user."
        : timedOut
          ? err instanceof Error
            ? err.message
            : "Model turn timed out."
          : err instanceof Error
            ? err.message
            : String(err);

      // The original checkpoint remains unchanged throughout the run.
      const failedEvent = this.finishRun(run, { status: "idle" }, {
        type: "turn_failed",
        turnId,
        error: errorMessage,
        aborted,
        ...(timedOut ? { timedOut: true } : {}),
        rolledBack: true,
        ...discardSteering(steering, aborted ? "cancelled" : "failed"),
      });
      publishTerminal(failedEvent);

      return {
        status: aborted ? "cancelled" : "failed",
        ok: false,
        turnId,
        error: errorMessage,
        aborted,
        timedOut,
        ...summarizeEffects(),
      };
    } finally {
      try {
        // Forced shutdown can settle the public outcome before a tool unwinds.
        workspaceLease?.release();
      } finally {
        this.clearActiveRun(run);
      }
    }
  }

  private activateRun(run: SessionRun): void {
    this.activeRun = run;
    this.ownedRun = run;
    this.status = "running";
  }

  private finishRun(
    run: SessionRun,
    patch: SessionCheckpointPatch,
    payload?: CheckpointSessionEventPayload,
  ): StoredSessionEvent | undefined {
    let event: StoredSessionEvent | undefined;
    try {
      const committed = this.store.commitCheckpoint(this.id, patch, payload, {
        expectedRun: { turnId: run.turnId },
      });
      this.syncRecordMeta(committed.record);
      event = committed.event;
    } catch (error) {
      // Another owner already recovered this claim. Retire the closing instance
      // without touching the replacement's checkpoint or publishing a duplicate.
      if (!this.closing || !(error instanceof SessionRunConflictError)) throw error;
    }
    this.ownedRun = null;
    this.status = "idle";
    this.clearActiveRun(run);
    this.kickFollowUpDrain();
    return event;
  }

  private clearActiveRun(run: SessionRun): void {
    if (this.activeRun === run) {
      this.activeSteering = null;
      this.activeRun = null;
      run.settle();
    }
  }

  private assertNotClosing(): void {
    if (this.closing) {
      throw new Error(`Session "${this.id}" is closing.`);
    }
  }

  private assertIdle(): void {
    if (this.status === "running") {
      if (this.hasOwnedRun && !this.hasActiveRun) {
        throw new SessionRunConflictError(`Session "${this.id}" still owns a run whose terminal checkpoint failed.`);
      }
      if (!this.hasActiveRun) {
        throw new SessionRunConflictError(
          `Session "${this.id}" is already running a turn in another process. Run /resume ${this.id} to refresh once it finishes.`,
        );
      }
      throw new SessionRunConflictError(
        `Session "${this.id}" is already running a turn. Cancel or wait for it to finish.`,
      );
    }
  }

  private snapshotState(): SessionStateSnapshot {
    return {
      messages: structuredClone(this.messages),
      contextTracker: this.contextTracker.snapshotState(),
    };
  }

  private syncRecordMeta(record: SessionRecord): void {
    this.lastSeq = record.lastSeq;
    this.updatedAt = record.updatedAt;
  }

  private persistAndEmit(
    payload: MidTurnSessionEventPayload,
    capture?: CapturedToolOutput,
  ): StoredSessionEvent {
    const stored = this.store.appendEvent(this.id, payload, capture);
    this.publishStoredEvent(stored);
    return stored;
  }

  private publishStoredEvent(stored: StoredSessionEvent): void {
    this.lastSeq = stored.seq;
    this.updatedAt = stored.createdAt;
    this.emitEvent(stored);
  }

  private emitEvent(event: SessionEvent): void {
    this.pendingEvents.push(event);
    if (this.isDispatching) return;

    this.isDispatching = true;
    try {
      while (this.pendingEvents.length > 0) {
        const next = this.pendingEvents.shift()!;
        const snapshot = [...this.subscribers.keys()];
        for (const token of snapshot) {
          const entry = this.subscribers.get(token);
          if (!entry) {
            continue;
          }
          if (next.seq !== null) {
            if (next.seq <= entry.lastDeliveredSeq) {
              continue;
            }
            entry.lastDeliveredSeq = next.seq;
          }
          this.deliver(entry.listener, next);
        }
      }
    } finally {
      this.pendingEvents.length = 0;
      this.isDispatching = false;
    }
  }

  private emitEphemeral(event: SessionEvent): void {
    this.emitEvent(event);
  }

  private deliver(listener: SessionEventListener, event: SessionEvent): void {
    try {
      listener(event);
    } catch {
      // Isolate buggy UI/SSE subscribers so one bad listener never breaks the loop.
    }
  }
}

export interface SessionManagerOptions {
  store: SessionStore;
  /** Resolve an `LLMProvider` instance when hydrating a persisted session. */
  resolveProvider?: (providerId: string) => LLMProvider;
  /** Build the toolset for a session's working directory. */
  createTools?: (cwd: string) => ToolsetBundle;
  toolPolicy?: ToolPolicy;
  baseSystemPrompt?: string;
  defaultTurnTimeoutMs?: number;
  defaultCompactThreshold?: number;
  defaultContextWindowOverride?: number;
  modelCatalog?: ModelCatalog;
  env?: NodeJS.ProcessEnv;
}

export interface CreateSessionOptions {
  provider?: LLMProvider;
  providerId?: string;
  model: string;
  cwd?: string;
  title?: string;
  promptCaching?: boolean;
  contextWindowOverride?: number | null;
}

function defaultToolsetFactory(): ToolsetBundle {
  const registry = createDefaultToolRegistry();
  return {
    tools: registry.toLoopTools(),
    deferredHint: registry.deferredSummary(),
  };
}

/**
 * Multi-thread coordinator sitting above `AgentSession` and `SessionStore`.
 *
 * Manages:
 *   - Crash recovery on startup (`recoverInterruptedSessions`)
 *   - Live in-memory session cache (so multiple clients attaching to the same
 *     session ID share the exact same live `AgentSession` instance)
 *   - Parallel thread creation, lookup (full ID or unique prefix), listing,
 *     deletion, and clean shutdown
 */
export class SessionManager {
  readonly store: SessionStore;
  readonly recoveredInterruptedCount: number;

  private readonly resolveProviderFn: (providerId: string) => LLMProvider;
  private readonly createToolsFn: (cwd: string) => ToolsetBundle;
  private readonly toolPolicy?: ToolPolicy;
  private readonly baseSystemPrompt: string;
  private readonly defaultTurnTimeoutMs?: number;
  private readonly defaultCompactThreshold: number;
  private readonly defaultContextWindowOverride?: number;
  private readonly modelCatalog?: ModelCatalog;
  private readonly liveSessions = new Map<string, AgentSession>();
  private closing = false;
  private forcedClose = false;
  private closePromise: Promise<void> | null = null;

  constructor(options: SessionManagerOptions) {
    this.store = options.store;
    const env = options.env ?? process.env;
    this.resolveProviderFn =
      options.resolveProvider ??
      ((providerId) => createProviderById(providerId, env).provider);
    this.createToolsFn = options.createTools ?? defaultToolsetFactory;
    this.toolPolicy = options.toolPolicy ? { ...options.toolPolicy } : undefined;
    this.baseSystemPrompt =
      options.baseSystemPrompt ?? DEFAULT_BASE_SYSTEM_PROMPT;
    this.defaultTurnTimeoutMs = options.defaultTurnTimeoutMs;
    this.defaultCompactThreshold =
      options.defaultCompactThreshold ?? DEFAULT_COMPACT_THRESHOLD;
    this.defaultContextWindowOverride = options.defaultContextWindowOverride;
    this.modelCatalog = options.modelCatalog;

    this.recoveredInterruptedCount = this.store.recoverInterruptedSessions();
  }

  createSession(options: CreateSessionOptions): AgentSession {
    this.assertNotClosing();
    const provider =
      options.provider ??
      (options.providerId
        ? this.resolveProviderFn(options.providerId)
        : undefined);
    if (!provider) {
      throw new Error(
        "createSession requires either `provider` or `providerId`.",
      );
    }

    const cleanedModel = options.model.trim();
    if (!cleanedModel) {
      throw new Error("Model name cannot be empty.");
    }
    if (this.modelCatalog) {
      assertAllowedSelection(this.modelCatalog, provider.id, cleanedModel);
    }

    const id = generateId("ses");
    const cwd = path.resolve(options.cwd ?? process.cwd());
    const contextWindowOverride =
      options.contextWindowOverride !== undefined
        ? options.contextWindowOverride
        : (this.defaultContextWindowOverride ?? null);
    const initialTracker = new ContextTracker(
      resolveContextWindow(
        provider.id,
        cleanedModel,
        contextWindowOverride ??
          resolveCatalogContextWindow(this.modelCatalog, provider.id, cleanedModel),
      ),
    );
    const initialState: SessionStateSnapshot = {
      messages: [],
      contextTracker: initialTracker.snapshotState(),
    };

    const record = this.store.createSession({
      id,
      title: options.title?.trim() || DEFAULT_SESSION_TITLE,
      cwd,
      providerId: provider.id,
      model: cleanedModel,
      promptCaching: options.promptCaching ?? true,
      contextWindowOverride,
      state: initialState,
    });

    const session = this.instantiateSession({ record, state: initialState }, provider);
    this.liveSessions.set(id, session);
    return session;
  }

  /**
   * Resolve a full session ID or unique prefix (e.g. `ses_a1b2` or `a1b2`).
   * Throws if a prefix matches multiple sessions ambiguously.
   */
  resolveSessionId(idOrPrefix: string): string | null {
    this.assertNotClosing();
    const query = idOrPrefix.trim();
    if (!query) return null;

    if (this.liveSessions.has(query) || this.store.getSessionRecord(query)) {
      return query;
    }

    const all = this.store.listSessions();
    const matches = all.filter(
      (s) =>
        s.id.startsWith(query) ||
        (s.id.startsWith("ses_") && s.id.slice(4).startsWith(query)),
    );

    if (matches.length === 1) {
      return matches[0]!.id;
    }
    if (matches.length > 1) {
      const preview = matches
        .slice(0, 5)
        .map((m) => m.id)
        .join(", ");
      throw new Error(
        `Session prefix "${query}" is ambiguous (${matches.length} matches: ${preview}). Provide more characters.`,
      );
    }
    return null;
  }

  /**
   * Load an existing session by exact ID or unique prefix.
   * Returns the cached live `AgentSession` if already loaded in memory,
   * unless `options.reload` is true (which refreshes an idle session from the store).
   */
  getSession(
    idOrPrefix: string,
    options?: { reload?: boolean },
  ): AgentSession | null {
    this.assertNotClosing();
    const resolvedId = this.resolveSessionId(idOrPrefix);
    if (!resolvedId) return null;

    const cached = this.liveSessions.get(resolvedId);
    if (cached) {
      if (!options?.reload) return cached;
      if (cached.hasOwnedRun) {
        throw new Error(
          `Cannot reload running session "${resolvedId}". Its current run still holds the store claim.`,
        );
      }
    }

    const persisted = this.store.getSession(resolvedId);
    if (!persisted) {
      if (cached) {
        cached.beginClose();
        this.liveSessions.delete(resolvedId);
      }
      return null;
    }

    let provider: LLMProvider;
    try {
      provider = this.resolveProviderFn(persisted.record.providerId);
    } catch (err) {
      provider = createUnavailableProvider(persisted.record.providerId, err);
    }

    const session = this.instantiateSession(persisted, provider);
    this.liveSessions.set(resolvedId, session);
    if (cached && cached !== session) {
      cached.beginClose();
    }
    return session;
  }

  listSessions(options?: { cwd?: string; limit?: number }): SessionRecord[] {
    this.assertNotClosing();
    return this.store.listSessions(options);
  }

  deleteSession(idOrPrefix: string): boolean {
    this.assertNotClosing();
    const resolvedId = this.resolveSessionId(idOrPrefix);
    if (!resolvedId) return false;

    const cached = this.liveSessions.get(resolvedId);
    if (cached?.hasOwnedRun) {
      throw new Error(
        `Cannot delete running session "${resolvedId}". Its current run still holds the store claim.`,
      );
    }

    const deleted = this.store.deleteSession(resolvedId);
    if (cached) {
      cached.beginClose();
      this.liveSessions.delete(resolvedId);
    }
    return deleted;
  }

  /** Whether shutdown had to fence a persistent claim outside its normal settlement. */
  get didForceClose(): boolean {
    return this.forcedClose;
  }

  close(options: { timeoutMs?: number } = {}): Promise<void> {
    if (this.closePromise) {
      return this.closePromise;
    }

    this.closing = true;
    const timeoutMs = options.timeoutMs ?? 5_000;
    const sessions = [...this.liveSessions.values()];

    const closePromise = (async () => {
      // Yield one microtask so `this.closePromise` is assigned before
      // synchronous `beginClose()` abort listeners can re-enter `close()`.
      await Promise.resolve();
      const waitAll = Promise.all(sessions.map((session) => session.waitForIdle()));
      if (timeoutMs > 0) {
        let timer: ReturnType<typeof setTimeout> | undefined;
        try {
          await Promise.race([
            waitAll,
            new Promise<void>((resolve) => { timer = setTimeout(resolve, timeoutMs); }),
          ]);
        } finally {
          clearTimeout(timer);
        }
      } else {
        await waitAll;
      }

      const failures: unknown[] = [];
      for (const session of sessions) {
        try {
          if (session.interruptClosingRun()) this.forcedClose = true;
        } catch (error) {
          failures.push(error);
        }
      }
      if (failures.length === 1) throw failures[0];
      if (failures.length > 1) throw new AggregateError(failures, "Could not finalize interrupted sessions.");
      this.store.close();
      this.liveSessions.clear();
    })();
    this.closePromise = closePromise;
    void closePromise.catch(() => {
      // A failed checkpoint must leave the handle open and make shutdown retryable.
      if (this.closePromise === closePromise) this.closePromise = null;
    });

    for (const session of sessions) {
      session.beginClose();
    }

    return closePromise;
  }

  private assertNotClosing(): void {
    if (this.closing) {
      throw new Error("SessionManager is closing or closed.");
    }
  }

  private instantiateSession(
    persisted: PersistedSession,
    provider: LLMProvider,
  ): AgentSession {
    return new AgentSession(persisted, {
      store: this.store,
      provider,
      toolset: this.createToolsFn(persisted.record.cwd),
      toolPolicy: this.toolPolicy,
      baseSystemPrompt: this.baseSystemPrompt,
      turnTimeoutMs: this.defaultTurnTimeoutMs,
      compactThreshold: this.defaultCompactThreshold,
      modelCatalog: this.modelCatalog,
    });
  }
}
