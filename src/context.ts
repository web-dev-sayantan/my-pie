import { toToolJsonSchema } from "./tools.js";
import { TOOL_OUTPUT_PATH_PREFIX } from "./tool-output.js";
import {
  extractToolAttachments,
  formatByteSize,
  formatToolOutputText,
  hasImageBlocks,
  type ContextSnapshot,
  type LLMProvider,
  type Message,
  type TokenUsage,
  type ToolCall,
  type ToolDefinition,
  type ToolOutput,
} from "./types.js";

export const DEFAULT_COMPACT_THRESHOLD = 0.8;
export const DEFAULT_COMPACT_TARGET = 0.55;
export const DEFAULT_KEEP_TAIL_RATIO = 0.2;
/**
 * Vision token heuristic per image block.
 * Vision encoders do NOT tokenize raw base64 characters (~1,600 tokens is a
 * conservative high-res estimate across Claude/OpenAI/Gemini; estimating via
 * `base64.length / 4` would falsely trigger emergency compaction on 1 image).
 */
export const IMAGE_TOKEN_ESTIMATE = 1_600;

const CLEARED_PREFIX = "[cleared";

/** Rehydrate old masked observations without their obsolete retry advice. */
export function cloneCompactedHistory(messages: Message[]): Message[] {
  const copy = structuredClone(messages);
  for (const message of copy) {
    if (message.role !== "tool_results") continue;
    for (const result of message.results) {
      if (typeof result.output === "string" && result.output.startsWith(CLEARED_PREFIX)) {
        result.output = result.output.replace(
          /; re-run tool if exact output is needed\]$/,
          "; original capture unavailable]",
        );
      }
    }
  }
  return copy;
}

export interface CompactionStats {
  count: number;
  tokensSaved: number;
  clearedToolResults: number;
  summarizedMessages: number;
}

export interface ContextTrackerState {
  lastExactTotalTokens: number | null;
  messagesLengthAtExact: number;
  lastPreCompactSnapshot: Message[] | null;
  stats: CompactionStats;
}

export type ParseCompactArgsResult =
  | { ok: true; forceSummarize: boolean; focus?: string }
  | { ok: false; error: string };

/**
 * Parse arguments passed to `/compact [--summarize] [focus]`.
 * Rejects unknown `--flags` explicitly instead of misinterpreting them as focus text.
 */
export function parseCompactArgs(rawArg: string): ParseCompactArgsResult {
  const arg = rawArg.trim();
  if (!arg) {
    return { ok: true, forceSummarize: false };
  }

  if (arg.startsWith("--")) {
    const spaceIdx = arg.search(/\s/);
    const flag = spaceIdx === -1 ? arg : arg.slice(0, spaceIdx);
    const rest = spaceIdx === -1 ? "" : arg.slice(spaceIdx).trim();
    if (flag !== "--summarize") {
      return {
        ok: false,
        error: `Unknown flag "${flag}". Usage: /compact [--summarize] [focus]`,
      };
    }
    return {
      ok: true,
      forceSummarize: true,
      ...(rest ? { focus: rest } : {}),
    };
  }

  return { ok: true, forceSummarize: true, focus: arg };
}

export interface ContextBreakdown {
  systemTokens: number;
  toolTokens: number;
  messageTokens: number;
  totalTokens: number;
  limitTokens: number;
  percent: number;
  source: "exact+delta" | "estimated";
  compactions: CompactionStats;
  canRestore: boolean;
}

export interface AutoCompactConfig {
  /** Trigger auto-compaction when context utilization >= thresholdRatio (default 0.80). */
  thresholdRatio?: number;
  /** After Stage 1 masking, stop if utilization <= targetRatio; otherwise escalate to Stage 2 (default 0.55). */
  targetRatio?: number;
  /** Number of most recent `tool_results` messages to keep un-masked during auto-compaction (default 2). */
  keepRecentToolMessages?: number;
  /** Minimum character length before a tool output is replaced with a 1-line stub (default 120). */
  minCharsToClear?: number;
}

export interface CompactionResult {
  changed: boolean;
  stage: "mask_tools" | "llm_summary";
  messages: Message[];
  beforeTokens: number;
  afterTokens: number;
  clearedToolResults: number;
  summarizedMessages: number;
  /** Present when LLM summarization was requested/attempted but no safe turn split existed. */
  skippedSummaryReason?: string;
}

/**
 * Fast, provider-agnostic token estimator (~4 chars/token).
 * Used for pre-flight deltas between turns and for offline tests; live turns
 * anchor to exact provider `usage.promptTokens`.
 */
export function estimateTextTokens(text: string): number {
  if (!text) return 0;
  return Math.ceil(text.length / 4);
}

export function estimateToolOutputTokens(output: ToolOutput): number {
  if (typeof output === "string") {
    return estimateTextTokens(output);
  }
  let tokens = 0;
  for (const block of output) {
    if (block.type === "text") {
      tokens += estimateTextTokens(block.text);
    } else if (block.type === "image") {
      tokens += IMAGE_TOKEN_ESTIMATE;
    }
  }
  return tokens;
}

export function estimateMessageTokens(msg: Message): number {
  if (msg.role === "user") {
    return 4 + estimateTextTokens(msg.content);
  }
  if (msg.role === "assistant") {
    let tokens = 4 + estimateTextTokens(msg.text);
    for (const call of msg.toolCalls) {
      tokens +=
        8 +
        estimateTextTokens(call.name) +
        estimateTextTokens(JSON.stringify(call.input ?? {}));
    }
    return tokens;
  }
  let tokens = 4;
  for (const result of msg.results) {
    tokens +=
      6 +
      estimateTextTokens(result.name) +
      estimateToolOutputTokens(result.output);
  }
  return tokens;
}

export function estimateToolsTokens(tools: ToolDefinition<any>[]): number {
  if (tools.length === 0) return 0;
  let total = 0;
  for (const tool of tools) {
    total +=
      12 +
      estimateTextTokens(tool.name) +
      estimateTextTokens(tool.description) +
      estimateTextTokens(JSON.stringify(toToolJsonSchema(tool)));
  }
  return total;
}

/**
 * Resolve the model's context window size (in tokens).
 * Local providers default conservatively to 32k so compaction kicks in before
 * Apple Silicon KV caches overflow; override anytime via CONTEXT_WINDOW or /context.
 */
export function resolveContextWindow(
  providerId: string,
  model: string,
  explicitOverride?: number,
): number {
  if (explicitOverride && explicitOverride > 0) {
    return explicitOverride;
  }

  const m = model.toLowerCase();
  if (m.includes("claude")) return 200_000;
  if (m.includes("gpt-4.1") || m.includes("gemini-2") || m.includes("gemini-3")) {
    return 1_000_000;
  }
  if (
    m.includes("gpt-4o") ||
    m.includes("gpt-5") ||
    m.includes("o3") ||
    m.includes("o4") ||
    m.includes("deepseek")
  ) {
    return 128_000;
  }
  if (providerId === "omlx" || providerId === "ollama") {
    return 32_768;
  }
  return 128_000;
}

/**
 * Tracks live context occupancy by anchoring to exact provider `usage` after
 * every turn and adding estimated token deltas for newly appended messages.
 */
export class ContextTracker {
  private limitTokens: number;
  private lastExactTotalTokens: number | null = null;
  private messagesLengthAtExact = 0;
  private lastPreCompactSnapshot: Message[] | null = null;
  private stats: CompactionStats = {
    count: 0,
    tokensSaved: 0,
    clearedToolResults: 0,
    summarizedMessages: 0,
  };

  constructor(limitTokens: number) {
    this.limitTokens = limitTokens;
  }

  get limit(): number {
    return this.limitTokens;
  }

  setLimit(limitTokens: number): void {
    this.limitTokens = limitTokens;
  }

  /**
   * Record ground-truth usage right after an assistant message is appended.
   * Current context occupancy after a turn is `promptTokens + outputTokens`
   * (NOT a cumulative sum across turns, since every turn resends the prefix).
   */
  recordTurnUsage(usage: TokenUsage, messageCountAfterTurn: number): void {
    if (
      usage.promptTokens > 0 &&
      !usage.unreported?.some((field) => field === "promptTokens" || field === "outputTokens")
    ) {
      this.lastExactTotalTokens = usage.promptTokens + usage.outputTokens;
      this.messagesLengthAtExact = messageCountAfterTurn;
    }
  }

  /**
   * Save a 1-slot undo snapshot and update compaction session metrics right
   * before replacing `messages` with compacted history.
   */
  recordCompaction(
    beforeMessages: Message[],
    result: Pick<
      CompactionResult,
      "beforeTokens" | "afterTokens" | "clearedToolResults" | "summarizedMessages"
    >,
  ): void {
    this.lastPreCompactSnapshot = structuredClone(beforeMessages);
    this.stats.count += 1;
    this.stats.tokensSaved += Math.max(0, result.beforeTokens - result.afterTokens);
    this.stats.clearedToolResults += result.clearedToolResults;
    this.stats.summarizedMessages += result.summarizedMessages;
    this.invalidateExact();
  }

  /**
   * Undo the most recent compaction (auto or manual), returning the saved
   * pre-compaction message array (or `null` if none is available).
   */
  restoreLastCompaction(): Message[] | null {
    if (!this.lastPreCompactSnapshot) return null;
    const restored = this.lastPreCompactSnapshot;
    this.lastPreCompactSnapshot = null;
    this.invalidateExact();
    return restored;
  }

  /**
   * Capture a deep snapshot of mutable tracker state before a turn starts so
   * failed or cancelled turns can roll back `messages` and tracker state atomically.
   */
  snapshotState(): ContextTrackerState {
    return {
      lastExactTotalTokens: this.lastExactTotalTokens,
      messagesLengthAtExact: this.messagesLengthAtExact,
      lastPreCompactSnapshot: this.lastPreCompactSnapshot
        ? structuredClone(this.lastPreCompactSnapshot)
        : null,
      stats: { ...this.stats },
    };
  }

  /** Restore a state snapshot captured before a failed or cancelled turn. */
  restoreState(state: ContextTrackerState): void {
    this.lastExactTotalTokens = state.lastExactTotalTokens;
    this.messagesLengthAtExact = state.messagesLengthAtExact;
    this.lastPreCompactSnapshot = state.lastPreCompactSnapshot
      ? cloneCompactedHistory(state.lastPreCompactSnapshot)
      : null;
    this.stats = { ...state.stats };
  }

  /**
   * Call after compaction, /clear, or provider switch so occupancy re-baselines
   * cleanly until the next turn returns fresh provider usage.
   */
  invalidateExact(): void {
    this.lastExactTotalTokens = null;
    this.messagesLengthAtExact = 0;
  }

  /** Reset exact baseline and discard undo snapshot (e.g. on `/clear`). */
  resetSession(): void {
    this.invalidateExact();
    this.lastPreCompactSnapshot = null;
    this.stats = {
      count: 0,
      tokensSaved: 0,
      clearedToolResults: 0,
      summarizedMessages: 0,
    };
  }

  breakdown(params: {
    system: string;
    tools: ToolDefinition<any>[];
    messages: Message[];
  }): ContextBreakdown {
    const systemTokens = estimateTextTokens(params.system);
    const toolTokens = estimateToolsTokens(params.tools);
    const messageTokens = params.messages.reduce(
      (sum, m) => sum + estimateMessageTokens(m),
      0,
    );

    let totalTokens: number;
    let source: "exact+delta" | "estimated";

    if (
      this.lastExactTotalTokens !== null &&
      params.messages.length >= this.messagesLengthAtExact
    ) {
      const deltaTokens = params.messages
        .slice(this.messagesLengthAtExact)
        .reduce((sum, m) => sum + estimateMessageTokens(m), 0);
      totalTokens = this.lastExactTotalTokens + deltaTokens;
      source = "exact+delta";
    } else {
      totalTokens = systemTokens + toolTokens + messageTokens;
      source = "estimated";
    }

    const percent =
      this.limitTokens > 0
        ? Math.min(999, Math.round((totalTokens / this.limitTokens) * 100))
        : 0;

    return {
      systemTokens,
      toolTokens,
      messageTokens,
      totalTokens,
      limitTokens: this.limitTokens,
      percent,
      source,
      compactions: { ...this.stats },
      canRestore: this.lastPreCompactSnapshot !== null,
    };
  }

  snapshot(params: {
    system: string;
    tools: ToolDefinition<any>[];
    messages: Message[];
  }): ContextSnapshot {
    const info = this.breakdown(params);
    return {
      usedTokens: info.totalTokens,
      limitTokens: info.limitTokens,
      percent: info.percent,
    };
  }
}

function summarizeToolHint(call: ToolCall | undefined): string {
  if (!call?.input || typeof call.input !== "object") return "";
  const input = call.input as Record<string, unknown>;
  for (const key of ["path", "query", "name", "command"]) {
    const val = input[key];
    if (typeof val === "string" && val.length > 0) {
      const clipped = val.length > 60 ? `${val.slice(0, 60)}…` : val;
      return `(${JSON.stringify(clipped)})`;
    }
  }
  return "";
}

function buildToolStub(
  name: string,
  hint: string,
  output: ToolOutput,
  isError: boolean,
  outputRef?: string,
): string {
  const tag = isError ? "cleared error" : "cleared";
  const retrieval = outputRef
    ? `retrieve with read_file(${JSON.stringify({ path: TOOL_OUTPUT_PATH_PREFIX + outputRef })})`
    : "original capture unavailable";
  if (typeof output === "string") {
    const lineCount = output.split("\n").length;
    const charCount = output.length.toLocaleString("en-US");
    const size =
      lineCount > 1
        ? `${lineCount} lines, ${charCount} chars`
        : `${charCount} chars`;
    return `[${tag}: ${name}${hint} — ${size}; ${retrieval}]`;
  }

  const attachments = extractToolAttachments(output);
  if (attachments.length > 0) {
    const totalBytes = attachments.reduce((sum, a) => sum + a.byteLength, 0);
    const mediaTypes = [...new Set(attachments.map((a) => a.mediaType))].join(
      ", ",
    );
    const label = `${attachments.length} image${attachments.length === 1 ? "" : "s"} (${mediaTypes}, ${formatByteSize(totalBytes)})`;
    return `[${tag}: ${name}${hint} — ${label}; ${retrieval}]`;
  }

  const text = formatToolOutputText(output);
  return `[${tag}: ${name}${hint} — ${text.length.toLocaleString("en-US")} chars; ${retrieval}]`;
}

/**
 * Stage 1 (Brave Observation Masking):
 * Replaces bulky interim `tool_results` outputs with clean 1-line stubs while
 * preserving:
 *   - 100% of user prompts, assistant text, and tool_call arguments
 *   - Exact `toolCallId` pairing required by Anthropic & OpenAI APIs
 *   - The most recent `keepRecentToolMessages` tool result turns (default 1 during
 *     an active loop so in-flight tool chains don't lose what they just read)
 */
export function maskToolOutputs(
  messages: Message[],
  options: {
    keepRecentToolMessages?: number;
    minCharsToClear?: number;
  } = {},
): { messages: Message[]; clearedCount: number; savedChars: number } {
  const keepRecent = options.keepRecentToolMessages ?? 1;
  const minChars = options.minCharsToClear ?? 120;

  // Map toolCallId -> ToolCall so stubs can include helpful hints like ("src/loop.ts")
  const callById = new Map<string, ToolCall>();
  const toolResultIndices: number[] = [];

  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i];
    if (msg?.role === "assistant") {
      for (const call of msg.toolCalls) {
        callById.set(call.id, call);
      }
    } else if (msg?.role === "tool_results") {
      toolResultIndices.push(i);
    }
  }

  const protectedIndices = new Set(
    keepRecent > 0 ? toolResultIndices.slice(-keepRecent) : [],
  );

  let clearedCount = 0;
  let savedChars = 0;

  const nextMessages: Message[] = messages.map((msg, idx) => {
    if (msg.role !== "tool_results" || protectedIndices.has(idx)) {
      return msg;
    }

    let mutated = false;
    const nextResults = msg.results.map((result) => {
      if (typeof result.output === "string") {
        if (
          result.output.startsWith(CLEARED_PREFIX) ||
          result.output.length < minChars
        ) {
          return result;
        }

        const hint = summarizeToolHint(callById.get(result.toolCallId));
        const stub = buildToolStub(
          result.name,
          hint,
          result.output,
          result.isError,
          result.outputRef,
        );
        if (stub.length >= result.output.length) {
          return result;
        }

        mutated = true;
        clearedCount++;
        savedChars += result.output.length - stub.length;
        return { ...result, output: stub };
      }

      const hasImages = hasImageBlocks(result.output);
      const formattedText = formatToolOutputText(result.output);
      if (!hasImages && formattedText.length < minChars) {
        return result;
      }

      const hint = summarizeToolHint(callById.get(result.toolCallId));
      const stub = buildToolStub(
        result.name,
        hint,
        result.output,
        result.isError,
        result.outputRef,
      );
      const beforePayloadChars = result.output.reduce(
        (sum, block) =>
          sum + (block.type === "text" ? block.text.length : block.data.length),
        0,
      );
      if (!hasImages && stub.length >= beforePayloadChars) {
        return result;
      }

      mutated = true;
      clearedCount++;
      savedChars += Math.max(0, beforePayloadChars - stub.length);
      return { ...result, output: stub };
    });

    return mutated ? { role: "tool_results", results: nextResults } : msg;
  });

  return { messages: nextMessages, clearedCount, savedChars };
}

/**
 * Find the earliest index where we can safely split `messages` into `[head, tail]`
 * while keeping roughly `keepTailTokens` verbatim at the tail.
 *
 * CRITICAL INVARIANT: Only splits on a `role === "user"` message so an
 * `assistant(toolCalls)` and its paired `tool_results` are NEVER separated.
 */
export function findSafeSplitIndex(
  messages: Message[],
  keepTailTokens: number,
): number {
  let tailTokens = 0;
  let candidate = messages.length;

  for (let i = messages.length - 1; i >= 2; i--) {
    const msg = messages[i]!;
    tailTokens += estimateMessageTokens(msg);
    if (msg.role === "user") {
      candidate = i;
      if (tailTokens >= keepTailTokens) {
        break;
      }
    }
  }

  return candidate < messages.length ? candidate : 0;
}

function serializeHistoryForSummary(messages: Message[]): string {
  const lines: string[] = [];
  for (const msg of messages) {
    if (msg.role === "user") {
      lines.push(`USER:\n${msg.content}`);
    } else if (msg.role === "assistant") {
      const callSummary =
        msg.toolCalls.length > 0
          ? `\n[tool calls: ${msg.toolCalls
              .map((c) => `${c.name}(${JSON.stringify(c.input ?? {})})`)
              .join("; ")}]`
          : "";
      lines.push(`ASSISTANT:\n${msg.text || "(no text)"}${callSummary}`);
    } else {
      const resultsText = msg.results
        .map(
          (r) =>
            `- ${r.name}${r.isError ? " [ERROR]" : ""}: ${formatToolOutputText(r.output)}`,
        )
        .join("\n");
      lines.push(`TOOL RESULTS:\n${resultsText}`);
    }
  }
  return lines.join("\n\n---\n\n");
}

const COMPACTION_SYSTEM_PROMPT = [
  "You are compacting a coding-assistant conversation into a concise, high-signal handoff summary.",
  "Preserve concrete technical facts: exact file paths, symbol names, architectural decisions, user constraints, errors encountered, and pending next steps.",
  "Do not invent details not present in the transcript.",
].join(" ");

/**
 * Stage 2 (Structured LLM Summarization Fallback):
 * Summarizes the older head of an already-masked transcript into a structured
 * handoff block while keeping the recent tail verbatim.
 */
export async function summarizeHistory(params: {
  provider: LLMProvider;
  model: string;
  messages: Message[];
  keepTailTokens: number;
  focus?: string;
  signal?: AbortSignal;
}): Promise<{ messages: Message[]; summarizedCount: number }> {
  const splitIdx = findSafeSplitIndex(params.messages, params.keepTailTokens);
  if (splitIdx === 0) {
    return { messages: params.messages, summarizedCount: 0 };
  }

  const head = params.messages.slice(0, splitIdx);
  const tail = params.messages.slice(splitIdx);

  const focusInstruction = params.focus
    ? `\n\nPay special attention to: ${params.focus}`
    : "";

  const prompt = [
    "Summarize the following conversation history into a concise structured handoff with these sections:",
    "1. Goal & User Constraints",
    "2. Key Decisions & Architecture",
    "3. Files Inspected / Modified",
    "4. Commands, Verification & Open Issues",
    "5. Current State & Next Steps",
    focusInstruction,
    "\nTranscript:\n",
    serializeHistoryForSummary(head),
  ].join("\n");

  let summary = "";
  params.signal?.throwIfAborted();
  for await (const event of params.provider.streamTurn({
    model: params.model,
    system: COMPACTION_SYSTEM_PROMPT,
    messages: [{ role: "user", content: prompt }],
    tools: [],
    maxTokens: 1500,
    promptCaching: false,
    signal: params.signal,
  })) {
    params.signal?.throwIfAborted();
    if (event.type === "response_complete") {
      summary = event.assistantMessage.text.trim();
    }
  }
  params.signal?.throwIfAborted();

  if (!summary) {
    throw new Error("Compaction model returned an empty summary.");
  }

  const compacted: Message[] = [
    {
      role: "user",
      content: `[Compacted conversation summary — earlier ${head.length} messages condensed]\n\n${summary}`,
    },
    {
      role: "assistant",
      text: "Understood. I have the compacted context and am ready to continue.",
      toolCalls: [],
    },
    ...tail,
  ];

  return { messages: compacted, summarizedCount: head.length };
}

/**
 * Two-stage escalation compaction:
 *   Stage 1 (always runs first, zero LLM cost):
 *     Replace interim tool outputs with clean 1-line stubs.
 *     If occupancy is now <= targetRatio (and LLM summary wasn't explicitly forced), STOP!
 *   Stage 2 (escalation fallback or explicit `--summarize` / focus):
 *     Summarize the older head of the already-masked history via the active LLM.
 */
export async function compactMessages(params: {
  provider: LLMProvider;
  model: string;
  system: string;
  tools: ToolDefinition<any>[];
  messages: Message[];
  limitTokens: number;
  targetRatio?: number;
  keepRecentToolMessages?: number;
  minCharsToClear?: number;
  forceSummarize?: boolean;
  focus?: string;
  signal?: AbortSignal;
}): Promise<CompactionResult> {
  const targetRatio = params.targetRatio ?? DEFAULT_COMPACT_TARGET;
  const fixedOverhead =
    estimateTextTokens(params.system) + estimateToolsTokens(params.tools);

  const measure = (msgs: Message[]) =>
    fixedOverhead + msgs.reduce((sum, m) => sum + estimateMessageTokens(m), 0);

  const beforeTokens = measure(params.messages);

  // Stage 1: Brave 1-line stub masking of interim tool outputs
  const stage1 = maskToolOutputs(params.messages, {
    keepRecentToolMessages: params.keepRecentToolMessages,
    minCharsToClear: params.minCharsToClear,
  });

  const afterStage1Tokens = measure(stage1.messages);
  const targetTokens = Math.floor(params.limitTokens * targetRatio);

  if (!params.forceSummarize && afterStage1Tokens <= targetTokens) {
    return {
      changed: stage1.clearedCount > 0,
      stage: "mask_tools",
      messages: stage1.messages,
      beforeTokens,
      afterTokens: afterStage1Tokens,
      clearedToolResults: stage1.clearedCount,
      summarizedMessages: 0,
    };
  }

  // Stage 2: Escalate to structured LLM summary (running on already-masked history!)
  const keepTailTokens = Math.floor(
    params.limitTokens * DEFAULT_KEEP_TAIL_RATIO,
  );
  const stage2 = await summarizeHistory({
    provider: params.provider,
    model: params.model,
    messages: stage1.messages,
    keepTailTokens,
    focus: params.focus,
    signal: params.signal,
  });

  const afterStage2Tokens = measure(stage2.messages);
  const skippedSummaryReason =
    stage2.summarizedCount === 0
      ? "Skipped LLM summary: need at least 2 user turns to split history safely."
      : undefined;

  return {
    changed: stage1.clearedCount > 0 || stage2.summarizedCount > 0,
    stage: stage2.summarizedCount > 0 ? "llm_summary" : "mask_tools",
    messages: stage2.messages,
    beforeTokens,
    afterTokens: afterStage2Tokens,
    clearedToolResults: stage1.clearedCount,
    summarizedMessages: stage2.summarizedCount,
    ...(skippedSummaryReason ? { skippedSummaryReason } : {}),
  };
}
