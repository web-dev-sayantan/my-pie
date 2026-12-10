import type { z } from "zod";
import type { AutoCompactConfig, ContextTracker } from "./context.js";
import type { CapturedToolOutput } from "./tool-output.js";
import type { WorkspaceEffectUpdate } from "./workspace-effects.js";

export type ToolPolicyMode = "read-only" | "workspace-write";
export type ToolAccess = "read" | "write" | "shell";

export interface ToolPolicy {
  readonly mode: ToolPolicyMode;
  readonly shellSandbox?: "required";
  /** Return a denial reason to further restrict the selected mode. */
  readonly authorize?: (invocation: Readonly<{
    toolName: string;
    access?: ToolAccess;
    input: unknown;
    cwd: string;
    sessionId?: string;
  }>) => string | undefined;
}

export interface ToolDenial {
  code: "tool_policy_denied";
  toolName: string;
  mode: ToolPolicyMode;
  reason: string;
}

/**
 * Runtime execution context passed to every tool invocation.
 * Keeping `cwd`, `signal`, and `sessionId` on a context object lets tools stay
 * stateless across parallel sessions, cancel child processes cleanly on abort,
 * and support cross-client approval gates later without changing signatures.
 */
export interface ToolContext {
  /** Per-session working directory / filesystem sandbox root. */
  cwd: string;
  /** Optional abort signal propagated from the active turn. */
  signal?: AbortSignal;
  /** Optional session identifier when running inside an AgentSession. */
  sessionId?: string;
  /** Host-selected mode for executors that enforce their own permissions. */
  readonly toolMode?: ToolPolicyMode;
  /** Require an OS-enforced Bash sandbox before running the command. */
  readonly shellSandbox?: "required";
  /** Read an archived observation from this session. */
  readonly getToolOutput?: (ref: string) => CapturedToolOutput | null;
}

export type ImageMediaType =
  | "image/png"
  | "image/jpeg"
  | "image/gif"
  | "image/webp";

export type ToolContentBlock =
  | { type: "text"; text: string }
  | {
      type: "image";
      mediaType: ImageMediaType;
      /** Base64-encoded image bytes (without a `data:...;base64,` prefix). */
      data: string;
      /** Original binary size in bytes (used for logs, stubs, and metadata). */
      byteLength?: number;
      /** Optional workspace-relative path for logs and compaction stubs. */
      path?: string;
    };

/**
 * Canonical tool execution output:
 *   - Plain UTF-8 `string` for text tools (keeps wire payloads and SQLite compact).
 *   - `ToolContentBlock[]` for multimodal tools (e.g. `read_file` on images).
 */
export type ToolOutput = string | ToolContentBlock[];

/**
 * Lightweight attachment metadata emitted on `tool_end` events so the event log
 * (`session_events`) and UI renderers never store or print raw base64 blobs.
 */
export interface ToolAttachmentSummary {
  type: "image";
  mediaType: ImageMediaType;
  byteLength: number;
  path?: string;
}

export function formatByteSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function hasImageBlocks(output: ToolOutput): boolean {
  return (
    Array.isArray(output) && output.some((block) => block.type === "image")
  );
}

export function extractToolAttachments(
  output: ToolOutput,
): ToolAttachmentSummary[] {
  if (typeof output === "string") return [];
  const attachments: ToolAttachmentSummary[] = [];
  for (const block of output) {
    if (block.type === "image") {
      attachments.push({
        type: "image",
        mediaType: block.mediaType,
        byteLength:
          block.byteLength ?? Math.floor((block.data.length * 3) / 4),
        ...(block.path ? { path: block.path } : {}),
      });
    }
  }
  return attachments;
}

/**
 * Format a `ToolOutput` into a human- and log-friendly UTF-8 string.
 * Never includes raw base64 image payloads.
 */
export function formatToolOutputText(output: ToolOutput): string {
  if (typeof output === "string") return output;

  const textParts: string[] = [];
  const imageSummaries: string[] = [];
  for (const block of output) {
    if (block.type === "text") {
      if (block.text) textParts.push(block.text);
    } else if (block.type === "image") {
      const bytes =
        block.byteLength ?? Math.floor((block.data.length * 3) / 4);
      const label = block.path
        ? `[image: ${block.path} (${block.mediaType}, ${formatByteSize(bytes)})]`
        : `[image: ${block.mediaType}, ${formatByteSize(bytes)}]`;
      imageSummaries.push(label);
    }
  }

  if (textParts.length > 0) {
    return textParts.join("\n");
  }
  return imageSummaries.join("\n") || "(empty multimodal output)";
}

/**
 * A single capability the model can invoke.
 * Arguments are validated with Zod before `execute` runs.
 */
interface ToolSchema<TInput> {
  name: string;
  description: string;
  inputSchema: z.ZodType<TInput>;
}

export interface ExecutableToolDefinition<TInput = unknown> extends ToolSchema<TInput> {
  /** Requested path for a built-in file mutation. */
  fileEffectPath?: (input: TInput) => string;
  /** Declared by trusted tool code. Undeclared tools are denied in read-only mode. */
  access?: ToolAccess;
  /** The executor honors the requested OS sandbox for shell commands. */
  sandboxedShell?: true;
  execute: (input: TInput, ctx: ToolContext) => Promise<ToolOutput> | ToolOutput;
  resolve?: never;
}

export interface RoutedToolDefinition<TInput = unknown> extends ToolSchema<TInput> {
  /** Resolve without side effects. The dispatcher validates and authorizes the target. */
  resolve: (input: TInput) => { tool: ExecutableToolDefinition<any>; input: unknown };
  execute?: never;
}

export type ToolDefinition<TInput = unknown> =
  | ExecutableToolDefinition<TInput>
  | RoutedToolDefinition<TInput>;

export interface ToolCall {
  id: string;
  name: string;
  input: unknown;
}

export interface ToolResult {
  toolCallId: string;
  name: string;
  output: ToolOutput;
  isError: boolean;
  outputRef?: string;
  denial?: ToolDenial;
}

/**
 * Canonical, provider-neutral conversation message format.
 * Storing history in our own schema lets the user switch providers or models
 * mid-conversation without losing context.
 */
export type Message =
  | { role: "user"; content: string }
  | {
      role: "assistant";
      text: string;
      toolCalls: ToolCall[];
      /** Optional opaque bag for provider-specific extras (e.g., thinking blocks). */
      providerMeta?: Record<string, unknown>;
    }
  | { role: "tool_results"; results: ToolResult[] };

export interface TokenUsage {
  /** Uncached (Anthropic) or total (OpenAI) input tokens reported by the SDK. */
  inputTokens: number;
  /** True total prompt tokens sent to the model (including cached tokens). */
  promptTokens: number;
  outputTokens: number;
  cacheReadTokens: number;
  cacheWriteTokens: number;
  /** Fields absent from the provider's response. Their numeric fallback is zero. */
  unreported?: TokenUsageField[];
}

export const TOKEN_USAGE_FIELDS = [
  "inputTokens", "promptTokens", "outputTokens", "cacheReadTokens", "cacheWriteTokens",
] as const;
export type TokenUsageField = (typeof TOKEN_USAGE_FIELDS)[number];

export interface ContextSnapshot {
  usedTokens: number;
  limitTokens: number;
  percent: number;
}

export type StopReason = "end_turn" | "tool_use" | "max_tokens" | "other";
export type RunBudgetCause = "max_tokens" | "max_iterations";

export interface ModelTurnRequest {
  model: string;
  system: string;
  messages: Message[];
  tools: ToolDefinition<any>[];
  maxTokens: number;
  /** Ask the provider adapter to apply its native prompt-caching strategy. */
  promptCaching: boolean;
  /** Optional abort signal for turn cancellation or per-turn timeouts. */
  signal?: AbortSignal;
}

export type ProviderStreamEvent =
  | { type: "text_delta"; text: string }
  | {
      type: "response_complete";
      assistantMessage: Extract<Message, { role: "assistant" }>;
      stopReason: StopReason;
      usage: TokenUsage;
    };

/**
 * Narrow port between the core loop and any LLM wire protocol.
 * Adapters translate canonical Messages/Tools <-> provider wire format
 * and encapsulate provider-specific prompt caching.
 */
export interface LLMProvider {
  readonly id: string;
  streamTurn(
    request: ModelTurnRequest,
  ): AsyncGenerator<ProviderStreamEvent, void, void>;
  /** Optional model discovery (e.g. GET /v1/models on oMLX / OpenRouter / OpenAI / Anthropic). */
  listModels?: (options?: { signal?: AbortSignal }) => Promise<string[]>;
}

/**
 * Events yielded by `runAgentLoop`.
 * Keeping the core loop event-driven decouples it from any UI
 * (plain terminal REPL today, TUI or desktop app later).
 */
export type LoopEvent =
  | { type: "iteration_start"; iteration: number }
  | { type: "text_delta"; text: string }
  | { type: "tool_start"; id: string; name: string; input: unknown }
  | {
      type: "tool_end";
      id: string;
      name: string;
      output: string;
      isError: boolean;
      /** Passed from the loop to persistence. Replay exposes only its reference. */
      capture?: CapturedToolOutput;
      denial?: ToolDenial;
      attachments?: ToolAttachmentSummary[];
    }
  | {
      type: "compaction";
      stage: "mask_tools" | "llm_summary";
      beforeTokens: number;
      afterTokens: number;
      clearedToolResults: number;
      summarizedMessages: number;
    }
  | {
      type: "turn_end";
      stopReason: StopReason;
      usage: TokenUsage;
      context?: ContextSnapshot;
    }
  | { type: "max_iterations"; iterations: number };

export interface AgentLoopOptions {
  provider: LLMProvider;
  model: string;
  system: string;
  /** Append-only conversation history. Mutated in place as turns complete. */
  messages: Message[];
  tools: ToolDefinition<any>[];
  /** Host-selected authorization for the resolved tool and validated arguments. */
  toolPolicy?: ToolPolicy;
  /** Persist effect intent and its observed result before delivering tool output. */
  recordWorkspaceEffect?: (effect: WorkspaceEffectUpdate) => void;
  /** Enables capture and same-session retrieval of archived tool observations. */
  getToolOutput?: ToolContext["getToolOutput"];
  /** Session-owned input delivered immediately before the next model call. */
  steering?: {
    deliverPending(iteration: number): void;
    continueAfterResponse(): boolean;
  };
  maxTokens?: number;
  maxIterations?: number;
  promptCaching?: boolean;
  /** Optional abort signal (e.g. from Ctrl+C) to cancel the active loop. */
  signal?: AbortSignal;
  /** Optional per-model-turn timeout in milliseconds. */
  turnTimeoutMs?: number;
  /** Optional context window tracker for live occupancy + auto-compaction. */
  contextTracker?: ContextTracker;
  /** Enable automatic high-water-mark compaction before model turns. */
  autoCompact?: AutoCompactConfig | false;
  /** Working directory passed to tools via `ToolContext.cwd` (defaults to `process.cwd()`). */
  cwd?: string;
  /** Optional session identifier passed to tools via `ToolContext.sessionId`. */
  sessionId?: string;
}
