import type { z } from "zod";
import type { AutoCompactConfig, ContextTracker } from "./context.js";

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
}

/**
 * A single capability the model can invoke.
 * Arguments are validated with Zod before `execute` runs.
 */
export interface ToolDefinition<TInput = unknown> {
  name: string;
  description: string;
  inputSchema: z.ZodType<TInput>;
  execute: (input: TInput, ctx: ToolContext) => Promise<string> | string;
}

export interface ToolCall {
  id: string;
  name: string;
  input: unknown;
}

export interface ToolResult {
  toolCallId: string;
  name: string;
  output: string;
  isError: boolean;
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
}

export interface ContextSnapshot {
  usedTokens: number;
  limitTokens: number;
  percent: number;
}

export type StopReason = "end_turn" | "tool_use" | "max_tokens" | "other";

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
  listModels?: () => Promise<string[]>;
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
