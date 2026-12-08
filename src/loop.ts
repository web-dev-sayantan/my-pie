import {
  DEFAULT_COMPACT_THRESHOLD,
  compactMessages,
} from "./context.js";
import {
  extractToolAttachments,
  formatToolOutputText,
  type AgentLoopOptions,
  type LoopEvent,
  type Message,
  type StopReason,
  type TokenUsage,
  type ToolCall,
  type ToolContext,
  type ToolDefinition,
  type ToolOutput,
  type ToolResult,
} from "./types.js";

const DEFAULT_MAX_TOKENS = 4096;
const DEFAULT_MAX_ITERATIONS = 25;

function createTurnSignal(
  parentSignal?: AbortSignal,
  timeoutMs?: number,
): { signal?: AbortSignal; cleanup: () => void } {
  if (timeoutMs === undefined || timeoutMs <= 0) {
    return { signal: parentSignal, cleanup: () => {} };
  }

  const timeoutController = new AbortController();
  const timer = setTimeout(() => {
    const err = new Error(`Model turn timed out after ${timeoutMs}ms`);
    err.name = "TimeoutError";
    timeoutController.abort(err);
  }, timeoutMs);

  const signal = parentSignal
    ? AbortSignal.any([parentSignal, timeoutController.signal])
    : timeoutController.signal;

  return {
    signal,
    cleanup: () => clearTimeout(timer),
  };
}

async function executeToolCall(
  call: ToolCall,
  toolMap: Map<string, ToolDefinition<any>>,
  toolContext: ToolContext,
): Promise<{ output: ToolOutput; isError: boolean }> {
  const tool = toolMap.get(call.name);
  if (!tool) {
    return {
      output: `Error: Unknown tool "${call.name}".`,
      isError: true,
    };
  }

  const parsed = tool.inputSchema.safeParse(call.input);
  if (!parsed.success) {
    return {
      output: `Error: Invalid arguments for "${call.name}": ${parsed.error.message}`,
      isError: true,
    };
  }

  try {
    toolContext.signal?.throwIfAborted();
    const output = await tool.execute(parsed.data, toolContext);
    toolContext.signal?.throwIfAborted();
    return { output, isError: false };
  } catch (err) {
    if (toolContext.signal?.aborted) {
      throw err;
    }
    const message = err instanceof Error ? err.message : String(err);
    return {
      output: `Error executing "${call.name}": ${message}`,
      isError: true,
    };
  }
}

/**
 * The core, provider-agnostic agent loop.
 *
 * Notice what this file does NOT know:
 *   - No SDK imports (@anthropic-ai/sdk or openai)
 *   - No wire message formats or cache_control syntax
 *   - No stdin/stdout or UI code
 *
 * Keeping `messages` append-only and `tools`/`system` stable is the universal
 * foundation that lets every provider's prompt cache hit across iterations.
 */
export async function* runAgentLoop(
  options: AgentLoopOptions,
): AsyncGenerator<LoopEvent, void, void> {
  const {
    provider,
    model,
    system,
    messages,
    tools,
    maxTokens = DEFAULT_MAX_TOKENS,
    maxIterations = DEFAULT_MAX_ITERATIONS,
    promptCaching = true,
    signal,
    turnTimeoutMs,
    contextTracker,
    autoCompact,
    cwd = process.cwd(),
    sessionId,
  } = options;

  const toolMap = new Map(tools.map((tool) => [tool.name, tool]));
  const toolContext: ToolContext = {
    cwd,
    ...(signal ? { signal } : {}),
    ...(sessionId ? { sessionId } : {}),
  };

  for (let iteration = 1; iteration <= maxIterations; iteration++) {
    signal?.throwIfAborted();
    yield { type: "iteration_start", iteration };
    signal?.throwIfAborted();

    // 0. High-water-mark auto-compaction (only triggers when crossing threshold
    //    so normal turns remain append-only and preserve prompt cache hits).
    if (contextTracker && autoCompact) {
      const threshold = autoCompact.thresholdRatio ?? DEFAULT_COMPACT_THRESHOLD;
      const current = contextTracker.snapshot({ system, tools, messages });
      if (
        current.limitTokens > 0 &&
        current.usedTokens / current.limitTokens >= threshold
      ) {
        const compacted = await compactMessages({
          provider,
          model,
          system,
          tools,
          messages,
          limitTokens: current.limitTokens,
          targetRatio: autoCompact.targetRatio,
          keepRecentToolMessages: autoCompact.keepRecentToolMessages ?? 2,
          minCharsToClear: autoCompact.minCharsToClear,
          signal,
        });
        if (compacted.changed) {
          contextTracker.recordCompaction(messages, compacted);
          messages.splice(0, messages.length, ...compacted.messages);
          yield {
            type: "compaction",
            stage: compacted.stage,
            beforeTokens: compacted.beforeTokens,
            afterTokens: compacted.afterTokens,
            clearedToolResults: compacted.clearedToolResults,
            summarizedMessages: compacted.summarizedMessages,
          };
        }
      }
    }

    let assistantMessage: Extract<Message, { role: "assistant" }> | undefined;
    let stopReason: StopReason = "end_turn";
    let usage: TokenUsage = {
      inputTokens: 0,
      promptTokens: 0,
      outputTokens: 0,
      cacheReadTokens: 0,
      cacheWriteTokens: 0,
    };

    const { signal: turnSignal, cleanup: cleanupTurnTimer } = createTurnSignal(
      signal,
      turnTimeoutMs,
    );

    // 1. Stream one turn through the active provider adapter.
    try {
      turnSignal?.throwIfAborted();
      for await (const event of provider.streamTurn({
        model,
        system,
        messages,
        tools,
        maxTokens,
        promptCaching,
        signal: turnSignal,
      })) {
        turnSignal?.throwIfAborted();
        if (event.type === "text_delta") {
          yield { type: "text_delta", text: event.text };
        } else if (event.type === "response_complete") {
          assistantMessage = event.assistantMessage;
          stopReason = event.stopReason;
          usage = event.usage;
        }
      }
    } finally {
      cleanupTurnTimer();
    }

    if (!assistantMessage) {
      throw new Error(
        `Provider "${provider.id}" ended stream without emitting response_complete.`,
      );
    }

    // 2. Append the assistant turn (append-only preserves prompt-cache prefix).
    messages.push(assistantMessage);

    contextTracker?.recordTurnUsage(usage, messages.length);
    const context = contextTracker?.snapshot({ system, tools, messages });

    yield {
      type: "turn_end",
      stopReason,
      usage,
      ...(context ? { context } : {}),
    };

    // 3. Stop when the model has no tool calls to run.
    if (stopReason !== "tool_use" || assistantMessage.toolCalls.length === 0) {
      return;
    }

    // 4. Execute every requested tool call and collect canonical ToolResults.
    const results: ToolResult[] = [];

    for (const call of assistantMessage.toolCalls) {
      signal?.throwIfAborted();
      yield {
        type: "tool_start",
        id: call.id,
        name: call.name,
        input: call.input,
      };

      const { output, isError } = await executeToolCall(
        call,
        toolMap,
        toolContext,
      );

      const attachments = extractToolAttachments(output);
      yield {
        type: "tool_end",
        id: call.id,
        name: call.name,
        output: formatToolOutputText(output),
        isError,
        ...(attachments.length > 0 ? { attachments } : {}),
      };

      results.push({
        toolCallId: call.id,
        name: call.name,
        output,
        isError,
      });
    }

    // 5. Append tool results and continue the loop.
    messages.push({
      role: "tool_results",
      results,
    });
  }

  yield { type: "max_iterations", iterations: maxIterations };
}
