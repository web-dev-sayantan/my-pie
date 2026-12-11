import {
  DEFAULT_COMPACT_THRESHOLD,
  compactMessages,
} from "./context.js";
import { defaultToolPolicy, dispatchToolCall } from "./tool-policy.js";
import { captureToolOutput, formatToolReplayPreview } from "./tool-output.js";
import {
  extractToolAttachments,
  formatToolOutputText,
  type AgentLoopOptions,
  type LoopEvent,
  type Message,
  type StopReason,
  type TokenUsage,
  type ToolContext,
  type ToolResult,
} from "./types.js";

const DEFAULT_MAX_TOKENS = 4096;
const DEFAULT_MAX_ITERATIONS = 50;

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
    toolPolicy: configuredToolPolicy = defaultToolPolicy,
    recordWorkspaceEffect,
    steering,
    getToolOutput,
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

  const toolPolicy = { ...configuredToolPolicy };
  const toolMap = new Map(tools.map((tool) => [tool.name, tool]));
  const toolContext: ToolContext = Object.freeze({
    cwd,
    toolMode: toolPolicy.mode,
    ...(toolPolicy.shellSandbox ? { shellSandbox: toolPolicy.shellSandbox } : {}),
    ...(signal ? { signal } : {}),
    ...(sessionId ? { sessionId } : {}),
    ...(getToolOutput ? { getToolOutput } : {}),
  });
  let invocationNumber = 0;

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
        signal?.throwIfAborted();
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
      if (iteration > 1) steering?.deliverPending(iteration);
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
      turnSignal?.throwIfAborted();
    } catch (error) {
      // SDKs can reject an aborted request with their own error. Preserve the
      // timeout or cancellation reason from the signal that stopped the call.
      turnSignal?.throwIfAborted();
      throw error;
    } finally {
      cleanupTurnTimer();
    }

    if (!assistantMessage) {
      throw new Error(
        `Provider "${provider.id}" ended stream without emitting response_complete.`,
      );
    }

    // A token cap can cut a tool-call argument stream in half. Keep the text
    // for continuation without advertising calls that never got results.
    if (stopReason === "max_tokens") {
      assistantMessage = { role: "assistant", text: assistantMessage.text, toolCalls: [] };
    }
    if (stopReason === "other" ||
        (stopReason === "tool_use") !== (assistantMessage.toolCalls.length > 0)) {
      throw new Error(`Provider "${provider.id}" returned an unusable response (${stopReason}).`);
    }

    // 2. Append the assistant turn (append-only preserves prompt-cache prefix).
    if (stopReason !== "max_tokens" || assistantMessage.text.trim()) {
      messages.push(assistantMessage);
    }

    contextTracker?.recordTurnUsage(usage, messages.length);
    const context = contextTracker?.snapshot({ system, tools, messages });

    yield {
      type: "turn_end",
      stopReason,
      usage,
      ...(context ? { context } : {}),
    };

    // 3. A pending correction can continue a normally completed response.
    if (stopReason === "end_turn" && steering?.continueAfterResponse()) {
      continue;
    }
    if (stopReason !== "tool_use") {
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

      signal?.throwIfAborted();
      const tool = toolMap.get(call.name);
      const observer = recordWorkspaceEffect
        ? { invocationId: String(++invocationNumber), record: recordWorkspaceEffect }
        : undefined;
      const result = tool
        ? await dispatchToolCall(tool, call.input, toolContext, toolPolicy, observer)
        : { output: `Error: Unknown tool "${call.name}".`, isError: true };
      const { output, isError, denial } = result;

      const attachments = extractToolAttachments(output);
      const capture = getToolOutput ? captureToolOutput(output) : undefined;
      yield {
        type: "tool_end",
        id: call.id,
        name: call.name,
        output: capture ? formatToolReplayPreview(output) : formatToolOutputText(output),
        isError,
        ...(capture ? { capture } : {}),
        ...(denial ? { denial } : {}),
        ...(attachments.length > 0 ? { attachments } : {}),
      };

      results.push({
        toolCallId: call.id,
        name: call.name,
        ...result,
        ...(capture ? { outputRef: capture.ref } : {}),
      });
    }

    // 5. Append tool results and continue the loop.
    signal?.throwIfAborted();
    messages.push({
      role: "tool_results",
      results,
    });
  }

  yield { type: "max_iterations", iterations: maxIterations };
}
