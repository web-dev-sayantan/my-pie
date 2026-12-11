import Anthropic from "@anthropic-ai/sdk";
import { toToolJsonSchema } from "../tools.js";
import { normalizeStreamTimeouts } from "./stream-timeouts.js";
import type {
  LLMProvider,
  Message,
  ModelTurnRequest,
  StopReason,
  ToolCall,
  ToolOutput,
  TokenUsageField,
} from "../types.js";

export type AnthropicStreamParams = Parameters<Anthropic["messages"]["stream"]>[0];

const EPHEMERAL_CACHE = { type: "ephemeral" as const };

function mapStopReason(reason: Anthropic.Message["stop_reason"]): StopReason {
  switch (reason) {
    case "tool_use":
      return "tool_use";
    case "end_turn":
    case "stop_sequence":
      return "end_turn";
    case "max_tokens":
      return "max_tokens";
    default:
      return "other";
  }
}

function toAnthropicToolResultContent(
  output: ToolOutput,
): Anthropic.ToolResultBlockParam["content"] {
  if (typeof output === "string") {
    return output;
  }

  const blocks: Array<Anthropic.TextBlockParam | Anthropic.ImageBlockParam> =
    output.map((block) => {
      if (block.type === "text") {
        return { type: "text", text: block.text };
      }
      return {
        type: "image",
        source: {
          type: "base64",
          media_type: block.mediaType,
          data: block.data,
        },
      };
    });

  return blocks.length > 0 ? blocks : "";
}

/**
 * Pure wire-format translator for Anthropic's Messages API.
 *
 * Prompt caching strategy (uses 3 of Anthropic's 4 allowed breakpoints):
 *   1. Last tool definition   -> caches all tool JSON schemas
 *   2. System prompt block    -> caches system instructions
 *   3. Last block of the last user/tool_results message
 *                             -> rolling checkpoint so prior turns + tool outputs
 *                                become cache reads on the very next iteration
 */
export function buildAnthropicRequest(
  request: ModelTurnRequest,
): AnthropicStreamParams {
  const enableCache = request.promptCaching;

  // 1. Tools (breakpoint on the final tool caches the entire tool array)
  const tools: Anthropic.Tool[] = request.tools.map((tool, idx) => {
    const isLast = idx === request.tools.length - 1;
    return {
      name: tool.name,
      description: tool.description,
      input_schema: toToolJsonSchema(tool) as Anthropic.Tool.InputSchema,
      ...(enableCache && isLast ? { cache_control: EPHEMERAL_CACHE } : {}),
    };
  });

  // 2. System prompt (array form required to attach cache_control)
  const system: Anthropic.TextBlockParam[] | undefined = request.system
    ? [
        {
          type: "text",
          text: request.system,
          ...(enableCache ? { cache_control: EPHEMERAL_CACHE } : {}),
        },
      ]
    : undefined;

  // 3. Messages
  const messages: Anthropic.MessageParam[] = request.messages.map((msg) => {
    if (msg.role === "user") {
      return {
        role: "user",
        content: [{ type: "text", text: msg.content }],
      };
    }

    if (msg.role === "assistant") {
      const blocks: Anthropic.ContentBlockParam[] = [];
      if (msg.text) {
        blocks.push({ type: "text", text: msg.text });
      }
      for (const call of msg.toolCalls) {
        blocks.push({
          type: "tool_use",
          id: call.id,
          name: call.name,
          input:
            call.input && typeof call.input === "object"
              ? (call.input as Record<string, unknown>)
              : {},
        });
      }
      return {
        role: "assistant",
        content: blocks.length > 0 ? blocks : [{ type: "text", text: "" }],
      };
    }

    // Canonical `tool_results` becomes an Anthropic `user` message of `tool_result` blocks
    const resultBlocks: Anthropic.ToolResultBlockParam[] = msg.results.map(
      (result) => ({
        type: "tool_result",
        tool_use_id: result.toolCallId,
        content: toAnthropicToolResultContent(result.output),
        is_error: result.isError,
      }),
    );

    return {
      role: "user",
      content: resultBlocks,
    };
  });

  // Attach rolling cache breakpoint to the last content block of the last user message
  if (enableCache) {
    for (let i = messages.length - 1; i >= 0; i--) {
      const msg = messages[i];
      if (msg?.role === "user" && Array.isArray(msg.content) && msg.content.length > 0) {
        const lastBlock = msg.content[msg.content.length - 1];
        if (lastBlock && (lastBlock.type === "text" || lastBlock.type === "tool_result")) {
          msg.content[msg.content.length - 1] = {
            ...lastBlock,
            cache_control: EPHEMERAL_CACHE,
          };
        }
        break;
      }
    }
  }

  return {
    model: request.model,
    max_tokens: request.maxTokens,
    ...(system ? { system } : {}),
    messages,
    ...(tools.length > 0 ? { tools } : {}),
  };
}

export interface AnthropicProviderOptions {
  apiKey?: string;
  baseURL?: string;
  id?: string;
}

export function createAnthropicProvider(
  options: AnthropicProviderOptions = {},
): LLMProvider {
  const client = new Anthropic({
    apiKey: options.apiKey,
    baseURL: options.baseURL,
  });

  return {
    id: options.id ?? "anthropic",

    async listModels(listOptions?: { signal?: AbortSignal }): Promise<string[]> {
      const ids: string[] = [];
      const page = client.models.list(
        undefined,
        listOptions?.signal ? { signal: listOptions.signal } : undefined,
      );
      for await (const model of page) {
        ids.push(model.id);
      }
      return ids;
    },

    streamTurn: normalizeStreamTimeouts(Anthropic.APIConnectionTimeoutError, async function* (request) {
      const params = buildAnthropicRequest(request);
      const stream = client.messages.stream(params, {
        signal: request.signal,
      });

      for await (const event of stream) {
        request.signal?.throwIfAborted();
        if (
          event.type === "content_block_delta" &&
          event.delta.type === "text_delta"
        ) {
          yield { type: "text_delta", text: event.delta.text };
        }
      }

      const response = await stream.finalMessage();
      request.signal?.throwIfAborted();

      let text = "";
      const toolCalls: ToolCall[] = [];

      for (const block of response.content) {
        if (block.type === "text") {
          text += block.text;
        } else if (block.type === "tool_use") {
          toolCalls.push({
            id: block.id,
            name: block.name,
            input: block.input,
          });
        }
      }

      const assistantMessage: Extract<Message, { role: "assistant" }> = {
        role: "assistant",
        text,
        toolCalls,
      };

      const cacheReadTokens = response.usage.cache_read_input_tokens ?? 0;
      const cacheWriteTokens = response.usage.cache_creation_input_tokens ?? 0;
      const unreported: TokenUsageField[] = [];
      if (response.usage.cache_read_input_tokens == null) unreported.push("cacheReadTokens");
      if (response.usage.cache_creation_input_tokens == null) unreported.push("cacheWriteTokens");

      yield {
        type: "response_complete",
        assistantMessage,
        stopReason: mapStopReason(response.stop_reason),
        usage: {
          inputTokens: response.usage.input_tokens,
          // Anthropic's input_tokens excludes cached prefix tokens; sum all three for true prompt size
          promptTokens:
            response.usage.input_tokens + cacheReadTokens + cacheWriteTokens,
          outputTokens: response.usage.output_tokens,
          cacheReadTokens,
          cacheWriteTokens,
          ...(unreported.length > 0 ? { unreported } : {}),
        },
      };
    }),
  };
}
