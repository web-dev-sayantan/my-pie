import OpenAI from "openai";
import type {
  ChatCompletionContentPart,
  ChatCompletionCreateParamsStreaming,
  ChatCompletionMessageParam,
  ChatCompletionTool,
} from "openai/resources/chat/completions";
import { toToolJsonSchema } from "../tools.js";
import { normalizeStreamTimeouts } from "./stream-timeouts.js";
import {
  formatToolOutputText,
  TOKEN_USAGE_FIELDS,
  type ImageMediaType,
  type LLMProvider,
  type Message,
  type ModelTurnRequest,
  type StopReason,
  type TokenUsage,
  type ToolCall,
} from "../types.js";

/**
 * OpenRouter (and some OpenAI-compatible gateways) accept Anthropic-style
 * `cache_control: { type: "ephemeral" }` on text content parts when routing to
 * Claude or Gemini models.
 */
interface CacheableTextPart {
  type: "text";
  text: string;
  cache_control?: { type: "ephemeral" };
}

export interface BuildOpenAIRequestOptions {
  /**
   * Attach explicit `cache_control: { type: "ephemeral" }` multipart blocks
   * (used for OpenRouter when targeting Anthropic/Gemini models).
   * OpenAI / DeepSeek / Grok cache prefixes automatically without breakpoints.
   */
  explicitCacheControl?: boolean;
  useMaxCompletionTokens?: boolean;
}

function mapFinishReason(
  reason: string | null | undefined,
  hasToolCalls: boolean,
): StopReason {
  if (reason === "length") return "max_tokens";
  if (reason === "tool_calls" || (hasToolCalls && (!reason || reason === "stop"))) {
    return "tool_use";
  }
  if (reason === "stop") return "end_turn";
  return "other";
}

function safeParseJsonArguments(raw: string): unknown {
  const trimmed = raw.trim();
  if (!trimmed) return {};
  try {
    return JSON.parse(trimmed);
  } catch {
    // Return raw payload so Zod validation in the loop surfaces a clean
    // `is_error: true` tool result and lets the model retry with valid JSON.
    return { __invalidJson: trimmed };
  }
}

/**
 * Pure wire-format translator for OpenAI Chat Completions–compatible APIs
 * (OpenRouter, OpenAI, Ollama, Groq, Together, LM Studio, vLLM).
 */
export function buildOpenAIRequest(
  request: ModelTurnRequest,
  options: BuildOpenAIRequestOptions = {},
): ChatCompletionCreateParamsStreaming {
  const useExplicitCache =
    request.promptCaching && Boolean(options.explicitCacheControl);

  const messages: ChatCompletionMessageParam[] = [];

  // 1. System prompt
  if (request.system) {
    if (useExplicitCache) {
      const part: CacheableTextPart = {
        type: "text",
        text: request.system,
        cache_control: { type: "ephemeral" },
      };
      messages.push({
        role: "system",
        content: [part] as unknown as ChatCompletionMessageParam["content"] & string,
      } as ChatCompletionMessageParam);
    } else {
      messages.push({ role: "system", content: request.system });
    }
  }

  // 2. Conversation history
  for (const msg of request.messages) {
    if (msg.role === "user") {
      messages.push({ role: "user", content: msg.content });
    } else if (msg.role === "assistant") {
      messages.push({
        role: "assistant",
        content: msg.text || null,
        ...(msg.toolCalls.length > 0
          ? {
              tool_calls: msg.toolCalls.map((call) => ({
                id: call.id,
                type: "function" as const,
                function: {
                  name: call.name,
                  arguments: JSON.stringify(call.input ?? {}),
                },
              })),
            }
          : {}),
      });
    } else if (msg.role === "tool_results") {
      // OpenAI Chat Completions requires all `role: "tool"` messages to be contiguous
      // immediately following the assistant `tool_calls` message, and does NOT accept
      // `image_url` parts inside `role: "tool"`. Emit text-only `role: "tool"` messages
      // first, then append a single synthetic `role: "user"` message carrying any images.
      const pendingImages: Array<{
        mediaType: ImageMediaType;
        data: string;
        label: string;
      }> = [];

      for (const result of msg.results) {
        if (Array.isArray(result.output)) {
          for (const block of result.output) {
            if (block.type === "image") {
              pendingImages.push({
                mediaType: block.mediaType,
                data: block.data,
                label: block.path ?? result.name,
              });
            }
          }
        }
        messages.push({
          role: "tool",
          tool_call_id: result.toolCallId,
          content: formatToolOutputText(result.output),
        });
      }

      if (pendingImages.length > 0) {
        const parts: ChatCompletionContentPart[] = pendingImages.map((img) => ({
          type: "image_url",
          image_url: {
            url: `data:${img.mediaType};base64,${img.data}`,
          },
        }));
        const labels = pendingImages.map((img) => img.label).join(", ");
        // Place trailing text part AFTER `image_url` parts so explicit cache_control
        // breakpoints (OpenRouter -> Claude/Gemini) cache the image payload too.
        parts.push({
          type: "text",
          text: `Attached ${pendingImages.length} image${pendingImages.length === 1 ? "" : "s"} from tool output above (${labels}).`,
        });
        messages.push({
          role: "user",
          content: parts,
        });
      }
    }
  }

  // 3. Rolling cache breakpoint on the last user/tool message (for explicit-cache gateways like OpenRouter -> Claude/Gemini)
  if (useExplicitCache) {
    for (let i = messages.length - 1; i >= 0; i--) {
      const msg = messages[i];
      if (!msg || (msg.role !== "user" && msg.role !== "tool")) {
        continue;
      }
      if (typeof msg.content === "string") {
        const part: CacheableTextPart = {
          type: "text",
          text: msg.content,
          cache_control: { type: "ephemeral" },
        };
        messages[i] = {
          ...msg,
          content: [part],
        } as ChatCompletionMessageParam;
        break;
      }
      if (Array.isArray(msg.content)) {
        const cloned = [...msg.content];
        for (let j = cloned.length - 1; j >= 0; j--) {
          const part = cloned[j];
          if (part && part.type === "text") {
            cloned[j] = {
              ...part,
              cache_control: { type: "ephemeral" },
            } as unknown as (typeof cloned)[number];
            messages[i] = {
              ...msg,
              content: cloned,
            } as ChatCompletionMessageParam;
            break;
          }
        }
        break;
      }
    }
  }

  // 4. Tools
  const tools: ChatCompletionTool[] = request.tools.map((tool) => ({
    type: "function",
    function: {
      name: tool.name,
      description: tool.description,
      parameters: toToolJsonSchema(tool),
    },
  }));

  return {
    model: request.model,
    ...(options.useMaxCompletionTokens
      ? { max_completion_tokens: request.maxTokens }
      : { max_tokens: request.maxTokens }),
    messages,
    ...(tools.length > 0 ? { tools } : {}),
    stream: true,
    // Request token & cache usage metrics on the final stream chunk
    stream_options: { include_usage: true },
  };
}

export interface OpenAICompatibleProviderOptions {
  id: string;
  apiKey: string;
  baseURL?: string;
  defaultHeaders?: Record<string, string>;
  useMaxCompletionTokens?: boolean;
  /**
   * Controls whether explicit `cache_control: { type: "ephemeral" }` blocks are added.
   * Pass a predicate for multi-vendor gateways like OpenRouter where only certain
   * upstream model families (Anthropic, Google) use explicit cache breakpoints.
   */
  explicitCacheControl?: boolean | ((model: string) => boolean);
}

export function createOpenAICompatibleProvider(
  options: OpenAICompatibleProviderOptions,
): LLMProvider {
  const client = new OpenAI({
    apiKey: options.apiKey,
    baseURL: options.baseURL,
    defaultHeaders: options.defaultHeaders,
  });

  return {
    id: options.id,

    async listModels(listOptions?: { signal?: AbortSignal }): Promise<string[]> {
      const page = await client.models.list(
        listOptions?.signal ? { signal: listOptions.signal } : undefined,
      );
      return page.data.map((m) => m.id).sort();
    },

    streamTurn: normalizeStreamTimeouts(OpenAI.APIConnectionTimeoutError, async function* (request) {
      const explicitCacheControl =
        typeof options.explicitCacheControl === "function"
          ? options.explicitCacheControl(request.model)
          : Boolean(options.explicitCacheControl);

      const params = buildOpenAIRequest(request, {
        explicitCacheControl,
        useMaxCompletionTokens: options.useMaxCompletionTokens,
      });
      const stream = await client.chat.completions.create(params, {
        signal: request.signal,
      });

      let text = "";
      let finishReason: string | null | undefined;
      const toolCallAccumulator = new Map<
        number,
        { id: string; name: string; argumentsJson: string }
      >();

      let usage: TokenUsage = {
        inputTokens: 0,
        promptTokens: 0,
        outputTokens: 0,
        cacheReadTokens: 0,
        cacheWriteTokens: 0,
        unreported: [...TOKEN_USAGE_FIELDS],
      };

      for await (const chunk of stream) {
        const choice = chunk.choices[0];
        if (choice) {
          if (choice.finish_reason) {
            finishReason = choice.finish_reason;
          }

          const delta = choice.delta;
          if (delta.content) {
            text += delta.content;
            yield { type: "text_delta", text: delta.content };
          }

          // OpenAI streams tool calls as incremental argument JSON chunks keyed by index
          if (delta.tool_calls) {
            for (const part of delta.tool_calls) {
              const existing = toolCallAccumulator.get(part.index) ?? {
                id: "",
                name: "",
                argumentsJson: "",
              };
              if (part.id) existing.id = part.id;
              if (part.function?.name) existing.name += part.function.name;
              if (part.function?.arguments) {
                existing.argumentsJson += part.function.arguments;
              }
              toolCallAccumulator.set(part.index, existing);
            }
          }
        }

        if (chunk.usage) {
          const details = chunk.usage.prompt_tokens_details as
            | { cached_tokens?: number; cache_write_tokens?: number }
            | undefined;
          const fields = {
            inputTokens: chunk.usage.prompt_tokens,
            // OpenAI-compatible prompt_tokens already includes cached tokens.
            promptTokens: chunk.usage.prompt_tokens,
            outputTokens: chunk.usage.completion_tokens,
            cacheReadTokens: details?.cached_tokens,
            cacheWriteTokens: details?.cache_write_tokens,
          };
          const unreported = TOKEN_USAGE_FIELDS.filter((field) => fields[field] == null);
          usage = {
            inputTokens: fields.inputTokens ?? 0,
            promptTokens: fields.promptTokens ?? 0,
            outputTokens: fields.outputTokens ?? 0,
            cacheReadTokens: fields.cacheReadTokens ?? 0,
            cacheWriteTokens: fields.cacheWriteTokens ?? 0,
            ...(unreported.length > 0 ? { unreported } : {}),
          };
        }
      }

      // The SDK may end iteration normally when the request is cancelled.
      request.signal?.throwIfAborted();

      const toolCalls: ToolCall[] = [...toolCallAccumulator.entries()]
        .sort(([a], [b]) => a - b)
        .map(([idx, acc]) => ({
          id: acc.id || `call_${idx}`,
          name: acc.name,
          input: safeParseJsonArguments(acc.argumentsJson),
        }));

      const assistantMessage: Extract<Message, { role: "assistant" }> = {
        role: "assistant",
        text,
        toolCalls,
      };

      yield {
        type: "response_complete",
        assistantMessage,
        stopReason: mapFinishReason(finishReason, toolCalls.length > 0),
        usage,
      };
    }),
  };
}
