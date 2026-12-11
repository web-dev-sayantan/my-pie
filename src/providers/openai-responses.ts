import { createHash } from "node:crypto";
import OpenAI from "openai";
import type {
  FunctionTool,
  ResponseCreateParamsStreaming,
  ResponseFunctionToolCall,
  ResponseInput,
  ResponseOutputItem,
  ResponseOutputMessage,
  ResponseReasoningItem,
  ResponseStreamEvent,
  ResponseUsage,
} from "openai/resources/responses/responses";
import { toToolJsonSchema } from "../tools.js";
import { normalizeStreamTimeouts } from "./stream-timeouts.js";
import {
  TOKEN_USAGE_FIELDS,
  type LLMProvider,
  type Message,
  type ModelTurnRequest,
  type ToolCall,
  type TokenUsage,
} from "../types.js";

const providerId = "openai-responses";
type AssistantMessage = Extract<Message, { role: "assistant" }>;
type NativeItem = ResponseFunctionToolCall | ResponseOutputMessage | ResponseReasoningItem;

function savedItems(message: AssistantMessage, prefix: string): NativeItem[] | undefined {
  const meta = message.providerMeta?.[providerId];
  if (!meta || typeof meta !== "object" || !("prefix" in meta) || meta.prefix !== prefix) return;
  if ("items" in meta && Array.isArray(meta.items)) return meta.items;
}

/**
 * Replay a native item batch only when the same model and exact preceding
 * request are available. Changed or compacted history uses canonical items.
 */
function buildRequest(request: ModelTurnRequest, scope: string): {
  params: ResponseCreateParamsStreaming;
  prefix: string;
} {
  const tools: FunctionTool[] = request.tools.map((tool) => ({
    type: "function",
    name: tool.name,
    description: tool.description,
    parameters: toToolJsonSchema(tool),
    strict: false, // The harness validates these schemas at the tool seam.
  }));
  const hash = createHash("sha256");
  hash.update(JSON.stringify([scope, request.model, request.system, tools]));
  const input: ResponseInput = [];

  function append(item: ResponseInput[number]) {
    input.push(item);
    hash.update("\n" + JSON.stringify(item));
  }

  for (const message of request.messages) {
    if (message.role === "user") {
      append({ role: "user", content: message.content });
    } else if (message.role === "assistant") {
      const native = message.providerMeta && savedItems(message, hash.copy().digest("hex"));
      if (native) {
        for (const item of native) append(item);
        continue;
      }
      if (message.text) append({ role: "assistant", content: message.text });
      for (const call of message.toolCalls) {
        append({
          type: "function_call",
          call_id: call.id,
          name: call.name,
          arguments: JSON.stringify(call.input ?? {}),
        });
      }
    } else {
      for (const result of message.results) {
        const output = typeof result.output === "string" ? result.output : result.output.map((block) =>
          block.type === "text"
            ? { type: "input_text" as const, text: block.text }
            : { type: "input_image" as const, detail: "auto" as const, image_url: `data:${block.mediaType};base64,${block.data}` },
        );
        append({ type: "function_call_output", call_id: result.toolCallId, output });
      }
    }
  }

  return {
    prefix: hash.digest("hex"),
    params: {
      model: request.model,
      instructions: request.system,
      input,
      tools,
      max_output_tokens: request.maxTokens,
      store: false,
      include: ["reasoning.encrypted_content"],
      stream: true,
    },
  };
}

function normalizeUsage(usage?: ResponseUsage | null): TokenUsage {
  const fields = {
    inputTokens: usage?.input_tokens,
    promptTokens: usage?.input_tokens,
    outputTokens: usage?.output_tokens,
    cacheReadTokens: usage?.input_tokens_details?.cached_tokens,
    cacheWriteTokens: usage?.input_tokens_details?.cache_write_tokens,
  };
  const unreported = TOKEN_USAGE_FIELDS.filter((field) => fields[field] == null);
  return {
    inputTokens: fields.inputTokens ?? 0,
    promptTokens: fields.promptTokens ?? 0,
    outputTokens: fields.outputTokens ?? 0,
    cacheReadTokens: fields.cacheReadTokens ?? 0,
    cacheWriteTokens: fields.cacheWriteTokens ?? 0,
    ...(unreported.length > 0 ? { unreported } : {}),
  };
}

function normalizeOutput(items: ResponseOutputItem[], prefix: string, incomplete: boolean): AssistantMessage {
  const text: string[] = [];
  const toolCalls: ToolCall[] = [];
  const native: NativeItem[] = [];
  for (const item of items) {
    if (item.type === "reasoning") {
      if (item.encrypted_content) {
        const { content: _content, ...opaque } = item;
        native.push(opaque);
      }
    } else if (item.type === "message") {
      for (const block of item.content) text.push(block.type === "output_text" ? block.text : block.refusal);
      native.push(item);
    } else if (item.type === "function_call") {
      if (incomplete) continue;
      let input: unknown;
      try {
        input = JSON.parse(item.arguments || "{}");
      } catch {
        throw new Error(`OpenAI Responses returned invalid JSON for tool call "${item.call_id}".`);
      }
      toolCalls.push({ id: item.call_id, name: item.name, input });
      native.push(item);
    } else if (!incomplete) {
      throw new Error(`OpenAI Responses returned unsupported output item "${item.type}".`);
    }
  }

  return {
    role: "assistant",
    text: text.join(""),
    toolCalls,
    ...(!incomplete && native.length > 0 ? { providerMeta: { [providerId]: { prefix, items: native } } } : {}),
  };
}

export function createOpenAIResponsesProvider(options: { apiKey: string; baseURL?: string }): LLMProvider {
  const client = new OpenAI({ apiKey: options.apiKey, baseURL: options.baseURL });
  const credential = createHash("sha256").update(options.apiKey).digest("hex");
  const scope = JSON.stringify([client.baseURL, client.organization, client.project, credential]);

  return {
    id: providerId,
    streamTurn: normalizeStreamTimeouts(OpenAI.APIConnectionTimeoutError, async function* (request) {
      const { params, prefix } = buildRequest(request, scope);
      request.signal?.throwIfAborted();
      const stream = await client.responses.create(params, { signal: request.signal });
      let terminal: Extract<ResponseStreamEvent, { type: "response.completed" | "response.incomplete" }> | undefined;
      const reasoning = new Map<number, ResponseReasoningItem>();
      for await (const event of stream) {
        request.signal?.throwIfAborted();
        if (event.type === "response.output_text.delta" || event.type === "response.refusal.delta") {
          yield { type: "text_delta", text: event.delta };
        } else if (event.type === "response.output_item.done" && event.item.type === "reasoning" && event.item.encrypted_content) {
          reasoning.set(event.output_index, event.item);
        } else if (event.type === "response.completed" || event.type === "response.incomplete") {
          terminal = event;
        } else if (event.type === "response.failed") {
          throw new Error(event.response.error?.message ?? "OpenAI Responses failed.");
        } else if (event.type === "error") {
          throw new Error(event.message);
        }
      }
      request.signal?.throwIfAborted();
      if (!terminal) throw new Error("OpenAI Responses stream ended without a terminal response.");
      const { response } = terminal;
      const incomplete = terminal.type === "response.incomplete";
      if (incomplete && response.incomplete_details?.reason !== "max_output_tokens") {
        throw new Error(`OpenAI Responses stopped early (${response.incomplete_details?.reason ?? "unknown reason"}).`);
      }
      const items = response.output.map((item, index) => item.type === "reasoning" ? reasoning.get(index) ?? item : item);
      const assistantMessage = normalizeOutput(items, prefix, incomplete);
      yield {
        type: "response_complete",
        assistantMessage,
        stopReason: incomplete ? "max_tokens" : assistantMessage.toolCalls.length > 0 ? "tool_use" : "end_turn",
        usage: normalizeUsage(response.usage),
      };
    }),
  };
}
