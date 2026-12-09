import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { EventEmitter } from "node:events";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { PassThrough } from "node:stream";
import { test, type TestContext } from "node:test";
import { fileURLToPath } from "node:url";
import { stripVTControlCharacters } from "node:util";
import { z } from "zod";
import {
  ContextTracker,
  IMAGE_TOKEN_ESTIMATE,
  compactMessages,
  estimateToolOutputTokens,
  findSafeSplitIndex,
  maskToolOutputs,
  parseCompactArgs,
  resolveContextWindow,
} from "./context.js";
import { runAgentLoop } from "./loop.js";
import {
  getProviderAvailability,
  loadModelCatalog,
  parseModelCatalog,
  resolveStartupSelection,
} from "./model-catalog.js";
import { buildAnthropicRequest, createAnthropicProvider } from "./providers/anthropic.js";
import { buildOpenAIRequest, createOpenAICompatibleProvider } from "./providers/openai-compatible.js";
import { isProviderId, openRouterUsesExplicitCache } from "./providers/registry.js";
import { SessionManager } from "./session.js";
import {
  InMemorySessionStore,
  SqliteSessionStore,
  type SessionEvent,
} from "./store.js";
import { ToolRegistry, createDefaultToolRegistry } from "./tool-registry.js";
import {
  MAX_BASH_OUTPUT_CHARS,
  createCoreTools,
  defineTool,
  detectImageMediaType,
} from "./tools.js";
import {
  formatToolOutputText,
  type LLMProvider,
  type LoopEvent,
  type Message,
  type ModelTurnRequest,
  type ProviderStreamEvent,
  type ToolContentBlock,
} from "./types.js";
import { createChalkRenderer } from "./ui/chalk-renderer.js";
import {
  countPhysicalRows,
  createPickerState,
  pickModelForProvider,
  pickProviderAndModel,
  reducePickerKey,
  renderPickerLines,
  runSelectPicker,
  stringDisplayWidth,
  truncateToPhysicalRows,
  type PickerInputStream,
} from "./ui/picker.js";
import { TerminalController } from "./ui/terminal.js";

/**
 * Notice how tiny a fake provider is now that `loop.ts` depends only on `LLMProvider`!
 */
function createMockProvider(
  id: string,
  scriptedTurns: ProviderStreamEvent[][],
): { provider: LLMProvider; requests: ModelTurnRequest[] } {
  const requests: ModelTurnRequest[] = [];
  let turnIndex = 0;

  const provider: LLMProvider = {
    id,
    async *streamTurn(request) {
      requests.push({
        ...request,
        messages: structuredClone(request.messages),
      });
      const events = scriptedTurns[turnIndex++];
      if (!events) {
        throw new Error(`Unexpected extra model turn #${turnIndex} on "${id}"`);
      }
      for (const event of events) {
        yield event;
      }
    },
  };

  return { provider, requests };
}

const ZERO_USAGE = {
  inputTokens: 100,
  promptTokens: 180,
  outputTokens: 20,
  cacheReadTokens: 80,
  cacheWriteTokens: 0,
};

async function verifyToolCallAndErrorRecovery() {
  const { provider, requests } = createMockProvider("mock-a", [
    [
      { type: "text_delta", text: "Let me " },
      { type: "text_delta", text: "check the workspace." },
      {
        type: "response_complete",
        assistantMessage: {
          role: "assistant",
          text: "Let me check the workspace.",
          toolCalls: [
            { id: "call_1", name: "read_file", input: { path: "package.json" } },
            {
              id: "call_2",
              name: "read_file",
              input: { path: "does-not-exist.txt" },
            },
          ],
        },
        stopReason: "tool_use",
        usage: ZERO_USAGE,
      },
    ],
    [
      { type: "text_delta", text: "Done!" },
      {
        type: "response_complete",
        assistantMessage: { role: "assistant", text: "Done!", toolCalls: [] },
        stopReason: "end_turn",
        usage: ZERO_USAGE,
      },
    ],
  ]);

  const messages: Message[] = [{ role: "user", content: "What files are here?" }];
  const events: LoopEvent[] = [];

  for await (const event of runAgentLoop({
    provider,
    model: "mock-model",
    system: "test",
    messages,
    tools: createCoreTools(process.cwd()),
  })) {
    events.push(event);
  }

  assert.equal(requests.length, 2, "Expected 2 model turns");
  assert.equal(messages.length, 4, "Expected user -> assistant -> tool_results -> assistant");

  const toolResultMsg = messages[2];
  assert.equal(toolResultMsg?.role, "tool_results");
  if (toolResultMsg?.role === "tool_results") {
    assert.equal(toolResultMsg.results[0]?.isError, false);
    assert.ok(
      formatToolOutputText(toolResultMsg.results[0]!.output).includes('"my-pie"'),
    );
    assert.equal(toolResultMsg.results[1]?.isError, true);
  }

  const streamed = events
    .filter((e) => e.type === "text_delta")
    .map((e) => e.text)
    .join("");
  assert.equal(streamed, "Let me check the workspace.Done!");
}

async function verifyMaxIterationsCap() {
  const toolTurn: ProviderStreamEvent[] = [
    {
      type: "response_complete",
      assistantMessage: {
        role: "assistant",
        text: "",
        toolCalls: [
          { id: "call_loop", name: "read_file", input: { path: "package.json" } },
        ],
      },
      stopReason: "tool_use",
      usage: ZERO_USAGE,
    },
  ];

  const { provider, requests } = createMockProvider("mock-loop", [toolTurn, toolTurn]);
  const events: LoopEvent[] = [];

  for await (const event of runAgentLoop({
    provider,
    model: "mock-model",
    system: "test",
    messages: [{ role: "user", content: "loop forever" }],
    tools: createCoreTools(process.cwd()),
    maxIterations: 2,
  })) {
    events.push(event);
  }

  assert.equal(requests.length, 2);
  assert.equal(events.at(-1)?.type, "max_iterations");
}

async function verifyMidConversationProviderSwitch() {
  const messages: Message[] = [{ role: "user", content: "Hi from turn 1" }];

  const mockA = createMockProvider("anthropic", [
    [
      {
        type: "response_complete",
        assistantMessage: { role: "assistant", text: "Hello from A", toolCalls: [] },
        stopReason: "end_turn",
        usage: ZERO_USAGE,
      },
    ],
  ]);

  for await (const _ of runAgentLoop({
    provider: mockA.provider,
    model: "claude-sonnet-4-5",
    system: "sys",
    messages,
    tools: [],
  })) {
    // consume
  }

  // Switch provider mid-conversation keeping the exact same `messages` history
  messages.push({ role: "user", content: "Now answer with provider B" });
  const mockB = createMockProvider("openrouter", [
    [
      {
        type: "response_complete",
        assistantMessage: { role: "assistant", text: "Hello from B", toolCalls: [] },
        stopReason: "end_turn",
        usage: ZERO_USAGE,
      },
    ],
  ]);

  for await (const _ of runAgentLoop({
    provider: mockB.provider,
    model: "openai/gpt-4.1",
    system: "sys",
    messages,
    tools: [],
  })) {
    // consume
  }

  assert.equal(mockB.requests[0]?.messages.length, 3);
  assert.equal(messages.length, 4);
}

function verifyAnthropicPromptCaching() {
  const tools = createCoreTools(process.cwd());
  const sampleMessages: Message[] = [
    { role: "user", content: "Read package.json" },
    {
      role: "assistant",
      text: "",
      toolCalls: [{ id: "call_1", name: "read_file", input: { path: "package.json" } }],
    },
    {
      role: "tool_results",
      results: [
        {
          toolCallId: "call_1",
          name: "read_file",
          output: '{"name":"my-pie"}',
          isError: false,
        },
      ],
    },
  ];

  const cachedReq = buildAnthropicRequest({
    model: "claude-sonnet-4-5",
    system: "You are a helpful coding assistant.",
    messages: sampleMessages,
    tools,
    maxTokens: 1024,
    promptCaching: true,
  });

  // 1. Last tool has ephemeral cache_control; earlier tools do not
  const lastTool = cachedReq.tools?.at(-1);
  assert.deepEqual(lastTool && "cache_control" in lastTool ? lastTool.cache_control : undefined, {
    type: "ephemeral",
  });
  const firstTool = cachedReq.tools?.[0];
  assert.equal(
    firstTool && "cache_control" in firstTool ? firstTool.cache_control : undefined,
    undefined,
  );

  // 2. System prompt block has ephemeral cache_control
  assert.ok(Array.isArray(cachedReq.system));
  assert.deepEqual(cachedReq.system[0]?.cache_control, { type: "ephemeral" });

  // 3. Rolling tail: last block of last user/tool_result message has ephemeral cache_control
  const lastWireMsg = cachedReq.messages.at(-1);
  assert.equal(lastWireMsg?.role, "user");
  assert.ok(Array.isArray(lastWireMsg?.content));
  const lastBlock = lastWireMsg.content.at(-1);
  assert.deepEqual(
    lastBlock && "cache_control" in lastBlock ? lastBlock.cache_control : undefined,
    { type: "ephemeral" },
  );

  // 4. Turning promptCaching off emits zero cache_control markers
  const uncachedReq = buildAnthropicRequest({
    model: "claude-sonnet-4-5",
    system: "You are a helpful coding assistant.",
    messages: sampleMessages,
    tools,
    maxTokens: 1024,
    promptCaching: false,
  });
  assert.equal(JSON.stringify(uncachedReq).includes("cache_control"), false);
}

function verifyOpenAICompatibleAndOpenRouterCaching() {
  const tools = createCoreTools(process.cwd());
  const sampleMessages: Message[] = [
    { role: "user", content: "Read package.json" },
    {
      role: "assistant",
      text: "",
      toolCalls: [{ id: "call_1", name: "read_file", input: { path: "package.json" } }],
    },
    {
      role: "tool_results",
      results: [
        {
          toolCallId: "call_1",
          name: "read_file",
          output: '{"name":"my-pie"}',
          isError: false,
        },
      ],
    },
  ];

  // OpenRouter routing to Claude -> explicit ephemeral cache_control enabled
  assert.equal(openRouterUsesExplicitCache("anthropic/claude-sonnet-4.5"), true);
  assert.equal(openRouterUsesExplicitCache("google/gemini-2.5-pro"), true);
  assert.equal(openRouterUsesExplicitCache("openai/gpt-4.1"), false);
  assert.equal(openRouterUsesExplicitCache("deepseek/deepseek-chat"), false);

  const openRouterClaudeReq = buildOpenAIRequest(
    {
      model: "anthropic/claude-sonnet-4.5",
      system: "System prompt",
      messages: sampleMessages,
      tools,
      maxTokens: 1024,
      promptCaching: true,
    },
    { explicitCacheControl: true },
  );

  assert.equal(openRouterClaudeReq.stream, true);
  assert.deepEqual(openRouterClaudeReq.stream_options, { include_usage: true });
  // System + last tool message should carry cache_control
  const systemMsg = openRouterClaudeReq.messages[0];
  assert.ok(Array.isArray(systemMsg?.content));
  assert.equal(JSON.stringify(systemMsg?.content).includes('"type":"ephemeral"'), true);

  const tailToolMsg = openRouterClaudeReq.messages.at(-1);
  assert.equal(tailToolMsg?.role, "tool");
  assert.ok(Array.isArray(tailToolMsg?.content));
  assert.equal(JSON.stringify(tailToolMsg?.content).includes('"type":"ephemeral"'), true);

  // OpenAI / OpenRouter targeting GPT -> automatic caching (no cache_control in payload)
  const openAIReq = buildOpenAIRequest(
    {
      model: "openai/gpt-4.1",
      system: "System prompt",
      messages: sampleMessages,
      tools,
      maxTokens: 1024,
      promptCaching: true,
    },
    { explicitCacheControl: false },
  );
  assert.equal(JSON.stringify(openAIReq).includes("cache_control"), false);
  assert.equal(openAIReq.messages.at(-1)?.role, "tool");
  assert.equal(typeof openAIReq.messages.at(-1)?.content, "string");
}

const streamRequest: ModelTurnRequest = {
  model: "fixture-model",
  system: "You can read workspace files.",
  messages: [{ role: "user", content: "Read package.json." }],
  tools: createCoreTools().filter((tool) => tool.name === "read_file"),
  maxTokens: 128,
  promptCaching: true,
};

const anthropicTextFrames = [
  {
    type: "message_start",
    message: {
      id: "msg_fixture",
      type: "message",
      role: "assistant",
      model: streamRequest.model,
      content: [],
      stop_reason: null,
      stop_sequence: null,
      usage: {
        input_tokens: 12,
        output_tokens: 1,
        cache_read_input_tokens: 30,
        cache_creation_input_tokens: 8,
      },
    },
  },
  { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
  { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "Reading " } },
];

const openAITextChunk = {
  choices: [{ index: 0, delta: { role: "assistant", content: "Reading " }, finish_reason: null }],
};

const anthropicNextTextFrame = {
  type: "content_block_delta",
  index: 0,
  delta: { type: "text_delta", text: "the file." },
};

function anthropicFrame(event: { type: string } & Record<string, unknown>): string {
  return `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`;
}

function openAIFrame(chunk: Record<string, unknown>): string {
  const message = {
    id: "chatcmpl_fixture",
    object: "chat.completion.chunk",
    created: 1,
    model: streamRequest.model,
    ...chunk,
  };
  return `data: ${JSON.stringify(message)}\n\n`;
}

const streamHeaders = { "content-type": "text/event-stream" };
const fixtureKey = "fixture-key";

function createAnthropicFixtureProvider() {
  return createAnthropicProvider({
    apiKey: fixtureKey,
    baseURL: "https://anthropic.fixture.invalid",
  });
}

function createOpenAIFixtureProvider() {
  return createOpenAICompatibleProvider({
    id: "openai-compatible-fixture",
    apiKey: fixtureKey,
    baseURL: "https://openai.fixture.invalid/v1",
  });
}

async function verifyAnthropicStream(t: TestContext) {
  const frames = [
    ...anthropicTextFrames,
    anthropicNextTextFrame,
    { type: "content_block_stop", index: 0 },
    {
      type: "content_block_start",
      index: 1,
      content_block: { type: "tool_use", id: "toolu_read", name: "read_file", input: {} },
    },
    { type: "content_block_delta", index: 1, delta: { type: "input_json_delta", partial_json: '{"pa' } },
    { type: "content_block_delta", index: 1, delta: { type: "input_json_delta", partial_json: 'th":"package.json"}' } },
    { type: "content_block_stop", index: 1 },
    {
      type: "message_delta",
      delta: { stop_reason: "tool_use", stop_sequence: null },
      usage: { output_tokens: 7 },
    },
    { type: "message_stop" },
  ].map(anthropicFrame);
  t.mock.method(globalThis, "fetch", async () => new Response(frames.join(""), { headers: streamHeaders }));

  const events: ProviderStreamEvent[] = [];
  for await (const event of createAnthropicFixtureProvider().streamTurn(streamRequest)) {
    events.push(event);
  }

  assert.deepEqual(events, [
    { type: "text_delta", text: "Reading " },
    { type: "text_delta", text: "the file." },
    {
      type: "response_complete",
      assistantMessage: {
        role: "assistant",
        text: "Reading the file.",
        toolCalls: [{ id: "toolu_read", name: "read_file", input: { path: "package.json" } }],
      },
      stopReason: "tool_use",
      usage: {
        inputTokens: 12,
        promptTokens: 50,
        outputTokens: 7,
        cacheReadTokens: 30,
        cacheWriteTokens: 8,
      },
    },
  ]);
}

async function verifyOpenAICompatibleStream(t: TestContext) {
  const frames = [
    openAITextChunk,
    {
      choices: [{
        index: 0,
        delta: {
          content: "the files.",
          tool_calls: [{ index: 1, id: "call_second", type: "function", function: { name: "read_", arguments: '{"pa' } }],
        },
        finish_reason: null,
      }],
    },
    {
      choices: [{
        index: 0,
        delta: {
          tool_calls: [
            { index: 0, id: "call_first", type: "function", function: { name: "read_file", arguments: '{"path":"package.json"}' } },
            { index: 1, function: { name: "file", arguments: 'th":"tsconfig.json"}' } },
          ],
        },
        finish_reason: null,
      }],
    },
    { choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }] },
    {
      choices: [],
      usage: {
        prompt_tokens: 50,
        completion_tokens: 9,
        total_tokens: 59,
        prompt_tokens_details: { cached_tokens: 30, cache_write_tokens: 8 },
      },
    },
  ].map(openAIFrame);
  const body = frames.join("") + "data: [DONE]\n\n";
  t.mock.method(globalThis, "fetch", async () => new Response(body, { headers: streamHeaders }));

  const events: ProviderStreamEvent[] = [];
  for await (const event of createOpenAIFixtureProvider().streamTurn(streamRequest)) {
    events.push(event);
  }

  assert.deepEqual(events, [
    { type: "text_delta", text: "Reading " },
    { type: "text_delta", text: "the files." },
    {
      type: "response_complete",
      assistantMessage: {
        role: "assistant",
        text: "Reading the files.",
        toolCalls: [
          { id: "call_first", name: "read_file", input: { path: "package.json" } },
          { id: "call_second", name: "read_file", input: { path: "tsconfig.json" } },
        ],
      },
      stopReason: "tool_use",
      usage: {
        inputTokens: 50,
        promptTokens: 50,
        outputTokens: 9,
        cacheReadTokens: 30,
        cacheWriteTokens: 8,
      },
    },
  ]);
}

async function verifyProviderStreamAbort(
  t: TestContext,
  createProvider: () => LLMProvider,
  firstFrames: string,
) {
  let transportSignal: AbortSignal | null | undefined;
  const fetchFixture: typeof fetch = async (_input, init) => {
    const signal = init?.signal;
    assert.ok(signal, "SDK must supply a transport abort signal");
    transportSignal = signal;
    const body = new ReadableStream<Uint8Array>({
      start(stream) {
        stream.enqueue(new TextEncoder().encode(firstFrames));
        // Leave the response open until the SDK cancels the underlying request.
        signal.addEventListener("abort", () => stream.error(signal.reason), { once: true });
      },
    });
    return new Response(body, { headers: streamHeaders });
  };
  t.mock.method(globalThis, "fetch", fetchFixture);

  const controller = new AbortController();
  const stream = createProvider().streamTurn({ ...streamRequest, signal: controller.signal });
  try {
    assert.deepEqual(await stream.next(), {
      done: false,
      value: { type: "text_delta", text: "Reading " },
    });
    assert.equal(transportSignal?.aborted, false);
    controller.abort();
    assert.equal(transportSignal?.aborted, true, "Cancellation must reach the active response");
    await assert.rejects(stream.next(), /abort/i);
  } finally {
    await stream.return();
  }
}

async function verifyHybridDeferredToolsPreserveCache() {
  const registry = new ToolRegistry();
  for (const tool of createCoreTools(process.cwd())) {
    registry.eager(tool);
  }
  registry.deferred(
    defineTool({
      name: "add_numbers",
      description: "Add two numbers together.",
      inputSchema: z.object({ a: z.number(), b: z.number() }),
      execute: ({ a, b }) => String(a + b),
    }),
    "math",
  );

  const tools = registry.toLoopTools();
  const toolNames = tools.map((t) => t.name);
  assert.ok(toolNames.includes("read_file"));
  assert.ok(toolNames.includes("tool_search"));
  assert.ok(toolNames.includes("tool_call"));
  assert.equal(toolNames.includes("add_numbers"), false, "Deferred tool must not be eager");
  assert.ok(registry.deferredSummary().includes("math: add_numbers"));

  const { provider, requests } = createMockProvider("mock-hybrid", [
    // Turn 1: discover deferred tool schema via tool_search
    [
      {
        type: "response_complete",
        assistantMessage: {
          role: "assistant",
          text: "",
          toolCalls: [{ id: "c1", name: "tool_search", input: { query: "math" } }],
        },
        stopReason: "tool_use",
        usage: ZERO_USAGE,
      },
    ],
    // Turn 2: call deferred tool (one valid, one invalid to test Zod validation inside tool_call)
    [
      {
        type: "response_complete",
        assistantMessage: {
          role: "assistant",
          text: "",
          toolCalls: [
            {
              id: "c2",
              name: "tool_call",
              input: { name: "add_numbers", arguments: { a: 2, b: 3 } },
            },
            {
              id: "c3",
              name: "tool_call",
              input: { name: "add_numbers", arguments: { a: "not-a-number" } },
            },
          ],
        },
        stopReason: "tool_use",
        usage: ZERO_USAGE,
      },
    ],
    // Turn 3: final answer
    [
      {
        type: "response_complete",
        assistantMessage: { role: "assistant", text: "2 + 3 = 5", toolCalls: [] },
        stopReason: "end_turn",
        usage: ZERO_USAGE,
      },
    ],
  ]);

  const messages: Message[] = [{ role: "user", content: "Add 2 and 3" }];
  for await (const _ of runAgentLoop({
    provider,
    model: "mock-model",
    system: registry.deferredSummary(),
    messages,
    tools,
  })) {
    // consume
  }

  assert.equal(requests.length, 3);

  // Critical prompt-cache invariant: wire tools array is byte-for-byte identical on every turn!
  const wireToolsByTurn = requests.map((req) =>
    JSON.stringify(buildAnthropicRequest(req).tools),
  );
  assert.equal(wireToolsByTurn[0], wireToolsByTurn[1]);
  assert.equal(wireToolsByTurn[1], wireToolsByTurn[2]);

  // Verify tool_search returned the schema and tool_call executed + validated args
  const searchResults = messages[2];
  assert.equal(searchResults?.role, "tool_results");
  if (searchResults?.role === "tool_results") {
    assert.ok(
      formatToolOutputText(searchResults.results[0]!.output).includes(
        '"name": "add_numbers"',
      ),
    );
  }

  const callResults = messages[4];
  assert.equal(callResults?.role, "tool_results");
  if (callResults?.role === "tool_results") {
    assert.equal(callResults.results[0]?.output, "5");
    assert.equal(callResults.results[0]?.isError, false);
    assert.equal(callResults.results[1]?.isError, true);
  }
}

async function verifyCoreFileTools() {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-test-"));
  try {
    const tools = createCoreTools(tmpDir);
    const byName = new Map(tools.map((t) => [t.name, t]));

    const ctx = { cwd: tmpDir };

    await byName.get("write_file")!.execute(
      {
        path: "notes/hello.txt",
        content: "alpha\nbeta\ngamma\n",
      },
      ctx,
    );

    await byName.get("edit_file")!.execute(
      {
        path: "notes/hello.txt",
        target: "beta",
        replacement: "BETA_EDITED",
        replaceAll: false,
      },
      ctx,
    );

    const content = await byName
      .get("read_file")!
      .execute({ path: "notes/hello.txt" }, ctx);
    assert.equal(content, "alpha\nBETA_EDITED\ngamma\n");

    const grepResult = await byName.get("grep")!.execute(
      {
        query: "beta_edited",
        path: ".",
        caseSensitive: false,
      },
      ctx,
    );
    assert.ok(
      formatToolOutputText(grepResult).includes("notes/hello.txt:2: BETA_EDITED"),
    );

    await assert.rejects(
      async () =>
        byName.get("read_file")!.execute({ path: "../outside.txt" }, ctx),
      /escapes workspace root/,
    );
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
}

function verifyChalkRenderer() {
  const outChunks: string[] = [];
  const errChunks: string[] = [];
  const renderer = createChalkRenderer({
    out: { write: (s) => outChunks.push(s) },
    err: { write: (s) => errChunks.push(s) },
  });

  renderer.renderBanner({
    providerId: "omlx",
    model: "qwen2.5-coder",
    promptCaching: true,
    exposedToolCount: 7,
    contextWindow: 32_768,
  });
  renderer.renderEvent({ type: "iteration_start", iteration: 1 });
  renderer.renderEvent({ type: "text_delta", text: "Checking " });
  renderer.renderEvent({ type: "text_delta", text: "files." });
  renderer.renderEvent({
    type: "tool_start",
    id: "c1",
    name: "read_file",
    input: { path: "package.json" },
  });
  renderer.renderEvent({
    type: "tool_end",
    id: "c1",
    name: "read_file",
    output: "\x1b[31mline 1\x1b[0m\n  line 2\nline 3\nline 4\nline 5\n",
    isError: false,
  });
  renderer.renderEvent({
    type: "compaction",
    stage: "mask_tools",
    beforeTokens: 28_000,
    afterTokens: 6_400,
    clearedToolResults: 4,
    summarizedMessages: 0,
  });
  renderer.renderEvent({
    type: "turn_end",
    stopReason: "end_turn",
    usage: {
      inputTokens: 120,
      promptTokens: 1520,
      outputTokens: 30,
      cacheReadTokens: 1400,
      cacheWriteTokens: 0,
    },
    context: { usedTokens: 1550, limitTokens: 32_768, percent: 5 },
  });
  // Verify mid-stream error flushes line state cleanly before next delta
  renderer.renderEvent({ type: "text_delta", text: "partial stream" });
  renderer.renderError("Connection refused");
  renderer.renderEvent({ type: "text_delta", text: "fresh turn" });
  renderer.renderModels("omlx", ["qwen2.5-coder", "llama-3.3"], "qwen2.5-coder");
  renderer.renderSessions(
    [
      {
        id: "ses_111111111111",
        title: "Refactor auth flow",
        cwd: "/tmp/repo",
        providerId: "omlx",
        model: "qwen2.5-coder",
        promptCaching: true,
        contextWindowOverride: null,
        status: "idle",
        messageCount: 6,
        lastSeq: 14,
        createdAt: "2026-12-08T10:00:00.000Z",
        updatedAt: "2026-12-08T10:05:00.000Z",
      },
    ],
    "ses_111111111111",
  );

  const stdoutText = outChunks.join("");
  const stderrText = errChunks.join("");
  assert.ok(stdoutText.includes("my-pie"));
  assert.ok(stdoutText.includes("Checking files."));
  assert.ok(stdoutText.includes("read_file"));
  assert.ok(stdoutText.includes("(5 lines)"));
  assert.ok(stdoutText.includes("  line 2"), "Indentation should be preserved in preview");
  assert.ok(stdoutText.includes("(+2 more lines)"));
  assert.equal(stdoutText.includes("\x1b[31m"), false, "Raw ANSI in tool output must be stripped");
  assert.ok(stdoutText.includes("cache read 1,400"));
  assert.ok(stdoutText.includes("compacted [mask_tools]"));
  assert.ok(stdoutText.includes("ctx 1.6k/32.8k (5%)"));
  assert.ok(stdoutText.includes("qwen2.5-coder"));
  assert.ok(stdoutText.includes("ses_111111111111"));
  assert.ok(stdoutText.includes("Refactor auth flow"));
  assert.ok(stdoutText.includes("partial stream\n"), "Mid-stream text must be flushed on error");
  assert.ok(stderrText.includes("Connection refused"));
  assert.ok(renderer.promptLabel().includes("you"));
}

function verifyTerminalMarkdown() {
  const chunks: string[] = [];
  const renderer = createChalkRenderer({
    out: { isTTY: true, columns: 40, write: (text) => chunks.push(text) },
    err: { write: (text) => chunks.push(text) },
  });
  const output = () => stripVTControlCharacters(chunks.join(""));
  const delta = (text: string) => renderer.renderEvent({ type: "text_delta", text });

  delta("## Che");
  delta("cklist\n\n- **Read");
  assert.match(output(), /\nChecklist\n/, "Completed lines appear before the turn ends");
  delta("y**\n\n``");
  delta('`ts\n  const sample = "**literal**";\n``');
  delta("`\n\n| Check | Result |\n| --- | --- |\n| Build | pass |");
  assert.match(output(), /\n- Ready\n/);
  assert.match(output(), /\n  const sample = "\*\*literal\*\*";\n/);
  assert.doesNotMatch(output(), /```|\| ---/);
  delta("\n\nBefore **tool**");
  renderer.renderEvent({
    type: "tool_start", id: "c1", name: "read_file", input: { path: "package.json" },
  });
  renderer.renderEvent({
    type: "tool_end", id: "c1", name: "read_file", output: "**file content**", isError: false,
  });
  assert.match(output(), /│ Build\s+│ pass\s+│[\s\S]*Before tool\n\n  ▸ read_file/);
  assert.match(output(), /✓ read_file → \*\*file content\*\*/);

  renderer.renderEvent({ type: "iteration_start", iteration: 2 });
  delta("Using `package.json`");
  renderer.renderEvent({
    type: "turn_end",
    stopReason: "end_turn",
    usage: { inputTokens: 12, promptTokens: 12, outputTokens: 3, cacheReadTokens: 0, cacheWriteTokens: 0 },
  });
  assert.match(output(), /assistant ›\nUsing package\.json\n  ↳ in 12/);

  // A cancelled turn can end without a closing fence or a turn_end event.
  delta("```ts\nconst partial = true;");
  renderer.renderInfo("Turn cancelled (history rolled back).");
  renderer.renderTurnSeparator();
  delta("## Retry\n\n- **Clean**");
  renderer.renderError("Connection refused");
  assert.match(output(), /const partial = true;\n• Turn cancelled/);
  assert.match(output(), /assistant ›\nRetry\n\n- Clean\n\nerror › Connection refused/);
  assert.equal(output().match(/const partial/g)?.length, 1);

  const redirected: string[] = [];
  const pipe = createChalkRenderer({ out: { isTTY: false, write: (text) => redirected.push(text) } });
  pipe.renderEvent({ type: "text_delta", text: "## Raw **Mark" });
  assert.ok(redirected.join("").endsWith("## Raw **Mark"), "Piped text appears immediately");
  pipe.renderEvent({ type: "text_delta", text: "down**\n" });
  pipe.renderTurnSeparator();
  assert.ok(redirected.join("").includes("## Raw **Markdown**\n"));
}

async function verifyAbortAndAtomicRollback() {
  // 1. Timeout aborts a hung stream cleanly
  const hungProvider: LLMProvider = {
    id: "mock-hung",
    async *streamTurn(request) {
      await new Promise<void>((_, reject) => {
        if (request.signal?.aborted) {
          reject(request.signal.reason);
          return;
        }
        request.signal?.addEventListener(
          "abort",
          () => reject(request.signal?.reason),
          { once: true },
        );
      });
    },
  };

  await assert.rejects(
    async () => {
      for await (const _ of runAgentLoop({
        provider: hungProvider,
        model: "mock",
        system: "sys",
        messages: [{ role: "user", content: "hang" }],
        tools: [],
        turnTimeoutMs: 30,
      })) {
        // wait
      }
    },
    (err: unknown) => err instanceof Error && err.name === "TimeoutError",
  );

  // 2. Iteration-2 failure after iteration-1 tool call rolls back cleanly to checkpoint
  const messages: Message[] = [
    { role: "user", content: "turn 1" },
    { role: "assistant", text: "ok", toolCalls: [] },
  ];
  const checkpoint = messages.length;
  messages.push({ role: "user", content: "turn 2" });

  let callCount = 0;
  const failOnSecondIteration: LLMProvider = {
    id: "mock-flaky",
    async *streamTurn() {
      callCount++;
      if (callCount === 1) {
        yield {
          type: "response_complete",
          assistantMessage: {
            role: "assistant",
            text: "",
            toolCalls: [{ id: "c1", name: "read_file", input: { path: "package.json" } }],
          },
          stopReason: "tool_use",
          usage: ZERO_USAGE,
        };
        return;
      }
      throw new Error("Simulated network drop on iteration 2");
    },
  };

  try {
    for await (const _ of runAgentLoop({
      provider: failOnSecondIteration,
      model: "mock",
      system: "sys",
      messages,
      tools: createCoreTools(process.cwd()),
    })) {
      // consume
    }
    assert.fail("Expected iteration 2 to throw");
  } catch {
    // At failure time, iteration 1 had already pushed assistant + tool_results
    assert.equal(messages.length, checkpoint + 3);
    assert.equal(messages.at(-1)?.role, "tool_results");
    // Atomic rollback restores the exact pre-turn transcript
    messages.length = checkpoint;
  }

  assert.equal(messages.length, 2);
  assert.equal(messages.at(-1)?.role, "assistant");
}

async function verifyContextTrackingAndCompaction() {
  // 1. Context window resolution defaults & overrides
  assert.equal(resolveContextWindow("anthropic", "claude-sonnet-4-5"), 200_000);
  assert.equal(resolveContextWindow("omlx", "qwen3-coder-30b"), 32_768);
  assert.equal(resolveContextWindow("omlx", "qwen3-coder-30b", 65_536), 65_536);

  // 2. Stage 1 observation masking: 1-line stubs with tool arg hints + recent-tail protection + idempotency
  const bigFile = "export const x = 1;\n".repeat(400); // ~8,000 chars
  const history: Message[] = [
    { role: "user", content: "Inspect src/a.ts" },
    {
      role: "assistant",
      text: "",
      toolCalls: [{ id: "t1", name: "read_file", input: { path: "src/a.ts" } }],
    },
    {
      role: "tool_results",
      results: [
        { toolCallId: "t1", name: "read_file", output: bigFile, isError: false },
      ],
    },
    { role: "assistant", text: "Read src/a.ts and found x = 1.", toolCalls: [] },
    { role: "user", content: "Now inspect src/b.ts" },
    {
      role: "assistant",
      text: "",
      toolCalls: [{ id: "t2", name: "read_file", input: { path: "src/b.ts" } }],
    },
    {
      role: "tool_results",
      results: [
        { toolCallId: "t2", name: "read_file", output: bigFile, isError: false },
      ],
    },
  ];

  // Auto mode keeps the latest tool_results message intact
  const maskedAuto = maskToolOutputs(history, { keepRecentToolMessages: 1 });
  assert.equal(maskedAuto.clearedCount, 1);
  const firstToolRes = maskedAuto.messages[2];
  assert.equal(firstToolRes?.role, "tool_results");
  if (firstToolRes?.role === "tool_results") {
    assert.ok(
      typeof firstToolRes.results[0]?.output === "string" &&
        firstToolRes.results[0].output.startsWith(
          '[cleared: read_file("src/a.ts")',
        ),
    );
    assert.equal(firstToolRes.results[0]?.toolCallId, "t1");
  }
  const latestToolRes = maskedAuto.messages[6];
  if (latestToolRes?.role === "tool_results") {
    assert.equal(latestToolRes.results[0]?.output, bigFile);
  }

  // Idempotent on second pass
  const maskedAgain = maskToolOutputs(maskedAuto.messages, { keepRecentToolMessages: 1 });
  assert.equal(maskedAgain.clearedCount, 0);

  // 3. Safe split index NEVER splits between assistant(toolCalls) and tool_results
  const splitIdx = findSafeSplitIndex(history, 2_500);
  assert.equal(history[splitIdx]?.role, "user");

  // 4. Two-stage escalation stops at Stage 1 (zero LLM calls) when masking drops below target
  const { provider: unusedProvider, requests: stage1Requests } = createMockProvider(
    "should-not-call",
    [],
  );
  const stage1Only = await compactMessages({
    provider: unusedProvider,
    model: "mock",
    system: "sys",
    tools: [],
    messages: history,
    limitTokens: 4_000,
    targetRatio: 0.7,
    keepRecentToolMessages: 0,
  });
  assert.equal(stage1Only.stage, "mask_tools");
  assert.equal(stage1Only.clearedToolResults, 2);
  assert.equal(stage1Requests.length, 0, "Stage 1 must not make any LLM calls");
  assert.ok(stage1Only.afterTokens < stage1Only.beforeTokens);

  // 5. Stage 2 escalation fires when text alone still exceeds target (and sees already-masked head!)
  const longDialogue: Message[] = [
    { role: "user", content: `Requirement: ${"a".repeat(2000)}` },
    {
      role: "assistant",
      text: "",
      toolCalls: [{ id: "t1", name: "read_file", input: { path: "src/a.ts" } }],
    },
    {
      role: "tool_results",
      results: [{ toolCallId: "t1", name: "read_file", output: bigFile, isError: false }],
    },
    { role: "assistant", text: `Analysis: ${"b".repeat(2000)}`, toolCalls: [] },
    { role: "user", content: "What should we do next?" },
  ];
  const { provider: summaryProvider, requests: summaryReqs } = createMockProvider(
    "mock-summarizer",
    [
      [
        {
          type: "response_complete",
          assistantMessage: {
            role: "assistant",
            text: "1. Goal: refactor src/a.ts\n5. Next: implement tests",
            toolCalls: [],
          },
          stopReason: "end_turn",
          usage: ZERO_USAGE,
        },
      ],
    ],
  );
  const escalated = await compactMessages({
    provider: summaryProvider,
    model: "mock",
    system: "sys",
    tools: [],
    messages: longDialogue,
    limitTokens: 1_500,
    targetRatio: 0.55,
    keepRecentToolMessages: 0,
  });
  assert.equal(escalated.stage, "llm_summary");
  assert.equal(escalated.clearedToolResults, 1);
  assert.ok(escalated.summarizedMessages >= 2);
  assert.equal(summaryReqs.length, 1);
  // Summarizer should receive the Stage-1 masked stub, NOT the raw 8KB file dump!
  const summaryInput =
    summaryReqs[0]?.messages[0]?.role === "user"
      ? summaryReqs[0].messages[0].content
      : "";
  assert.ok(summaryInput.includes('[cleared: read_file("src/a.ts")'));
  assert.equal(summaryInput.includes(bigFile), false);
  assert.equal(escalated.messages[0]?.role, "user");
  assert.equal(escalated.messages[1]?.role, "assistant");
  assert.equal(escalated.messages.at(-1)?.role, "user");

  // 6. Explicit --summarize on a single-turn conversation reports skippedSummaryReason cleanly
  const singleTurn: Message[] = [
    { role: "user", content: "Just one turn" },
    { role: "assistant", text: "Reply", toolCalls: [] },
  ];
  const unsplit = await compactMessages({
    provider: unusedProvider,
    model: "mock",
    system: "sys",
    tools: [],
    messages: singleTurn,
    limitTokens: 100,
    forceSummarize: true,
  });
  assert.equal(unsplit.changed, false);
  assert.ok(unsplit.skippedSummaryReason?.includes("at least 2 user turns"));

  // 7. Auto-compaction inside runAgentLoop keeps latest 2 tool_results by default,
  //    records compaction stats, and supports /restore via ContextTracker.restoreLastCompaction()
  const tracker = new ContextTracker(2_500);
  const threeToolTurns: Message[] = [
    ...history,
    { role: "assistant", text: "Read b.ts too.", toolCalls: [] },
    { role: "user", content: "Now inspect src/c.ts" },
    {
      role: "assistant",
      text: "",
      toolCalls: [{ id: "t3", name: "read_file", input: { path: "src/c.ts" } }],
    },
    {
      role: "tool_results",
      results: [{ toolCallId: "t3", name: "read_file", output: bigFile, isError: false }],
    },
  ];
  const liveMessages: Message[] = structuredClone(threeToolTurns);
  const { provider: loopProvider } = createMockProvider("mock-live", [
    [
      {
        type: "response_complete",
        assistantMessage: { role: "assistant", text: "All good.", toolCalls: [] },
        stopReason: "end_turn",
        usage: {
          inputTokens: 400,
          promptTokens: 400,
          outputTokens: 20,
          cacheReadTokens: 0,
          cacheWriteTokens: 0,
        },
      },
    ],
  ]);

  const events: LoopEvent[] = [];
  for await (const event of runAgentLoop({
    provider: loopProvider,
    model: "mock",
    system: "sys",
    messages: liveMessages,
    tools: [],
    contextTracker: tracker,
    // Omit keepRecentToolMessages to verify default = 2
    autoCompact: { thresholdRatio: 0.8, targetRatio: 5.0 },
  })) {
    events.push(event);
  }

  const compactEvt = events.find((e) => e.type === "compaction");
  assert.ok(compactEvt && compactEvt.type === "compaction");
  assert.equal(compactEvt.stage, "mask_tools");
  assert.equal(compactEvt.clearedToolResults, 1, "Default keepRecentToolMessages=2 clears 1 of 3 tool turns");

  const info = tracker.breakdown({ system: "sys", tools: [], messages: liveMessages });
  assert.equal(info.compactions.count, 1);
  assert.ok(info.compactions.tokensSaved > 0);
  assert.equal(info.canRestore, true);

  const restored = tracker.restoreLastCompaction();
  assert.ok(restored);
  assert.equal(restored.length, threeToolTurns.length);
  const restoredFirstTool = restored[2];
  assert.equal(
    restoredFirstTool?.role === "tool_results" ? restoredFirstTool.results[0]?.output : "",
    bigFile,
    "/restore must bring back the original unmasked tool output",
  );
  assert.equal(tracker.restoreLastCompaction(), null, "Snapshot is single-use");

  const turnEndEvt = events.find((e) => e.type === "turn_end");
  assert.ok(turnEndEvt && turnEndEvt.type === "turn_end" && turnEndEvt.context);
  assert.equal(turnEndEvt.context.usedTokens, 420);

  // 8. Atomic rollback restores BOTH messages AND ContextTracker state when a turn
  //    fails after auto-compaction has already fired in iteration 1
  const rollbackTracker = new ContextTracker(2_500);
  const rollbackMessages: Message[] = structuredClone(threeToolTurns);
  rollbackTracker.recordTurnUsage(
    {
      inputTokens: 2_100,
      promptTokens: 2_100,
      outputTokens: 100,
      cacheReadTokens: 0,
      cacheWriteTokens: 0,
    },
    rollbackMessages.length,
  );
  const preTurnMsgs = structuredClone(rollbackMessages);
  const preTurnState = rollbackTracker.snapshotState();
  rollbackMessages.push({ role: "user", content: "This turn will fail mid-flight" });

  const failingAfterCompact: LLMProvider = {
    id: "mock-fail-after-compact",
    async *streamTurn() {
      throw new Error("Simulated provider failure after auto-compaction");
    },
  };

  let sawCompactionBeforeFail = false;
  await assert.rejects(async () => {
    for await (const event of runAgentLoop({
      provider: failingAfterCompact,
      model: "mock",
      system: "sys",
      messages: rollbackMessages,
      tools: [],
      contextTracker: rollbackTracker,
      autoCompact: { thresholdRatio: 0.8, targetRatio: 5.0 },
    })) {
      if (event.type === "compaction") sawCompactionBeforeFail = true;
    }
  });

  assert.equal(sawCompactionBeforeFail, true);
  assert.equal(
    rollbackTracker.breakdown({ system: "sys", tools: [], messages: rollbackMessages })
      .compactions.count,
    1,
    "Before rollback, compaction was recorded",
  );

  // Perform the exact atomic rollback used by index.ts
  rollbackMessages.splice(0, rollbackMessages.length, ...preTurnMsgs);
  rollbackTracker.restoreState(preTurnState);

  const afterRollback = rollbackTracker.breakdown({
    system: "sys",
    tools: [],
    messages: rollbackMessages,
  });
  assert.equal(rollbackMessages.length, preTurnMsgs.length);
  assert.equal(afterRollback.compactions.count, 0, "Discarded compaction must not stay in stats");
  assert.equal(afterRollback.canRestore, false, "Failed turn must not leak into /restore snapshot");
  assert.equal(afterRollback.source, "exact+delta", "Exact baseline from previous turn preserved");
  assert.equal(afterRollback.totalTokens, 2_200);

  // 9. Strict /compact argument parsing rejects unknown flags & malformed flags cleanly
  assert.deepEqual(parseCompactArgs(""), { ok: true, forceSummarize: false });
  assert.deepEqual(parseCompactArgs("   "), { ok: true, forceSummarize: false });
  assert.deepEqual(parseCompactArgs("--summarize"), {
    ok: true,
    forceSummarize: true,
  });
  assert.deepEqual(parseCompactArgs("--summarize keep auth decisions"), {
    ok: true,
    forceSummarize: true,
    focus: "keep auth decisions",
  });
  assert.deepEqual(parseCompactArgs("  --summarize\tkeep db schema  "), {
    ok: true,
    forceSummarize: true,
    focus: "keep db schema",
  });
  assert.deepEqual(parseCompactArgs("keep auth decisions"), {
    ok: true,
    forceSummarize: true,
    focus: "keep auth decisions",
  });

  const unknownFlag = parseCompactArgs("--other");
  assert.equal(unknownFlag.ok, false);
  if (!unknownFlag.ok) {
    assert.ok(unknownFlag.error.includes('Unknown flag "--other"'));
  }

  const malformedFlag = parseCompactArgs("--summarizefoo");
  assert.equal(malformedFlag.ok, false);
  if (!malformedFlag.ok) {
    assert.ok(malformedFlag.error.includes('Unknown flag "--summarizefoo"'));
  }
}

async function verifyToolContextAndSignalAbort() {
  const dirA = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-ctx-a-"));
  const dirB = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-ctx-b-"));

  try {
    // 1. Unpinned core tools dynamically sandbox to ctx.cwd per call
    const sharedTools = createCoreTools();
    const byName = new Map(sharedTools.map((t) => [t.name, t]));
    await byName
      .get("write_file")!
      .execute({ path: "who.txt", content: "dir-A" }, { cwd: dirA });
    await byName
      .get("write_file")!
      .execute({ path: "who.txt", content: "dir-B" }, { cwd: dirB });

    assert.equal(
      await byName.get("read_file")!.execute({ path: "who.txt" }, { cwd: dirA }),
      "dir-A",
    );
    assert.equal(
      await byName.get("read_file")!.execute({ path: "who.txt" }, { cwd: dirB }),
      "dir-B",
    );

    // 2. Deferred tool via tool_call receives full ToolContext (cwd + sessionId + signal)
    let capturedCtx: { cwd: string; sessionId?: string; hasSignal: boolean } | null = null;
    const registry = new ToolRegistry().deferred(
      defineTool({
        name: "inspect_ctx",
        description: "Capture ToolContext",
        inputSchema: z.object({}),
        execute(_input, ctx) {
          capturedCtx = {
            cwd: ctx.cwd,
            sessionId: ctx.sessionId,
            hasSignal: ctx.signal !== undefined,
          };
          return "ok";
        },
      }),
      "debug",
    );

    const { provider } = createMockProvider("mock-ctx", [
      [
        {
          type: "response_complete",
          assistantMessage: {
            role: "assistant",
            text: "",
            toolCalls: [
              {
                id: "tc1",
                name: "tool_call",
                input: { name: "inspect_ctx", arguments: {} },
              },
            ],
          },
          stopReason: "tool_use",
          usage: ZERO_USAGE,
        },
      ],
      [
        {
          type: "response_complete",
          assistantMessage: { role: "assistant", text: "done", toolCalls: [] },
          stopReason: "end_turn",
          usage: ZERO_USAGE,
        },
      ],
    ]);

    const controller = new AbortController();
    for await (const _ of runAgentLoop({
      provider,
      model: "mock",
      system: "sys",
      messages: [{ role: "user", content: "check ctx" }],
      tools: registry.toLoopTools(),
      cwd: dirA,
      sessionId: "ses_ctx_test",
      signal: controller.signal,
    })) {
      // consume
    }

    assert.deepEqual(capturedCtx, {
      cwd: dirA,
      sessionId: "ses_ctx_test",
      hasSignal: true,
    });

    // 3. Aborting inside a tool re-throws instead of swallowing into isError ToolResult
    const abortController = new AbortController();
    const slowTool = defineTool({
      name: "slow_tool",
      description: "Waits until aborted",
      inputSchema: z.object({}),
      execute(_input, ctx) {
        return new Promise<string>((_, reject) => {
          ctx.signal?.addEventListener(
            "abort",
            () => reject(ctx.signal?.reason ?? new Error("Aborted")),
            { once: true },
          );
          setTimeout(() => abortController.abort(new Error("User cancelled")), 15);
        });
      },
    });

    const { provider: abortProvider } = createMockProvider("mock-tool-abort", [
      [
        {
          type: "response_complete",
          assistantMessage: {
            role: "assistant",
            text: "",
            toolCalls: [{ id: "tc_slow", name: "slow_tool", input: {} }],
          },
          stopReason: "tool_use",
          usage: ZERO_USAGE,
        },
      ],
    ]);

    await assert.rejects(async () => {
      for await (const _ of runAgentLoop({
        provider: abortProvider,
        model: "mock",
        system: "sys",
        messages: [{ role: "user", content: "run slow" }],
        tools: [slowTool],
        signal: abortController.signal,
      })) {
        // wait
      }
    }, /User cancelled/);
  } finally {
    await fs.rm(dirA, { recursive: true, force: true });
    await fs.rm(dirB, { recursive: true, force: true });
  }
}

async function verifyHybridSqliteStoreAndRestartSurvival() {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-sqlite-"));
  const dbPath = path.join(tmpDir, "sessions.db");
  const workDir = path.join(tmpDir, "workspace");
  await fs.mkdir(workDir, { recursive: true });
  await fs.writeFile(
    path.join(workDir, "big.txt"),
    Array.from({ length: 40 }, (_, i) => `line ${i + 1}: ${"x".repeat(30)}`).join("\n"),
    "utf8",
  );

  try {
    // Phase 1: Create session, run multi-iteration turn with streaming deltas + tool call, compact
    const store1 = new SqliteSessionStore(dbPath);
    const { provider: provider1 } = createMockProvider("mock-persist", [
      [
        { type: "text_delta", text: "Reading " },
        { type: "text_delta", text: "big.txt..." },
        {
          type: "response_complete",
          assistantMessage: {
            role: "assistant",
            text: "Reading big.txt...",
            toolCalls: [{ id: "c1", name: "read_file", input: { path: "big.txt" } }],
          },
          stopReason: "tool_use",
          usage: {
            inputTokens: 200,
            promptTokens: 200,
            outputTokens: 30,
            cacheReadTokens: 0,
            cacheWriteTokens: 0,
          },
        },
      ],
      [
        { type: "text_delta", text: "Done reading." },
        {
          type: "response_complete",
          assistantMessage: {
            role: "assistant",
            text: "Done reading.",
            toolCalls: [],
          },
          stopReason: "end_turn",
          usage: {
            inputTokens: 900,
            promptTokens: 900,
            outputTokens: 20,
            cacheReadTokens: 0,
            cacheWriteTokens: 0,
          },
        },
      ],
    ]);

    const manager1 = new SessionManager({
      store: store1,
      resolveProvider: () => provider1,
    });

    const session1 = manager1.createSession({
      provider: provider1,
      model: "mock-model",
      cwd: workDir,
    });

    const liveEvents: SessionEvent[] = [];
    const unsub = session1.subscribe((e) => liveEvents.push(e));

    const turn1 = await session1.sendMessage("Inspect big.txt for me");
    assert.equal(turn1.ok, true);
    unsub();

    // Ephemeral text_delta streamed live (seq === null), never stored in SQLite
    const liveDeltas = liveEvents.filter((e) => e.type === "text_delta");
    assert.equal(liveDeltas.length, 3);
    assert.ok(liveDeltas.every((e) => e.seq === null));

    const persistedAfterTurn1 = session1.getEvents();
    assert.equal(
      persistedAfterTurn1.some((e) => (e as { type: string }).type === "text_delta"),
      false,
      "Ephemeral text_delta must not bloat session_events",
    );
    assert.deepEqual(
      persistedAfterTurn1.map((e) => e.seq),
      persistedAfterTurn1.map((_, idx) => idx + 1),
      "Persisted event sequence numbers must be strictly monotonic starting at 1",
    );

    // Auto-title derived from first prompt
    assert.equal(session1.getRecord().title, "Inspect big.txt for me");

    // Manual compaction persists updated checkpoint AND /restore snapshot
    const compacted = await session1.compact({ keepRecentToolMessages: 0 });
    assert.equal(compacted.changed, true);
    assert.equal(compacted.stage, "mask_tools");
    assert.equal(session1.getContextBreakdown().canRestore, true);

    const savedId = session1.id;
    const seqBeforeRestart = session1.getRecord().lastSeq;
    await manager1.close();

    // Phase 2: Fresh process restart against the same SQLite DB
    const store2 = new SqliteSessionStore(dbPath);
    const { provider: provider2 } = createMockProvider("mock-persist", [
      [
        { type: "text_delta", text: "Resumed fine!" },
        {
          type: "response_complete",
          assistantMessage: {
            role: "assistant",
            text: "Resumed fine!",
            toolCalls: [],
          },
          stopReason: "end_turn",
          usage: ZERO_USAGE,
        },
      ],
    ]);

    const manager2 = new SessionManager({
      store: store2,
      resolveProvider: (id) => {
        assert.equal(id, "mock-persist");
        return provider2;
      },
    });

    const listed = manager2.listSessions();
    assert.equal(listed.length, 1);
    assert.equal(listed[0]?.id, savedId);
    assert.equal(listed[0]?.title, "Inspect big.txt for me");

    // Lookup by short hex prefix (without `ses_`)
    const resumed = manager2.getSession(savedId.slice(4, 10));
    assert.ok(resumed, "Should hydrate persisted session by unique prefix");
    assert.equal(resumed.id, savedId);
    assert.equal(resumed.cwd, path.resolve(workDir));
    assert.equal(resumed.getMessages().length, 4);
    assert.equal(
      resumed.getContextBreakdown().canRestore,
      true,
      "/restore snapshot must survive process restart",
    );

    // Verify /restore works after restart
    const restoreRes = resumed.restoreLastCompaction();
    assert.equal(restoreRes.restored, true);
    const restoredToolMsg = resumed.getMessages()[2];
    assert.equal(restoredToolMsg?.role, "tool_results");
    if (restoredToolMsg?.role === "tool_results") {
      assert.ok(
        formatToolOutputText(restoredToolMsg.results[0]!.output).includes(
          "line 40:",
        ),
      );
    }

    // Verify race-free `subscribe({ afterSeq })` replays missed events + live events
    const replayAndLive: SessionEvent[] = [];
    const unsub2 = resumed.subscribe((e) => replayAndLive.push(e), {
      afterSeq: seqBeforeRestart,
    });
    // Should already have received the `session_updated (restored)` event synchronously
    assert.equal(replayAndLive.length, 1);
    assert.equal(replayAndLive[0]?.type, "session_updated");
    assert.equal(replayAndLive[0]?.seq, seqBeforeRestart + 1);

    const turn2 = await resumed.sendMessage("Still remember?");
    assert.equal(turn2.ok, true);
    unsub2();

    const committedFromSub = replayAndLive.filter((e) => e.seq !== null);
    const seqs = committedFromSub.map((e) => e.seq as number);
    for (let i = 1; i < seqs.length; i++) {
      assert.equal(
        seqs[i],
        seqs[i - 1]! + 1,
        "No gaps or duplicate seqs across afterSeq replay -> live handoff",
      );
    }

    // Calling getSession again returns the exact same live instance
    assert.equal(manager2.getSession(savedId), resumed);

    await manager2.close();
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
}

async function verifySqliteCheckpointRollback() {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-checkpoint-"));
  const dbPath = path.join(tmpDir, "sessions.db");
  const sessionId = "ses_checkpoint_rollback";
  const turnId = "turn_checkpoint_rollback";

  try {
    let checkpointBefore: ReturnType<SqliteSessionStore["getSession"]>;
    let eventsBefore: ReturnType<SqliteSessionStore["getEvents"]>;
    const store = new SqliteSessionStore(dbPath);
    const contextTracker = new ContextTracker(8192).snapshotState();
    const patch = {
      title: "Completed turn",
      status: "idle",
      state: {
        messages: [
          { role: "user", content: "First prompt" },
          { role: "assistant", text: "First answer", toolCalls: [] },
        ],
        contextTracker,
      },
    } satisfies Parameters<SqliteSessionStore["commitCheckpoint"]>[1];
    const completion = { type: "turn_completed", turnId } as const;
    try {
      store.createSession({
        id: sessionId,
        title: "New session",
        cwd: tmpDir,
        providerId: "mock",
        model: "mock-1",
        promptCaching: true,
        contextWindowOverride: null,
        state: { messages: [], contextTracker },
      });
      store.beginRun(sessionId, {
        turnId,
        event: { type: "user_message", turnId, content: "First prompt" },
      });
      checkpointBefore = store.getSession(sessionId);
      assert.ok(checkpointBefore);
      eventsBefore = store.getEvents(sessionId);

      const fault = new DatabaseSync(dbPath);
      try {
        // Fail whichever write runs second, once the first is visible in SQLite.
        fault.exec(`
          CREATE TRIGGER reject_completed_checkpoint
          BEFORE UPDATE OF state_json ON sessions
          WHEN NEW.status = 'idle'
            AND EXISTS (
              SELECT 1 FROM session_events
              WHERE session_id = NEW.id AND seq = NEW.last_seq AND type = 'turn_completed'
            )
          BEGIN
            SELECT RAISE(ABORT, 'Injected second checkpoint write failure');
          END;

          CREATE TRIGGER reject_checkpoint_event
          BEFORE INSERT ON session_events
          WHEN NEW.type = 'turn_completed'
            AND EXISTS (
              SELECT 1 FROM sessions
              WHERE id = NEW.session_id AND last_seq = NEW.seq AND status = 'idle'
            )
          BEGIN
            SELECT RAISE(ABORT, 'Injected second checkpoint write failure');
          END;
        `);
        assert.throws(
          () => store.commitCheckpoint(sessionId, patch, completion),
          /Injected second checkpoint write failure/,
        );
        fault.exec(`
          DROP TRIGGER reject_completed_checkpoint;
          DROP TRIGGER reject_checkpoint_event;
        `);
      } finally {
        fault.close();
      }
    } finally {
      store.close();
    }

    const reopened = new SqliteSessionStore(dbPath);
    try {
      assert.deepEqual(reopened.getSession(sessionId), checkpointBefore);
      assert.deepEqual(reopened.getEvents(sessionId), eventsBefore);

      const committed = reopened.commitCheckpoint(sessionId, patch, completion);
      assert.equal(committed.record.status, "idle");
      assert.equal(committed.record.lastSeq, checkpointBefore.record.lastSeq + 1);
      assert.deepEqual(reopened.getSession(sessionId)?.state, patch.state);
      assert.deepEqual(reopened.getEvents(sessionId), [...eventsBefore, committed.event]);
    } finally {
      reopened.close();
    }
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
}

async function verifyParallelSessionsAndCrashRecovery() {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-parallel-"));
  const dbPath = path.join(tmpDir, "parallel.db");
  const dirA = path.join(tmpDir, "repo-a");
  const dirB = path.join(tmpDir, "repo-b");
  await fs.mkdir(dirA, { recursive: true });
  await fs.mkdir(dirB, { recursive: true });

  const makeDelayedWriterProvider = (
    id: string,
    fileName: string,
    content: string,
    delayMs: number,
  ): LLMProvider => {
    let step = 0;
    return {
      id,
      async *streamTurn(req) {
        await new Promise((r) => setTimeout(r, delayMs));
        req.signal?.throwIfAborted();
        if (step++ === 0) {
          yield {
            type: "response_complete",
            assistantMessage: {
              role: "assistant",
              text: "",
              toolCalls: [
                { id: `call_${id}`, name: "write_file", input: { path: fileName, content } },
              ],
            },
            stopReason: "tool_use",
            usage: ZERO_USAGE,
          };
          return;
        }
        yield {
          type: "response_complete",
          assistantMessage: { role: "assistant", text: `wrote ${fileName}`, toolCalls: [] },
          stopReason: "end_turn",
          usage: ZERO_USAGE,
        };
      },
    };
  };

  try {
    // 1. Two parallel sessions on the same SQLite store write to isolated cwds concurrently
    const store = new SqliteSessionStore(dbPath);
    const providers = new Map<string, LLMProvider>([
      ["pA", makeDelayedWriterProvider("pA", "a.txt", "hello from A", 25)],
      ["pB", makeDelayedWriterProvider("pB", "b.txt", "hello from B", 10)],
    ]);

    const manager = new SessionManager({
      store,
      resolveProvider: (id) => {
        const p = providers.get(id);
        if (!p) throw new Error(`Missing mock provider ${id}`);
        return p;
      },
    });

    const sA = manager.createSession({ providerId: "pA", model: "m", cwd: dirA });
    const sB = manager.createSession({ providerId: "pB", model: "m", cwd: dirB });

    const [resA, resB] = await Promise.all([
      sA.sendMessage("write a.txt"),
      sB.sendMessage("write b.txt"),
    ]);

    assert.equal(resA.ok, true);
    assert.equal(resB.ok, true);
    assert.equal(await fs.readFile(path.join(dirA, "a.txt"), "utf8"), "hello from A");
    assert.equal(await fs.readFile(path.join(dirB, "b.txt"), "utf8"), "hello from B");
    await assert.rejects(() => fs.stat(path.join(dirA, "b.txt")));
    await assert.rejects(() => fs.stat(path.join(dirB, "a.txt")));

    // 2. Single-flight lock + cancel rolls back atomically (including auto-title)
    const hungProvider: LLMProvider = {
      id: "hung",
      async *streamTurn(req) {
        req.signal?.throwIfAborted();
        await new Promise<void>((_, reject) => {
          req.signal?.addEventListener("abort", () => reject(req.signal?.reason), {
            once: true,
          });
        });
      },
    };
    const sCancel = manager.createSession({
      provider: hungProvider,
      model: "m",
      cwd: dirA,
    });
    const inFlight = sCancel.sendMessage("This turn will be cancelled");
    await assert.rejects(
      () => sCancel.sendMessage("Concurrent second turn on same session"),
      /already running a turn/,
    );
    assert.equal(sCancel.cancel(), true);
    const cancelOutcome = await inFlight;
    assert.equal(cancelOutcome.ok, false);
    if (!cancelOutcome.ok) {
      assert.equal(cancelOutcome.aborted, true);
    }
    assert.equal(sCancel.getMessages().length, 0, "Cancelled first turn must roll back messages");
    assert.equal(sCancel.getRecord().title, "New session", "Auto-title must roll back on failed first turn");
    const lastEvt = sCancel.getEvents().at(-1);
    assert.equal(lastEvt?.type, "turn_failed");

    // 3. Simulated process crash mid-turn: claim sA via beginRun with a dead PID, reopen DB, verify recovery
    store.beginRun(sA.id, { turnId: "turn_simulated_crash" });
    await manager.close();

    const recoveredStore = new SqliteSessionStore(dbPath, {
      isProcessAlive: () => false,
    });
    const recoveredManager = new SessionManager({
      store: recoveredStore,
      resolveProvider: (id) => providers.get(id) ?? hungProvider,
    });
    assert.equal(recoveredManager.recoveredInterruptedCount, 1);
    const recoveredA = recoveredManager.getSession(sA.id);
    assert.ok(recoveredA);
    assert.equal(recoveredA.getRecord().status, "idle");
    assert.equal(recoveredA.getMessages().length, 4, "Committed checkpoint before crash preserved");
    const recoveredEvt = recoveredA.getEvents().at(-1);
    assert.equal(recoveredEvt?.type, "turn_failed");
    if (recoveredEvt?.type === "turn_failed") {
      assert.equal(recoveredEvt.turnId, "turn_simulated_crash");
    }
    await recoveredManager.close();

    // 4. Verify InMemorySessionStore satisfies the exact same SessionStore port
    const memStore = new InMemorySessionStore();
    const { provider: memProv } = createMockProvider("mem", [
      [
        {
          type: "response_complete",
          assistantMessage: { role: "assistant", text: "hi from mem", toolCalls: [] },
          stopReason: "end_turn",
          usage: ZERO_USAGE,
        },
      ],
    ]);
    const memManager = new SessionManager({
      store: memStore,
      resolveProvider: () => memProv,
    });
    const memSession = memManager.createSession({ provider: memProv, model: "m", cwd: dirA });
    const memOutcome = await memSession.sendMessage("hello memory");
    assert.equal(memOutcome.ok, true);
    assert.equal(memManager.listSessions().length, 1);
    await memManager.close();
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
}

async function verifySessionHardeningRegressions() {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-hardening-"));

  try {
    // 1. Multi-connection / multi-CLI safety: second manager must NOT recover a live PID's turn
    //    or allow a competing turn to overwrite it. Also checks 0700 parent dir mode.
    const nestedDbDir = path.join(tmpDir, "private-store");
    const dbPath = path.join(nestedDbDir, "sessions.db");
    let releaseSlow!: () => void;
    const slowGate = new Promise<void>((r) => {
      releaseSlow = r;
    });
    const slowProvider: LLMProvider = {
      id: "slow",
      async *streamTurn(req) {
        await slowGate;
        req.signal?.throwIfAborted();
        const lastUser = req.messages.at(-1);
        const text =
          lastUser?.role === "user" ? `reply:${lastUser.content}` : "reply";
        yield {
          type: "response_complete",
          assistantMessage: { role: "assistant", text, toolCalls: [] },
          stopReason: "end_turn",
          usage: ZERO_USAGE,
        };
      },
    };

    const storeA = new SqliteSessionStore(dbPath);
    if (process.platform !== "win32") {
      const dirStat = await fs.stat(nestedDbDir);
      assert.equal(dirStat.mode & 0o777, 0o700, "New store directory must be 0700");
    }
    const managerA = new SessionManager({
      store: storeA,
      resolveProvider: () => slowProvider,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const sessionA = managerA.createSession({
      provider: slowProvider,
      model: "m",
      cwd: tmpDir,
    });

    // Hydrate the same session on Connection B *before* Connection A starts its turn
    // to test the worst-case stale in-memory cache scenario.
    const storeB = new SqliteSessionStore(dbPath);
    const managerB = new SessionManager({
      store: storeB,
      resolveProvider: () => slowProvider,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const sessionB = managerB.getSession(sessionA.id);
    assert.ok(sessionB);

    const turnA = sessionA.sendMessage("first prompt");

    // Opening a third manager while turnA is live must NOT recover it
    const storeC = new SqliteSessionStore(dbPath);
    const managerC = new SessionManager({
      store: storeC,
      resolveProvider: () => slowProvider,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    assert.equal(
      managerC.recoveredInterruptedCount,
      0,
      "Live PID running session must not be recovered by another CLI",
    );
    await managerC.close();

    // Competing send from Connection B must reject without touching Connection A's DB row
    await assert.rejects(
      () => sessionB.sendMessage("competing prompt"),
      /already running/,
    );
    assert.equal(sessionB.isRunning, false);
    assert.equal(sessionB.getMessages().length, 0);

    releaseSlow();
    const resA = await turnA;
    assert.equal(resA.ok, true);
    const savedAfterA = storeA.getSession(sessionA.id);
    assert.ok(savedAfterA);
    assert.equal(savedAfterA.record.status, "idle");
    assert.equal(savedAfterA.state.messages.length, 2);
    assert.equal(
      savedAfterA.state.messages[0]?.role === "user"
        ? savedAfterA.state.messages[0].content
        : "",
      "first prompt",
    );
    await managerB.close();
    await managerA.close();

    // 2. Atomic checkpoint + event commits: terminal/update events never bypass commitCheckpoint
    class SpyStore extends InMemorySessionStore {
      readonly appendEventTypes: string[] = [];
      readonly commitEventTypes: string[] = [];
      override appendEvent(
        sessionId: string,
        payload: Parameters<InMemorySessionStore["appendEvent"]>[1],
      ) {
        this.appendEventTypes.push(payload.type);
        return super.appendEvent(sessionId, payload);
      }
      override commitCheckpoint(
        id: string,
        patch: Parameters<InMemorySessionStore["commitCheckpoint"]>[1],
        event?: Parameters<InMemorySessionStore["commitCheckpoint"]>[2],
      ) {
        if (event) this.commitEventTypes.push(event.type);
        return super.commitCheckpoint(id, patch, event);
      }
    }
    const spyStore = new SpyStore();
    const { provider: quickProv } = createMockProvider("quick", [
      [
        {
          type: "response_complete",
          assistantMessage: { role: "assistant", text: "ok", toolCalls: [] },
          stopReason: "end_turn",
          usage: ZERO_USAGE,
        },
      ],
    ]);
    const spyManager = new SessionManager({
      store: spyStore,
      resolveProvider: () => quickProv,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const spySession = spyManager.createSession({
      provider: quickProv,
      model: "m",
      cwd: tmpDir,
    });
    await spySession.sendMessage("hello atomic");
    spySession.setTitle("Renamed");
    assert.equal(
      spyStore.appendEventTypes.includes("turn_completed"),
      false,
      "turn_completed must be committed atomically with checkpoint, not via separate appendEvent",
    );
    assert.equal(
      spyStore.appendEventTypes.includes("session_updated"),
      false,
      "session_updated must be committed atomically with checkpoint",
    );
    assert.ok(spyStore.commitEventTypes.includes("turn_completed"));
    assert.ok(spyStore.commitEventTypes.includes("session_updated"));
    await spyManager.close();

    // 3. Failed initial write (beginRun) must NOT wedge session as running
    class FailFirstBeginRunStore extends InMemorySessionStore {
      private failedOnce = false;
      override beginRun(
        id: string,
        options?: Parameters<InMemorySessionStore["beginRun"]>[1],
      ) {
        if (!this.failedOnce) {
          this.failedOnce = true;
          throw new Error("Injected beginRun failure");
        }
        return super.beginRun(id, options);
      }
    }
    const failStartStore = new FailFirstBeginRunStore();
    const { provider: retryProv } = createMockProvider("retry", [
      [
        {
          type: "response_complete",
          assistantMessage: { role: "assistant", text: "recovered", toolCalls: [] },
          stopReason: "end_turn",
          usage: ZERO_USAGE,
        },
      ],
    ]);
    const failStartMgr = new SessionManager({
      store: failStartStore,
      resolveProvider: () => retryProv,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const failStartSession = failStartMgr.createSession({
      provider: retryProv,
      model: "m",
      cwd: tmpDir,
    });
    await assert.rejects(
      () => failStartSession.sendMessage("fails at start"),
      /Injected beginRun failure/,
    );
    assert.equal(failStartSession.isRunning, false);
    assert.equal(failStartSession.getMessages().length, 0);
    assert.equal(failStartSession.getRecord().title, "New session");
    const retryOutcome = await failStartSession.sendMessage("retry works");
    assert.equal(retryOutcome.ok, true);
    await failStartMgr.close();

    // 4. Late cancellation during `turn_end` callback must roll back, never commit
    const { provider: lateCancelProv } = createMockProvider("late-cancel", [
      [
        {
          type: "response_complete",
          assistantMessage: { role: "assistant", text: "almost done", toolCalls: [] },
          stopReason: "end_turn",
          usage: ZERO_USAGE,
        },
      ],
    ]);
    const lateCancelMgr = new SessionManager({
      store: new InMemorySessionStore(),
      resolveProvider: () => lateCancelProv,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const lateCancelSession = lateCancelMgr.createSession({
      provider: lateCancelProv,
      model: "m",
      cwd: tmpDir,
    });
    let lateCancelAccepted = false;
    lateCancelSession.subscribe((e) => {
      if (e.type === "turn_end") {
        lateCancelAccepted = lateCancelSession.cancel();
      }
    });
    const lateCancelOutcome = await lateCancelSession.sendMessage("cancel at turn_end");
    assert.equal(lateCancelAccepted, true);
    assert.equal(lateCancelOutcome.ok, false);
    if (!lateCancelOutcome.ok) {
      assert.equal(lateCancelOutcome.aborted, true);
    }
    assert.equal(lateCancelSession.getMessages().length, 0);
    assert.equal(lateCancelSession.getEvents().at(-1)?.type, "turn_failed");
    await lateCancelMgr.close();

    // 5. Crash recovery preserves interrupted turnId and does NOT leak auto-derived title
    const crashDbPath = path.join(tmpDir, "crash.db");
    const deadPid = 999_999;
    const crashedStore = new SqliteSessionStore(crashDbPath, {
      ownerPid: deadPid,
      isProcessAlive: (pid) => pid === deadPid,
    });
    const hungProvider: LLMProvider = {
      id: "hung",
      async *streamTurn(req) {
        req.signal?.throwIfAborted();
        await new Promise<void>((_, reject) => {
          req.signal?.addEventListener("abort", () => reject(req.signal?.reason), {
            once: true,
          });
        });
      },
    };
    const crashedMgr = new SessionManager({
      store: crashedStore,
      resolveProvider: () => hungProvider,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const crashedSession = crashedMgr.createSession({
      provider: hungProvider,
      model: "m",
      cwd: tmpDir,
    });
    // Start a real turn so beginRun writes status='running', owner_pid, active_turn_id, user_message
    const interruptedTurn = crashedSession.sendMessage("interrupted first prompt");
    // Simulate hard process death by closing the underlying DB directly before recovery
    const firstEvt = crashedStore.getEvents(crashedSession.id)[0];
    assert.equal(firstEvt?.type, "user_message");
    const expectedTurnId = firstEvt?.type === "user_message" ? firstEvt.turnId : "";
    assert.ok(expectedTurnId.startsWith("turn_"));

    // Open a new manager that sees deadPid as dead -> should recover with exact turnId
    const postCrashStore = new SqliteSessionStore(crashDbPath, {
      isProcessAlive: () => false,
    });
    const postCrashMgr = new SessionManager({
      store: postCrashStore,
      resolveProvider: () => hungProvider,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    assert.equal(postCrashMgr.recoveredInterruptedCount, 1);
    const recoveredSession = postCrashMgr.getSession(crashedSession.id);
    assert.ok(recoveredSession);
    assert.equal(recoveredSession.getRecord().status, "idle");
    assert.equal(
      recoveredSession.getRecord().title,
      "New session",
      "Auto-derived title must NOT survive a first-turn crash",
    );
    assert.equal(recoveredSession.getMessages().length, 0);
    const recoveredLastEvt = recoveredSession.getEvents().at(-1);
    assert.equal(recoveredLastEvt?.type, "turn_failed");
    if (recoveredLastEvt?.type === "turn_failed") {
      assert.equal(
        recoveredLastEvt.turnId,
        expectedTurnId,
        "Recovery turn_failed must preserve the interrupted turn's turnId",
      );
    }
    await postCrashMgr.close();
    // Clean up the simulated crashed manager's dangling promise
    crashedSession.cancel();
    await interruptedTurn.catch(() => undefined);
    await crashedMgr.close();

    // 6. Chained turn started inside `turn_completed` remains cancellable
    let turnIndex = 0;
    const chainProvider: LLMProvider = {
      id: "chain",
      async *streamTurn(req) {
        if (turnIndex++ === 0) {
          yield {
            type: "response_complete",
            assistantMessage: { role: "assistant", text: "first done", toolCalls: [] },
            stopReason: "end_turn",
            usage: ZERO_USAGE,
          };
          return;
        }
        req.signal?.throwIfAborted();
        await new Promise<void>((_, reject) => {
          req.signal?.addEventListener("abort", () => reject(req.signal?.reason), {
            once: true,
          });
        });
      },
    };
    const chainMgr = new SessionManager({
      store: new InMemorySessionStore(),
      resolveProvider: () => chainProvider,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const chainSession = chainMgr.createSession({
      provider: chainProvider,
      model: "m",
      cwd: tmpDir,
    });
    let chainedTurnPromise: Promise<unknown> | undefined;
    const stopChainSub = chainSession.subscribe((e) => {
      if (e.type === "turn_completed") {
        stopChainSub();
        chainedTurnPromise = chainSession.sendMessage("chained second turn");
      }
    });
    const firstChainOutcome = await chainSession.sendMessage("first turn");
    assert.equal(firstChainOutcome.ok, true);
    assert.ok(chainedTurnPromise, "Chained turn should have started from turn_completed");
    assert.equal(chainSession.isRunning, true);
    assert.equal(
      chainSession.cancel(),
      true,
      "Chained turn started inside turn_completed must remain cancellable",
    );
    const secondChainOutcome = (await chainedTurnPromise) as { ok: boolean; aborted?: boolean };
    assert.equal(secondChainOutcome.ok, false);
    assert.equal(secondChainOutcome.aborted, true);
    await chainMgr.close();

    // 7. `await manager.close()` while a turn is active cleanly persists rollback before closing SQLite
    const shutdownDbPath = path.join(tmpDir, "shutdown.db");
    const shutdownStore = new SqliteSessionStore(shutdownDbPath);
    const shutdownMgr = new SessionManager({
      store: shutdownStore,
      resolveProvider: () => hungProvider,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const shutdownSession = shutdownMgr.createSession({
      provider: hungProvider,
      model: "m",
      cwd: tmpDir,
    });
    const shutdownTurn = shutdownSession.sendMessage("running during shutdown");
    await shutdownMgr.close();
    const shutdownOutcome = await shutdownTurn;
    assert.equal(shutdownOutcome.ok, false);
    if (!shutdownOutcome.ok) {
      assert.equal(shutdownOutcome.aborted, true);
    }

    const verifyClosedStore = new SqliteSessionStore(shutdownDbPath);
    const verifyClosedMgr = new SessionManager({
      store: verifyClosedStore,
      resolveProvider: () => hungProvider,
    });
    assert.equal(
      verifyClosedMgr.recoveredInterruptedCount,
      0,
      "Graceful close() must persist idle rollback before closing SQLite",
    );
    const reopened = verifyClosedStore.getSession(shutdownSession.id);
    assert.ok(reopened);
    assert.equal(reopened.record.status, "idle");
    assert.equal(
      verifyClosedStore.getEvents(shutdownSession.id).at(-1)?.type,
      "turn_failed",
    );
    await verifyClosedMgr.close();
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
}

// Minimal valid 1x1 PNG (67 bytes)
const TINY_PNG_BASE64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
const TINY_PNG_BYTES = Buffer.from(TINY_PNG_BASE64, "base64");
const TINY_JPEG_BYTES = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46]);
const TINY_GIF_BYTES = Buffer.from("GIF89a\x01\x00\x01\x00\x00\x00\x00;", "binary");
const TINY_WEBP_BYTES = Buffer.from("RIFF\x10\x00\x00\x00WEBPVP8 \x04\x00\x00\x00", "binary");

async function verifyFiveToolCoreSurfaceAndSymlinkContainment() {
  // 1. Default registry exposes strictly the 5 minimal tools (no list_files, no git_*, no meta-tools)
  const defaultRegistry = createDefaultToolRegistry();
  const defaultNames = defaultRegistry.toLoopTools().map((t) => t.name);
  assert.deepEqual(defaultNames, [
    "read_file",
    "write_file",
    "edit_file",
    "grep",
    "bash",
  ]);
  assert.equal(defaultRegistry.deferredSummary(), "");

  const outerDir = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-5tool-"));
  const workspaceDir = path.join(outerDir, "workspace");
  const secretPath = path.join(outerDir, "secret.txt");
  await fs.mkdir(workspaceDir, { recursive: true });
  await fs.writeFile(secretPath, "TOP_SECRET_OUTSIDE", "utf8");

  try {
    const tools = createCoreTools();
    const byName = new Map(tools.map((t) => [t.name, t]));
    const ctx = { cwd: workspaceDir };

    // 2. read_file offset/limit line slicing + EOF handling + directory rejection
    await byName.get("write_file")!.execute(
      {
        path: "lines.txt",
        content: "one\ntwo\nthree\nfour\nfive\n",
      },
      ctx,
    );
    const sliced = await byName
      .get("read_file")!
      .execute({ path: "lines.txt", offset: 2, limit: 2 }, ctx);
    assert.equal(sliced, "[Lines 2-3 of 5]\ntwo\nthree");

    const pastEof = await byName
      .get("read_file")!
      .execute({ path: "lines.txt", offset: 10, limit: 5 }, ctx);
    assert.ok(
      typeof pastEof === "string" && pastEof.includes("past EOF"),
      "Offset past EOF should report line count cleanly",
    );

    await assert.rejects(
      async () => byName.get("read_file")!.execute({ path: "." }, ctx),
      /is a directory/,
    );

    // 3. Large text truncation hints offset/limit
    const bigText = Array.from(
      { length: 1200 },
      (_, i) => `row-${i + 1}: ${"x".repeat(25)}`,
    ).join("\n");
    await byName
      .get("write_file")!
      .execute({ path: "big.txt", content: bigText }, ctx);
    const truncated = await byName
      .get("read_file")!
      .execute({ path: "big.txt" }, ctx);
    assert.ok(
      typeof truncated === "string" &&
        truncated.includes("pass offset and limit"),
    );

    // 4. Symlink escape rejected across read_file, write_file, edit_file, bash.cwd
    const escapedFileLink = path.join(workspaceDir, "escape.txt");
    await fs.symlink(secretPath, escapedFileLink);
    const escapedDirLink = path.join(workspaceDir, "escape-dir");
    await fs.symlink(outerDir, escapedDirLink);

    await assert.rejects(
      async () => byName.get("read_file")!.execute({ path: "escape.txt" }, ctx),
      /escapes workspace root via symlink/,
    );
    await assert.rejects(
      async () =>
        byName
          .get("write_file")!
          .execute({ path: "escape.txt", content: "pwned" }, ctx),
      /escapes workspace root via symlink/,
    );
    await assert.rejects(
      async () =>
        byName
          .get("write_file")!
          .execute({ path: "escape-dir/new.txt", content: "pwned" }, ctx),
      /escapes workspace root via symlink/,
    );
    await assert.rejects(
      async () =>
        byName.get("edit_file")!.execute(
          {
            path: "escape.txt",
            target: "TOP_SECRET",
            replacement: "NOPE",
            replaceAll: false,
          },
          ctx,
        ),
      /escapes workspace root via symlink/,
    );
    await assert.rejects(
      async () =>
        byName
          .get("bash")!
          .execute({ command: "pwd", cwd: "escape-dir" }, ctx),
      /escapes workspace root via symlink/,
    );
    // Secret file must remain completely untouched
    assert.equal(await fs.readFile(secretPath, "utf8"), "TOP_SECRET_OUTSIDE");

    // Valid relative symlink staying inside workspace must still work (including on macOS /var -> /private/var)
    await fs.symlink("./lines.txt", path.join(workspaceDir, "lines-link.txt"));
    await byName
      .get("write_file")!
      .execute({ path: "lines-link.txt", content: "one\ntwo\nthree\nfour\nfive\n" }, ctx);
    assert.equal(
      await byName.get("read_file")!.execute({ path: "lines-link.txt", offset: 1, limit: 1 }, ctx),
      "[Lines 1-1 of 5]\none",
    );

    // 5. Symlink cycle must not hang grep
    await fs.symlink(workspaceDir, path.join(workspaceDir, "self-loop"));
    const grepRes = await byName
      .get("grep")!
      .execute({ query: "three", path: ".", caseSensitive: false }, ctx);
    assert.ok(formatToolOutputText(grepRes).includes("lines.txt:3: three"));

    // 6. edit_file rejects identical target/replacement and binary files
    await assert.rejects(
      async () =>
        byName.get("edit_file")!.execute(
          {
            path: "lines.txt",
            target: "two",
            replacement: "two",
            replaceAll: false,
          },
          ctx,
        ),
      /identical/,
    );
    await fs.writeFile(
      path.join(workspaceDir, "bin.dat"),
      Buffer.from([0x01, 0x00, 0x02, 0x03]),
    );
    await assert.rejects(
      async () =>
        byName.get("read_file")!.execute({ path: "bin.dat" }, ctx),
      /binary file/,
    );
    await assert.rejects(
      async () =>
        byName.get("edit_file")!.execute(
          { path: "bin.dat", target: "a", replacement: "b", replaceAll: false },
          ctx,
        ),
      /binary file/,
    );

    // 7. Pre-aborted signal re-throws before mutating disk
    const aborted = new AbortController();
    aborted.abort(new Error("Pre-aborted write"));
    await assert.rejects(
      async () =>
        byName
          .get("write_file")!
          .execute(
            { path: "never-written.txt", content: "nope" },
            { cwd: workspaceDir, signal: aborted.signal },
          ),
      /Pre-aborted write/,
    );
    await assert.rejects(
      async () => fs.stat(path.join(workspaceDir, "never-written.txt")),
    );
  } finally {
    await fs.rm(outerDir, { recursive: true, force: true });
  }
}

async function verifyMultimodalReadFileProvidersCompactionAndPersistence() {
  // 1. Magic-byte detection across PNG, JPEG, GIF, WebP and non-image bytes
  assert.equal(detectImageMediaType(TINY_PNG_BYTES), "image/png");
  assert.equal(detectImageMediaType(TINY_JPEG_BYTES), "image/jpeg");
  assert.equal(detectImageMediaType(TINY_GIF_BYTES), "image/gif");
  assert.equal(detectImageMediaType(TINY_WEBP_BYTES), "image/webp");
  assert.equal(detectImageMediaType(Buffer.from("<html>404</html>")), null);

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-mm-"));
  const workDir = path.join(tmpDir, "workspace");
  const dbPath = path.join(tmpDir, "sessions.db");
  await fs.mkdir(path.join(workDir, "assets"), { recursive: true });
  await fs.writeFile(path.join(workDir, "assets/pixel.png"), TINY_PNG_BYTES);
  await fs.writeFile(path.join(workDir, "assets/photo.jpg"), TINY_JPEG_BYTES);
  await fs.writeFile(path.join(workDir, "assets/anim.gif"), TINY_GIF_BYTES);
  await fs.writeFile(path.join(workDir, "assets/card.webp"), TINY_WEBP_BYTES);
  await fs.writeFile(
    path.join(workDir, "assets/spoofed-text.png"),
    "<html>Not actually a PNG</html>",
    "utf8",
  );
  await fs.writeFile(
    path.join(workDir, "assets/corrupt-bin.png"),
    Buffer.from([0xde, 0xad, 0x00, 0xbe, 0xef]),
  );
  // Oversized PNG header (> 5 MB)
  const oversizedPng = Buffer.alloc(5 * 1024 * 1024 + 64);
  TINY_PNG_BYTES.copy(oversizedPng, 0);
  await fs.writeFile(path.join(workDir, "assets/huge.png"), oversizedPng);

  try {
    const tools = createCoreTools();
    const readFile = tools.find((t) => t.name === "read_file")!;
    const ctx = { cwd: workDir };

    // 2. Multimodal image read for PNG/JPEG/GIF/WebP
    const pngOutput = await readFile.execute({ path: "assets/pixel.png" }, ctx);
    assert.ok(Array.isArray(pngOutput), "PNG read_file must return ToolContentBlock[]");
    assert.equal(pngOutput.length, 2);
    assert.equal(pngOutput[0]?.type, "text");
    assert.equal(pngOutput[1]?.type, "image");
    if (pngOutput[1]?.type === "image") {
      assert.equal(pngOutput[1].mediaType, "image/png");
      assert.equal(pngOutput[1].data, TINY_PNG_BASE64);
      assert.equal(pngOutput[1].byteLength, TINY_PNG_BYTES.length);
      assert.equal(pngOutput[1].path, "assets/pixel.png");
    }

    for (const [rel, expectedMime] of [
      ["assets/photo.jpg", "image/jpeg"],
      ["assets/anim.gif", "image/gif"],
      ["assets/card.webp", "image/webp"],
    ] as const) {
      const out = await readFile.execute({ path: rel }, ctx);
      assert.ok(Array.isArray(out));
      const imgBlock = out.find((b) => b.type === "image");
      assert.ok(imgBlock && imgBlock.type === "image");
      assert.equal(imgBlock.mediaType, expectedMime);
    }

    // 3. Spoofed `.png` with plain text must NOT emit an image block
    const spoofed = await readFile.execute(
      { path: "assets/spoofed-text.png" },
      ctx,
    );
    assert.equal(typeof spoofed, "string");
    assert.equal(spoofed, "<html>Not actually a PNG</html>");

    // 4. Corrupt binary `.png` & oversized PNG rejected cleanly
    await assert.rejects(
      async () => readFile.execute({ path: "assets/corrupt-bin.png" }, ctx),
      /binary file/,
    );
    await assert.rejects(
      async () => readFile.execute({ path: "assets/huge.png" }, ctx),
      /exceeding the .* limit/,
    );

    // 5. Wire translation: Anthropic native image block + 3-breakpoint prompt caching
    const multiToolMessages: Message[] = [
      { role: "user", content: "Inspect the pixel and check notes" },
      {
        role: "assistant",
        text: "",
        toolCalls: [
          { id: "c_img", name: "read_file", input: { path: "assets/pixel.png" } },
          { id: "c_txt", name: "read_file", input: { path: "assets/spoofed-text.png" } },
        ],
      },
      {
        role: "tool_results",
        results: [
          { toolCallId: "c_img", name: "read_file", output: pngOutput, isError: false },
          {
            toolCallId: "c_txt",
            name: "read_file",
            output: "<html>Not actually a PNG</html>",
            isError: false,
          },
        ],
      },
    ];

    const anthropicReq = buildAnthropicRequest({
      model: "claude-sonnet-4-5",
      system: "sys",
      messages: multiToolMessages,
      tools,
      maxTokens: 1024,
      promptCaching: true,
    });
    const anthLastMsg = anthropicReq.messages.at(-1);
    assert.equal(anthLastMsg?.role, "user");
    assert.ok(Array.isArray(anthLastMsg?.content));
    const imgToolResult = anthLastMsg.content[0];
    assert.ok(imgToolResult && imgToolResult.type === "tool_result");
    assert.ok(Array.isArray(imgToolResult.content));
    const anthImageBlock = imgToolResult.content.find((b) => b.type === "image");
    assert.ok(anthImageBlock && anthImageBlock.type === "image");
    assert.deepEqual(anthImageBlock.source, {
      type: "base64",
      media_type: "image/png",
      data: TINY_PNG_BASE64,
    });
    const anthLastBlock = anthLastMsg.content.at(-1);
    assert.deepEqual(
      anthLastBlock && "cache_control" in anthLastBlock
        ? anthLastBlock.cache_control
        : undefined,
      { type: "ephemeral" },
    );

    // 6. Wire translation: OpenAI Chat Completions emits contiguous text-only `role: "tool"`
    //    messages followed by ONE synthetic `role: "user"` message with `image_url` + trailing text.
    const openaiReq = buildOpenAIRequest(
      {
        model: "anthropic/claude-sonnet-4.5",
        system: "sys",
        messages: multiToolMessages,
        tools,
        maxTokens: 1024,
        promptCaching: true,
      },
      { explicitCacheControl: true },
    );
    // Expected roles: system, user, assistant, tool (c_img), tool (c_txt), synthetic user (image_url + cached text)
    assert.deepEqual(
      openaiReq.messages.map((m) => m.role),
      ["system", "user", "assistant", "tool", "tool", "user"],
    );
    const toolMsg0 = openaiReq.messages[3];
    const toolMsg1 = openaiReq.messages[4];
    assert.equal(typeof toolMsg0?.content, "string");
    assert.equal(typeof toolMsg1?.content, "string");
    assert.equal(
      String(toolMsg0?.content).includes(TINY_PNG_BASE64),
      false,
      "role:tool must not dump raw base64",
    );
    const synthUser = openaiReq.messages[5];
    assert.equal(synthUser?.role, "user");
    assert.ok(Array.isArray(synthUser?.content));
    assert.equal(synthUser.content[0]?.type, "image_url");
    assert.equal(
      synthUser.content[0]?.type === "image_url"
        ? synthUser.content[0].image_url.url
        : "",
      `data:image/png;base64,${TINY_PNG_BASE64}`,
    );
    const trailingText = synthUser.content.at(-1);
    assert.equal(trailingText?.type, "text");
    assert.equal(
      JSON.stringify(trailingText).includes('"type":"ephemeral"'),
      true,
      "OpenRouter explicit cache_control must sit on trailing text part after image_url",
    );

    // 7. Vision token heuristic & Stage 1/2 compaction safety
    const largeFakeImageBlocks: ToolContentBlock[] = [
      { type: "text", text: "Read image big.png (image/png, 900 KB)" },
      {
        type: "image",
        mediaType: "image/png",
        data: "A".repeat(1_200_000), // Would be 300k tokens if naively divided by 4!
        byteLength: 900_000,
        path: "big.png",
      },
    ];
    const imgTokens = estimateToolOutputTokens(largeFakeImageBlocks);
    assert.ok(
      imgTokens >= IMAGE_TOKEN_ESTIMATE && imgTokens < IMAGE_TOKEN_ESTIMATE + 50,
      `Image token estimate must use vision heuristic (~${IMAGE_TOKEN_ESTIMATE}), got ${imgTokens}`,
    );

    const compactHistory: Message[] = [
      { role: "user", content: "Look at pixel.png" },
      {
        role: "assistant",
        text: "",
        toolCalls: [{ id: "img_1", name: "read_file", input: { path: "assets/pixel.png" } }],
      },
      {
        role: "tool_results",
        results: [
          { toolCallId: "img_1", name: "read_file", output: pngOutput, isError: false },
        ],
      },
      { role: "assistant", text: "It is a 1x1 black pixel.", toolCalls: [] },
      { role: "user", content: "Now continue." },
    ];
    // Stage 1 clears old image even though its caption text is short (< 120 chars)
    const masked = maskToolOutputs(compactHistory, { keepRecentToolMessages: 0 });
    assert.equal(masked.clearedCount, 1);
    const clearedMsg = masked.messages[2];
    assert.equal(clearedMsg?.role, "tool_results");
    if (clearedMsg?.role === "tool_results") {
      assert.equal(typeof clearedMsg.results[0]?.output, "string");
      assert.ok(
        String(clearedMsg.results[0]?.output).startsWith(
          '[cleared: read_file("assets/pixel.png") — 1 image (image/png,',
        ),
      );
    }

    // Stage 2 summarization must never pass raw base64 into the summary prompt
    const summaryPrompts: string[] = [];
    const summaryProvider: LLMProvider = {
      id: "mock-summary-mm",
      async *streamTurn(req) {
        summaryPrompts.push(JSON.stringify(req.messages));
        yield {
          type: "response_complete",
          assistantMessage: { role: "assistant", text: "Compact summary.", toolCalls: [] },
          stopReason: "end_turn",
          usage: ZERO_USAGE,
        };
      },
    };
    await compactMessages({
      provider: summaryProvider,
      model: "mock",
      system: "sys",
      tools: [],
      messages: compactHistory,
      limitTokens: 2000,
      keepRecentToolMessages: 1, // Keep image unmasked into Stage 2 to verify Stage 2 serialization too
      forceSummarize: true,
    });
    assert.equal(summaryPrompts.length, 1);
    assert.equal(
      summaryPrompts[0]!.includes(TINY_PNG_BASE64),
      false,
      "Stage 2 summary prompt must never include raw base64 image data",
    );

    // 8. End-to-end SQLite session persistence + event-log hygiene (zero base64 in session_events)
    const { provider: liveMock } = createMockProvider("mock-mm-session", [
      [
        {
          type: "response_complete",
          assistantMessage: {
            role: "assistant",
            text: "",
            toolCalls: [
              { id: "mm_1", name: "read_file", input: { path: "assets/pixel.png" } },
            ],
          },
          stopReason: "tool_use",
          usage: ZERO_USAGE,
        },
      ],
      [
        {
          type: "response_complete",
          assistantMessage: {
            role: "assistant",
            text: "Saw the PNG image.",
            toolCalls: [],
          },
          stopReason: "end_turn",
          usage: ZERO_USAGE,
        },
      ],
    ]);

    const store1 = new SqliteSessionStore(dbPath);
    const manager1 = new SessionManager({
      store: store1,
      resolveProvider: () => liveMock,
    });
    const session1 = manager1.createSession({
      provider: liveMock,
      model: "mock",
      cwd: workDir,
    });
    const renderedOut: string[] = [];
    const renderer = createChalkRenderer({
      out: { write: (s) => renderedOut.push(s) },
      err: { write: () => {} },
    });
    session1.subscribe((e) => {
      if (e.type === "tool_end") renderer.renderEvent(e);
    });

    const outcome = await session1.sendMessage("Read assets/pixel.png");
    assert.equal(outcome.ok, true);
    const sessionId = session1.id;

    // Verify ChalkRenderer printed readable summary and NOT base64
    const rendered = renderedOut.join("");
    assert.ok(rendered.includes("Read image assets/pixel.png"));
    assert.equal(rendered.includes(TINY_PNG_BASE64), false);

    // Verify SQLite event log has attachments metadata and ZERO raw base64
    const events = store1.getEvents(sessionId);
    const toolEndEv = events.find((e) => e.type === "tool_end");
    assert.ok(toolEndEv && toolEndEv.type === "tool_end");
    assert.equal(toolEndEv.attachments?.length, 1);
    assert.equal(toolEndEv.attachments?.[0]?.mediaType, "image/png");
    assert.equal(
      JSON.stringify(events).includes(TINY_PNG_BASE64),
      false,
      "session_events must not duplicate raw base64 payloads",
    );
    await manager1.close();

    // Restart from SQLite and confirm full multimodal ToolContentBlock[] survived in state_json
    const store2 = new SqliteSessionStore(dbPath);
    const manager2 = new SessionManager({
      store: store2,
      resolveProvider: () => liveMock,
    });
    const resumed = manager2.getSession(sessionId);
    assert.ok(resumed);
    const resumedToolMsg = resumed.getMessages()[2];
    assert.equal(resumedToolMsg?.role, "tool_results");
    if (resumedToolMsg?.role === "tool_results") {
      const out = resumedToolMsg.results[0]?.output;
      assert.ok(Array.isArray(out));
      const img = out.find((b) => b.type === "image");
      assert.ok(img && img.type === "image");
      assert.equal(img.data, TINY_PNG_BASE64);
    }
    await manager2.close();
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
}

async function verifyBashToolLifecycleAndAdversarialCases() {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-bash-"));
  const subDir = path.join(tmpDir, "nested");
  await fs.mkdir(subDir, { recursive: true });
  const spillFilesToCleanup: string[] = [];

  try {
    const tools = createCoreTools();
    const bashTool = tools.find((t) => t.name === "bash")!;

    // 1. Basic execution in ctx.cwd and relative sub-cwd + silent command handling
    const pwdOut = await bashTool.execute({ command: "pwd -P" }, { cwd: tmpDir });
    assert.equal(pwdOut, await fs.realpath(tmpDir));

    const nestedOut = await bashTool.execute(
      { command: "pwd -P", cwd: "nested" },
      { cwd: tmpDir },
    );
    assert.equal(nestedOut, await fs.realpath(subDir));

    const silentOut = await bashTool.execute({ command: "true" }, { cwd: tmpDir });
    assert.equal(silentOut, "(no output)");

    // 2. Non-zero exit code surfaces as recoverable `isError: true` in runAgentLoop
    const { provider: errRecoverProvider } = createMockProvider("mock-bash-err", [
      [
        {
          type: "response_complete",
          assistantMessage: {
            role: "assistant",
            text: "",
            toolCalls: [
              {
                id: "b_fail",
                name: "bash",
                input: { command: "echo boom-stderr >&2; exit 42" },
              },
            ],
          },
          stopReason: "tool_use",
          usage: ZERO_USAGE,
        },
      ],
      [
        {
          type: "response_complete",
          assistantMessage: { role: "assistant", text: "Recovered.", toolCalls: [] },
          stopReason: "end_turn",
          usage: ZERO_USAGE,
        },
      ],
    ]);
    const errMessages: Message[] = [{ role: "user", content: "run failing cmd" }];
    for await (const _ of runAgentLoop({
      provider: errRecoverProvider,
      model: "mock",
      system: "sys",
      messages: errMessages,
      tools,
      cwd: tmpDir,
    })) {
      // consume
    }
    const failRes = errMessages[2];
    assert.equal(failRes?.role, "tool_results");
    if (failRes?.role === "tool_results") {
      assert.equal(failRes.results[0]?.isError, true);
      const txt = formatToolOutputText(failRes.results[0]!.output);
      assert.ok(txt.includes("code 42") && txt.includes("boom-stderr"));
    }

    // 3. Pre-aborted signal rejects immediately without spawning command
    const preAborted = new AbortController();
    preAborted.abort(new Error("Already cancelled"));
    await assert.rejects(
      async () =>
        bashTool.execute(
          { command: "touch should-not-exist.txt" },
          { cwd: tmpDir, signal: preAborted.signal },
        ),
      /Already cancelled/,
    );
    await assert.rejects(
      async () => fs.stat(path.join(tmpDir, "should-not-exist.txt")),
    );

    // 4. Process-group abort kills spawned child processes (no orphans!) & re-throws
    const pidFile = path.join(tmpDir, "child.pid");
    const abortCtrl = new AbortController();
    const startMs = Date.now();
    const runningPromise = bashTool.execute(
      {
        command: `sleep 30 & echo $! > "${pidFile}"; wait`,
        timeoutMs: 20_000,
      },
      { cwd: tmpDir, signal: abortCtrl.signal },
    );

    // Wait until child PID file is written (bounded poll up to 2s)
    let childPid = 0;
    for (let i = 0; i < 40; i++) {
      try {
        const raw = (await fs.readFile(pidFile, "utf8")).trim();
        if (raw && /^\d+$/.test(raw)) {
          childPid = Number(raw);
          break;
        }
      } catch {
        // not written yet
      }
      await new Promise((r) => setTimeout(r, 25));
    }
    assert.ok(childPid > 0, "Expected spawned sleep child PID to be recorded");

    abortCtrl.abort(new Error("User pressed Ctrl+C"));
    await assert.rejects(
      async () => await runningPromise,
      /User pressed Ctrl\+C/,
    );
    assert.ok(
      Date.now() - startMs < 5_000,
      "Aborted bash command must settle quickly",
    );

    // Verify the child sleep process itself was killed via process-group signal (ESRCH)
    let childAlive = true;
    for (let i = 0; i < 20; i++) {
      try {
        process.kill(childPid, 0);
        await new Promise((r) => setTimeout(r, 25));
      } catch (err) {
        if ((err as NodeJS.ErrnoException).code === "ESRCH") {
          childAlive = false;
          break;
        }
      }
    }
    assert.equal(childAlive, false, `Orphan child PID ${childPid} must be dead after abort`);

    // 5. SIGTERM-trapping process escalates to SIGKILL and settles promptly
    const trapCtrl = new AbortController();
    const trapStart = Date.now();
    const trapPromise = bashTool.execute(
      {
        command: "trap '' TERM; sleep 30",
        timeoutMs: 20_000,
      },
      { cwd: tmpDir, signal: trapCtrl.signal },
    );
    await new Promise((r) => setTimeout(r, 100));
    trapCtrl.abort(new Error("Force kill trapped process"));
    await assert.rejects(
      async () => await trapPromise,
      /Force kill trapped process/,
    );
    assert.ok(
      Date.now() - trapStart < 3_000,
      "SIGTERM-trapping process must be SIGKILL'd cleanly",
    );

    // 6. Per-command timeout is a RECOVERABLE tool error (NOT an abort) with partial output
    const { provider: timeoutProvider } = createMockProvider("mock-bash-timeout", [
      [
        {
          type: "response_complete",
          assistantMessage: {
            role: "assistant",
            text: "",
            toolCalls: [
              {
                id: "b_to",
                name: "bash",
                input: {
                  command: "echo PARTIAL_BEFORE_HANG; sleep 10",
                  timeoutMs: 200,
                },
              },
            ],
          },
          stopReason: "tool_use",
          usage: ZERO_USAGE,
        },
      ],
      [
        {
          type: "response_complete",
          assistantMessage: {
            role: "assistant",
            text: "Saw timeout and recovered.",
            toolCalls: [],
          },
          stopReason: "end_turn",
          usage: ZERO_USAGE,
        },
      ],
    ]);
    const timeoutMessages: Message[] = [{ role: "user", content: "run slow cmd" }];
    const turnSignal = new AbortController().signal;
    for await (const _ of runAgentLoop({
      provider: timeoutProvider,
      model: "mock",
      system: "sys",
      messages: timeoutMessages,
      tools,
      cwd: tmpDir,
      signal: turnSignal,
    })) {
      // consume
    }
    assert.equal(turnSignal.aborted, false, "Per-command timeout must not abort parent turn");
    const toRes = timeoutMessages[2];
    assert.equal(toRes?.role, "tool_results");
    if (toRes?.role === "tool_results") {
      assert.equal(toRes.results[0]?.isError, true);
      const txt = formatToolOutputText(toRes.results[0]!.output);
      assert.ok(txt.includes("Command timed out after 200ms"));
      assert.ok(txt.includes("PARTIAL_BEFORE_HANG"));
    }

    // 7. Huge output truncates to head+tail and spills full output to temp file
    const hugeOut = await bashTool.execute(
      {
        command: `node -e 'process.stdout.write("HEAD_MARKER\\n"); process.stdout.write("x".repeat(${MAX_BASH_OUTPUT_CHARS + 10_000})); process.stdout.write("\\nTAIL_MARKER\\n")'`,
      },
      { cwd: tmpDir },
    );
    assert.equal(typeof hugeOut, "string");
    const hugeText = String(hugeOut);
    assert.ok(hugeText.includes("HEAD_MARKER"));
    assert.ok(hugeText.includes("TAIL_MARKER"));
    const spillMatch = hugeText.match(/saved to (\S+\.log)/);
    assert.ok(spillMatch?.[1], "Truncated bash output must include spill log path");
    spillFilesToCleanup.push(spillMatch[1]);
    const spilledContent = await fs.readFile(spillMatch[1], "utf8");
    assert.ok(spilledContent.startsWith("HEAD_MARKER\n"));
    assert.ok(spilledContent.endsWith("\nTAIL_MARKER\n"));
    assert.ok(spilledContent.length > MAX_BASH_OUTPUT_CHARS + 10_000);

    // 8. Graceful SessionManager.close() while a bash tool is running kills child & rolls back SQLite
    const closeDbPath = path.join(tmpDir, "close-bash.db");
    const closePidFile = path.join(tmpDir, "close-bash.pid");
    let bashStartedResolve: (() => void) | undefined;
    const bashStarted = new Promise<void>((resolve) => {
      bashStartedResolve = resolve;
    });
    const { provider: closeBashProvider } = createMockProvider("mock-close-bash", [
      [
        {
          type: "response_complete",
          assistantMessage: {
            role: "assistant",
            text: "",
            toolCalls: [
              {
                id: "b_close",
                name: "bash",
                input: {
                  command: `sleep 30 & echo $! > "${closePidFile}"; wait`,
                  timeoutMs: 25_000,
                },
              },
            ],
          },
          stopReason: "tool_use",
          usage: ZERO_USAGE,
        },
      ],
    ]);

    const closeStore = new SqliteSessionStore(closeDbPath);
    const closeMgr = new SessionManager({
      store: closeStore,
      resolveProvider: () => closeBashProvider,
    });
    const closeSession = closeMgr.createSession({
      provider: closeBashProvider,
      model: "mock",
      cwd: tmpDir,
    });
    closeSession.subscribe((e) => {
      if (e.type === "tool_start" && e.name === "bash") {
        bashStartedResolve?.();
      }
    });

    const activeTurn = closeSession.sendMessage("Run long bash");
    await bashStarted;
    // Wait until the sleep child PID is written so we can verify it dies on close()
    let closeChildPid = 0;
    for (let i = 0; i < 40; i++) {
      try {
        const raw = (await fs.readFile(closePidFile, "utf8")).trim();
        if (raw && /^\d+$/.test(raw)) {
          closeChildPid = Number(raw);
          break;
        }
      } catch {
        // wait
      }
      await new Promise((r) => setTimeout(r, 25));
    }
    assert.ok(closeChildPid > 0, "Expected bash child PID before close()");

    await closeMgr.close();
    const closeOutcome = await activeTurn;
    assert.equal(closeOutcome.ok, false);
    if (!closeOutcome.ok) {
      assert.equal(closeOutcome.aborted, true);
    }

    // Verify child process is dead and SQLite cleanly rolled back to idle
    let closeChildAlive = true;
    for (let i = 0; i < 20; i++) {
      try {
        process.kill(closeChildPid, 0);
        await new Promise((r) => setTimeout(r, 25));
      } catch (err) {
        if ((err as NodeJS.ErrnoException).code === "ESRCH") {
          closeChildAlive = false;
          break;
        }
      }
    }
    assert.equal(closeChildAlive, false, "SessionManager.close() must kill active bash process group");

    const verifyStore = new SqliteSessionStore(closeDbPath);
    const verifyMgr = new SessionManager({
      store: verifyStore,
      resolveProvider: () => closeBashProvider,
    });
    assert.equal(verifyMgr.recoveredInterruptedCount, 0);
    const persistedAfterClose = verifyStore.getSession(closeSession.id);
    assert.equal(persistedAfterClose?.record.status, "idle");
    assert.equal(verifyStore.getEvents(closeSession.id).at(-1)?.type, "turn_failed");
    await verifyMgr.close();
  } finally {
    for (const file of spillFilesToCleanup) {
      await fs.rm(file, { force: true }).catch(() => undefined);
    }
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
}

async function verifyModelCatalogAndSeedConfig() {
  // 1. Seed repo models.json loads cleanly and defines the exact curated surface
  const seed = loadModelCatalog();
  assert.deepEqual(seed.default, {
    provider: "omlx",
    model: "Qwen3.6-35B-A3B-4bit",
  });
  const providerIds = seed.providers.filter((p) => p.enabled).map((p) => p.id);
  assert.deepEqual(providerIds, ["anthropic", "openrouter", "omlx"]);

  const byId = new Map(seed.providers.map((p) => [p.id, p.models.map((m) => m.id)]));
  assert.deepEqual(byId.get("anthropic"), ["claude-haiku-5-5", "claude-sonnet-5-5"]);
  assert.deepEqual(byId.get("openrouter"), [
    "deepseek/deepseek-v4.1-flash-1017",
    "z-ai/glm-5.3-flash",
  ]);
  assert.deepEqual(byId.get("omlx"), ["Qwen3.6-35B-A3B-4bit", "Qwen3.8-27B-4bit"]);

  // 2. Availability reflects env keys (local omlx always available; cloud providers need env keys)
  const availNoKeys = getProviderAvailability(seed, {});
  assert.equal(availNoKeys.find((p) => p.id === "omlx")?.available, true);
  assert.equal(availNoKeys.find((p) => p.id === "anthropic")?.available, false);
  assert.match(
    availNoKeys.find((p) => p.id === "anthropic")?.unavailableReason ?? "",
    /ANTHROPIC_API_KEY/,
  );
  assert.equal(availNoKeys.find((p) => p.id === "openrouter")?.available, false);

  const availWithOR = getProviderAvailability(seed, {
    OPENROUTER_API_KEY: "test-or-key",
  });
  assert.equal(availWithOR.find((p) => p.id === "openrouter")?.available, true);

  // 3. Startup resolution uses config.default and strictly rejects disallowed env overrides
  const startupDefault = resolveStartupSelection(seed, {});
  assert.equal(startupDefault.providerId, "omlx");
  assert.equal(startupDefault.model, "Qwen3.6-35B-A3B-4bit");

  const startupEnv = resolveStartupSelection(seed, {
    PROVIDER: "openrouter",
    MODEL: "z-ai/glm-5.3-flash",
    OPENROUTER_API_KEY: "test-or-key",
  });
  assert.equal(startupEnv.providerId, "openrouter");
  assert.equal(startupEnv.model, "z-ai/glm-5.3-flash");

  assert.throws(
    () =>
      resolveStartupSelection(seed, {
        PROVIDER: "openai",
        OPENAI_API_KEY: "test-key",
      }),
    /not allowed by model config/,
  );
  assert.throws(
    () =>
      resolveStartupSelection(seed, {
        PROVIDER: "omlx",
        MODEL: "zeta-2.1-mlx-4bit",
      }),
    /not allowed for provider "omlx"/,
  );

  // 4. Strict schema validation rejects invalid configs
  assert.throws(
    () =>
      parseModelCatalog({
        providers: { unknown_vendor: { models: ["m1"] } },
      }),
    /unknown provider "unknown_vendor"/,
  );
  // Prototype keys (constructor, toString, etc.) must never pass as registered providers
  assert.equal(isProviderId("constructor"), false);
  assert.equal(isProviderId("toString"), false);
  assert.throws(
    () =>
      parseModelCatalog({
        providers: { constructor: { models: ["m1"] } },
      }),
    /unknown provider "constructor"/,
  );
  assert.throws(
    () =>
      parseModelCatalog({
        providers: { omlx: { models: ["qwen", "qwen"] } },
      }),
    /duplicate model "qwen"/,
  );
  assert.throws(
    () =>
      parseModelCatalog({
        providers: { omlx: { models: ["   "] } },
      }),
    /empty model id/,
  );
  assert.throws(
    () =>
      parseModelCatalog({
        providers: { omlx: { enabled: true, models: [] } },
      }),
    /must define at least one model/,
  );
  assert.throws(
    () =>
      parseModelCatalog({
        default: { provider: "omlx", model: "unlisted-model" },
        providers: { omlx: { models: ["Qwen3.6-35B-A3B-4bit"] } },
      }),
    /default\.model "unlisted-model" is not allowed/,
  );
  assert.throws(
    () => loadModelCatalog({ configPath: "/nonexistent/path/models.json" }),
    /Failed to read model config/,
  );
}

async function verifyCatalogEnforcementAndConcurrencyGuards() {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-catalog-"));
  const dbPath = path.join(tmpDir, "sessions.db");

  const catalog = parseModelCatalog({
    default: { provider: "omlx", model: "Qwen3.6-35B-A3B-4bit" },
    providers: {
      omlx: {
        enabled: true,
        models: [
          { id: "Qwen3.6-35B-A3B-4bit", label: "Qwen 3.6", contextWindow: 32768 },
          { id: "Qwen3.8-27B-4bit", label: "Qwen 3.8", contextWindow: 65536 },
        ],
      },
      openrouter: {
        enabled: true,
        models: [
          { id: "deepseek/deepseek-v4.1-flash-1017", contextWindow: 128000 },
          { id: "z-ai/glm-5.3-flash", contextWindow: 128000 },
        ],
      },
    },
  });

  let releaseSlow!: () => void;
  let slowGate = new Promise<void>((r) => {
    releaseSlow = r;
  });
  const makeMock = (id: string, gate?: () => Promise<void>): LLMProvider => ({
    id,
    async *streamTurn(req) {
      if (gate) await gate();
      req.signal?.throwIfAborted();
      yield {
        type: "response_complete",
        assistantMessage: {
          role: "assistant",
          text: `${id}:${req.model}`,
          toolCalls: [],
        },
        stopReason: "end_turn",
        usage: ZERO_USAGE,
      };
    },
  });

  const omlxSlow = makeMock("omlx", () => slowGate);
  const omlxFast = makeMock("omlx");
  const openrouterFast = makeMock("openrouter");
  const openaiMock = makeMock("openai");

  try {
    // 1. Strict catalog enforcement on createSession, setModel, setProvider + contextWindow wiring
    const storeA = new SqliteSessionStore(dbPath);
    const mgrA = new SessionManager({
      store: storeA,
      modelCatalog: catalog,
      resolveProvider: (id) => (id === "openrouter" ? openrouterFast : omlxFast),
      createTools: () => ({ tools: [], deferredHint: "" }),
    });

    assert.throws(
      () =>
        mgrA.createSession({
          provider: openaiMock,
          model: "gpt-4.1",
          cwd: tmpDir,
        }),
      /Provider "openai" is not allowed/,
    );
    assert.throws(
      () =>
        mgrA.createSession({
          provider: omlxFast,
          model: "unlisted-model",
          cwd: tmpDir,
        }),
      /Model "unlisted-model" is not allowed/,
    );

    const sessionA = mgrA.createSession({
      provider: omlxFast,
      model: "Qwen3.6-35B-A3B-4bit",
      cwd: tmpDir,
    });
    assert.equal(sessionA.contextLimit, 32768);

    // Reject unlisted model in setModel without mutating state or seq
    assert.throws(() => sessionA.setModel("not-allowed"), /not allowed/);
    assert.equal(sessionA.getRecord().model, "Qwen3.6-35B-A3B-4bit");
    assert.equal(sessionA.getRecord().lastSeq, 0);

    // Allowed setModel updates model + catalog contextWindow
    sessionA.setModel("Qwen3.8-27B-4bit");
    assert.equal(sessionA.getRecord().model, "Qwen3.8-27B-4bit");
    assert.equal(sessionA.contextLimit, 65536);
    assert.equal(sessionA.getRecord().lastSeq, 1);

    // Re-entrant subscriber on session_updated can safely chain another setModel
    let reentrantDone = false;
    const stopReentrant = sessionA.subscribe((e) => {
      if (e.type === "session_updated" && !reentrantDone) {
        reentrantDone = true;
        sessionA.setModel("Qwen3.6-35B-A3B-4bit");
      }
    });
    sessionA.setModel("Qwen3.8-27B-4bit");
    stopReentrant();
    assert.equal(reentrantDone, true);
    assert.equal(sessionA.getRecord().model, "Qwen3.6-35B-A3B-4bit");

    // setProvider trims model, rejects unlisted provider/model, and accepts allowed pair
    assert.throws(() => sessionA.setProvider(omlxFast, "   "), /cannot be empty/);
    assert.throws(
      () => sessionA.setProvider(openaiMock, "gpt-4.1"),
      /Provider "openai" is not allowed/,
    );
    assert.throws(
      () => sessionA.setProvider(openrouterFast, "openai/gpt-4.1"),
      /Model "openai\/gpt-4.1" is not allowed/,
    );
    sessionA.setProvider(openrouterFast, "  z-ai/glm-5.3-flash  ");
    assert.equal(sessionA.getRecord().providerId, "openrouter");
    assert.equal(sessionA.getRecord().model, "z-ai/glm-5.3-flash");
    assert.equal(sessionA.contextLimit, 128000);

    // Switch back to omlx for multi-terminal concurrency tests
    sessionA.setProvider(omlxSlow, "Qwen3.6-35B-A3B-4bit");
    const baseSeq = sessionA.getRecord().lastSeq;

    // 2. Multi-terminal concurrency: live turn blocks competing setModel/setProvider,
    //    and stale checkpoint blocks both mutations and turn startup
    const storeB = new SqliteSessionStore(dbPath);
    const mgrB = new SessionManager({
      store: storeB,
      modelCatalog: catalog,
      resolveProvider: (id) => (id === "openrouter" ? openrouterFast : omlxFast),
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const storeC = new SqliteSessionStore(dbPath);
    const mgrC = new SessionManager({
      store: storeC,
      modelCatalog: catalog,
      resolveProvider: (id) => (id === "openrouter" ? openrouterFast : omlxFast),
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const sessionB = mgrB.getSession(sessionA.id);
    const sessionC = mgrC.getSession(sessionA.id);
    assert.ok(sessionB && sessionC);
    assert.equal(sessionB.getRecord().lastSeq, baseSeq);
    assert.equal(sessionC.getRecord().lastSeq, baseSeq);

    // Start live turn on Connection A
    const activeTurnA = sessionA.sendMessage("live turn");
    // Connection B must NOT mutate model, provider, or title while A is running
    assert.throws(
      () => sessionB.setModel("Qwen3.8-27B-4bit"),
      /currently running/,
    );
    assert.equal(sessionB.getRecord().model, "Qwen3.6-35B-A3B-4bit");
    assert.equal(sessionB.contextLimit, 32768);
    assert.throws(
      () => sessionB.setProvider(openrouterFast, "z-ai/glm-5.3-flash"),
      /currently running/,
    );
    assert.equal(sessionB.getRecord().providerId, "omlx");
    assert.throws(
      () => sessionB.setTitle("Concurrent rename"),
      /currently running/,
    );
    // Reloading a running cached session owned by THIS manager must reject cleanly
    assert.throws(
      () => mgrA.getSession(sessionA.id, { reload: true }),
      /Cannot reload running session/,
    );

    // Reloading from a DIFFERENT manager while sessionA is running caches a snapshot
    // with `isRunning === true` and `hasActiveRun === false`, and retires the displaced handle.
    const runningSnapshotB = mgrB.getSession(sessionA.id, { reload: true });
    assert.ok(runningSnapshotB);
    assert.equal(runningSnapshotB.isRunning, true);
    assert.equal(runningSnapshotB.hasActiveRun, false);
    assert.equal(runningSnapshotB.cancel(), false);
    assert.throws(
      () => sessionB.setTitle("Displaced handle rename"),
      /is closing/,
    );
    await assert.rejects(
      () => sessionB.sendMessage("displaced handle prompt"),
      /is closing/,
    );
    await assert.rejects(
      () => runningSnapshotB.sendMessage("blocked while other process runs"),
      /already running/,
    );
    assert.throws(
      () => mgrB.deleteSession(sessionA.id),
      /Cannot delete running session/,
    );

    // Finish turn A -> DB advances last_seq past C's stale un-reloaded snapshot and returns to idle
    releaseSlow();
    const turnARes = await activeTurnA;
    assert.equal(turnARes.ok, true);
    assert.ok(sessionA.getRecord().lastSeq > baseSeq);

    // Now C is stale: setTitle, setModel, and sendMessage must ALL reject with stale-checkpoint error
    // (setTitle must NOT bypass expectedLastSeq and silently re-sync C's lastSeq)
    const staleSeqC = sessionC.getRecord().lastSeq;
    assert.throws(
      () => sessionC.setTitle("Stale rename attempt"),
      /changed in another process/,
    );
    assert.equal(sessionC.getRecord().lastSeq, staleSeqC);
    assert.throws(
      () => sessionC.setModel("Qwen3.8-27B-4bit"),
      /changed in another process/,
    );
    assert.equal(sessionC.getRecord().model, "Qwen3.6-35B-A3B-4bit");
    await assert.rejects(
      () => sessionC.sendMessage("stale prompt"),
      /changed in another process/,
    );
    assert.equal(sessionC.isRunning, false);
    await mgrC.close();

    // Explicit reload on mgrB (whose cache currently holds `runningSnapshotB` with stale `isRunning === true`)
    // MUST succeed now that sessionA is idle in SQLite!
    assert.equal(mgrB.getSession(sessionA.id), runningSnapshotB);
    const reloadedB = mgrB.getSession(sessionA.id, { reload: true });
    assert.ok(reloadedB && reloadedB !== runningSnapshotB);
    assert.equal(reloadedB.isRunning, false);
    assert.equal(reloadedB.getRecord().lastSeq, sessionA.getRecord().lastSeq);
    assert.equal(reloadedB.getMessages().length, 2);
    const reloadedTurn = await reloadedB.sendMessage("after reload");
    assert.equal(reloadedTurn.ok, true);

    // Verify InMemorySessionStore enforces the exact same requireIdle & expectedLastSeq guards
    // including the stale setTitle-then-send regression
    const memStore = new InMemorySessionStore();
    const memMgr1 = new SessionManager({
      store: memStore,
      modelCatalog: catalog,
      resolveProvider: () => omlxFast,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const memMgr2 = new SessionManager({
      store: memStore,
      modelCatalog: catalog,
      resolveProvider: () => omlxFast,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const memSession1 = memMgr1.createSession({
      provider: omlxFast,
      model: "Qwen3.6-35B-A3B-4bit",
      cwd: tmpDir,
    });
    const memSession2 = memMgr2.getSession(memSession1.id);
    assert.ok(memSession2);

    memSession1.setModel("Qwen3.8-27B-4bit");
    assert.throws(
      () => memSession2.setTitle("Stale in-memory rename"),
      /changed in another process/,
    );
    await assert.rejects(
      () => memSession2.sendMessage("stale send after blocked rename"),
      /changed in another process/,
    );
    assert.equal(memStore.getSession(memSession1.id)?.record.model, "Qwen3.8-27B-4bit");

    memStore.beginRun(memSession1.id, { turnId: "external_turn" });
    assert.throws(
      () =>
        memStore.commitCheckpoint(
          memSession1.id,
          { model: "Qwen3.6-35B-A3B-4bit" },
          undefined,
          { requireIdle: true },
        ),
      /currently running/,
    );
    memStore.commitCheckpoint(memSession1.id, { status: "idle" }, {
      type: "turn_completed",
      turnId: "external_turn",
    });
    assert.throws(
      () => memStore.beginRun(memSession1.id, { expectedLastSeq: 0 }),
      /changed in another process/,
    );
    await memMgr2.close();
    await memMgr1.close();

    // 3. Injected commitCheckpoint write failure rolls back model, provider & contextLimit cleanly
    class FailCommitStore extends InMemorySessionStore {
      failCommits = false;
      override commitCheckpoint(
        id: string,
        patch: Parameters<InMemorySessionStore["commitCheckpoint"]>[1],
        event?: Parameters<InMemorySessionStore["commitCheckpoint"]>[2],
        options?: Parameters<InMemorySessionStore["commitCheckpoint"]>[3],
      ) {
        if (this.failCommits) {
          throw new Error("Injected checkpoint failure");
        }
        return super.commitCheckpoint(id, patch, event, options);
      }
    }
    const failStore = new FailCommitStore();
    const failMgr = new SessionManager({
      store: failStore,
      modelCatalog: catalog,
      resolveProvider: () => omlxFast,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const failSession = failMgr.createSession({
      provider: omlxFast,
      model: "Qwen3.6-35B-A3B-4bit",
      cwd: tmpDir,
    });
    failStore.failCommits = true;
    assert.throws(
      () => failSession.setModel("Qwen3.8-27B-4bit"),
      /Injected checkpoint failure/,
    );
    assert.equal(failSession.getRecord().model, "Qwen3.6-35B-A3B-4bit");
    assert.equal(failSession.contextLimit, 32768);

    assert.throws(
      () => failSession.setProvider(openrouterFast, "z-ai/glm-5.3-flash"),
      /Injected checkpoint failure/,
    );
    assert.equal(failSession.getRecord().providerId, "omlx");
    assert.equal(failSession.getRecord().model, "Qwen3.6-35B-A3B-4bit");
    assert.equal(failSession.contextLimit, 32768);

    assert.throws(
      () => failSession.setContextWindow(16384),
      /Injected checkpoint failure/,
    );
    assert.equal(failSession.contextLimit, 32768);
    assert.equal(failSession.getRecord().contextWindowOverride, null);
    await failMgr.close();

    // 4. Legacy session resume: loads history safely, blocks sendMessage AND compact until switched
    const legacyDbPath = path.join(tmpDir, "legacy.db");
    const unrestrictedStore = new SqliteSessionStore(legacyDbPath);
    const unrestrictedMgr = new SessionManager({
      store: unrestrictedStore,
      resolveProvider: () => omlxFast,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const legacySession = unrestrictedMgr.createSession({
      provider: omlxFast,
      model: "legacy-removed-model",
      cwd: tmpDir,
    });
    await legacySession.sendMessage("saved legacy history");
    await legacySession.sendMessage("second turn for summary compaction");
    const legacyId = legacySession.id;

    // Also persist a cloud session whose provider key will later be removed
    const anthropicSavedMock = makeMock("anthropic");
    const legacyCloudSession = unrestrictedMgr.createSession({
      provider: anthropicSavedMock,
      model: "claude-sonnet-5-5",
      cwd: tmpDir,
    });
    await legacyCloudSession.sendMessage("saved anthropic history");
    const legacyCloudId = legacyCloudSession.id;
    await unrestrictedMgr.close();

    let spyLegacyCalls = 0;
    const spyOmlx: LLMProvider = {
      id: "omlx",
      async *streamTurn(req) {
        spyLegacyCalls += 1;
        yield* omlxFast.streamTurn(req);
      },
    };

    const strictStore = new SqliteSessionStore(legacyDbPath);
    const strictMgr = new SessionManager({
      store: strictStore,
      modelCatalog: catalog,
      resolveProvider: (providerId) => {
        if (providerId === "omlx") return spyOmlx;
        throw new Error(`Missing ANTHROPIC_API_KEY for provider "${providerId}".`);
      },
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const resumedLegacy = strictMgr.getSession(legacyId);
    assert.ok(resumedLegacy);
    assert.equal(resumedLegacy.getMessages().length, 4);
    assert.equal(resumedLegacy.isCurrentModelAllowed(), false);
    await assert.rejects(
      () => resumedLegacy.sendMessage("blocked until switched"),
      /Model "legacy-removed-model" is not allowed/,
    );
    // Forced compaction on a disallowed legacy model must also reject with ZERO provider calls
    await assert.rejects(
      () => resumedLegacy.compact({ forceSummarize: true }),
      /Model "legacy-removed-model" is not allowed/,
    );
    assert.equal(
      spyLegacyCalls,
      0,
      "Disallowed legacy session compaction must never invoke the provider",
    );
    assert.equal(resumedLegacy.isRunning, false);

    resumedLegacy.setModel("Qwen3.8-27B-4bit");
    assert.equal(resumedLegacy.isCurrentModelAllowed(), true);
    const resumedTurn = await resumedLegacy.sendMessage("works after switching");
    assert.equal(resumedTurn.ok, true);
    assert.equal(spyLegacyCalls, 1);

    // Cloud session whose provider is disabled AND whose API key is missing must STILL load
    // so the user can read history and switch via setProvider()
    const resumedCloud = strictMgr.getSession(legacyCloudId);
    assert.ok(resumedCloud);
    assert.equal(resumedCloud.getMessages().length, 2);
    assert.equal(resumedCloud.isCurrentModelAllowed(), false);
    assert.match(resumedCloud.providerUnavailableReason ?? "", /ANTHROPIC_API_KEY/);
    await assert.rejects(
      () => resumedCloud.sendMessage("cannot send without switching"),
      /Provider "anthropic" is not allowed/,
    );
    resumedCloud.setProvider(omlxFast, "Qwen3.6-35B-A3B-4bit");
    assert.equal(resumedCloud.providerUnavailableReason, null);
    assert.equal(resumedCloud.isCurrentModelAllowed(), true);
    const switchedCloudTurn = await resumedCloud.sendMessage("resumed on omlx");
    assert.equal(switchedCloudTurn.ok, true);
    await strictMgr.close();

    await mgrB.close();
    await mgrA.close();
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
}

async function verifyInteractivePickerAndRenderer() {
  // 1. Pure state machine: disabled skipping, filtering, viewport clamping, confirm/cancel
  let state = createPickerState({
    title: "Select provider",
    options: [
      { value: "anthropic", label: "anthropic", disabled: true, disabledReason: "missing key" },
      { value: "openrouter", label: "openrouter" },
      { value: "omlx", label: "omlx" },
    ],
    initialValue: "anthropic", // disabled -> must fall back to first enabled ("openrouter")
    filterable: false,
  });
  assert.equal(state.cursor, 1);

  state = reducePickerKey(state, { name: "down" });
  assert.equal(state.cursor, 2);
  // Wrapping down skips index 0 (disabled) and lands on 1
  state = reducePickerKey(state, { name: "down" });
  assert.equal(state.cursor, 1);
  // Wrapping up skips index 0 (disabled) and lands on 2
  state = reducePickerKey(state, { name: "up" });
  assert.equal(state.cursor, 2);

  state = reducePickerKey(state, { name: "return" });
  assert.equal(state.status, "confirmed");
  assert.equal(state.selectedValue, "omlx");

  // Filter + viewport scrolling
  let longState = createPickerState({
    title: "Many models",
    options: Array.from({ length: 10 }, (_, i) => ({
      value: `model-${i}`,
      label: `Model ${i}`,
    })),
    maxVisible: 4,
    filterable: true,
  });
  for (let i = 0; i < 6; i++) {
    longState = reducePickerKey(longState, { name: "down" });
  }
  assert.equal(longState.cursor, 6);
  assert.equal(longState.scrollOffset, 3);
  const frameText = stripVTControlCharacters(renderPickerLines(longState).join("\n"));
  assert.ok(frameText.includes("↑ 3 more"));
  assert.ok(frameText.includes("↓ 3 more"));

  // Typing filter narrows to model-9 and backspace clears
  longState = reducePickerKey(longState, { sequence: "9" });
  assert.equal(longState.filter, "9");
  assert.equal(longState.cursor, 0);
  const filteredConfirm = reducePickerKey(longState, { name: "return" });
  assert.equal(filteredConfirm.selectedValue, "model-9");

  longState = reducePickerKey(longState, { name: "backspace" });
  assert.equal(longState.filter, "");

  // 2. Simulated TTY stream tests: 2-step provider -> model, Esc back, Ctrl+C abort, cleanup
  const createMockTty = () => {
    const emitter = new EventEmitter();
    const rawHistory: boolean[] = [];
    const chunks: string[] = [];
    const input: PickerInputStream & EventEmitter = Object.assign(emitter, {
      isTTY: true,
      isRaw: false,
      setRawMode(mode: boolean) {
        this.isRaw = mode;
        rawHistory.push(mode);
      },
      resume() {},
      pause() {},
    });
    const output = {
      rows: 24,
      columns: 80,
      write(chunk: string) {
        chunks.push(chunk);
      },
    };
    return { input, output, rawHistory, chunks };
  };

  const catalog = loadModelCatalog();

  // Flow A: open /use with OPENROUTER_API_KEY set (anthropic disabled), choose openrouter,
  // see cross-provider history warning, press Esc to go back, choose omlx -> Qwen3.8-27B-4bit
  {
    const { input, output, rawHistory, chunks } = createMockTty();
    const pickPromise = pickProviderAndModel({
      catalog,
      env: { OPENROUTER_API_KEY: "test-key" },
      activeProviderId: "omlx",
      activeModel: "Qwen3.6-35B-A3B-4bit",
      historyMessageCount: 4,
      input,
      output,
      skipEmitKeypressEvents: true,
    });

    // Initially highlighted on active provider "omlx" (index 2). Move up -> "openrouter" (index 1)
    input.emit("keypress", "", { name: "up" });
    input.emit("keypress", "\r", { name: "return" });
    await new Promise((r) => setImmediate(r));

    const midOutput = stripVTControlCharacters(chunks.join(""));
    assert.ok(
      midOutput.includes("4 existing history messages to openrouter"),
      "Cross-provider switch must display history notice",
    );

    // Esc back to provider list (should remember openrouter), move down to omlx, confirm
    input.emit("keypress", "\x1b", { name: "escape" });
    await new Promise((r) => setImmediate(r));
    input.emit("keypress", "", { name: "down" });
    input.emit("keypress", "\r", { name: "return" });
    await new Promise((r) => setImmediate(r));

    // In omlx models, cursor starts on current Qwen3.6 -> move down to Qwen3.8 -> confirm
    input.emit("keypress", "", { name: "down" });
    input.emit("keypress", "\r", { name: "return" });

    const choice = await pickPromise;
    assert.deepEqual(choice, {
      status: "confirmed",
      value: {
        providerId: "omlx",
        model: "Qwen3.8-27B-4bit",
      },
    });
    assert.equal(input.isRaw, false, "Raw mode must be restored on exit");
    assert.equal(input.listenerCount("keypress"), 0, "No keypress listener leaks");
    assert.ok(rawHistory.includes(true) && rawHistory.at(-1) === false);
    const fullOutput = chunks.join("");
    assert.ok(fullOutput.includes("\x1b[?25l"), "Picker hides cursor while open");
    assert.ok(fullOutput.includes("\x1b[?25h"), "Picker restores cursor on exit");
  }

  // Flow B: Ctrl+C in pickModelForProvider aborts cleanly and restores terminal
  {
    const { input, output, chunks } = createMockTty();
    const pickPromise = pickModelForProvider({
      catalog,
      providerId: "omlx",
      activeModel: "Qwen3.6-35B-A3B-4bit",
      input,
      output,
      skipEmitKeypressEvents: true,
    });
    input.emit("keypress", "\x03", { name: "c", ctrl: true });
    const res = await pickPromise;
    assert.equal(res.status, "aborted");
    assert.equal(res.reason, "ctrl_c");
    assert.equal(input.isRaw, false);
    assert.equal(input.listenerCount("keypress"), 0);
    assert.ok(chunks.join("").includes("\x1b[?25h"));
  }

  // Flow B2: SIGTERM restores terminal FIRST and preserves requested shutdown (both unit + real subprocess)
  {
    const { input, output, chunks } = createMockTty();
    let terminatedWith: NodeJS.Signals | null = null;
    let cursorRestoredBeforeSignal = false;
    let rawRestoredBeforeSignal = false;

    const pickPromise = runSelectPicker({
      title: "SIGTERM test",
      options: [
        { value: "a", label: "Model A" },
        { value: "b", label: "Model B" },
      ],
      input,
      output,
      skipEmitKeypressEvents: true,
      onTerminateSignal(sig) {
        terminatedWith = sig;
        cursorRestoredBeforeSignal = chunks.join("").includes("\x1b[?25h");
        rawRestoredBeforeSignal = input.isRaw === false;
      },
    });

    process.emit("SIGTERM", "SIGTERM");
    const res = await pickPromise;
    assert.deepEqual(res, { status: "aborted", reason: "sigterm" });
    assert.equal(terminatedWith, "SIGTERM", "Standalone SIGTERM must re-deliver SIGTERM");
    assert.equal(cursorRestoredBeforeSignal, true, "Cursor must be restored before re-raising SIGTERM");
    assert.equal(rawRestoredBeforeSignal, true, "Raw mode must be restored before re-raising SIGTERM");
    assert.equal(input.listenerCount("keypress"), 0);
  }

  // Flow B3: External AbortSignal (used by CLI SIGTERM handler) aborts pickProviderAndModel cleanly
  {
    const { input, output, chunks } = createMockTty();
    const ac = new AbortController();
    const pickPromise = pickProviderAndModel({
      catalog,
      env: { OPENROUTER_API_KEY: "test-key" },
      activeProviderId: "omlx",
      activeModel: "Qwen3.6-35B-A3B-4bit",
      input,
      output,
      signal: ac.signal,
      skipEmitKeypressEvents: true,
    });
    // Advance into model step then abort via shutdown signal
    input.emit("keypress", "\r", { name: "return" });
    await new Promise((r) => setImmediate(r));
    ac.abort();
    const res = await pickPromise;
    assert.deepEqual(res, { status: "aborted", reason: "signal" });
    assert.equal(input.isRaw, false);
    assert.ok(chunks.join("").includes("\x1b[?25h"));
    assert.equal(input.listenerCount("keypress"), 0);
  }

  // Flow B4: Real child process receiving SIGTERM while picker is open restores cursor and terminates with SIGTERM
  {
    const script = `
      import { EventEmitter } from "node:events";
      import { runSelectPicker } from "./src/ui/picker.js";
      const input = Object.assign(new EventEmitter(), {
        isTTY: true,
        isRaw: false,
        setRawMode(m) { this.isRaw = m; },
        resume() {},
        pause() {},
      });
      const output = {
        rows: 24,
        columns: 80,
        write(chunk) { process.stdout.write(chunk); },
      };
      const p = runSelectPicker({
        title: "Subprocess SIGTERM",
        options: [{ value: "a", label: "A" }],
        input,
        output,
        skipEmitKeypressEvents: true,
      });
      process.stderr.write("READY\\n");
      await p;
      // Keep event loop alive briefly if SIGTERM were swallowed so test would catch it
      setTimeout(() => process.exit(0), 3000);
    `;
    const child = spawn(
      process.execPath,
      ["--import", "tsx", "--input-type=module", "-e", script],
      { cwd: process.cwd(), stdio: ["ignore", "pipe", "pipe"] },
    );
    let childStdout = "";
    let childStderr = "";
    child.stdout.on("data", (d) => {
      childStdout += d.toString();
    });
    const exitInfo = await new Promise<{ code: number | null; signal: NodeJS.Signals | null }>(
      (resolve, reject) => {
        const timeout = setTimeout(() => {
          child.kill("SIGKILL");
          reject(new Error("Subprocess ignored SIGTERM while picker was open"));
        }, 5000);
        child.stderr.on("data", (d) => {
          childStderr += d.toString();
          if (childStderr.includes("READY")) {
            child.kill("SIGTERM");
          }
        });
        child.once("exit", (code, signal) => {
          clearTimeout(timeout);
          resolve({ code, signal });
        });
        child.once("error", (err) => {
          clearTimeout(timeout);
          reject(err);
        });
      },
    );
    assert.equal(
      exitInfo.signal,
      "SIGTERM",
      `Child must terminate with SIGTERM, got code=${exitInfo.code} signal=${exitInfo.signal}`,
    );
    assert.ok(
      childStdout.includes("\x1b[?25h"),
      "Child must restore terminal cursor before exiting on SIGTERM",
    );
  }

  // Flow C: runSelectPicker returns cancelled on Esc + handles wrapped rows in narrow terminals
  {
    const { input, output, chunks } = createMockTty();
    output.columns = 24;
    const longNotice =
      "Next turn will send 12 existing history messages to openrouter.";
    const p = runSelectPicker({
      title: "Narrow terminal test",
      notice: longNotice,
      options: [
        { value: "a", label: "deepseek/deepseek-v4.1-flash-1017" },
        { value: "b", label: "z-ai/glm-5.3-flash" },
      ],
      input,
      output,
      skipEmitKeypressEvents: true,
    });

    const logicalCount = renderPickerLines(
      createPickerState({
        title: "Narrow terminal test",
        notice: longNotice,
        options: [
          { value: "a", label: "deepseek/deepseek-v4.1-flash-1017" },
          { value: "b", label: "z-ai/glm-5.3-flash" },
        ],
      }),
    ).length;
    const expectedPhysical = countPhysicalRows(
      renderPickerLines(
        createPickerState({
          title: "Narrow terminal test",
          notice: longNotice,
          options: [
            { value: "a", label: "deepseek/deepseek-v4.1-flash-1017" },
            { value: "b", label: "z-ai/glm-5.3-flash" },
          ],
        }),
      ),
      24,
    );
    assert.ok(
      expectedPhysical > logicalCount,
      "Narrow terminal fixture should wrap beyond logical line count",
    );

    input.emit("keypress", "", { name: "down" });
    input.emit("keypress", "\x1b", { name: "escape" });
    assert.deepEqual(await p, { status: "cancelled" });
    assert.equal(input.listenerCount("keypress"), 0);
    assert.ok(
      chunks.join("").includes(`\x1b[${expectedPhysical}A\r\x1b[J`),
      `Picker clear must move up by physical wrapped rows (${expectedPhysical}), not logical lines (${logicalCount})`,
    );
  }

  // Flow C2: Wide CJK / Hangul / Emoji / combining-mark display width & narrow redraw accuracy
  {
    assert.equal(stringDisplayWidth("模型"), 4);
    assert.equal(stringDisplayWidth("モデル"), 6);
    assert.equal(stringDisplayWidth("모델"), 4);
    assert.equal(stringDisplayWidth("e\u0301"), 1);
    assert.equal(stringDisplayWidth("ＡＢ"), 4);
    assert.equal(stringDisplayWidth("🚀"), 2);
    assert.equal(stringDisplayWidth("❯↑↓×·"), 5);
    // Odd-column wrap boundary: 9 ASCII + 1 CJK (2 cols) in width 10 must wrap to 2 rows
    assert.equal(countPhysicalRows(["123456789模"], 10), 2);
    // Combining marks do not add extra columns
    assert.equal(countPhysicalRows(["e\u0301".repeat(10)], 10), 1);

    const { input, output, chunks } = createMockTty();
    output.columns = 20;
    output.rows = 24;
    const cjkOptions = [
      { value: "cn", label: "深度求索大语言模型测试版本" }, // 13 CJK chars = 26 cols (> 20)
      { value: "jp", label: "日本語モデル表示幅テスト" }, // 12 CJK chars = 24 cols (> 20)
    ];
    const p = runSelectPicker({
      title: "Select model",
      options: cjkOptions,
      input,
      output,
      skipEmitKeypressEvents: true,
    });
    const rendered = renderPickerLines(
      createPickerState({
        title: "Select model",
        options: cjkOptions,
      }),
      { columns: 20, rows: 24 },
    );
    const widePhysical = countPhysicalRows(rendered, 20);
    const naiveLengthRows = rendered.reduce(
      (sum, line) => sum + Math.max(1, Math.ceil(stripVTControlCharacters(line).length / 20)),
      0,
    );
    assert.ok(
      widePhysical > naiveLengthRows,
      `Wide CJK labels must count more physical rows (${widePhysical}) than UTF-16 length (${naiveLengthRows})`,
    );
    input.emit("keypress", "\x1b", { name: "escape" });
    assert.deepEqual(await p, { status: "cancelled" });
    assert.ok(
      chunks.join("").includes(`\x1b[${widePhysical}A\r\x1b[J`),
      `Clear must move up by wide-aware physical rows (${widePhysical})`,
    );
  }

  // Flow C3: Screen-height budget — picker NEVER exceeds output.rows - 1 even in narrow short terminals
  {
    const longOptions = Array.from({ length: 8 }, (_, i) => ({
      value: `opt-${i}`,
      label: `provider/very-long-model-identifier-variant-${i}-日本語テスト`,
      detail: "128k ctx · extra-long-metadata-description",
    }));
    const longNotice =
      "Next turn will send 24 existing history messages to openrouter across provider boundary.";

    const viewports = [
      { columns: 24, rows: 10 },
      { columns: 20, rows: 7 },
      { columns: 16, rows: 5 },
      { columns: 32, rows: 12 },
      { columns: 80, rows: 24 },
    ];
    for (const vp of viewports) {
      let s = createPickerState({
        title: "Select model (openrouter)",
        subtitle: "8 configured",
        notice: longNotice,
        options: longOptions,
        maxVisible: Math.max(1, Math.min(12, vp.rows - 6)),
      });
      for (const step of [0, 3, 7]) {
        while (s.cursor !== step) {
          s = reducePickerKey(s, { name: "down" });
        }
        const lines = renderPickerLines(s, vp);
        const rowsUsed = countPhysicalRows(lines, vp.columns);
        const maxAllowed = Math.max(1, vp.rows - 1);
        assert.ok(
          rowsUsed <= maxAllowed,
          `Viewport ${vp.columns}x${vp.rows} cursor=${step} used ${rowsUsed} rows > max ${maxAllowed}`,
        );
        const plain = stripVTControlCharacters(lines.join("\n"));
        assert.ok(
          plain.includes("❯"),
          `Viewport ${vp.columns}x${vp.rows} cursor=${step} must keep selected option visible`,
        );
      }
    }

    // Verify truncateToPhysicalRows handles ANSI + wide chars without leaking escapes or exceeding budget
    const trunc = truncateToPhysicalRows(
      "\x1b[36m  ❯ 日本語モデル長いラベルテスト\x1b[39m",
      14,
      1,
    );
    assert.equal(countPhysicalRows([trunc], 14), 1);
    assert.ok(stripVTControlCharacters(trunc).endsWith("…"));
    assert.ok(trunc.endsWith("\x1b[0m"));

    // Interactive navigation in a narrow short TTY (24x9): every clear sequence must stay <= 8 rows
    const { input, output, chunks } = createMockTty();
    output.columns = 24;
    output.rows = 9;
    const pickP = runSelectPicker({
      title: "Narrow short TTY",
      notice: longNotice,
      options: longOptions,
      input,
      output,
      skipEmitKeypressEvents: true,
    });
    input.emit("keypress", "", { name: "down" });
    input.emit("keypress", "", { name: "down" });
    input.emit("keypress", "", { name: "down" });
    input.emit("keypress", "\x1b", { name: "escape" });
    assert.deepEqual(await pickP, { status: "cancelled" });
    const clearMatches = [...chunks.join("").matchAll(/\x1b\[(\d+)A\r\x1b\[J/g)];
    assert.ok(clearMatches.length >= 4, "Expected clear sequence on every redraw and dismissal");
    for (const m of clearMatches) {
      const movedUp = Number(m[1]);
      assert.ok(
        movedUp <= output.rows - 1,
        `Clear moved up ${movedUp} rows which exceeds viewport limit ${output.rows - 1}`,
      );
    }
  }

  // Flow D: TerminalController TTY lifecycle — readLine -> picker handoff -> readLine -> EOF resolves cleanly
  {
    const rawModes: boolean[] = [];
    const termIn = Object.assign(new PassThrough(), {
      isTTY: true,
      isRaw: false,
      setRawMode(mode: boolean) {
        this.isRaw = mode;
        rawModes.push(mode);
      },
    });
    const termOut = Object.assign(new PassThrough(), {
      isTTY: true,
      rows: 24,
      columns: 80,
    });
    const controller = new TerminalController(termIn, termOut);
    assert.equal(controller.isInteractive, true);

    const line1Promise = controller.readLine("you › ");
    termIn.write("first command\n");
    assert.equal(await line1Promise, "first command");

    // Hand off to interactive picker and ensure readline does not collide
    const picked = await controller.withExclusiveInput(async () => {
      const pickP = pickModelForProvider({
        catalog,
        providerId: "omlx",
        activeModel: "Qwen3.6-35B-A3B-4bit",
        input: termIn,
        output: termOut,
      });
      await new Promise((r) => setImmediate(r));
      termIn.write("\x1b[B\r"); // Down arrow + Enter -> Qwen3.8-27B-4bit
      return pickP;
    });
    assert.deepEqual(picked, { status: "confirmed", value: "Qwen3.8-27B-4bit" });
    assert.equal(termIn.isRaw, false);
    assert.ok(rawModes.includes(true) && rawModes.at(-1) === false);

    // Subsequent readLine must work after picker returns
    const line2Promise = controller.readLine("you › ");
    termIn.write("second command\n");
    assert.equal(await line2Promise, "second command");

    // Closing stdin (EOF) while a TTY readLine is pending MUST settle promptly to null (never hang)
    const pendingOnEof = controller.readLine("you › ");
    termIn.end();
    const eofResult = await Promise.race([
      pendingOnEof,
      new Promise<string>((resolve) => setTimeout(() => resolve("TIMED_OUT"), 500)),
    ]);
    assert.equal(
      eofResult,
      null,
      "Pending TTY readLine must resolve to null on EOF instead of hanging",
    );
    controller.close();
  }

  // 3. Renderer promptLabel with context + renderModels live/configured/filter/showAll modes
  const outChunks: string[] = [];
  const renderer = createChalkRenderer({
    out: { write: (s) => outChunks.push(s) },
    err: { write: () => {} },
  });
  const labelWithCtx = stripVTControlCharacters(
    renderer.promptLabel({ providerId: "omlx", model: "Qwen3.6-35B-A3B-4bit" }),
  );
  assert.ok(labelWithCtx.includes("omlx:Qwen3.6-35B-A3B-4bit"));
  assert.ok(labelWithCtx.includes("you › "));

  const manyModels = Array.from({ length: 40 }, (_, i) => `vendor/model-${String(i).padStart(2, "0")}`);
  manyModels.push("z-ai/glm-5.3-flash");
  renderer.renderModels("openrouter", manyModels, "z-ai/glm-5.3-flash", {
    allowedModelIds: new Set(["z-ai/glm-5.3-flash", "vendor/model-39"]),
    source: "live",
  });
  const modelsText = stripVTControlCharacters(outChunks.join(""));
  assert.ok(modelsText.includes("41 live · 2 enabled in models.json"));
  assert.ok(modelsText.includes("z-ai/glm-5.3-flash [active]"));
  assert.ok(modelsText.includes("vendor/model-39 [enabled]"));
  assert.ok(modelsText.includes("/models --all or /models <filter>"));

  // Configured fallback must NOT label models as "live"
  outChunks.length = 0;
  renderer.renderModels("omlx", ["Qwen3.6-35B-A3B-4bit", "Qwen3.8-27B-4bit"], "Qwen3.6-35B-A3B-4bit", {
    allowedModelIds: new Set(["Qwen3.6-35B-A3B-4bit", "Qwen3.8-27B-4bit"]),
    source: "configured",
  });
  const configuredText = stripVTControlCharacters(outChunks.join(""));
  assert.ok(configuredText.includes("Configured models on omlx (2 configured in models.json)"));
  assert.equal(configuredText.includes("live"), false);

  // `--all` and filter expose every matching model without the 30-row cap
  outChunks.length = 0;
  renderer.renderModels("openrouter", manyModels, "z-ai/glm-5.3-flash", {
    allowedModelIds: new Set(["z-ai/glm-5.3-flash"]),
    source: "live",
    showAll: true,
  });
  const allText = stripVTControlCharacters(outChunks.join(""));
  assert.ok(allText.includes("vendor/model-38"));
  assert.equal(allText.includes("more (use /models"), false);

  outChunks.length = 0;
  renderer.renderModels("openrouter", manyModels, "z-ai/glm-5.3-flash", {
    allowedModelIds: new Set(["z-ai/glm-5.3-flash"]),
    source: "live",
    filter: "model-3",
  });
  const filteredText = stripVTControlCharacters(outChunks.join(""));
  assert.ok(filteredText.includes('matching "model-3"'));
  assert.ok(filteredText.includes("vendor/model-39"));
  assert.equal(filteredText.includes("vendor/model-00"), false);
}

async function verifySessionEventOrderingDeleteAndShutdownBehavior() {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-behavior-"));

  try {
    const fastEchoProvider: LLMProvider = {
      id: "echo",
      async *streamTurn(req) {
        req.signal?.throwIfAborted();
        const lastUser = [...req.messages]
          .reverse()
          .find((m) => m.role === "user");
        const reply = `echo:${typeof lastUser?.content === "string" ? lastUser.content : "msg"}`;
        yield { type: "text_delta", text: reply };
        yield {
          type: "response_complete",
          assistantMessage: { role: "assistant", text: reply, toolCalls: [] },
          stopReason: "end_turn",
          usage: {
            inputTokens: 10,
            outputTokens: 5,
            promptTokens: 10,
            cacheReadTokens: 0,
            cacheWriteTokens: 0,
          },
        };
      },
    };

    // 1. Multi-subscriber ordered delivery: automation subscriber chains Turn 2 from
    //    Turn 1's `turn_completed` while a passive SSE/UI subscriber records every event.
    //    Both subscribers must see strictly ascending seqs with Turn 1 `turn_completed`
    //    delivered BEFORE Turn 2 `user_message`, plus live ephemeral text_deltas in order.
    const orderMgr = new SessionManager({
      store: new InMemorySessionStore(),
      resolveProvider: () => fastEchoProvider,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const orderSession = orderMgr.createSession({
      provider: fastEchoProvider,
      model: "echo-1",
      cwd: tmpDir,
    });

    const autoSeen: Array<{ seq: number | null; type: string }> = [];
    const uiSeen: Array<{ seq: number | null; type: string }> = [];
    const unsubSiblingSeen: number[] = [];
    let chainedPromise: Promise<unknown> | null = null;
    let unsubSibling: (() => void) | null = null;

    orderSession.subscribe((e) => {
      autoSeen.push({ seq: e.seq, type: e.type });
      if (e.type === "turn_completed" && !chainedPromise) {
        orderSession.setTitle("Chained after turn 1");
        chainedPromise = orderSession.sendMessage("follow-up prompt");
      }
      if (e.type === "user_message" && unsubSibling) {
        // Unsubscribing a sibling during dispatch must stop further delivery immediately
        unsubSibling();
        unsubSibling = null;
      }
    });
    orderSession.subscribe((e) => {
      uiSeen.push({ seq: e.seq, type: e.type });
    });
    unsubSibling = orderSession.subscribe((e) => {
      if (e.seq !== null) unsubSiblingSeen.push(e.seq);
    });

    const t1 = await orderSession.sendMessage("first prompt");
    assert.equal(t1.ok, true);
    assert.ok(chainedPromise, "Automation listener should chain follow-up turn");
    await chainedPromise;

    const storedEvents = orderSession.getEvents();
    const expectedSeqs = storedEvents.map((e) => e.seq);
    const autoPersistedSeqs = autoSeen
      .filter((e) => e.seq !== null)
      .map((e) => e.seq);
    const uiPersistedSeqs = uiSeen
      .filter((e) => e.seq !== null)
      .map((e) => e.seq);

    assert.deepEqual(
      autoPersistedSeqs,
      expectedSeqs,
      "Automation subscriber must observe persisted events in exact stored seq order",
    );
    assert.deepEqual(
      uiPersistedSeqs,
      expectedSeqs,
      "Passive UI/SSE subscriber must observe persisted events in exact stored seq order (no inversion)",
    );

    const uiCompletedIdx = uiSeen.findIndex((e) => e.type === "turn_completed");
    const uiUpdatedIdx = uiSeen.findIndex((e) => e.type === "session_updated");
    const uiSecondUserIdx = uiSeen.findIndex(
      (e, idx) => idx > uiCompletedIdx && e.type === "user_message",
    );
    assert.ok(
      uiCompletedIdx >= 0 &&
        uiUpdatedIdx > uiCompletedIdx &&
        uiSecondUserIdx > uiUpdatedIdx,
      "Passive subscriber must see turn 1 completion -> title update -> turn 2 user_message in strict order",
    );
    assert.equal(
      uiSeen.filter((e) => e.type === "text_delta").length,
      2,
      "Ephemeral text_delta events must still stream to live subscribers",
    );
    assert.deepEqual(
      unsubSiblingSeen,
      [],
      "Listener unsubscribed during earlier callback in the same dispatch must not receive that event",
    );

    // 2. Reconnecting client (`subscribe({ afterSeq })`) catching up through re-entrant
    //    replay mutations AND mid-dispatch subscriptions without drops or duplicates.
    const replaySession = orderMgr.createSession({
      provider: fastEchoProvider,
      model: "echo-1",
      cwd: tmpDir,
    });
    replaySession.setTitle("v1"); // seq 1
    replaySession.setTitle("v2"); // seq 2

    const reconnectingSeqs: number[] = [];
    const stopReconnect = replaySession.subscribe(
      (e) => {
        if (e.seq !== null) reconnectingSeqs.push(e.seq);
        if (e.seq === 1) {
          replaySession.setTitle("v3-during-replay"); // seq 3
        }
      },
      { afterSeq: 0 },
    );
    replaySession.setTitle("v4-live"); // seq 4
    stopReconnect();
    assert.deepEqual(
      reconnectingSeqs,
      [1, 2, 3, 4],
      "Reconnecting subscriber must catch events committed during replay and seamlessly receive live events",
    );

    // Subscribe both an `afterSeq` client and a live-only client FROM INSIDE a live callback
    // while another event is already committed and queued behind the current event.
    const midReplayClientSeqs: number[] = [];
    const midLiveOnlyClientSeqs: number[] = [];
    let attachedMidDispatch = false;
    const stopDriver = replaySession.subscribe((e) => {
      if (e.seq === 5 && !attachedMidDispatch) {
        attachedMidDispatch = true;
        replaySession.setTitle("v6-queued-behind-5"); // seq 6 (queued!)
        replaySession.subscribe(
          (ev) => {
            if (ev.seq !== null) midReplayClientSeqs.push(ev.seq);
          },
          { afterSeq: 3 },
        );
        replaySession.subscribe((ev) => {
          if (ev.seq !== null) midLiveOnlyClientSeqs.push(ev.seq);
        });
      }
    });
    replaySession.setTitle("v5-trigger"); // seq 5 -> enqueues seq 6 & attaches clients
    replaySession.setTitle("v7-after-attach"); // seq 7
    stopDriver();

    assert.deepEqual(
      midReplayClientSeqs,
      [4, 5, 6, 7],
      "Mid-dispatch afterSeq subscriber must not duplicate already-replayed queued seq 6",
    );
    assert.deepEqual(
      midLiveOnlyClientSeqs,
      [7],
      "Mid-dispatch live-only subscriber must only receive events committed after it subscribed",
    );

    // Per-subscription token isolation: independent unsub handles + high afterSeq clamping
    const sharedSeqs: number[] = [];
    const sharedListener = (ev: SessionEvent) => {
      if (ev.seq !== null) sharedSeqs.push(ev.seq);
    };
    const unsubA = replaySession.subscribe(sharedListener);
    const unsubB = replaySession.subscribe(sharedListener, { afterSeq: 999 });
    unsubA(); // Must NOT cancel unsubB
    replaySession.setTitle("v8-after-unsubA"); // seq 8
    unsubB();
    assert.deepEqual(
      sharedSeqs,
      [8],
      "Unsubscribing one handle must not remove another subscription for the same callback, and future events after high afterSeq must still arrive",
    );

    // Late cancel during `assistant_message` must NOT persist `turn_end`,
    // and `waitForIdle()` must wait across a chained turn started inside `turn_completed`.
    const cancelMidTurnSession = orderMgr.createSession({
      provider: fastEchoProvider,
      model: "echo-1",
      cwd: tmpDir,
    });
    const stopCancelMid = cancelMidTurnSession.subscribe((ev) => {
      if (ev.type === "assistant_message") {
        cancelMidTurnSession.cancel();
      }
    });
    const midCancelOutcome = await cancelMidTurnSession.sendMessage("cancel on assistant_message");
    stopCancelMid();
    assert.equal(midCancelOutcome.ok, false);
    const midCancelTypes = cancelMidTurnSession.getEvents().map((e) => e.type);
    assert.equal(
      midCancelTypes.includes("turn_end"),
      false,
      "Cancelling during assistant_message must abort before persisting turn_end",
    );
    assert.equal(midCancelTypes.at(-1), "turn_failed");

    let chainedStarted = false;
    const stopWaitChain = cancelMidTurnSession.subscribe((ev) => {
      if (ev.type === "turn_completed" && !chainedStarted) {
        chainedStarted = true;
        void cancelMidTurnSession.sendMessage("chained turn for waitForIdle");
      }
    });
    const firstForWait = cancelMidTurnSession.sendMessage("first turn for waitForIdle");
    const idlePromise = cancelMidTurnSession.waitForIdle();
    await firstForWait;
    await idlePromise;
    stopWaitChain();
    assert.equal(chainedStarted, true);
    assert.equal(
      cancelMidTurnSession.hasActiveRun,
      false,
      "waitForIdle() must not resolve while a chained turn started in turn_completed is still active",
    );
    assert.equal(
      cancelMidTurnSession.getMessages().length,
      4,
      "Both turns must have settled before waitForIdle() resolved",
    );
    await orderMgr.close();

    // 3. Multi-connection SQLite TOCTOU delete race + InMemory parity + handle retirement
    const deleteDbPath = path.join(tmpDir, "delete-race.db");
    const peerStore = new SqliteSessionStore(deleteDbPath);
    let injectCompetingRun = false;
    class RacingDeleteStore extends SqliteSessionStore {
      override deleteSession(id: string): boolean {
        if (injectCompetingRun) {
          injectCompetingRun = false;
          // Another terminal claims the session right after our manager's local checks
          peerStore.beginRun(id, {
            turnId: "turn_competing_peer",
            event: {
              type: "user_message",
              turnId: "turn_competing_peer",
              content: "active work on peer terminal",
            },
          });
        }
        return super.deleteSession(id);
      }
    }

    const racingStore = new RacingDeleteStore(deleteDbPath);
    const racingMgr = new SessionManager({
      store: racingStore,
      resolveProvider: () => fastEchoProvider,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const targetSession = racingMgr.createSession({
      provider: fastEchoProvider,
      model: "echo-1",
      cwd: tmpDir,
    });

    injectCompetingRun = true;
    assert.throws(
      () => racingMgr.deleteSession(targetSession.id),
      /Cannot delete running session/,
      "Atomic store delete guard must reject when another connection claimed the run",
    );

    const surviving = peerStore.getSession(targetSession.id);
    assert.ok(surviving, "Running session row must survive rejected delete");
    assert.equal(surviving.record.status, "running");
    const survivingEvents = peerStore.getEvents(targetSession.id);
    assert.equal(survivingEvents.length, 1);
    assert.equal(survivingEvents[0]?.type, "user_message");
    assert.equal(
      racingMgr.getSession(targetSession.id),
      targetSession,
      "Failed delete must NOT evict the cached handle from SessionManager",
    );

    // Once peer finishes its turn, deletion succeeds and retires the cached handle
    peerStore.commitCheckpoint(
      targetSession.id,
      { status: "idle" },
      { type: "turn_completed", turnId: "turn_competing_peer" },
    );
    assert.equal(racingMgr.deleteSession(targetSession.id), true);
    assert.equal(peerStore.getSession(targetSession.id), null);
    assert.equal(peerStore.getEvents(targetSession.id).length, 0);
    assert.throws(
      () => targetSession.setTitle("use after delete"),
      /is closing/,
      "Deleted session handle must be retired",
    );
    await racingMgr.close();
    peerStore.close();

    // InMemorySessionStore parity for atomic running-session delete guard
    const memStore = new InMemorySessionStore();
    memStore.createSession({
      id: "ses_mem_running",
      title: "Running in memory",
      cwd: tmpDir,
      providerId: "echo",
      model: "echo-1",
      promptCaching: true,
      contextWindowOverride: null,
      state: {
        messages: [],
        contextTracker: new ContextTracker(8192).snapshotState(),
      },
    });
    memStore.beginRun("ses_mem_running", {
      turnId: "turn_mem_1",
      event: { type: "user_message", turnId: "turn_mem_1", content: "in flight" },
    });
    assert.throws(
      () => memStore.deleteSession("ses_mem_running"),
      /Cannot delete running session/,
    );
    assert.ok(memStore.getSession("ses_mem_running"));
    assert.equal(memStore.getEvents("ses_mem_running").length, 1);

    // Dead-PID crashed session must remain deletable without waiting for a restart
    // (both SqliteSessionStore and InMemorySessionStore)
    const deadOwnerPid = 888_777;
    let deadOwnerAlive = true;
    const deadPidDbPath = path.join(tmpDir, "dead-pid-delete.db");
    const deadPidSqlite = new SqliteSessionStore(deadPidDbPath, {
      ownerPid: deadOwnerPid,
      isProcessAlive: (pid) => (pid === deadOwnerPid ? deadOwnerAlive : true),
    });
    deadPidSqlite.createSession({
      id: "ses_dead_owner",
      title: "Crashed run",
      cwd: tmpDir,
      providerId: "echo",
      model: "echo-1",
      promptCaching: true,
      contextWindowOverride: null,
      state: {
        messages: [],
        contextTracker: new ContextTracker(8192).snapshotState(),
      },
    });
    deadPidSqlite.beginRun("ses_dead_owner", {
      turnId: "turn_dead_1",
      event: { type: "user_message", turnId: "turn_dead_1", content: "crashed" },
    });
    assert.throws(
      () => deadPidSqlite.deleteSession("ses_dead_owner"),
      /Cannot delete running session/,
    );
    deadOwnerAlive = false;
    assert.equal(
      deadPidSqlite.deleteSession("ses_dead_owner"),
      true,
      "SQLite deleteSession must allow removing an orphaned run whose owner PID is dead",
    );
    assert.equal(deadPidSqlite.getSession("ses_dead_owner"), null);
    assert.equal(deadPidSqlite.getEvents("ses_dead_owner").length, 0);
    deadPidSqlite.close();

    let deadMemAlive = true;
    const deadPidMem = new InMemorySessionStore({
      ownerPid: deadOwnerPid,
      isProcessAlive: (pid) => (pid === deadOwnerPid ? deadMemAlive : true),
    });
    deadPidMem.createSession({
      id: "ses_dead_mem",
      title: "Crashed mem run",
      cwd: tmpDir,
      providerId: "echo",
      model: "echo-1",
      promptCaching: true,
      contextWindowOverride: null,
      state: {
        messages: [],
        contextTracker: new ContextTracker(8192).snapshotState(),
      },
    });
    deadPidMem.beginRun("ses_dead_mem", {
      turnId: "turn_dead_mem",
      event: { type: "user_message", turnId: "turn_dead_mem", content: "crashed" },
    });
    deadMemAlive = false;
    assert.equal(
      deadPidMem.deleteSession("ses_dead_mem"),
      true,
      "InMemory deleteSession must allow removing an orphaned run whose owner PID is dead",
    );

    // 4. Graceful daemon shutdown under load:
    //    (a) `waitForIdle()` and `manager.close()` triggered synchronously from `user_message`
    //    (b) Admission closed while draining + concurrent/repeated `close()` calls
    //    (c) Displaced handle after `getSession(..., { reload: true })` cannot orphan a run
    const shutdownDbPath = path.join(tmpDir, "shutdown-lifecycle.db");
    class TracedCloseStore extends SqliteSessionStore {
      ops: string[] = [];
      closeCount = 0;

      override commitCheckpoint(
        id: string,
        patch: Parameters<SqliteSessionStore["commitCheckpoint"]>[1],
        event?: Parameters<SqliteSessionStore["commitCheckpoint"]>[2],
        options?: Parameters<SqliteSessionStore["commitCheckpoint"]>[3],
      ) {
        this.ops.push(`commit:${event?.type ?? "checkpoint"}`);
        return super.commitCheckpoint(id, patch, event, options);
      }

      override close(): void {
        this.closeCount += 1;
        this.ops.push("store:close");
        super.close();
      }
    }

    const slowAbortProvider: LLMProvider = {
      id: "slow-abort",
      async *streamTurn(req) {
        // Wait asynchronously even if aborted before streamTurn is entered so rollback
        // genuinely happens across a real timer tick after `user_message` callback returns.
        await new Promise<void>((resolve) => {
          const finish = () => setTimeout(resolve, 15);
          if (req.signal?.aborted) {
            finish();
          } else {
            req.signal?.addEventListener("abort", finish, { once: true });
          }
        });
        req.signal?.throwIfAborted();
        yield {
          type: "response_complete",
          assistantMessage: { role: "assistant", text: "done", toolCalls: [] },
          stopReason: "end_turn",
          usage: {
            inputTokens: 1,
            outputTokens: 1,
            promptTokens: 1,
            cacheReadTokens: 0,
            cacheWriteTokens: 0,
          },
        };
      },
    };

    const tracedStoreA = new TracedCloseStore(shutdownDbPath);
    const mgrA = new SessionManager({
      store: tracedStoreA,
      resolveProvider: () => slowAbortProvider,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const sessionA = mgrA.createSession({
      provider: slowAbortProvider,
      model: "slow-1",
      cwd: tmpDir,
    });

    // Displaced handle from an idle reload must be retired immediately even when lastSeq is unchanged
    const reloadedA = mgrA.getSession(sessionA.id, { reload: true });
    assert.ok(reloadedA && reloadedA !== sessionA);
    assert.throws(
      () => sessionA.setTitle("orphaned edit"),
      /is closing/,
      "Displaced handle after idle reload must reject mutations",
    );
    assert.throws(
      () => sessionA.subscribe(() => {}),
      /is closing/,
      "Displaced handle must reject new subscriptions",
    );
    assert.throws(
      () => sessionA.getEvents(),
      /is closing/,
      "Displaced handle must reject getEvents()",
    );
    await assert.rejects(
      () => sessionA.sendMessage("orphaned turn"),
      /is closing/,
      "Displaced handle after idle reload must not start an untracked run",
    );

    let waitForIdleSawActiveRun: boolean | null = null;
    let closeFromUserMsg1: Promise<void> | null = null;
    let closeFromUserMsg2: Promise<void> | null = null;

    reloadedA.subscribe((e) => {
      if (e.type === "user_message") {
        void reloadedA.waitForIdle().then(() => {
          waitForIdleSawActiveRun = reloadedA.hasActiveRun;
        });
        // Simulate SIGINT + SIGTERM racing during the opening event callback
        closeFromUserMsg1 = mgrA.close();
        closeFromUserMsg2 = mgrA.close();
      }
    });

    const turnOutcome = await reloadedA.sendMessage("shutdown during user_message");
    assert.equal(turnOutcome.ok, false);
    if (!turnOutcome.ok) {
      assert.equal(turnOutcome.aborted, true);
    }
    assert.ok(closeFromUserMsg1 && closeFromUserMsg2);
    assert.equal(
      closeFromUserMsg1,
      closeFromUserMsg2,
      "Concurrent close() calls must share a single drain promise",
    );

    // Admission must be closed both while draining and after shutdown finishes
    assert.throws(
      () =>
        mgrA.createSession({
          provider: slowAbortProvider,
          model: "slow-1",
          cwd: tmpDir,
        }),
      /SessionManager is closing or closed/,
    );
    assert.throws(
      () => mgrA.getSession(reloadedA.id),
      /SessionManager is closing or closed/,
    );
    assert.throws(
      () => mgrA.deleteSession(reloadedA.id),
      /SessionManager is closing or closed/,
    );
    assert.throws(
      () => mgrA.listSessions(),
      /SessionManager is closing or closed/,
    );

    await Promise.all([closeFromUserMsg1, closeFromUserMsg2]);
    // Repeated close() after completion must be an idempotent no-op
    await mgrA.close();

    assert.equal(
      waitForIdleSawActiveRun,
      false,
      "waitForIdle() invoked during user_message must not resolve while hasActiveRun is true",
    );
    assert.equal(
      tracedStoreA.closeCount,
      1,
      "store.close() must be invoked exactly once across concurrent & repeated close() calls",
    );
    assert.deepEqual(
      tracedStoreA.ops,
      ["commit:turn_failed", "store:close"],
      "Rollback checkpoint must commit strictly before SQLite closes",
    );

    // Reopen from disk to confirm zero crashed/running residue
    const checkStore = new SqliteSessionStore(shutdownDbPath);
    const checkMgr = new SessionManager({
      store: checkStore,
      resolveProvider: () => slowAbortProvider,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    assert.equal(checkMgr.recoveredInterruptedCount, 0);
    const finalPersisted = checkStore.getSession(reloadedA.id);
    assert.ok(finalPersisted);
    assert.equal(finalPersisted.record.status, "idle");
    assert.equal(finalPersisted.record.messageCount, 0);
    assert.equal(
      checkStore.getEvents(reloadedA.id).at(-1)?.type,
      "turn_failed",
    );
    await checkMgr.close();

    // Re-entrant `manager.close()` invoked synchronously from an AbortSignal listener
    // during `beginClose()` must share the same closePromise and call `store.close()` once.
    const reentrantCloseDb = path.join(tmpDir, "reentrant-close.db");
    const reentrantStore = new TracedCloseStore(reentrantCloseDb);
    let reentrantClosePromise: Promise<void> | null = null;
    let reentrantMgr!: SessionManager;
    const abortHookProvider: LLMProvider = {
      id: "abort-hook",
      async *streamTurn(req) {
        await new Promise<void>((resolve) => {
          req.signal?.addEventListener(
            "abort",
            () => {
              reentrantClosePromise = reentrantMgr.close();
              setTimeout(resolve, 10);
            },
            { once: true },
          );
        });
        req.signal?.throwIfAborted();
      },
    };
    reentrantMgr = new SessionManager({
      store: reentrantStore,
      resolveProvider: () => abortHookProvider,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    const reentrantSession = reentrantMgr.createSession({
      provider: abortHookProvider,
      model: "hook-1",
      cwd: tmpDir,
    });
    const inFlightHookTurn = reentrantSession.sendMessage("trigger abort hook");
    // Yield a macrotask so provider.streamTurn registers its abort listener
    await new Promise((r) => setTimeout(r, 10));
    const outerClosePromise = reentrantMgr.close();
    assert.equal(
      reentrantClosePromise,
      outerClosePromise,
      "Re-entrant manager.close() inside abort listener must share the active closePromise",
    );
    await Promise.all([outerClosePromise, inFlightHookTurn]);
    assert.equal(
      reentrantStore.closeCount,
      1,
      "Re-entrant close() inside abort listener must close SQLite exactly once",
    );
    assert.deepEqual(
      reentrantStore.ops,
      ["commit:turn_failed", "store:close"],
      "Rollback must still commit before SQLite closes under re-entrant close()",
    );
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
}

function verifyCliHelp() {
  const cli = fileURLToPath(new URL("./index.ts", import.meta.url));
  const help = execFileSync(process.execPath, ["--import", "tsx", cli, "--help"], {
    encoding: "utf8",
    timeout: 5_000,
  });
  assert.match(help, /^Usage: my-pie \[options\]/m);
  assert.match(help, /--config <path>.*bundled models\.json/);
}

const verificationOptions = { timeout: 30_000 };

test("CLI help documents the command and model catalog path", verificationOptions, verifyCliHelp);
test("Agent loop recovers from tool errors across iterations", verificationOptions, verifyToolCallAndErrorRecovery);
test("Agent loop stops at the iteration limit", verificationOptions, verifyMaxIterationsCap);
test("Agent loop preserves history across provider switches", verificationOptions, verifyMidConversationProviderSwitch);
test("Anthropic requests set three prompt cache breakpoints", verificationOptions, verifyAnthropicPromptCaching);
test("OpenAI-compatible requests set provider-specific cache options", verificationOptions, verifyOpenAICompatibleAndOpenRouterCaching);
test("Anthropic streams text, tool arguments, and cache usage", verificationOptions, verifyAnthropicStream);
test("OpenAI-compatible streams reassemble tool calls and report final usage", verificationOptions, verifyOpenAICompatibleStream);
test("Anthropic rejects cancellation after streaming begins", verificationOptions, (t) =>
  verifyProviderStreamAbort(
    t,
    createAnthropicFixtureProvider,
    [...anthropicTextFrames, anthropicNextTextFrame].map(anthropicFrame).join(""),
  ),
);
test("OpenAI-compatible rejects cancellation after streaming begins", verificationOptions, (t) =>
  verifyProviderStreamAbort(t, createOpenAIFixtureProvider, openAIFrame(openAITextChunk)),
);
test("Deferred tools preserve the prompt cache prefix", verificationOptions, verifyHybridDeferredToolsPreserveCache);
test("Core tools read, write, edit, and search workspace files", verificationOptions, verifyCoreFileTools);
test("Chalk renderer formats and flushes streamed output", verificationOptions, verifyChalkRenderer);
test("Terminal streams Markdown and preserves raw piped output", verificationOptions, verifyTerminalMarkdown);
test("Agent loop rolls back an aborted multi-iteration turn", verificationOptions, verifyAbortAndAtomicRollback);
test("Context tracking, compaction, and restore preserve conversation state", verificationOptions, verifyContextTrackingAndCompaction);
test("Tools use the session working directory and propagate aborts", verificationOptions, verifyToolContextAndSignalAbort);
test("SQLite preserves sessions and event replay across restarts", verificationOptions, verifyHybridSqliteStoreAndRestartSurvival);
test("SQLite rolls back the event when a checkpoint write fails", verificationOptions, verifySqliteCheckpointRollback);
test("Parallel sessions isolate turns and recover interrupted runs", verificationOptions, verifyParallelSessionsAndCrashRecovery);
test("Session ownership protects concurrent turns, rollback, and shutdown", verificationOptions, verifySessionHardeningRegressions);
test("Core tools enforce symlink containment and handle file boundaries", verificationOptions, verifyFiveToolCoreSurfaceAndSymlinkContainment);
test("Image tool results survive provider translation, compaction, and persistence", verificationOptions, verifyMultimodalReadFileProvidersCompactionAndPersistence);
test("Bash handles process-group cancellation, timeouts, and output spill", verificationOptions, verifyBashToolLifecycleAndAdversarialCases);
test("Model catalog validates configuration and provider availability", verificationOptions, verifyModelCatalogAndSeedConfig);
test("Catalog enforcement and store concurrency guards handle stale sessions", verificationOptions, verifyCatalogEnforcementAndConcurrencyGuards);
test("Interactive picker handles key input, signals, and terminal restoration", verificationOptions, verifyInteractivePickerAndRenderer);
test("Session events stay ordered during replay, deletion, and shutdown", verificationOptions, verifySessionEventOrderingDeleteAndShutdownBehavior);
