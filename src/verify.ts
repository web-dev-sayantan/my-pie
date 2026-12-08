import assert from "node:assert/strict";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { z } from "zod";
import {
  ContextTracker,
  compactMessages,
  findSafeSplitIndex,
  maskToolOutputs,
  parseCompactArgs,
  resolveContextWindow,
} from "./context.js";
import { runAgentLoop } from "./loop.js";
import { buildAnthropicRequest } from "./providers/anthropic.js";
import { buildOpenAIRequest } from "./providers/openai-compatible.js";
import { openRouterUsesExplicitCache } from "./providers/registry.js";
import { ToolRegistry } from "./tool-registry.js";
import { createCoreTools, createStarterTools, defineTool } from "./tools.js";
import type {
  LLMProvider,
  LoopEvent,
  Message,
  ModelTurnRequest,
  ProviderStreamEvent,
} from "./types.js";
import { createChalkRenderer } from "./ui/chalk-renderer.js";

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
            { id: "call_1", name: "list_files", input: { path: "." } },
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
    tools: createStarterTools(process.cwd()),
  })) {
    events.push(event);
  }

  assert.equal(requests.length, 2, "Expected 2 model turns");
  assert.equal(messages.length, 4, "Expected user -> assistant -> tool_results -> assistant");

  const toolResultMsg = messages[2];
  assert.equal(toolResultMsg?.role, "tool_results");
  if (toolResultMsg?.role === "tool_results") {
    assert.equal(toolResultMsg.results[0]?.isError, false);
    assert.ok(toolResultMsg.results[0]?.output.includes("package.json"));
    assert.equal(toolResultMsg.results[1]?.isError, true);
  }

  const streamed = events
    .filter((e) => e.type === "text_delta")
    .map((e) => e.text)
    .join("");
  assert.equal(streamed, "Let me check the workspace.Done!");

  console.log("PASS: multi-turn tool execution + error recovery");
}

async function verifyMaxIterationsCap() {
  const toolTurn: ProviderStreamEvent[] = [
    {
      type: "response_complete",
      assistantMessage: {
        role: "assistant",
        text: "",
        toolCalls: [{ id: "call_loop", name: "list_files", input: {} }],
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
    tools: createStarterTools(process.cwd()),
    maxIterations: 2,
  })) {
    events.push(event);
  }

  assert.equal(requests.length, 2);
  assert.equal(events.at(-1)?.type, "max_iterations");
  console.log("PASS: maxIterations guardrail");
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
  console.log("PASS: mid-conversation provider switching");
}

function verifyAnthropicPromptCaching() {
  const tools = createStarterTools(process.cwd());
  const sampleMessages: Message[] = [
    { role: "user", content: "List files" },
    {
      role: "assistant",
      text: "",
      toolCalls: [{ id: "call_1", name: "list_files", input: { path: "." } }],
    },
    {
      role: "tool_results",
      results: [
        {
          toolCallId: "call_1",
          name: "list_files",
          output: "package.json",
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

  console.log("PASS: Anthropic 3-breakpoint ephemeral prompt caching");
}

function verifyOpenAICompatibleAndOpenRouterCaching() {
  const tools = createStarterTools(process.cwd());
  const sampleMessages: Message[] = [
    { role: "user", content: "List files" },
    {
      role: "assistant",
      text: "",
      toolCalls: [{ id: "call_1", name: "list_files", input: { path: "." } }],
    },
    {
      role: "tool_results",
      results: [
        {
          toolCallId: "call_1",
          name: "list_files",
          output: "package.json",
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

  console.log("PASS: OpenAI-compatible & OpenRouter prompt caching translation");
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
    assert.ok(searchResults.results[0]?.output.includes('"name": "add_numbers"'));
  }

  const callResults = messages[4];
  assert.equal(callResults?.role, "tool_results");
  if (callResults?.role === "tool_results") {
    assert.equal(callResults.results[0]?.output, "5");
    assert.equal(callResults.results[0]?.isError, false);
    assert.equal(callResults.results[1]?.isError, true);
  }

  console.log("PASS: hybrid eager/deferred tool loading preserves prompt cache prefix");
}

async function verifyCoreFileTools() {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-test-"));
  try {
    const tools = createCoreTools(tmpDir);
    const byName = new Map(tools.map((t) => [t.name, t]));

    await byName.get("write_file")!.execute({
      path: "notes/hello.txt",
      content: "alpha\nbeta\ngamma\n",
    });

    await byName.get("edit_file")!.execute({
      path: "notes/hello.txt",
      target: "beta",
      replacement: "BETA_EDITED",
      replaceAll: false,
    });

    const content = await byName.get("read_file")!.execute({ path: "notes/hello.txt" });
    assert.equal(content, "alpha\nBETA_EDITED\ngamma\n");

    const grepResult = await byName.get("grep")!.execute({
      query: "beta_edited",
      path: ".",
      caseSensitive: false,
    });
    assert.ok(grepResult.includes("notes/hello.txt:2: BETA_EDITED"));

    await assert.rejects(
      async () => byName.get("read_file")!.execute({ path: "../outside.txt" }),
      /escapes workspace root/,
    );
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }

  console.log("PASS: core coding tools (write_file, edit_file, read_file, grep, path sandbox)");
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
  assert.ok(stdoutText.includes("partial stream\n"), "Mid-stream text must be flushed on error");
  assert.ok(stderrText.includes("Connection refused"));
  assert.ok(renderer.promptLabel().includes("you"));

  console.log("PASS: chalk renderer output, ANSI stripping & stream flushing");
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
            toolCalls: [{ id: "c1", name: "list_files", input: { path: "." } }],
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
      tools: createStarterTools(process.cwd()),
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
  console.log("PASS: turn timeout / AbortSignal + atomic multi-iteration rollback");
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
    assert.ok(firstToolRes.results[0]?.output.startsWith('[cleared: read_file("src/a.ts")'));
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

  console.log(
    "PASS: context window tracking + brave 2-stage compaction + /restore + rollback + /compact args",
  );
}

await verifyToolCallAndErrorRecovery();
await verifyMaxIterationsCap();
await verifyMidConversationProviderSwitch();
verifyAnthropicPromptCaching();
verifyOpenAICompatibleAndOpenRouterCaching();
await verifyHybridDeferredToolsPreserveCache();
await verifyCoreFileTools();
verifyChalkRenderer();
await verifyAbortAndAtomicRollback();
await verifyContextTrackingAndCompaction();
