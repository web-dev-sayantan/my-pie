import assert from "node:assert/strict";
import { execFileSync, spawn, spawnSync } from "node:child_process";
import { EventEmitter, once } from "node:events";
import fs from "node:fs/promises";
import { createServer } from "node:net";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { PassThrough } from "node:stream";
import { createInterface } from "node:readline";
import { test, type TestContext } from "node:test";
import { fileURLToPath } from "node:url";
import { stripVTControlCharacters } from "node:util";
import Anthropic from "@anthropic-ai/sdk";
import OpenAI from "openai";
import { z } from "zod";
import { BashSandboxUnavailableError } from "./bash-sandbox.js";
import {
  previewScopedFileRestore,
  readFileImage,
  type FileCheckpoint,
} from "./experiments/scoped-file-restore.js";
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
import { createOpenAIResponsesProvider } from "./providers/openai-responses.js";
import { isProviderId, openRouterUsesExplicitCache } from "./providers/registry.js";
import { SessionManager } from "./session.js";
import {
  InMemorySessionStore,
  SqliteSessionStore,
  type SessionEvent,
  type SessionStateSnapshot,
  type SessionStore,
  type SessionStoreRuntimeOptions,
} from "./store.js";
import { ToolRegistry, createDefaultToolRegistry } from "./tool-registry.js";
import { startLocalDaemon, type LocalDaemon } from "./transport/daemon.js";
import { acquireDaemonLease } from "./transport/daemon-lease.js";
import {
  MAX_CAPTURED_TOOL_OUTPUT_BYTES,
  MAX_CAPTURED_TOOL_OUTPUTS_PER_SESSION,
} from "./tool-output.js";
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
import type { JsonlRecord } from "./ui/jsonl.js";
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
import { acquireWorkspaceLease } from "./workspace-lease.js";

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

async function verifyRunOutcomes() {
  class FailingOutcomeStore extends InMemorySessionStore {
    override commitCheckpoint(...args: Parameters<InMemorySessionStore["commitCheckpoint"]>) {
      if (args[2]?.type === "turn_incomplete" && this.failIncomplete) {
        throw new Error("Injected incomplete checkpoint failure");
      }
      return super.commitCheckpoint(...args);
    }
    failIncomplete = false;
  }

  const store = new FailingOutcomeStore();
  let toolRuns = 0;
  let iteration = 0;
  const tool = defineTool({
    name: "observe",
    description: "Record an observation.",
    inputSchema: z.object({}),
    async execute() {
      toolRuns++;
      return "observed";
    },
  });
  const provider: LLMProvider = {
    id: "outcome-fixture",
    async *streamTurn(request) {
      const prompt = request.messages.findLast((message) => message.role === "user")?.content;
      if (prompt === "failure") throw new Error("Provider unavailable");
      if (prompt === "timeout") {
        // Simulate an SDK that substitutes a generic AbortError for the timeout.
        await new Promise<void>((resolve) => request.signal?.addEventListener("abort", () => resolve(), { once: true }));
        throw new DOMException("SDK request aborted", "AbortError");
      }
      const stopReason = prompt === "incomplete" ? "max_tokens" : prompt === "iterate" ? "tool_use" : "end_turn";
      yield {
        type: "response_complete",
        stopReason,
        usage: ZERO_USAGE,
        assistantMessage: {
          role: "assistant",
          text: stopReason === "tool_use" ? "" : "Model text",
          toolCalls: stopReason === "end_turn" ? [] : [{ id: `call_${++iteration}`, name: "observe", input: {} }],
        },
      };
    },
  };
  const manager = new SessionManager({
    store,
    resolveProvider: () => provider,
    createTools: () => ({ tools: [tool], deferredHint: "" }),
    defaultTurnTimeoutMs: 40,
  });
  const createSession = () => manager.createSession({ provider, model: "fixture", cwd: process.cwd() });
  try {
    const session = createSession();
    let chained: ReturnType<typeof session.sendMessage> | undefined;
    const terminalCheckpoints: Array<ReturnType<typeof store.getSession>> = [];
    session.subscribe((event) => {
      if (event.type === "turn_incomplete") {
        terminalCheckpoints.push(store.getSession(session.id));
        chained = session.sendMessage("continue");
      }
    });
    const capped = await session.sendMessage("incomplete");
    assert.deepEqual(capped, {
      status: "incomplete", ok: false, turnId: capped.turnId,
      cause: "max_tokens", aborted: false, timedOut: false,
    });
    assert.equal(toolRuns, 0);
    const checkpoint = terminalCheckpoints[0];
    assert.equal(terminalCheckpoints.length, 1);
    assert.equal(checkpoint?.record.status, "idle");
    assert.equal(checkpoint.record.messageCount, 2);
    assert.deepEqual(checkpoint.state.messages, [
      { role: "user", content: "incomplete" },
      { role: "assistant", text: "Model text", toolCalls: [] },
    ]);
    assert.ok(chained);
    assert.equal((await chained).status, "completed");

    const iterating = createSession();
    const cappedIterations = await iterating.sendMessage("iterate");
    assert.equal(cappedIterations.status, "incomplete");
    assert.equal(cappedIterations.cause, "max_iterations");
    const events = store.getEvents(iterating.id);
    const limit = events.find((event) => event.type === "max_iterations");
    assert.equal(toolRuns, limit?.iterations);
    assert.ok(toolRuns > 0);
    assert.equal(events.at(-1)?.type, "turn_incomplete");
    const messages = iterating.getMessages();
    assert.equal(messages.length, toolRuns * 2 + 1);
    for (let i = 1; i < messages.length; i += 2) {
      const call = messages[i];
      const result = messages[i + 1];
      assert.equal(call?.role, "assistant");
      assert.equal(result?.role, "tool_results");
      assert.equal(call.toolCalls[0]?.id, result.results[0]?.toolCallId);
    }

    const unstable = createSession();
    const failed = await unstable.sendMessage("failure");
    assert.equal(failed.status, "failed");
    assert.equal(failed.error, "Provider unavailable");
    const timedOut = await unstable.sendMessage("timeout");
    assert.equal(timedOut.status, "failed");
    assert.equal(timedOut.timedOut, true);
    const timeoutEvent = store.getEvents(unstable.id).at(-1);
    assert.equal(timeoutEvent?.type, "turn_failed");
    assert.equal(timeoutEvent.timedOut, true);

    store.failIncomplete = true;
    const rejected = await unstable.sendMessage("incomplete");
    assert.equal(rejected.status, "failed");
    assert.match(rejected.error, /Injected incomplete checkpoint failure/);
    assert.equal(store.getEvents(unstable.id).some((event) => event.type === "turn_incomplete"), false);
    assert.deepEqual(unstable.getMessages(), []);
    store.failIncomplete = false;

    let closing: Promise<void> | undefined;
    unstable.subscribe((event) => {
      if (event.type === "turn_end") closing = manager.close();
    });
    const cancelled = await unstable.sendMessage("incomplete");
    assert.ok(closing);
    await closing;
    assert.equal(cancelled.status, "cancelled");
    assert.deepEqual(unstable.getMessages(), []);
  } finally {
    await manager.close();
  }
}

async function verifyWorkspaceEffects() {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-effects-"));
  const dbPath = path.join(cwd, "sessions.db");
  const provider: LLMProvider = {
    id: "effects-fixture",
    async *streamTurn(request) {
      const last = request.messages.at(-1);
      const requestedFile = last?.role === "user" ? last.content : undefined;
      const call = requestedFile === "bash"
        ? { id: "bash", name: "bash", input: { command: "printf observed > command.txt; exit 7" } }
        : requestedFile
          ? { id: "write", name: "write_file", input: { path: requestedFile, content: "observed" } }
          : undefined;
      yield {
        type: "response_complete",
        assistantMessage: {
          role: "assistant",
          text: call ? "" : "Done",
          toolCalls: call ? [call] : [],
        },
        stopReason: call ? "tool_use" : "end_turn",
        usage: ZERO_USAGE,
      };
    },
  };
  const storeA = new SqliteSessionStore(dbPath);
  const managerA = new SessionManager({ store: storeA, resolveProvider: () => provider });
  const storeB = new SqliteSessionStore(dbPath);
  const managerB = new SessionManager({ store: storeB, resolveProvider: () => provider });
  try {
    const session = managerA.createSession({ provider, model: "fixture", cwd });
    const competing = managerB.getSession(session.id);
    assert.ok(competing);
    let shuttingDown: Promise<void> | undefined;
    session.subscribe((event) => {
      if (event.type === "tool_effect_intent" && event.action.kind === "file") {
        event.action.requestedPath = "ignored-subscriber-mutation.txt";
      }
      if (event.type === "tool_effect_result") shuttingDown = managerA.close();
    });
    const inFlight = session.sendMessage("cancelled.txt");
    await assert.rejects(competing.sendMessage("competing.txt"), /already running/);
    const cancelled = await inFlight;
    await shuttingDown;
    assert.ok(shuttingDown, "A live effect result callback should have started shutdown.");
    assert.equal(cancelled.status, "cancelled");
    const confirmed = {
      invocationId: "1",
      tool: "write_file",
      action: { kind: "file", requestedPath: "cancelled.txt" },
      status: "confirmed",
    };
    assert.deepEqual(cancelled.workspaceEffects, [confirmed]);
    assert.equal(await fs.readFile(path.join(cwd, "cancelled.txt"), "utf8"), "observed");
    await assert.rejects(fs.access(path.join(cwd, "competing.txt")), { code: "ENOENT" });

    const reopened = managerB.getSession(session.id, { reload: true });
    assert.ok(reopened);
    assert.deepEqual(reopened.getMessages(), []);
    assert.deepEqual(reopened.getWorkspaceEffects(cancelled.turnId), [confirmed]);
    const other = managerB.createSession({ provider, model: "fixture", cwd });
    assert.deepEqual(other.getWorkspaceEffects(cancelled.turnId), []);
    assert.deepEqual(reopened.getWorkspaceEffects("legacy-turn-without-effects"), []);
    assert.throws(() => storeB.appendEvent(other.id, {
      type: "tool_effect_result", turnId: cancelled.turnId, invocationId: "1", result: "returned",
    }), /not active in this session/);
    const command = await other.sendMessage("bash");
    assert.equal(command.status, "completed");
    assert.deepEqual(command.workspaceEffects, [{
      invocationId: "1", tool: "bash", action: { kind: "command" }, status: "possible",
    }]);
    assert.equal(await fs.readFile(path.join(cwd, "command.txt"), "utf8"), "observed");

    const injection = new DatabaseSync(dbPath);
    try {
      injection.exec(`
        CREATE TRIGGER reject_effect_result BEFORE INSERT ON session_events
        WHEN NEW.type = 'tool_effect_result'
        BEGIN SELECT RAISE(ABORT, 'injected result failure'); END
      `);
      const failed = await reopened.sendMessage("uncertain.txt");
      assert.equal(failed.status, "failed");
      assert.match(failed.error, /injected result failure/);
      const pending = {
        invocationId: "1",
        tool: "write_file",
        action: { kind: "file", requestedPath: "uncertain.txt" },
        status: "uncertain",
      };
      assert.deepEqual(failed.workspaceEffects, [pending]);
      assert.equal(await fs.readFile(path.join(cwd, "uncertain.txt"), "utf8"), "observed");
      const afterFailure = managerB.getSession(session.id, { reload: true });
      assert.deepEqual(afterFailure?.getMessages(), []);
      assert.deepEqual(afterFailure?.getWorkspaceEffects(failed.turnId), [pending]);
      assert.equal(afterFailure?.getRecord().status, "idle");
      assert.equal(afterFailure?.getEvents().at(-1)?.type, "turn_failed");
    } finally {
      injection.close();
    }
  } finally {
    await Promise.all([managerA.close(), managerB.close()]);
    await fs.rm(cwd, { recursive: true, force: true });
  }
}

async function verifyWorkspaceWriteOwnership(t: TestContext) {
  const temp = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-workspace-owner-"));
  const repo = path.join(temp, "repo");
  const nested = path.join(repo, "nested");
  const alias = path.join(temp, "alias");
  const otherWorktree = path.join(temp, "other-worktree");
  const otherNested = path.join(otherWorktree, "subdirectory");
  const otherAlias = path.join(temp, "other-alias");
  let release!: () => void;
  let enter!: () => void;
  const held = new Promise<void>((resolve) => { release = resolve; });
  const entered = new Promise<void>((resolve) => { enter = resolve; });
  const provider: LLMProvider = {
    id: "workspace-owner-fixture",
    async *streamTurn(request) {
      const last = request.messages.at(-1);
      const prompt = last?.role === "user" ? last.content : undefined;
      if (prompt === "alpha") {
        enter();
        await held;
      }
      const toolCalls = prompt === "alpha" || prompt === "beta" ? [{
        id: "edit", name: "edit_file",
        input: { path: "shared.txt", target: prompt, replacement: prompt.toUpperCase() },
      }] : [];
      yield {
        type: "response_complete",
        assistantMessage: { role: "assistant", text: toolCalls.length ? "" : "Done", toolCalls },
        stopReason: toolCalls.length ? "tool_use" : "end_turn",
        usage: ZERO_USAGE,
      };
    },
  };
  const store = new SqliteSessionStore(path.join(temp, "first.db"));
  const manager = new SessionManager({ store });
  const peer = new SessionManager({ store: new SqliteSessionStore(path.join(temp, "second.db")) });
  const reader = new SessionManager({ store: new InMemorySessionStore(), toolPolicy: { mode: "read-only" } });
  try {
    await Promise.all([
      fs.mkdir(path.join(repo, ".git"), { recursive: true }),
      fs.mkdir(nested, { recursive: true }),
      fs.mkdir(otherNested, { recursive: true }),
    ]);
    await fs.writeFile(path.join(otherWorktree, ".git"), "gitdir: ../repo/.git/worktrees/other\n");
    await fs.symlink(repo, alias, "dir");
    await fs.symlink(otherNested, otherAlias, "dir");
    const otherLease = acquireWorkspaceLease(otherWorktree);
    try {
      assert.throws(() => acquireWorkspaceLease(otherAlias), /overlapping workspace/);
      acquireWorkspaceLease(repo).release();
    } finally {
      otherLease.release();
    }
    const sharedFile = path.join(repo, "shared.txt");
    await fs.writeFile(sharedFile, "alpha\nbeta\n");
    await fs.writeFile(path.join(otherWorktree, "shared.txt"), "alpha\nbeta\n");
    assert.throws(() => acquireWorkspaceLease(sharedFile), { code: "ENOTDIR" });
    assert.throws(() => acquireWorkspaceLease(path.join(temp, "missing")), { code: "ENOENT" });

    const first = manager.createSession({ cwd: alias, provider, model: "fixture" });
    const second = peer.createSession({ cwd: repo, provider, model: "fixture" });
    const aliasedPeer = peer.createSession({ cwd: alias, provider, model: "fixture" });
    const inNestedDirectory = peer.createSession({ cwd: nested, provider, model: "fixture" });
    const inParentDirectory = peer.createSession({ cwd: temp, provider, model: "fixture" });
    const readOnly = reader.createSession({ cwd: repo, provider, model: "fixture" });
    const separate = peer.createSession({ cwd: otherWorktree, provider, model: "fixture" });
    const queue = peer.createSession({ cwd: repo, provider, model: "fixture" });

    // The workspace is already claimed when SQLite starts the turn. A failure
    // inserting the start event must release it without changing the session.
    const fault = new DatabaseSync(path.join(temp, "first.db"));
    try {
      fault.exec(`CREATE TRIGGER fail_workspace_start BEFORE INSERT ON session_events
        WHEN NEW.type = 'user_message' BEGIN SELECT RAISE(ABORT, 'injected start failure'); END`);
      await assert.rejects(first.sendMessage("start fails"), /injected start failure/);
      assert.deepEqual(first.getEvents(), []);
      assert.equal(first.getRecord().status, "idle");
      assert.equal((await second.sendMessage("proof of release")).status, "completed");
    } finally {
      fault.exec("DROP TRIGGER IF EXISTS fail_workspace_start");
      fault.close();
    }

    const commitCheckpoint = store.commitCheckpoint.bind(store);
    t.mock.method(store, "commitCheckpoint", (...args: Parameters<typeof commitCheckpoint>) => {
      if (args[2]?.type === "turn_failed" || args[2]?.type === "turn_completed") {
        assert.throws(() => acquireWorkspaceLease(repo), /overlapping workspace/);
      }
      return commitCheckpoint(...args);
    });
    let retry: ReturnType<typeof second.sendMessage> | undefined;
    let reentrantCompletion: ReturnType<typeof second.sendMessage> | undefined;
    const unsubscribe = second.subscribe((event) => {
      if (event.type !== "turn_completed") return;
      unsubscribe();
      reentrantCompletion = second.sendMessage("after the successful edit");
    });
    first.subscribe((event) => {
      if (event.type === "tool_effect_result") first.cancel();
      if (event.type === "turn_failed") retry = second.sendMessage("beta");
    });
    const beforeConflict = second.getEvents();
    const inFlight = first.sendMessage("alpha");
    await Promise.race([
      entered,
      inFlight.then((outcome) => assert.fail(`Writer settled early: ${outcome.status}`)),
    ]);
    for (const candidate of [second, aliasedPeer, inNestedDirectory, inParentDirectory]) {
      await assert.rejects(candidate.sendMessage("blocked"), /already running.*overlapping workspace/);
      assert.equal(candidate.getRecord().status, "idle");
    }
    assert.deepEqual(second.getEvents(), beforeConflict);
    assert.equal(inNestedDirectory.getEvents().length, 0);
    assert.equal(inParentDirectory.getEvents().length, 0);
    assert.equal((await readOnly.sendMessage("read-only peer")).status, "completed");
    assert.equal((await separate.sendMessage("independent worktree")).status, "completed");
    queue.enqueueFollowUp({ requestId: "blocked-followup", content: "resume when the workspace is free" });
    await assert.rejects(queue.resumeFollowUps(), /overlapping workspace/);
    assert.equal(queue.getFollowUps()[0]?.status, "queued");
    await fs.unlink(alias);
    await fs.symlink(otherWorktree, alias, "dir");

    release();
    assert.equal((await inFlight).status, "cancelled");
    assert.ok(retry, "The terminal callback should have started the next writer.");
    assert.equal((await retry).status, "completed");
    assert.ok(reentrantCompletion, "The successful turn should also release before notifying subscribers.");
    assert.equal((await reentrantCompletion).status, "completed");
    assert.equal(await fs.readFile(sharedFile, "utf8"), "ALPHA\nBETA\n");
    assert.equal(await fs.readFile(path.join(otherWorktree, "shared.txt"), "utf8"), "alpha\nbeta\n");
    await queue.resumeFollowUps();
    assert.equal(queue.getFollowUps()[0]?.status, "started");
    assert.equal(queue.getEvents().filter((event) => event.type === "turn_completed").length, 1);
  } finally {
    release();
    await Promise.all([manager.close(), peer.close(), reader.close()]);
    await fs.rm(temp, { recursive: true, force: true });
  }
}

async function verifyWorkspaceLeaseAcrossProcesses() {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-workspace-process-"));
  const child = spawn(process.execPath, ["--import", import.meta.resolve("tsx"), "--input-type=module", "-e", `
    import { acquireWorkspaceLease } from ${JSON.stringify(new URL("./workspace-lease.ts", import.meta.url).href)};
    let lease = acquireWorkspaceLease(process.argv[1]);
    process.stdin.on("data", (input) => {
      if (String(input).trim() === "release") {
        setTimeout(() => lease.release(), 10);
      } else {
        lease = acquireWorkspaceLease(process.argv[1]);
        console.log("claimed");
      }
    });
    console.log("ready");
  `, cwd], { stdio: ["pipe", "pipe", "pipe"], env: { ...process.env, TMPDIR: cwd } });
  const lines = createInterface({ input: child.stdout });
  const closed = once(child, "close");
  const guard = setTimeout(() => child.kill("SIGKILL"), 5_000);
  let stderr = "";
  child.stderr.setEncoding("utf8").on("data", (data: string) => { stderr += data; });
  try {
    const ready = await Promise.race([once(lines, "line").then(([line]) => line), closed.then(() => null)]);
    assert.equal(ready, "ready", stderr);
    const nested = path.join(cwd, "nested");
    await fs.mkdir(nested);
    assert.throws(() => acquireWorkspaceLease(nested), /already running.*overlapping workspace/);
    // An ancestor's temporary denial must be retried. A separate process
    // releases the ancestor while this process is waiting inside SQLite.
    child.stdin.write("release\n");
    acquireWorkspaceLease(nested).release();
    const claimed = once(lines, "line");
    child.stdin.write("claim\n");
    assert.equal(await Promise.race([claimed.then(([line]) => line), closed.then(() => null)]), "claimed", stderr);
    assert.throws(() => acquireWorkspaceLease(nested), /already running.*overlapping workspace/);
    child.kill("SIGKILL");
    await closed;
    acquireWorkspaceLease(nested).release();
  } finally {
    clearTimeout(guard);
    lines.close();
    child.kill("SIGKILL");
    await closed.catch(() => {});
    await fs.rm(cwd, { recursive: true, force: true });
  }
}

async function verifyWorkspaceLeaseCleanup(t: TestContext) {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-workspace-cleanup-"));
  const lease = acquireWorkspaceLease(cwd);
  const close = DatabaseSync.prototype.close;
  let closeCount = 0;
  const mock = t.mock.method(DatabaseSync.prototype, "close", function (this: DatabaseSync) {
    close.call(this);
    if (++closeCount === 1) throw new Error("injected close failure");
  });
  try {
    assert.throws(lease.release, (error) => {
      assert.ok(error instanceof AggregateError);
      assert.match(String(error.errors[0]), /injected close failure/);
      return true;
    });
    assert.ok(closeCount > 1, "Ancestor connections must still be closed.");
    assert.doesNotThrow(lease.release);
    assert.equal(mock.mock.callCount(), closeCount);
  } finally {
    mock.mock.restore();
    lease.release();
    await fs.rm(cwd, { recursive: true, force: true });
  }
}

async function verifyProjectInstructions() {
  const temp = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-instructions-"));
  const root = path.join(temp, "repo");
  const pkg = path.join(root, "packages");
  const cwd = path.join(pkg, "app");
  const external = path.join(temp, "other");
  const linked = path.join(root, "linked");
  const store = new InMemorySessionStore();
  const response: ProviderStreamEvent[] = [{
    type: "response_complete",
    assistantMessage: { role: "assistant", text: "Finished", toolCalls: [] },
    stopReason: "end_turn",
    usage: ZERO_USAGE,
  }];
  const { provider, requests } = createMockProvider("instructions-fixture", Array.from({ length: 6 }, () => response));
  const manager = new SessionManager({
    store,
    resolveProvider: () => provider,
    createTools: () => ({ tools: [], deferredHint: "- deferred hint" }),
  });
  try {
    await fs.mkdir(cwd, { recursive: true });
    await Promise.all([fs.mkdir(external), fs.mkdir(linked)]);
    await fs.writeFile(path.join(root, ".git"), "gitdir: /elsewhere\n");
    await fs.writeFile(path.join(temp, "AGENTS.md"), "ancestor must not load");
    await fs.writeFile(path.join(root, "AGENTS.md"), "Root prefers spaces.");
    await fs.writeFile(path.join(pkg, "AGENTS.md"), `Package rules\n${"a".repeat(8_192)}\ncutoff sentinel`);
    await fs.writeFile(path.join(cwd, "AGENTS.md"), "App prefers tabs.");
    await fs.symlink(path.join(temp, "AGENTS.md"), path.join(linked, "AGENTS.md"));

    const app = manager.createSession({ provider, model: "fixture", cwd });
    const guidance = app.getProjectInstructions();
    assert.equal(guidance.root, await fs.realpath(root));
    assert.deepEqual(guidance.sources, [
      { path: "AGENTS.md", truncated: false },
      { path: path.join("packages", "AGENTS.md"), truncated: true },
      { path: path.join("packages", "app", "AGENTS.md"), truncated: false },
    ]);
    await app.sendMessage("First prompt");
    const system = requests[0]!.system;
    assert.match(system, /deferred hint[\s\S]*Root prefers spaces[\s\S]*Package rules[\s\S]*App prefers tabs/);
    assert.doesNotMatch(system, /ancestor must not load|cutoff sentinel/);
    await app.sendMessage("Second prompt");
    assert.equal(requests[1]!.system, system);
    assert.equal((await app.compact({ forceSummarize: true })).changed, true);
    await app.sendMessage("After compaction");
    assert.equal(requests[3]!.system, system);

    const outside = manager.createSession({ provider, model: "fixture", cwd: external });
    assert.deepEqual(outside.getProjectInstructions().sources, []);
    await outside.sendMessage("Another workspace");
    assert.doesNotMatch(requests[4]!.system, /Root prefers spaces|ancestor must not load/);
    const withSymlink = manager.createSession({ provider, model: "fixture", cwd: linked });
    assert.match(withSymlink.getProjectInstructions().sources.at(-1)!.skipped!, /regular file/);

    await fs.writeFile(path.join(cwd, "AGENTS.md"), "App now prefers two spaces.");
    const reloaded = manager.getSession(app.id, { reload: true });
    assert.ok(reloaded);
    await reloaded.sendMessage("After reload");
    assert.match(requests[5]!.system, /App now prefers two spaces/);
    assert.doesNotMatch(requests[5]!.system, /App prefers tabs/);
  } finally {
    await manager.close();
    await fs.rm(temp, { recursive: true, force: true });
  }
}

async function verifyActiveTurnSteering() {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-steering-"));
  const dbPath = path.join(root, "sessions.sqlite");
  let startTool!: () => void;
  let resumeTool!: () => void;
  const toolStarted = new Promise<void>((resolve) => { startTool = resolve; });
  const toolResume = new Promise<void>((resolve) => { resumeTool = resolve; });
  const tool = defineTool({
    name: "wait_for_user",
    description: "Wait for the steering fixture.",
    inputSchema: z.object({}),
    access: "read",
    async execute() {
      startTool();
      await toolResume;
      return "all tool output";
    },
  });
  const answer = (text: string): ProviderStreamEvent => ({
    type: "response_complete",
    assistantMessage: { role: "assistant", text, toolCalls: [] },
    stopReason: "end_turn",
    usage: ZERO_USAGE,
  });
  const { provider, requests } = createMockProvider("steering", [
    [
      { type: "text_delta", text: "streamed" },
      {
        type: "response_complete",
        assistantMessage: {
          role: "assistant", text: "planning",
          toolCalls: [{ id: "wait", name: "wait_for_user", input: {} }],
        },
        stopReason: "tool_use",
        usage: ZERO_USAGE,
      },
    ],
    [answer("first answer")],
    [answer("corrected answer")],
    [answer("next turn")],
  ]);
  const store = new SqliteSessionStore(dbPath, { ownerPid: 52_001, isProcessAlive: () => true });
  const peer = new SqliteSessionStore(dbPath, { ownerPid: 52_002, isProcessAlive: () => true });
  const manager = new SessionManager({
    store,
    resolveProvider: () => provider,
    createTools: () => ({ tools: [tool], deferredHint: "" }),
  });
  const peerManager = new SessionManager({ store: peer, resolveProvider: () => provider });
  const injection = new DatabaseSync(dbPath);
  try {
    const session = manager.createSession({ provider, model: "fixture", cwd: root });
    const attachedPeer = peerManager.getSession(session.id);
    assert.ok(attachedPeer);
    const errors: unknown[] = [];
    let firstTurnId = "";
    let nextTurn: Promise<unknown> | undefined;
    let capturedDuplicate = false;
    let gracefulStops = 0;
    session.subscribe((event) => {
      try {
        if (event.type === "text_delta" && !firstTurnId) {
          firstTurnId = event.turnId;
          assert.deepEqual(session.steer({
            expectedTurnId: firstTurnId, requestId: "stream", content: "while streaming",
          }), { turnId: firstTurnId, requestId: "stream", duplicate: false });
        } else if (event.type === "steering_accepted" && event.requestId === "stream") {
          capturedDuplicate = session.steer({
            expectedTurnId: firstTurnId, requestId: "stream", content: "while streaming",
          }).duplicate;
        } else if (event.type === "turn_end" && event.stopReason === "end_turn" && event.turnId === firstTurnId) {
          if (++gracefulStops === 1) {
            session.steer({ expectedTurnId: firstTurnId, requestId: "near-end", content: "after normal stop" });
          }
        } else if (event.type === "turn_completed" && event.turnId === firstTurnId) {
          assert.equal(session.activeTurnId, null);
          nextTurn = session.sendMessage("new turn");
          assert.throws(() => session.steer({
            expectedTurnId: firstTurnId, requestId: "late", content: "old turn",
          }), /not accepting steering/);
        }
      } catch (error) {
        errors.push(error);
      }
    });
    const inFlight = session.sendMessage("start");
    await Promise.race([toolStarted, inFlight.then(() => {
      throw new Error("The steering fixture turn finished before the tool started.");
    })]);
    assert.equal(session.activeTurnId, firstTurnId);
    assert.throws(() => attachedPeer.steer({
      expectedTurnId: firstTurnId, requestId: "competing", content: "peer",
    }), /not accepting steering/);
    assert.throws(() => peer.appendEvent(session.id, {
      type: "steering_accepted", turnId: firstTurnId, requestId: "peer", content: "peer",
    }), /not active in this session/);
    assert.throws(() => session.steer({
      expectedTurnId: firstTurnId, requestId: "stream", content: "changed request",
    }), /already used for different content/);
    injection.exec(`
      CREATE TRIGGER reject_steering_acceptance BEFORE INSERT ON session_events
      WHEN NEW.type = 'steering_accepted'
      BEGIN SELECT RAISE(ABORT, 'injected steering acceptance failure'); END;
    `);
    const duringTool = { expectedTurnId: firstTurnId, requestId: "tool", content: "while tool is running" };
    assert.throws(() => session.steer(duringTool), /injected steering acceptance failure/);
    injection.exec("DROP TRIGGER reject_steering_acceptance");
    assert.equal(session.steer(duringTool).duplicate, false);
    resumeTool();
    const first = await inFlight;
    await nextTurn;
    assert.equal(first.status, "completed");
    assert.ok(nextTurn);
    assert.deepEqual(errors, []);
    assert.equal(capturedDuplicate, true);
    assert.deepEqual(requests[1]?.messages.map((message) => message.role), [
      "user", "assistant", "tool_results", "user", "user",
    ]);
    assert.deepEqual(requests[1]?.messages.slice(-2), [
      { role: "user", content: "while streaming" },
      { role: "user", content: "while tool is running" },
    ]);
    assert.deepEqual(requests[2]?.messages.at(-1), { role: "user", content: "after normal stop" });
    const events = store.getEvents(session.id);
    const acceptances = events.filter((event) => event.type === "steering_accepted");
    assert.deepEqual(acceptances.map(({ turnId, requestId }) => [turnId, requestId]), [
      [firstTurnId, "stream"], [firstTurnId, "tool"], [firstTurnId, "near-end"],
    ]);
    const deliveries = events.filter((event) => event.type === "steering_delivered");
    assert.deepEqual(deliveries.map(({ turnId, requestId, iteration }) => [turnId, requestId, iteration]), [
      [firstTurnId, "stream", 2], [firstTurnId, "tool", 2], [firstTurnId, "near-end", 3],
    ]);
    assert.ok(events.find((event) => event.type === "tool_end")!.seq < deliveries[0]!.seq);
    assert.throws(() => session.steer(duringTool), /not accepting steering/);
  } finally {
    resumeTool();
    injection.close();
    await Promise.all([manager.close(), peerManager.close()]);
    await fs.rm(root, { recursive: true, force: true });
  }
}

async function verifySteeringDisposition() {
  class FailingDeliveryStore extends InMemorySessionStore {
    override appendEvent(...args: Parameters<InMemorySessionStore["appendEvent"]>) {
      if (args[1].type === "steering_delivered") throw new Error("injected steering delivery failure");
      return super.appendEvent(...args);
    }
  }
  const store = new FailingDeliveryStore();
  const { provider, requests } = createMockProvider("steering-disposition", [
    [
      { type: "text_delta", text: "before cap" },
      {
        type: "response_complete",
        assistantMessage: { role: "assistant", text: "partial", toolCalls: [] },
        stopReason: "max_tokens",
        usage: ZERO_USAGE,
      },
    ],
    [
      { type: "text_delta", text: "before failed delivery" },
      {
        type: "response_complete",
        assistantMessage: { role: "assistant", text: "normal stop", toolCalls: [] },
        stopReason: "end_turn",
        usage: ZERO_USAGE,
      },
    ],
    [{ type: "text_delta", text: "before shutdown" }],
  ]);
  const manager = new SessionManager({
    store, resolveProvider: () => provider, createTools: () => ({ tools: [], deferredHint: "" }),
  });
  try {
    const capped = manager.createSession({ provider, model: "fixture" });
    capped.subscribe((event) => {
      if (event.type === "text_delta") {
        capped.steer({ expectedTurnId: event.turnId, requestId: "capped", content: "try again" });
      }
    });
    assert.equal((await capped.sendMessage("budget")).status, "incomplete");
    const incomplete = store.getEvents(capped.id).at(-1);
    assert.equal(incomplete?.type, "turn_incomplete");
    assert.deepEqual(incomplete.discardedSteering, { requestIds: ["capped"], reason: "budget_exhausted" });
    assert.deepEqual(capped.getMessages(), [
      { role: "user", content: "budget" },
      { role: "assistant", text: "partial", toolCalls: [] },
    ]);

    const faulted = manager.createSession({ provider, model: "fixture" });
    faulted.subscribe((event) => {
      if (event.type === "text_delta") {
        faulted.steer({ expectedTurnId: event.turnId, requestId: "delivery-fault", content: "correction" });
      }
    });
    const failed = await faulted.sendMessage("delivery fault");
    assert.equal(failed.status, "failed");
    assert.match(failed.error, /injected steering delivery failure/);
    assert.equal(requests.length, 2, "A failed delivery must prevent the next provider call.");
    const failedEvent = store.getEvents(faulted.id).at(-1);
    assert.equal(failedEvent?.type, "turn_failed");
    assert.deepEqual(failedEvent.discardedSteering, { requestIds: ["delivery-fault"], reason: "failed" });
    assert.deepEqual(faulted.getMessages(), []);

    const stopped = manager.createSession({ provider, model: "fixture" });
    let shutdown: Promise<void> | undefined;
    stopped.subscribe((event) => {
      if (event.type === "text_delta") {
        stopped.steer({ expectedTurnId: event.turnId, requestId: "late", content: "late correction" });
      } else if (event.type === "steering_accepted") {
        shutdown = manager.close();
      }
    });
    assert.equal((await stopped.sendMessage("shut down")).status, "cancelled");
    assert.ok(shutdown);
    await shutdown;
    assert.equal(requests.length, 3);
    const terminal = store.getEvents(stopped.id).at(-1);
    assert.equal(terminal?.type, "turn_failed");
    assert.deepEqual(terminal.discardedSteering, { requestIds: ["late"], reason: "cancelled" });
    assert.deepEqual(stopped.getMessages(), []);
  } finally {
    await manager.close();
  }
}

async function verifySteeringRecovery() {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-steering-recovery-"));
  const dbPath = path.join(root, "sessions.sqlite");
  let live = true;
  const isProcessAlive = (pid: number) => pid === 52_011 && live;
  const oldOwner = new SqliteSessionStore(dbPath, { ownerPid: 52_011, isProcessAlive });
  const newOwner = new SqliteSessionStore(dbPath, { ownerPid: 52_012, isProcessAlive });
  try {
    for (const id of ["startup", "inline"]) {
      oldOwner.createSession({
        id, title: id, cwd: root, providerId: "fixture", model: "fixture",
        promptCaching: true, contextWindowOverride: null,
        state: { messages: [], contextTracker: new ContextTracker(8_192).snapshotState() },
      });
      oldOwner.beginRun(id, { turnId: `turn-${id}` });
      for (const requestId of ["delivered", "pending"]) {
        oldOwner.appendEvent(id, {
          type: "steering_accepted", turnId: `turn-${id}`, requestId, content: requestId,
        });
      }
      oldOwner.appendEvent(id, {
        type: "steering_delivered", turnId: `turn-${id}`, requestId: "delivered", iteration: 2,
      });
    }
    assert.equal(newOwner.recoverInterruptedSessions(), 0);
    live = false;
    newOwner.beginRun("inline", { turnId: "new-owner" });
    newOwner.commitCheckpoint("inline", { status: "idle" }, { type: "turn_completed", turnId: "new-owner" });
    assert.equal(newOwner.recoverInterruptedSessions(), 1);
    for (const id of ["startup", "inline"]) {
      const failure = newOwner.getEvents(id).find((event) => event.type === "turn_failed");
      assert.equal(failure?.turnId, `turn-${id}`);
      assert.deepEqual(failure.discardedSteering, { requestIds: ["pending"], reason: "interrupted" });
      assert.deepEqual(newOwner.getSession(id)?.state.messages, []);
    }
  } finally {
    oldOwner.close();
    newOwner.close();
    await fs.rm(root, { recursive: true, force: true });
  }
}

async function verifyDurableFollowUps() {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-follow-ups-"));
  const dbPath = path.join(cwd, "queue.db");
  const providerCalls: string[] = [];
  const provider: LLMProvider = {
    id: "queue-fixture",
    async *streamTurn(request) {
      const prompt = request.messages.findLast((message) => message.role === "user")!.content;
      providerCalls.push(prompt);
      if (prompt === "hold") {
        yield { type: "text_delta", text: "running" };
        request.signal?.throwIfAborted();
        await new Promise<void>((resolve) => request.signal?.addEventListener("abort", () => resolve(), { once: true }));
        request.signal?.throwIfAborted();
      }
      if (prompt === "first") throw new Error("Provider failed first queued turn");
      yield {
        type: "response_complete",
        assistantMessage: { role: "assistant", text: "Done", toolCalls: [] },
        stopReason: "end_turn",
        usage: ZERO_USAGE,
      };
    },
  };
  const open = () => new SessionManager({
    store: new SqliteSessionStore(dbPath),
    resolveProvider: () => provider,
    createTools: () => ({ tools: [], deferredHint: "" }),
  });
  const firstManager = open();
  let resumedManager: SessionManager | undefined;
  let competitorManager: SessionManager | undefined;
  try {
    const session = firstManager.createSession({ provider, model: "fixture", cwd });
    let stopped: Promise<void> | undefined;
    let duplicate: ReturnType<typeof session.enqueueFollowUp> | undefined;
    session.subscribe((event) => {
      if (event.type !== "text_delta") return;
      session.enqueueFollowUp({ requestId: "entry-1", content: "first" });
      duplicate = session.enqueueFollowUp({ requestId: "entry-1", content: "first" });
      session.enqueueFollowUp({ requestId: "discard", content: "removed" });
      session.removeFollowUp("discard");
      session.enqueueFollowUp({ requestId: "entry-2", content: "second" });
      stopped = firstManager.close();
    });
    assert.equal((await session.sendMessage("hold")).status, "cancelled");
    assert.ok(stopped);
    await stopped;
    assert.equal(duplicate?.requestId, "entry-1");
    assert.deepEqual(providerCalls, ["hold"]);

    resumedManager = open();
    competitorManager = open();
    const reopened = resumedManager.getSession(session.id);
    const competitor = competitorManager.getSession(session.id);
    assert.ok(reopened && competitor);
    const statuses = () => reopened.getFollowUps().map(({ requestId, status }) => [requestId, status]);
    const pending = [["entry-1", "queued"], ["discard", "removed"], ["entry-2", "queued"]];
    assert.deepEqual(statuses(), pending);
    const db = new DatabaseSync(dbPath);
    try {
      db.exec(`
        CREATE TRIGGER reject_follow_up_start BEFORE INSERT ON session_events
        WHEN NEW.type = 'user_message' AND json_extract(NEW.payload_json, '$.followUpId') IS NOT NULL
        BEGIN SELECT RAISE(ABORT, 'injected queued start failure'); END
      `);
      await assert.rejects(reopened.resumeFollowUps(), /injected queued start failure/);
      assert.deepEqual(statuses(), pending);
      assert.equal(reopened.isRunning, false);
      db.exec("DROP TRIGGER reject_follow_up_start");
    } finally {
      db.close();
    }

    reopened.subscribe((event) => {
      if (event.type === "user_message" && event.followUpId === "entry-1") {
        reopened.enqueueFollowUp({ requestId: "reentrant", content: "third" });
      }
    });
    const [claim, competingClaim] = await Promise.allSettled([
      reopened.resumeFollowUps(), competitor.resumeFollowUps(),
    ]);
    assert.equal(claim?.status, "fulfilled");
    assert.equal(competingClaim?.status, "rejected");
    assert.deepEqual(providerCalls, ["hold", "first", "second", "third"]);
    assert.deepEqual(statuses(), [
      ["entry-1", "started"], ["discard", "removed"], ["entry-2", "started"], ["reentrant", "started"],
    ]);
    const identities = reopened.getEvents().flatMap((event) =>
      event.type === "user_message" && event.followUpId ? [event.followUpId] : [],
    );
    assert.deepEqual(identities, ["entry-1", "entry-2", "reentrant"]);
    assert.equal(reopened.enqueueFollowUp({ requestId: "entry-1", content: "first" }).status, "started");
  } finally {
    await Promise.all([firstManager.close(), resumedManager?.close(), competitorManager?.close()]);
    await fs.rm(cwd, { recursive: true, force: true });
  }
}

async function verifyFollowUpOwnership(mode: "completed" | "cancelled" | "failed") {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-follow-up-owner-"));
  const dbPath = path.join(cwd, "sessions.db");
  let release!: () => void;
  let streamStarted!: () => void;
  const held = new Promise<void>((resolve) => { release = resolve; });
  const started = new Promise<void>((resolve) => { streamStarted = resolve; });
  const calls: string[] = [];
  const provider: LLMProvider = {
    id: "queue-owner",
    async *streamTurn({ messages, signal }) {
      const prompt = messages.findLast((message) => message.role === "user")!.content;
      calls.push(prompt);
      if (prompt === "first") {
        streamStarted();
        await held;
        signal?.throwIfAborted();
        if (mode === "failed") throw new Error("injected provider failure");
      }
      yield {
        type: "response_complete",
        assistantMessage: { role: "assistant", text: "done", toolCalls: [] },
        stopReason: "end_turn",
        usage: ZERO_USAGE,
      };
    },
  };
  const open = (ownerPid: number) => new SessionManager({
    store: new SqliteSessionStore(dbPath, { ownerPid }),
    resolveProvider: () => provider,
    createTools: () => ({ tools: [], deferredHint: "" }),
  });
  const owner = open(process.pid);
  const peer = open(2 ** 30);
  try {
    const session = owner.createSession({ cwd, provider, model: "fixture" });
    const first = session.sendMessage("first");
    await started;
    const other = peer.getSession(session.id)!;
    const input = { requestId: "second", content: "second" };
    const queued = { type: "follow_up_queued", ...input } as const;
    const expectedRun = { turnId: session.activeTurnId };
    assert.equal(other.getRecord().lastSeq, session.getRecord().lastSeq);
    assert.throws(() => other.enqueueFollowUp(input), /currently running/);
    assert.throws(() => peer.store.commitCheckpoint(session.id, {}, queued), /require its active claim/);
    assert.throws(() => peer.store.commitCheckpoint(session.id, {}, queued, { expectedRun }), /no longer owned/);
    assert.throws(() => owner.store.commitCheckpoint(session.id, {}, queued, {
      expectedRun: { turnId: "stale" },
    }), /no longer owned/);
    assert.deepEqual(other.getFollowUps(), []);

    assert.equal(session.enqueueFollowUp(input).status, "queued");
    const freshPeer = peer.getSession(session.id, { reload: true })!;
    assert.throws(() => freshPeer.removeFollowUp(input.requestId), /currently running/);
    assert.throws(() => peer.store.commitCheckpoint(session.id, {}, {
      type: "follow_up_removed", requestId: input.requestId,
    }), /require its active claim/);
    session.enqueueFollowUp({ requestId: " padded ", content: "discard" });
    session.removeFollowUp(" padded ");
    let finishQueue!: () => void;
    const drained = new Promise<void>((resolve) => { finishQueue = resolve; });
    const unsubscribe = session.subscribe((event) => {
      if (event.type === "turn_completed" && calls.length === 2) finishQueue();
    });
    try {
      if (mode === "cancelled") assert.equal(session.cancel(), true);
      release();
      assert.equal((await first).status, mode);
      const guard = setTimeout(finishQueue, 1_000);
      try {
        await drained;
      } finally {
        clearTimeout(guard);
      }
    } finally {
      unsubscribe();
    }
    assert.deepEqual(calls, ["first", "second"]);
    assert.equal(freshPeer.getFollowUps()[0]?.status, "started");
    assert.equal(freshPeer.getFollowUps()[1]?.status, "removed");
  } finally {
    release();
    await Promise.all([owner.close(), peer.close()]);
    await fs.rm(cwd, { recursive: true, force: true });
  }
}

async function verifyShutdownDeadlineFencesRun() {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-shutdown-deadline-"));
  const dbPath = path.join(cwd, "sessions.db");
  let enterTool!: () => void;
  let finishTool!: () => void;
  const toolEntered = new Promise<void>((resolve) => { enterTool = resolve; });
  const toolResult = new Promise<void>((resolve) => { finishTool = resolve; });
  class TracedStore extends SqliteSessionStore {
    closed = false;
    lateWriteAttempts = 0;

    override appendEvent(...args: Parameters<SqliteSessionStore["appendEvent"]>) {
      if (this.closed) this.lateWriteAttempts++;
      return super.appendEvent(...args);
    }

    override commitCheckpoint(...args: Parameters<SqliteSessionStore["commitCheckpoint"]>) {
      if (this.closed) this.lateWriteAttempts++;
      return super.commitCheckpoint(...args);
    }

    override close() {
      super.close();
      this.closed = true;
    }
  }
  const store = new TracedStore(dbPath);
  const { provider } = createMockProvider("late-tool", [[{
    type: "response_complete",
    assistantMessage: {
      role: "assistant", text: "", toolCalls: [{ id: "slow", name: "slow_write", input: {} }],
    },
    stopReason: "tool_use",
    usage: ZERO_USAGE,
  }]]);
  const manager = new SessionManager({
    store,
    resolveProvider: () => provider,
    createTools: () => ({
      deferredHint: "",
      tools: [defineTool({
        name: "slow_write",
        description: "Wait before reporting a fixture effect.",
        access: "write",
        inputSchema: z.object({}),
        async execute() {
          enterTool();
          await toolResult;
          return "done";
        },
      })],
    }),
  });
  const controlDb = new DatabaseSync(dbPath);
  const view = new SqliteSessionStore(dbPath);
  try {
    const session = manager.createSession({ cwd, provider, model: "fixture" });
    let terminalInFlight: boolean | undefined;
    session.subscribe((event) => {
      if (event.type === "turn_failed") terminalInFlight = session.hasActiveRun;
    });
    const turn = session.sendMessage("hold the tool");
    await toolEntered;
    const turnId = session.activeTurnId!;
    session.steer({ expectedTurnId: turnId, requestId: "pending", content: "correct the tool" });
    controlDb.exec(`CREATE TRIGGER fail_shutdown BEFORE INSERT ON session_events
      WHEN NEW.type = 'turn_failed' BEGIN SELECT RAISE(ABORT, 'injected shutdown failure'); END`);
    try {
      const closing = manager.close({ timeoutMs: 15 });
      assert.equal(manager.close(), closing);
      await assert.rejects(closing, /injected shutdown failure/);
      assert.equal(store.closed, false);
      assert.equal(view.getSessionRecord(session.id)?.status, "running");
      assert.equal(view.getEvents(session.id).some((event) => event.type === "turn_failed"), false);
    } finally {
      controlDb.exec("DROP TRIGGER fail_shutdown");
    }

    await manager.close({ timeoutMs: 15 });
    assert.equal(manager.didForceClose, true);
    assert.equal(store.closed, true);
    assert.equal(terminalInFlight, false);
    const outcome = await turn;
    assert.equal(outcome.status, "cancelled");
    assert.equal(outcome.workspaceEffects?.[0]?.status, "uncertain");
    assert.equal(outcome.turnId, turnId);
    assert.deepEqual(view.getSession(session.id)?.state.messages, []);
    const terminal = view.getEvents(session.id).at(-1);
    assert.equal(terminal?.type, "turn_failed");
    assert.deepEqual(terminal.discardedSteering, { requestIds: ["pending"], reason: "cancelled" });

    assert.throws(() => acquireWorkspaceLease(cwd), /already running.*overlapping workspace/);
    const replacement = view.beginRun(session.id, { turnId: "replacement" });
    assert.throws(() => view.commitCheckpoint(session.id, { status: "idle" }, undefined, {
      expectedRun: { turnId },
    }), /expected run is no longer owned/);
    finishTool();
    await new Promise<void>((resolve) => setImmediate(resolve));
    acquireWorkspaceLease(cwd).release();
    assert.equal(store.lateWriteAttempts, 0);
    assert.deepEqual(view.getSessionRecord(session.id), replacement.record);
  } finally {
    finishTool();
    await manager.close();
    view.close();
    controlDb.close();
    await fs.rm(cwd, { recursive: true, force: true });
  }
}

async function verifyShutdownDuringExplicitCompaction() {
  const store = new InMemorySessionStore();
  let beginSummary!: () => void;
  let finishSummary!: () => void;
  const summaryStarted = new Promise<void>((resolve) => { beginSummary = resolve; });
  const summaryResult = new Promise<void>((resolve) => { finishSummary = resolve; });
  const provider: LLMProvider = {
    id: "slow-summary",
    async *streamTurn(request) {
      if (!request.promptCaching) {
        beginSummary();
        await summaryResult;
      }
      yield {
        type: "response_complete",
        assistantMessage: { role: "assistant", text: "reply", toolCalls: [] },
        stopReason: "end_turn",
        usage: ZERO_USAGE,
      };
    },
  };
  const manager = new SessionManager({
    store,
    resolveProvider: () => provider,
    createTools: () => ({ tools: [], deferredHint: "" }),
  });
  try {
    const session = manager.createSession({ provider, model: "fixture" });
    await session.sendMessage("first");
    await session.sendMessage("second");
    const before = store.getSession(session.id)?.state;
    const rejected = assert.rejects(session.compact({ forceSummarize: true }), /cancelled during session shutdown/);
    await summaryStarted;
    await manager.close({ timeoutMs: 15 });
    await rejected;
    finishSummary();
    await new Promise<void>((resolve) => setImmediate(resolve));
    assert.equal(manager.didForceClose, true);
    assert.equal(store.getSessionRecord(session.id)?.status, "idle");
    assert.deepEqual(store.getSession(session.id)?.state, before);
    assert.equal(store.getEvents(session.id).some((event) => event.type === "compaction"), false);
  } finally {
    finishSummary();
    await manager.close();
  }
}

async function verifyFailedTerminalClaimRetained() {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-owned-run-"));
  const dbPath = path.join(cwd, "sessions.db");
  const store = new SqliteSessionStore(dbPath);
  const provider: LLMProvider = {
    id: "failed-run",
    async *streamTurn() { throw new Error("injected provider failure"); },
  };
  const manager = new SessionManager({ store });
  const control = new DatabaseSync(dbPath);
  try {
    const session = manager.createSession({ cwd, provider, model: "fixture" });
    control.exec(`CREATE TRIGGER fail_terminal_claim BEFORE INSERT ON session_events
      WHEN NEW.type = 'turn_failed' BEGIN SELECT RAISE(ABORT, 'injected terminal failure'); END`);
    try {
      await assert.rejects(session.sendMessage("fail while running"), /injected terminal failure/);
      assert.equal(session.hasActiveRun, false);
      assert.equal(session.hasOwnedRun, true);
      assert.throws(() => manager.getSession(session.id, { reload: true }), /Cannot reload running session/);
      assert.throws(() => manager.deleteSession(session.id), /Cannot delete running session/);
      assert.equal(manager.getSession(session.id), session);
    } finally {
      control.exec("DROP TRIGGER fail_terminal_claim");
    }
    await manager.close();
    assert.equal(session.hasOwnedRun, false);
    const reopened = new SqliteSessionStore(dbPath);
    try {
      assert.equal(reopened.getSessionRecord(session.id)?.status, "idle");
      assert.equal(reopened.getEvents(session.id).at(-1)?.type, "turn_failed");
    } finally {
      reopened.close();
    }
  } finally {
    await manager.close();
    control.close();
    await fs.rm(cwd, { recursive: true, force: true });
  }
}

async function verifyCompactionRecoversAbandonedClaim() {
  let alive = true;
  const store = new InMemorySessionStore({ isProcessAlive: () => alive });
  const { provider } = createMockProvider("compaction-owner", []);
  const manager = new SessionManager({ store, resolveProvider: () => provider });
  try {
    const session = manager.createSession({ provider, model: "fixture" });
    store.beginRun(session.id, { turnId: "abandoned" });
    const reloaded = manager.getSession(session.id, { reload: true })!;
    await assert.rejects(reloaded.compact(), /already running/);
    alive = false;
    assert.equal((await reloaded.compact()).changed, false);
    const recovery = store.getEvents(session.id).at(-1);
    assert.equal(recovery?.type, "turn_failed");
    assert.equal(recovery.turnId, "abandoned");
    assert.equal(store.getSessionRecord(session.id)?.status, "idle");
  } finally {
    await manager.close();
  }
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

function responsesFrame<T extends { type: string }>(event: T) {
  return `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`;
}

async function verifyProviderSdkTimeouts(t: TestContext) {
  let firstFrames = "";
  let errorResponse: ((error: Error) => void) | undefined;
  t.mock.method(globalThis, "fetch", async () => new Response(new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(firstFrames));
      errorResponse = (error) => controller.error(error);
    },
  }), { headers: streamHeaders }));

  const cases = [
    {
      provider: createAnthropicFixtureProvider(),
      frames: anthropicTextFrames.map(anthropicFrame).join(""),
      error: new Anthropic.APIConnectionTimeoutError(),
    },
    {
      provider: createOpenAIFixtureProvider(),
      frames: openAIFrame(openAITextChunk),
      error: new OpenAI.APIConnectionTimeoutError(),
    },
    {
      provider: createOpenAIResponsesProvider({ apiKey: fixtureKey, baseURL: "https://responses.fixture.invalid/v1" }),
      frames: responsesFrame({ type: "response.output_text.delta", delta: "Reading " }),
      error: new OpenAI.APIConnectionTimeoutError(),
    },
  ];

  const manager = new SessionManager({
    store: new InMemorySessionStore(),
    createTools: () => ({ tools: [], deferredHint: "" }),
  });
  try {
    for (const { provider, frames, error } of cases) {
      firstFrames = frames;
      const session = manager.createSession({ provider, model: streamRequest.model, cwd: process.cwd() });
      session.subscribe((event) => {
        if (event.type === "text_delta") errorResponse?.(error);
      });

      const outcome = await session.sendMessage("Read the fixture.");
      assert.equal(outcome.status, "failed", provider.id);
      assert.equal(outcome.timedOut, true, provider.id);
      assert.equal(outcome.aborted, false, provider.id);
      const event = session.getEvents().at(-1);
      assert.equal(event?.type, "turn_failed", provider.id);
      assert.equal(event.timedOut, true, provider.id);
      assert.equal(event.error, error.message, provider.id);

      const controller = new AbortController();
      const stream = provider.streamTurn({ ...streamRequest, signal: controller.signal });
      assert.equal((await stream.next()).value?.type, "text_delta", provider.id);
      errorResponse?.(error);
      const reason = new Error("Cancelled by the fixture");
      controller.abort(reason);
      await assert.rejects(stream.next(), (error) => error === reason);
    }
  } finally {
    await manager.close();
  }
}

async function verifyOpenAIResponsesContinuation(t: TestContext) {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-responses-"));
  const dbPath = path.join(cwd, "session.db");
  const baseURL = "https://responses.fixture.invalid/v1";
  let reads = 0;
  const tool = defineTool({
    name: "observe",
    description: "Return a fixture observation.",
    access: "read",
    inputSchema: z.object({}),
    execute() { reads++; return "observed\n".repeat(500); },
  });
  const createManager = () => new SessionManager({
    store: new SqliteSessionStore(dbPath),
    resolveProvider: () => createOpenAIResponsesProvider({ apiKey: fixtureKey, baseURL }),
    createTools: () => ({ tools: [tool], deferredHint: "" }),
  });
  const reasoning = (index: number) => ({
    type: "reasoning", id: `rs_${index}`, summary: [], encrypted_content: `encrypted-fixture-${index}`,
  });
  const message = (index: number, text = "Observed") => ({
    type: "message", id: `msg_${index}`, role: "assistant", phase: "final_answer", status: "completed",
    content: [{ type: "output_text", text, annotations: [] }],
  });
  const call = {
    type: "function_call", id: "fc_first", call_id: "call_observe", name: "observe",
    arguments: "{}", status: "completed",
  };
  const bodies: Record<string, unknown>[] = [];
  t.mock.method(globalThis, "fetch", async (input: string, init: RequestInit) => {
    assert.equal(String(input), `${baseURL}/responses`);
    const index = bodies.push(JSON.parse(String(init.body))) - 1;
    const output = index === 0 ? [call] : index === 5
      ? [message(index, "Partial reply"), { ...call, arguments: '{"unfinished":' }]
      : [message(index)];
    const opaque = reasoning(index);
    const { encrypted_content: _encrypted, ...withoutEncrypted } = opaque;
    const type = index === 5 ? "response.incomplete" : "response.completed";
    return new Response([
      { type: "response.output_item.done", item: opaque, output_index: 0 },
      ...(index === 0 ? [] : [{ type: "response.output_text.delta", delta: index === 5 ? "Partial reply" : "Observed" }]),
      {
        type,
        response: {
          output: [withoutEncrypted, ...output],
          ...(index === 5 ? { incomplete_details: { reason: "max_output_tokens" } } : {}),
          usage: { input_tokens: 250, output_tokens: 50, input_tokens_details: { cached_tokens: 80 } },
        },
      },
    ].map(responsesFrame).join(""), { headers: streamHeaders });
  });

  const provider = createOpenAIResponsesProvider({ apiKey: fixtureKey, baseURL });
  const first = createManager();
  let reopened: SessionManager | undefined;
  try {
    const active = first.createSession({ provider, model: "experiment-model", cwd });
    const outcome = await active.sendMessage("Take an observation.");
    assert.equal(outcome.status, "completed", JSON.stringify(outcome));
    assert.equal(reads, 1);
    assert.equal(bodies[0]?.store, false);
    assert.deepEqual(bodies[0]?.include, ["reasoning.encrypted_content"]);
    const secondRequest = bodies[1]?.input as Record<string, unknown>[];
    assert.deepEqual(secondRequest[1], reasoning(0));
    assert.equal(secondRequest[2]?.call_id, "call_observe");
    assert.equal(secondRequest[3]?.type, "function_call_output");
    assert.equal(secondRequest[3]?.call_id, secondRequest[2]?.call_id);
    const usage = active.getEvents().find((event) => event.type === "turn_end");
    assert.equal(usage?.usage.cacheReadTokens, 80);
    assert.deepEqual(usage?.usage.unreported, ["cacheWriteTokens"]);
    assert.doesNotMatch(JSON.stringify(active.getEvents()), /encrypted-fixture/);
    await first.close();

    reopened = createManager();
    const resumed = reopened.getSession(active.id);
    assert.ok(resumed);
    assert.match(JSON.stringify(resumed.getMessages()), /encrypted-fixture-1/);
    assert.equal((await resumed.sendMessage("Resume.")).status, "completed");
    assert.match(JSON.stringify(bodies[2]?.input), /encrypted-fixture-1/);
    assert.match(JSON.stringify(bodies[2]?.input), /final_answer/);
    const otherWire = buildOpenAIRequest({
      ...streamRequest, messages: resumed.getMessages(), tools: [tool],
    });
    assert.doesNotMatch(JSON.stringify(otherWire), /encrypted-fixture/);

    const compaction = await resumed.compact();
    assert.equal(compaction.changed, true);
    assert.equal(compaction.stage, "mask_tools");
    assert.equal((await resumed.sendMessage("After compaction.")).status, "completed");
    assert.match(JSON.stringify(bodies[3]?.input), /encrypted-fixture-0/);
    assert.doesNotMatch(JSON.stringify(bodies[3]?.input), /encrypted-fixture-[12]/);

    const rotated = createOpenAIResponsesProvider({ apiKey: "rotated-fixture-key", baseURL });
    for await (const _event of rotated.streamTurn({
      ...streamRequest,
      system: String(bodies[3]?.instructions),
      model: "experiment-model",
      messages: [...resumed.getMessages(), { role: "user", content: "Credential changed." }],
      tools: [tool],
    })) {
      // Drive the native request builder with the same history and tool list.
    }
    assert.doesNotMatch(JSON.stringify(bodies[4]?.input), /encrypted-fixture/);

    const capped = await resumed.sendMessage("Hit the response cap.");
    assert.equal(capped.status, "incomplete");
    assert.equal(capped.cause, "max_tokens");
    assert.equal(reads, 1);
    assert.deepEqual(resumed.getMessages().at(-1), { role: "assistant", text: "Partial reply", toolCalls: [] });
  } finally {
    await first.close();
    await reopened?.close();
    await fs.rm(cwd, { recursive: true, force: true });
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

async function verifyResolvedToolPolicy() {
  const workspace = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-policy-"));
  const store = new InMemorySessionStore();
  const registry = createDefaultToolRegistry();
  const invocations: string[] = [];
  registry.deferred(defineTool({
    name: "deferred_read",
    access: "read",
    description: "Read a value.",
    inputSchema: z.object({ value: z.string().trim().default("default value") }),
    execute: ({ value }) => {
      invocations.push("deferred_read");
      return value;
    },
  }));
  registry.deferred(defineTool({
    name: "deferred_write",
    access: "write",
    description: "Set a value.",
    inputSchema: z.object({ value: z.string().trim() }),
    execute: ({ value }) => {
      invocations.push("deferred_write");
      return value;
    },
  }));
  registry.eager(defineTool({
    name: "unknown_access",
    description: "An unclassified operation.",
    inputSchema: z.object({}),
    execute: () => {
      invocations.push("unknown_access");
      return "ran";
    },
  }));
  const createTools = () => ({ tools: registry.toLoopTools(), deferredHint: registry.deferredSummary() });
  const makeProvider = (calls: Array<{ id: string; name: string; input: unknown }>) => createMockProvider("policy-fixture", [
    [{
      type: "response_complete",
      assistantMessage: { role: "assistant", text: "", toolCalls: calls },
      stopReason: "tool_use",
      usage: ZERO_USAGE,
    }],
    [{
      type: "response_complete",
      assistantMessage: { role: "assistant", text: "Finished", toolCalls: [] },
      stopReason: "end_turn",
      usage: ZERO_USAGE,
    }],
  ]).provider;
  const readOnlyProvider = makeProvider([
    { id: "read", name: "read_file", input: { path: "sample.txt" } },
    { id: "write", name: "write_file", input: { path: "write.txt", content: "denied" } },
    { id: "edit", name: "edit_file", input: { path: "sample.txt", target: "old", replacement: "new" } },
    { id: "shell", name: "bash", input: { command: "touch shell.txt" } },
    { id: "unknown", name: "unknown_access", input: {} },
    { id: "deferred-write", name: "tool_call", input: { name: "deferred_write", arguments: { value: "denied" } } },
    { id: "deferred-read", name: "tool_call", input: { name: "deferred_read" } },
    { id: "search", name: "tool_search", input: { query: "*" } },
  ]);
  const authorized: Array<{ toolName: string; input: unknown; cwd: string; sessionId?: string }> = [];
  const readOnlyManager = new SessionManager({
    store,
    createTools,
    toolPolicy: {
      mode: "read-only",
      authorize: (invocation) => {
        authorized.push(invocation);
        return undefined;
      },
    },
  });

  try {
    await fs.writeFile(path.join(workspace, "sample.txt"), "old");
    const readOnly = readOnlyManager.createSession({ cwd: workspace, provider: readOnlyProvider, model: "fixture" });
    assert.equal((await readOnly.sendMessage("Try the available tools")).status, "completed");
    const readOnlyEvents = store.getEvents(readOnly.id).filter((event) => event.type === "tool_end");
    assert.deepEqual(readOnlyEvents.filter(({ isError }) => isError).map(({ denial }) => denial?.toolName), [
      "write_file", "edit_file", "bash", "unknown_access", "deferred_write",
    ]);
    const nestedDenial = readOnlyEvents.find(({ id }) => id === "deferred-write");
    assert.equal(nestedDenial?.name, "tool_call");
    assert.equal(nestedDenial?.denial?.code, "tool_policy_denied");
    const results = readOnly.getMessages().find((message) => message.role === "tool_results");
    assert.equal(results?.results.find(({ toolCallId }) => toolCallId === "deferred-write")?.denial?.toolName, "deferred_write");
    assert.match(readOnlyEvents.find(({ id }) => id === "search")?.output ?? "", /deferred_write/);
    assert.deepEqual(invocations, ["deferred_read"]);
    assert.deepEqual(authorized.map(({ toolName }) => toolName), ["read_file", "deferred_read", "tool_search"]);
    const deferredRead = authorized.find(({ toolName }) => toolName === "deferred_read");
    assert.deepEqual(deferredRead?.input, { value: "default value" });
    assert.equal(deferredRead?.cwd, workspace);
    assert.equal(deferredRead?.sessionId, readOnly.id);
    assert.deepEqual(await fs.readdir(workspace), ["sample.txt"]);
    assert.equal(await fs.readFile(path.join(workspace, "sample.txt"), "utf8"), "old");

    const writeStore = new InMemorySessionStore();
    const writeManager = new SessionManager({
      store: writeStore,
      createTools,
      toolPolicy: {
        mode: "workspace-write",
        authorize: ({ toolName, input }) => toolName === "deferred_write" &&
          (input as { value: string }).value === "blocked" ? "Blocked value." : undefined,
      },
    });
    try {
      const provider = makeProvider([
        { id: "write", name: "write_file", input: { path: "write.txt", content: "allowed" } },
        { id: "deferred-denied", name: "tool_call", input: { name: "deferred_write", arguments: { value: " blocked " } } },
        { id: "deferred-allowed", name: "tool_call", input: { name: "deferred_write", arguments: { value: "allowed" } } },
      ]);
      const writable = writeManager.createSession({ cwd: workspace, provider, model: "fixture" });
      assert.equal((await writable.sendMessage("Write a file and a value")).status, "completed");
      const denied = writeStore.getEvents(writable.id).find((event) => event.type === "tool_end" && event.id === "deferred-denied");
      assert.ok(denied?.type === "tool_end");
      assert.equal(denied.denial?.reason, "Blocked value.");
      assert.equal(await fs.readFile(path.join(workspace, "write.txt"), "utf8"), "allowed");
      assert.deepEqual(invocations, ["deferred_read", "deferred_write"]);
    } finally {
      await writeManager.close();
    }

    for (const name of ["write_file", "tool_call"]) {
      const controller = new AbortController();
      const provider = makeProvider([{
        id: "cancelled",
        name,
        input: name === "write_file"
          ? { path: "cancelled.txt", content: "must not run" }
          : { name: "deferred_write", arguments: { value: "must not run" } },
      }]);
      await assert.rejects(async () => {
        for await (const _event of runAgentLoop({
          provider,
          model: "fixture",
          system: "",
          messages: [],
          tools: registry.toLoopTools(),
          cwd: workspace,
          signal: controller.signal,
          toolPolicy: {
            mode: "workspace-write",
            authorize: () => {
              controller.abort();
              return undefined;
            },
          },
        })) {
          // Consume events.
        }
      }, { name: "AbortError" });
      assert.deepEqual(invocations, ["deferred_read", "deferred_write"]);
      await assert.rejects(fs.access(path.join(workspace, "cancelled.txt")), { code: "ENOENT" });
    }
  } finally {
    await readOnlyManager.close();
    await fs.rm(workspace, { recursive: true, force: true });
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
    await fs.writeFile(path.join(tmpDir, "tool-output:notes.txt"), "regular file");
    assert.equal(await byName.get("read_file")!.execute({ path: "tool-output:notes.txt" }, ctx), "regular file");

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
  const trackerWithPartialUsage = new ContextTracker(32_768);
  trackerWithPartialUsage.recordTurnUsage({ ...ZERO_USAGE, outputTokens: 0, unreported: ["outputTokens"] }, 0);
  assert.equal(trackerWithPartialUsage.breakdown({ system: "", tools: [], messages: [] }).source, "estimated");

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

type SessionStoreContractFactory = (
  dbPath: string,
  options: SessionStoreRuntimeOptions,
) => { store: SessionStore; peer: SessionStore };

async function verifySessionStoreContract(factory: SessionStoreContractFactory) {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-store-contract-"));
  const id = "contract-session";
  const ownerPid = 123_456;
  let ownerAlive = true;
  try {
    const { store, peer } = factory(path.join(tmpDir, "sessions.db"), {
      ownerPid,
      isProcessAlive: (pid) => pid !== ownerPid || ownerAlive,
    });
    try {
      const snapshot = () => ({
        session: peer.getSession(id),
        events: peer.getEvents(id),
      });
      const emptyState = {
        messages: [],
        contextTracker: new ContextTracker(8192).snapshotState(),
      };
      store.createSession({
        id,
        title: "New session",
        cwd: tmpDir,
        providerId: "mock",
        model: "mock-1",
        promptCaching: true,
        contextWindowOverride: null,
        state: emptyState,
      });

      const injectedFailure = new Error("Injected store input failure");
      const faultingStart = {
        turnId: "faulting-turn",
        event: {
          type: "user_message",
          turnId: "faulting-turn",
          get content(): string {
            throw injectedFailure;
          },
        },
      } satisfies NonNullable<Parameters<SessionStore["beginRun"]>[1]>;
      const idle = snapshot();
      assert.throws(() => store.beginRun(id, faultingStart), injectedFailure);
      assert.deepEqual(snapshot(), idle, "Failed opening event must leave the session idle");

      const turnId = "first-turn";
      const start = store.beginRun(id, {
        turnId,
        event: { type: "user_message", turnId, content: "First prompt" },
        expectedLastSeq: 0,
      });
      assert.deepEqual(snapshot(), {
        session: { record: start.record, state: emptyState },
        events: [start.event],
      });
      assert.equal(start.record.status, "running");
      assert.equal(start.record.lastSeq, 1);

      const running = snapshot();
      assert.equal(peer.recoverInterruptedSessions(), 0);
      assert.throws(() => peer.beginRun(id), /already running/);
      assert.throws(
        () => peer.commitCheckpoint(id, { title: "Concurrent rename" }, undefined, {
          requireIdle: true,
        }),
        /currently running/,
      );
      assert.throws(() => peer.deleteSession(id), /Cannot delete running session/);
      assert.throws(() => store.commitCheckpoint(id, {}, {
        type: "follow_up_queued", requestId: "missing-claim", content: "Rejected follow-up",
      }), /require its active claim/);
      assert.throws(
        () => store.appendEvent(id, {
          type: "tool_start",
          id: "faulting-tool",
          turnId,
          name: "fault",
          get input(): unknown {
            throw injectedFailure;
          },
        }),
        injectedFailure,
      );
      assert.deepEqual(snapshot(), running, "Rejected writes must leave the running session unchanged");

      const completedState: SessionStateSnapshot = {
        ...emptyState,
        messages: [
          { role: "user", content: "First prompt" },
          { role: "assistant", text: "First answer", toolCalls: [] },
        ],
      };
      const patch = {
        title: "First prompt",
        status: "idle",
        state: completedState,
      } as const;
      assert.throws(
        () => store.commitCheckpoint(id, patch, {
          type: "turn_completed",
          get turnId(): string {
            throw injectedFailure;
          },
        }),
        injectedFailure,
      );
      assert.deepEqual(snapshot(), running, "Failed terminal event must leave the checkpoint unchanged");
      const completed = store.commitCheckpoint(id, patch, { type: "turn_completed", turnId });
      assert.deepEqual(peer.getSession(id), { record: completed.record, state: completedState });
      assert.deepEqual(peer.getEvents(id, { afterSeq: start.record.lastSeq }), [completed.event]);
      assert.equal(completed.record.status, "idle");
      assert.equal(completed.record.lastSeq, 2);
      assert.equal(completed.record.messageCount, 2);
      assert.throws(() => peer.beginRun(id, { expectedLastSeq: 0 }), /changed in another process/);
      assert.throws(
        () => peer.commitCheckpoint(id, { title: "Stale rename" }, undefined, {
          expectedLastSeq: 0,
        }),
        /changed in another process/,
      );

      const interruptedTurnId = "interrupted-turn";
      store.beginRun(id, {
        turnId: interruptedTurnId,
        event: { type: "user_message", turnId: interruptedTurnId, content: "Interrupted prompt" },
      });
      ownerAlive = false;
      const interrupted = snapshot();
      assert.throws(() => peer.beginRun(id, { expectedLastSeq: 0 }), /changed in another process/);
      assert.throws(() => peer.beginRun(id, faultingStart), injectedFailure);
      assert.deepEqual(snapshot(), interrupted, "Failed takeover must leave ownership and the event log intact");

      assert.equal(peer.recoverInterruptedSessions(), 1);
      assert.equal(peer.recoverInterruptedSessions(), 0);
      const recovered = snapshot();
      assert.equal(recovered.session?.record.status, "idle");
      assert.equal(recovered.session?.record.title, completed.record.title);
      assert.deepEqual(recovered.session?.state, completedState);
      assert.deepEqual(recovered.events.map((event) => event.seq), [1, 2, 3, 4]);
      const terminalEvent = recovered.events.at(-1);
      assert.equal(terminalEvent?.type, "turn_failed");
      assert.equal(terminalEvent.turnId, interruptedTurnId);
      assert.equal(terminalEvent.aborted, true);
      assert.equal(terminalEvent.rolledBack, true);

      // Dead owners can also be taken over or deleted without startup recovery.
      store.beginRun(id, { turnId: "orphaned-turn" });
      const replacement = peer.beginRun(id, {
        turnId: "replacement-turn",
        event: { type: "user_message", turnId: "replacement-turn", content: "Retry" },
      });
      const takeover = store.getEvents(id, { afterSeq: 4 });
      assert.deepEqual(takeover.map((event) => event.type), ["turn_failed", "user_message"]);
      const orphanedEvent = takeover[0];
      assert.equal(orphanedEvent?.type, "turn_failed");
      assert.equal(orphanedEvent.turnId, "orphaned-turn");
      assert.deepEqual(takeover[1], replacement.event);
      assert.equal(replacement.record.status, "running");
      assert.equal(replacement.record.lastSeq, 6);
      assert.equal(peer.deleteSession(id), true);
      assert.equal(store.getSession(id), null);
      assert.deepEqual(store.getEvents(id), []);
    } finally {
      if (peer !== store) peer.close();
      store.close();
    }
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

async function verifyBashSandbox(t: TestContext) {
  const bash = createCoreTools().find((tool) => tool.name === "bash");
  assert.ok(bash);
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-sandbox-"));
  const workspace = path.join(dir, "workspace's");
  const outside = path.join(dir, "outside.txt");
  const secretName = "MY_PIE_TEST_PROVIDER_CREDENTIAL";
  const previousSecret = process.env[secretName];
  const previousBashEnv = process.env.BASH_ENV;
  const startupScript = path.join(dir, "startup.sh");
  const quote = (value: string) => "'" + value.replaceAll("'", "'\\''") + "'";
  const node = (source: string) => `${quote(process.execPath)} -e ${quote(source)}`;
  const write = (file: string) =>
    node(`require('node:fs').writeFileSync(${JSON.stringify(file)}, "changed")`);
  const writeMode = { cwd: workspace, shellSandbox: "required", toolMode: "workspace-write" } as const;
  const readMode = { ...writeMode, toolMode: "read-only" } as const;
  let server: ReturnType<typeof createServer> | undefined;
  try {
    await fs.mkdir(workspace);
    process.env[secretName] = "fixture-secret";
    await fs.writeFile(startupScript, `printf started > ${quote(outside)}`);
    process.env.BASH_ENV = startupScript;
    const checkEnv = `printf '%s' "\${${secretName}-absent}"`;
    assert.equal(await bash.execute({ command: checkEnv }, { cwd: workspace }), "absent");
    await assert.rejects(fs.stat(outside), { code: "ENOENT" });

    const inside = path.join(workspace, "inside.txt");
    await assert.rejects(async () => bash.execute({ command: write(inside) }, {
      cwd: workspace, toolMode: "read-only",
    }), /Read-only Bash requires an OS sandbox/);
    await assert.rejects(fs.stat(inside), { code: "ENOENT" });
    try {
      // A blocked launcher must never run the model's command as a fallback.
      await bash.execute({ command: write(inside) }, writeMode);
    } catch (error) {
      if (!(error instanceof BashSandboxUnavailableError)) throw error;
      await assert.rejects(fs.stat(inside), { code: "ENOENT" });
      assert.match(error.message, /Required Bash sandbox is unavailable/);
      if (process.env.MY_PIE_REQUIRE_SEATBELT_TEST === "1") throw error;
      t.diagnostic("Seatbelt is unavailable in this process. Verified that the command was prevented from running.");
      return;
    }
    assert.equal(await fs.readFile(inside, "utf8"), "changed");
    assert.equal(await bash.execute({ command: checkEnv }, writeMode), "absent");
    assert.equal(await bash.execute({ command: "cat inside.txt" }, readMode), "changed");
    await fs.writeFile(path.join(workspace, "probe.test.mjs"), `
      import assert from "node:assert/strict";
      import { readFileSync } from "node:fs";
      assert.equal(readFileSync("inside.txt", "utf8"), "changed");
    `);
    const output = await bash.execute({ command: `${quote(process.execPath)} --test probe.test.mjs` }, writeMode);
    assert.match(String(output), /probe\.test\.mjs/);
    await assert.rejects(async () => bash.execute({
      command: write(path.join(workspace, "not-created")),
    }, readMode), /operation not permitted|access denied|permission denied/i);
    await assert.rejects(fs.stat(path.join(workspace, "not-created")), { code: "ENOENT" });

    // Kernel filesystem checks also apply to a child writing through a symlink.
    await fs.symlink(outside, path.join(workspace, "external-link"));
    for (const context of [writeMode, readMode]) {
      await assert.rejects(async () => bash.execute({ command: write("external-link") }, context), /operation not permitted|access denied|permission denied/i);
      await assert.rejects(fs.stat(outside), { code: "ENOENT" });
    }
    const scratch = await bash.execute({ command: 'printf %s "$TMPDIR"' }, readMode);
    assert.ok(typeof scratch === "string");
    await assert.rejects(fs.stat(scratch), { code: "ENOENT" });

    server = createServer((socket) => socket.end());
    const listener = server;
    await new Promise<void>((resolve, reject) => {
      listener.once("error", reject);
      listener.listen(0, "127.0.0.1", resolve);
    });
    const address = server.address();
    assert.ok(address && typeof address !== "string");
    const connect = node(`
      const socket = require('node:net').connect(${address.port}, '127.0.0.1');
      socket.once('connect', () => { console.log('connected'); socket.end(); });
      socket.once('error', (error) => { console.error(error.code); process.exitCode = 1; });
    `);
    assert.equal(await bash.execute({ command: connect }, { cwd: workspace }), "connected");
    for (const context of [writeMode, readMode]) {
      await assert.rejects(async () => bash.execute({ command: connect, timeoutMs: 2_000 }, context), /EPERM|EACCES/);
    }
    await assert.rejects(async () => bash.execute({
      command: "echo partial; sleep 3",
      timeoutMs: 200,
    }, writeMode), /timed out after 200ms\npartial/);
  } finally {
    if (previousSecret === undefined) delete process.env[secretName];
    else process.env[secretName] = previousSecret;
    if (previousBashEnv === undefined) delete process.env.BASH_ENV;
    else process.env.BASH_ENV = previousBashEnv;
    if (server?.listening) await new Promise<void>((resolve) => server!.close(() => resolve()));
    await fs.rm(dir, { recursive: true, force: true });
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
  assert.deepEqual(byId.get("omlx"), [
    "Qwen3.6-35B-A3B-4bit", "Qwen4-35B-A3B-oQ4e-mtp", "Qwen3.8-27B-4bit",
  ]);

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
          { id: "Qwen4-35B-A3B-oQ4e-mtp", label: "Qwen 4", contextWindow: 65536 },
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
    sessionA.setModel("Qwen4-35B-A3B-oQ4e-mtp");
    assert.equal(sessionA.getRecord().model, "Qwen4-35B-A3B-oQ4e-mtp");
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
    sessionA.setModel("Qwen4-35B-A3B-oQ4e-mtp");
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
      () => sessionB.setModel("Qwen4-35B-A3B-oQ4e-mtp"),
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
      () => sessionC.setModel("Qwen4-35B-A3B-oQ4e-mtp"),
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

    // Verify the stale setTitle-then-send regression also holds for sessions sharing an in-memory store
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

    memSession1.setModel("Qwen4-35B-A3B-oQ4e-mtp");
    assert.throws(
      () => memSession2.setTitle("Stale in-memory rename"),
      /changed in another process/,
    );
    await assert.rejects(
      () => memSession2.sendMessage("stale send after blocked rename"),
      /changed in another process/,
    );
    assert.equal(memStore.getSession(memSession1.id)?.record.model, "Qwen4-35B-A3B-oQ4e-mtp");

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
      () => failSession.setModel("Qwen4-35B-A3B-oQ4e-mtp"),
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

    const savedQwen = unrestrictedMgr.createSession({
      provider: omlxFast,
      model: "Qwen3.8-27B-4bit",
      cwd: tmpDir,
    });
    await savedQwen.sendMessage("saved Qwen 3.8 history");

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

    const bundledMgr = new SessionManager({
      store: new SqliteSessionStore(legacyDbPath),
      modelCatalog: loadModelCatalog({ env: {} }),
      resolveProvider: () => omlxFast,
      createTools: () => ({ tools: [], deferredHint: "" }),
    });
    try {
      const resumedQwen = bundledMgr.getSession(savedQwen.id);
      assert.ok(resumedQwen);
      const resumedTurn = await resumedQwen.sendMessage("continue with the saved model");
      assert.equal(resumedTurn.status, "completed");
      assert.equal(resumedQwen.getRecord().model, "Qwen3.8-27B-4bit");
      assert.equal(resumedQwen.getMessages().length, 4);
    } finally {
      await bundledMgr.close();
    }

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

    resumedLegacy.setModel("Qwen4-35B-A3B-oQ4e-mtp");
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
  // see cross-provider history warning, press Esc to go back, choose omlx -> Qwen4-35B-A3B-oQ4e-mtp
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

    // In omlx models, cursor starts on current Qwen3.6 -> move down to Qwen4 -> confirm
    input.emit("keypress", "", { name: "down" });
    input.emit("keypress", "\r", { name: "return" });

    const choice = await pickPromise;
    assert.deepEqual(choice, {
      status: "confirmed",
      value: {
        providerId: "omlx",
        model: "Qwen4-35B-A3B-oQ4e-mtp",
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
      termIn.write("\x1b[B\r"); // Down arrow + Enter -> Qwen4-35B-A3B-oQ4e-mtp
      return pickP;
    });
    assert.deepEqual(picked, { status: "confirmed", value: "Qwen4-35B-A3B-oQ4e-mtp" });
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
  renderer.renderModels("omlx", ["Qwen3.6-35B-A3B-4bit", "Qwen4-35B-A3B-oQ4e-mtp"], "Qwen3.6-35B-A3B-4bit", {
    allowedModelIds: new Set(["Qwen3.6-35B-A3B-4bit", "Qwen4-35B-A3B-oQ4e-mtp"]),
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

    // 3. Multi-connection SQLite TOCTOU delete race and handle retirement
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

async function verifyArchitectureGuardrails() {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-invariants-"));
  const checker = fileURLToPath(new URL("../scripts/check-invariants.ts", import.meta.url));
  // Resolve the loader from this checkout even when checking a fixture directory.
  const loader = import.meta.resolve("tsx");
  const check = () => execFileSync(process.execPath, ["--import", loader, checker], {
    cwd: root,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
    timeout: 5_000,
  });

  try {
    const src = path.join(root, "src");
    await fs.mkdir(src);
    await fs.writeFile(path.join(src, "loop.ts"), '// import "node:http";\nconst example = "chalk";\n');
    await fs.writeFile(path.join(src, "session.ts"), 'import type { SessionStore } from "./store.js";\n');
    await fs.writeFile(path.join(src, "tools.ts"), "export const root = (ctx) => ctx.cwd;\n");
    assert.doesNotThrow(check);

    await fs.appendFile(path.join(src, "loop.ts"), 'import "node:readline/promises";\n');
    await fs.appendFile(path.join(src, "session.ts"), 'await import("./ui/terminal.js");\nimport "node:sqlite";\n');
    await fs.appendFile(path.join(src, "tools.ts"), 'process["cwd"]();\n');
    assert.throws(check, (error: unknown) => {
      const failure = error as { status: number; stderr: string };
      assert.equal(failure.status, 1);
      assert.match(failure.stderr, /src\/loop\.ts:3:1 .*node:readline\/promises/);
      assert.match(failure.stderr, /src\/session\.ts:2:7 .*ui\/terminal\.js/);
      assert.match(failure.stderr, /src\/session\.ts:3:1 .*node:sqlite/);
      assert.match(failure.stderr, /src\/tools\.ts:2:1 .*ctx\.cwd/);
      return true;
    });
  } finally {
    await fs.rm(root, { recursive: true, force: true });
  }
}

async function openSse(url: string, options: RequestInit = {}) {
  const controller = new AbortController();
  const response = await fetch(url, {
    ...options,
    signal: AbortSignal.any([controller.signal, AbortSignal.timeout(5_000)]),
  });
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type") ?? "", /text\/event-stream/);
  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  return {
    close: () => controller.abort(),
    async next(): Promise<SessionEvent | null> {
      while (!buffer.includes("\n\n")) {
        const { value, done } = await reader.read();
        if (done) return null;
        buffer += decoder.decode(value, { stream: true });
      }
      const end = buffer.indexOf("\n\n");
      const frame = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      const data = frame.split("\n").find((line) => line.startsWith("data: "));
      assert.ok(data);
      const event = JSON.parse(data.slice(6)) as SessionEvent;
      const cursor = frame.split("\n").find((line) => line.startsWith("id: "));
      assert.equal(cursor, event.seq === null ? undefined : `id: ${event.seq}`);
      return event;
    },
  };
}

function daemonPost(url: string, body: unknown) {
  return fetch(url, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(5_000),
  });
}

async function verifyDaemonOwnership() {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-daemon-owner-"));
  const dbPath = path.join(cwd, "session.db");
  const alias = path.join(cwd, "alias.db");
  try {
    const owner = acquireDaemonLease(dbPath);
    try {
      await fs.symlink(dbPath, alias);
      assert.throws(() => acquireDaemonLease(alias), /already owns this database/);
      const fault = new DatabaseSync(dbPath);
      try {
        fault.exec(`CREATE TRIGGER fail_lease_delete BEFORE DELETE ON local_daemon_owner
          BEGIN SELECT RAISE(ABORT, 'injected lease release failure'); END`);
        assert.throws(() => owner.release(), /injected lease release failure/);
        assert.throws(() => acquireDaemonLease(alias), /already owns this database/);
      } finally {
        fault.exec("DROP TRIGGER IF EXISTS fail_lease_delete");
        fault.close();
      }
    } finally {
      owner.release();
    }
    const db = new DatabaseSync(dbPath);
    try {
      db.prepare("INSERT INTO local_daemon_owner VALUES (1, ?, 'interrupted')").run(2 ** 30);
    } finally {
      db.close();
    }
    const recovered = acquireDaemonLease(alias);
    assert.equal(recovered.dbPath, await fs.realpath(dbPath));
    recovered.release();
  } finally {
    await fs.rm(cwd, { recursive: true, force: true });
  }
}

function loopbackUnavailable(code: string | undefined): boolean {
  return process.env.MY_PIE_REQUIRE_LOOPBACK_TESTS !== "1" &&
    (code === "EPERM" || code === "EACCES");
}

async function verifyLocalDaemon(t: TestContext) {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-daemon-"));
  const dbPath = path.join(cwd, "session.db");
  let daemon: LocalDaemon | undefined;
  let manager: SessionManager | undefined;
  const streams: Awaited<ReturnType<typeof openSse>>[] = [];
  const reports: unknown[] = [];
  const externalPid = process.pid + 1;
  let externalAlive = true;
  const provider: LLMProvider = {
    id: "daemon-fixture",
    async *streamTurn(request) {
      const input = request.messages.at(-1);
      yield { type: "text_delta", text: input?.role === "user" && input.content === "large" ? "X".repeat(2 ** 20) : "running" };
      request.signal?.throwIfAborted();
      await new Promise<void>((resolve) => request.signal?.addEventListener("abort", () => resolve(), { once: true }));
      request.signal?.throwIfAborted();
    },
  };
  try {
    try {
      daemon = await startLocalDaemon({
        dbPath,
        port: 0,
        createManager: (file) => manager = new SessionManager({
          store: new SqliteSessionStore(file, { isProcessAlive: (pid) => pid === externalPid ? externalAlive : true }),
          resolveProvider: () => provider,
        }),
        createSession: (owner) => owner.createSession({ provider, model: "fixture", cwd }),
        onError: (error) => reports.push(error),
      });
    } catch (error) {
      if (loopbackUnavailable((error as NodeJS.ErrnoException).code)) {
        // The ownership lease must also be released when listen fails.
        acquireDaemonLease(dbPath).release();
        t.skip("This process cannot bind loopback sockets.");
        return;
      }
      throw error;
    }
    assert.ok(manager);
    const create = await daemonPost(`${daemon.url}/sessions`, {});
    assert.equal(create.status, 201);
    const { session: { id } } = await create.json() as { session: { id: string } };
    const session = manager.getSession(id);
    assert.ok(session);
    let subscriptions = 0;
    let released: (() => void) | undefined;
    const subscribe = session.subscribe.bind(session);
    t.mock.method(session, "subscribe", (...args: Parameters<typeof subscribe>) => {
      const unsubscribe = subscribe(...args);
      subscriptions++;
      return () => {
        unsubscribe();
        subscriptions--;
        released?.();
      };
    });
    const endpoint = `${daemon.url}/sessions/${id}`;
    const live = await openSse(`${endpoint}/events`);
    streams.push(live);
    const first = await daemonPost(`${endpoint}/messages`, { content: "hold" });
    assert.equal(first.status, 202);
    const { turnId } = await first.json() as { turnId: string };
    assert.equal((await live.next())?.type, "user_message");
    const iteration = await live.next();
    assert.equal(iteration?.type, "iteration_start");
    assert.equal((await live.next())?.type, "text_delta");
    assert.equal((await daemonPost(`${endpoint}/messages`, { content: "competes" })).status, 409);
    const overlapping = await daemonPost(`${daemon.url}/sessions`, {});
    assert.equal(overlapping.status, 201);
    const overlapId = (await overlapping.json() as { session: { id: string } }).session.id;
    const conflict = await daemonPost(`${daemon.url}/sessions/${overlapId}/messages`, { content: "shares the workspace" });
    assert.equal(conflict.status, 409);
    assert.match((await conflict.json() as { error: string }).error, /overlapping workspace/);
    assert.equal((await daemonPost(`${endpoint}/cancel`, { turnId: "stale" })).status, 409);

    const unsubscribed = new Promise<void>((resolve) => { released = resolve; });
    live.close();
    await unsubscribed;
    assert.equal(subscriptions, 0);
    assert.equal(session.activeTurnId, turnId);

    const resumed = await openSse(`${endpoint}/events?afterSeq=0`, { headers: { "Last-Event-ID": String(iteration.seq! - 1) } });
    streams.push(resumed);
    assert.deepEqual(await resumed.next(), iteration);
    assert.equal((await daemonPost(`${endpoint}/cancel`, { turnId })).status, 202);
    const failed = await resumed.next();
    assert.equal(failed?.type, "turn_failed");
    assert.equal(failed.turnId, turnId);

    const fault = new DatabaseSync(dbPath);
    try {
      fault.exec(`CREATE TRIGGER fail_daemon_claim BEFORE INSERT ON session_events
        WHEN NEW.type = 'user_message' BEGIN SELECT RAISE(ABORT, 'injected daemon claim failure'); END`);
      assert.equal((await daemonPost(`${endpoint}/messages`, { content: "write fails" })).status, 500);
      assert.equal(manager.store.getSession(id)?.record.status, "idle");
      assert.match(String(reports.pop()), /injected daemon claim failure/);
      fault.exec("DROP TRIGGER fail_daemon_claim");
    } finally {
      fault.close();
    }

    // A different connection can write larger events than the daemon's HTTP
    // body limit. Refresh the stale checkpoint without dropping the first SSE.
    const external = new SqliteSessionStore(dbPath, { ownerPid: externalPid });
    const externalTurnId = "turn_external_fixture";
    const largePrompt = "external fixture: " + "🧪".repeat(300_000);
    try {
      const externalStart = external.beginRun(id, {
        turnId: externalTurnId,
        event: { type: "user_message", turnId: externalTurnId, content: largePrompt },
      }).event;
      assert.ok(externalStart);
      assert.equal((await daemonPost(`${endpoint}/messages`, { content: "external turn still active" })).status, 409);
      const externalEnd = external.commitCheckpoint(id, { status: "idle" }, {
        type: "turn_completed", turnId: externalTurnId,
      }).event;
      assert.ok(externalEnd);

      const restarted = await daemonPost(`${endpoint}/messages`, { content: "after external turn" });
      assert.equal(restarted.status, 202);
      const { turnId: restartedId } = await restarted.json() as { turnId: string };
      assert.deepEqual(await resumed.next(), externalStart);
      assert.deepEqual(await resumed.next(), externalEnd);
      assert.equal((await resumed.next())?.type, "user_message");
      assert.equal((await resumed.next())?.type, "iteration_start");
      assert.equal((await resumed.next())?.type, "text_delta");
      assert.equal((await daemonPost(`${endpoint}/cancel`, { turnId: restartedId })).status, 202);
      assert.equal((await resumed.next())?.type, "turn_failed");

      const catchUp = await openSse(`${endpoint}/events?afterSeq=0`, { headers: { "Last-Event-ID": String(failed.seq) } });
      streams.push(catchUp);
      assert.deepEqual(await catchUp.next(), externalStart);
      assert.deepEqual(await catchUp.next(), externalEnd);
      catchUp.close();

      const orphaned = external.beginRun(id, {
        turnId: "turn_orphaned_fixture",
        event: { type: "user_message", turnId: "turn_orphaned_fixture", content: "interrupted external turn" },
      }).event;
      assert.equal((await daemonPost(`${endpoint}/messages`, { content: "still owned" })).status, 409);
      externalAlive = false;
      const afterCrash = await daemonPost(`${endpoint}/messages`, { content: "recover external turn" });
      assert.equal(afterCrash.status, 202);
      const { turnId: recoveredId } = await afterCrash.json() as { turnId: string };
      assert.deepEqual(await resumed.next(), orphaned);
      const recovered = await resumed.next();
      assert.equal(recovered?.type, "turn_failed");
      assert.equal(recovered.turnId, "turn_orphaned_fixture");
      assert.equal((await resumed.next())?.type, "user_message");
      assert.equal((await resumed.next())?.type, "iteration_start");
      assert.equal((await resumed.next())?.type, "text_delta");
      assert.equal((await daemonPost(`${endpoint}/cancel`, { turnId: recoveredId })).status, 202);
      assert.equal((await resumed.next())?.type, "turn_failed");
    } finally {
      external.close();
    }

    const latestSeq = manager.store.getSession(id)?.record.lastSeq;
    const overflow = await openSse(`${endpoint}/events?afterSeq=${latestSeq}`);
    streams.push(overflow);
    const pending = await daemonPost(`${endpoint}/messages`, { content: "large" });
    assert.equal(pending.status, 202);
    await assert.rejects(async () => {
      while (await overflow.next()) {
        // A buffer overflow may terminate the connection before queued frames flush.
      }
    }, /terminated|aborted/i);
    assert.equal(manager.store.getSession(id)?.record.status, "running");
    assert.deepEqual(reports, []);

    let reenteredClose: Promise<void> | undefined;
    t.mock.method(manager, "close", () => {
      reenteredClose = daemon!.close();
      return Promise.reject(new Error("injected session settlement failure"));
    }, { times: 1 });
    const failedClose = daemon.close();
    await assert.rejects(failedClose, /injected session settlement failure/);
    assert.equal(reenteredClose, failedClose);
    assert.throws(() => acquireDaemonLease(dbPath), /already owns this database/);

    const leaseFault = new DatabaseSync(dbPath);
    try {
      leaseFault.exec(`CREATE TRIGGER fail_daemon_lease_delete BEFORE DELETE ON local_daemon_owner
        BEGIN SELECT RAISE(ABORT, 'injected daemon lease cleanup failure'); END`);
      const close = daemon.close();
      assert.equal(daemon.close(), close);
      await assert.rejects(close, /injected daemon lease cleanup failure/);
      assert.throws(() => acquireDaemonLease(dbPath), /already owns this database/);
    } finally {
      leaseFault.exec("DROP TRIGGER IF EXISTS fail_daemon_lease_delete");
      leaseFault.close();
    }
    await daemon.close();
    acquireDaemonLease(dbPath).release();
    const reopened = new SqliteSessionStore(dbPath);
    try {
      assert.equal(reopened.getSession(id)?.record.status, "idle");
      assert.equal(reopened.getEvents(id).at(-1)?.type, "turn_failed");
    } finally {
      reopened.close();
    }
  } finally {
    for (const stream of streams) stream.close();
    await daemon?.close();
    await fs.rm(cwd, { recursive: true, force: true });
  }
}

async function verifyDaemonClosesWithGappedSse(t: TestContext) {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-sse-shutdown-"));
  const dbPath = path.join(cwd, "sessions.db");
  const reports: unknown[] = [];
  let manager: SessionManager | undefined;
  let daemon: LocalDaemon | undefined;
  let sse: Awaited<ReturnType<typeof openSse>> | undefined;
  let finish!: () => void;
  const held = new Promise<void>((resolve) => { finish = resolve; });
  const provider: LLMProvider = {
    id: "gapped-sse",
    async *streamTurn() {
      yield { type: "text_delta", text: "hold" };
      await held;
    },
  };
  try {
    try {
      daemon = await startLocalDaemon({
        dbPath,
        port: 0,
        createManager: (file) => manager = new SessionManager({ store: new SqliteSessionStore(file) }),
        createSession: (owner) => owner.createSession({ cwd, provider, model: "fixture" }),
        onError: (error) => reports.push(error),
      });
    } catch (error) {
      if (loopbackUnavailable((error as NodeJS.ErrnoException).code)) {
        t.skip("This process cannot bind loopback sockets.");
        return;
      }
      throw error;
    }
    assert.ok(manager);
    const closeManager = manager.close.bind(manager);
    t.mock.method(manager, "close", () => closeManager({ timeoutMs: 15 }));
    const creation = await daemonPost(`${daemon.url}/sessions`, {});
    assert.equal(creation.status, 201);
    const { session: { id } } = await creation.json() as { session: { id: string } };
    const endpoint = `${daemon.url}/sessions/${id}`;
    sse = await openSse(`${endpoint}/events`);
    const accepted = await daemonPost(`${endpoint}/messages`, { content: "hold" });
    assert.equal(accepted.status, 202);
    const { turnId } = await accepted.json() as { turnId: string };
    assert.equal((await sse.next())?.type, "user_message");
    const last = await sse.next();
    assert.equal(last?.type, "iteration_start");
    assert.equal((await sse.next())?.type, "text_delta");

    // Persist an event outside the publisher so the shutdown terminal event triggers replay.
    const gap = manager.store.appendEvent(id, { type: "iteration_start", turnId, iteration: 2 });
    assert.equal(gap.seq, last.seq + 1);
    await daemon.close();
    assert.equal(daemon.didForceClose, true);
    assert.deepEqual(reports, []);

    const reopened = new SqliteSessionStore(dbPath);
    try {
      assert.equal(reopened.getEvents(id).at(-1)?.type, "turn_failed");
    } finally {
      reopened.close();
    }
  } finally {
    finish();
    sse?.close();
    await daemon?.close();
    await fs.rm(cwd, { recursive: true, force: true });
  }
}

const unresponsiveProviderFixture = `
  import { SessionManager } from ${JSON.stringify(new URL("./session.ts", import.meta.url).href)};
  import { SqliteSessionStore } from ${JSON.stringify(new URL("./store.ts", import.meta.url).href)};
  if (process.argv.includes("force close after failed rollback")) {
    const commit = SqliteSessionStore.prototype.commitCheckpoint;
    let failedOnce = false;
    SqliteSessionStore.prototype.commitCheckpoint = function(id, patch, event, options) {
      if (event?.type === "turn_failed" && !failedOnce) {
        failedOnce = true;
        throw new Error("fixture rollback failed once");
      }
      return commit.call(this, id, patch, event, options);
    };
  }
  const createSession = SessionManager.prototype.createSession;
  SessionManager.prototype.createSession = function(options) {
    return createSession.call(this, { ...options, provider: {
      id: "omlx",
      async *streamTurn() {
        yield { type: "text_delta", text: "unresponsive provider" };
        if (process.argv.includes("force close after failed rollback")) {
          setTimeout(() => {}, 30_000);
          throw new Error("fixture provider failed");
        }
        await new Promise(resolve => setTimeout(resolve, 30_000));
      },
    } });
  };
  const close = SessionManager.prototype.close;
  SessionManager.prototype.close = function() {
    if (process.argv.includes("force shutdown with failing checkpoint")) {
      console.error("fixture shutdown attempt");
    }
    return close.call(this, { timeoutMs: 50 });
  };
`;

async function verifyDaemonSigterm(
  t: TestContext,
  mode: "cooperative" | "unresponsive" | "failing-checkpoint" = "cooperative",
) {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-daemon-signal-"));
  const fixture = path.join(cwd, "provider.mjs");
  const config = path.join(cwd, "models.json");
  const dbPath = path.join(cwd, "session.db");
  const cli = fileURLToPath(new URL("./index.ts", import.meta.url));
  await fs.writeFile(config, JSON.stringify({ providers: { omlx: { models: ["daemon-fixture"] } } }));
  await fs.writeFile(fixture, mode !== "cooperative" ? unresponsiveProviderFixture : `
    globalThis.fetch = async (url, options) => {
      if (String(url) !== "https://daemon.fixture.invalid/v1/chat/completions") throw new Error("Unexpected network call");
      return new Response(new ReadableStream({
        start(controller) {
          controller.enqueue(new TextEncoder().encode('data: {"choices":[{"index":0,"delta":{"content":"streaming"},"finish_reason":null}]}\\n\\n'));
          options.signal.addEventListener("abort", () => controller.error(options.signal.reason), { once: true });
        }
      }), { headers: { "content-type": "text/event-stream" } });
    };
  `);
  const child = spawn(process.execPath, [
    "--import", import.meta.resolve("tsx"), "--import", fixture, cli,
    "serve", "--port", "0", "--db", dbPath, "--config", config, "--cwd", cwd,
  ], {
    cwd,
    env: { PATH: process.env.PATH, PROVIDER: "omlx", MODEL: "daemon-fixture", OMLX_BASE_URL: "https://daemon.fixture.invalid/v1" },
    stdio: ["ignore", "pipe", "pipe"],
  });
  let stderr = "";
  child.stderr.setEncoding("utf8").on("data", (chunk: string) => { stderr += chunk; });
  const lines = createInterface({ input: child.stdout });
  const closed = new Promise<number | null>((resolve, reject) => {
    child.once("error", reject);
    child.once("close", resolve);
  });
  const guard = setTimeout(() => child.kill("SIGKILL"), 10_000);
  let stream: Awaited<ReturnType<typeof openSse>> | undefined;
  let fault: DatabaseSync | undefined;
  try {
    const line = await Promise.race([
      new Promise<string>((resolve) => lines.once("line", resolve)),
      closed.then(() => undefined),
    ]);
    if (!line && loopbackUnavailable(/listen (EPERM|EACCES)/.exec(stderr)?.[1])) {
      t.skip("This process cannot bind loopback sockets.");
      return;
    }
    assert.ok(line, stderr);
    const { url } = JSON.parse(line) as { url: string };
    const creation = await daemonPost(`${url}/sessions`, {});
    assert.equal(creation.status, 201);
    const { session: { id } } = await creation.json() as { session: { id: string } };
    const endpoint = `${url}/sessions/${id}`;
    stream = await openSse(`${endpoint}/events`);
    const accepted = await daemonPost(`${endpoint}/messages`, { content: "hold for SIGTERM" });
    assert.equal(accepted.status, 202);
    const { turnId } = await accepted.json() as { turnId: string };
    assert.equal((await stream.next())?.type, "user_message");
    assert.equal((await stream.next())?.type, "iteration_start");
    assert.equal((await stream.next())?.type, "text_delta");
    if (mode === "failing-checkpoint") {
      fault = new DatabaseSync(dbPath);
      fault.exec(`CREATE TRIGGER fail_daemon_shutdown BEFORE INSERT ON session_events
        WHEN NEW.type = 'turn_failed' BEGIN SELECT RAISE(ABORT, 'injected daemon shutdown failure'); END`);
    }
    assert.ok(child.kill("SIGTERM"));
    assert.equal(await closed, fault ? 1 : 143, stderr);
    assert.doesNotMatch(stderr, /database is not open/i);
    const persisted = new SqliteSessionStore(dbPath);
    try {
      if (fault) {
        assert.match(stderr, /injected daemon shutdown failure/);
        assert.equal(persisted.getSessionRecord(id)?.status, "running");
        fault.exec("DROP TRIGGER fail_daemon_shutdown");
        assert.equal(persisted.recoverInterruptedSessions(), 1);
      }
      const snapshot = persisted.getSession(id);
      assert.equal(snapshot?.record.status, "idle");
      assert.deepEqual(snapshot?.state.messages, []);
      const terminal = persisted.getEvents(id).at(-1);
      assert.equal(terminal?.type, "turn_failed");
      assert.equal(terminal.turnId, turnId);
      assert.equal(terminal.aborted, true);
      if (mode === "unresponsive") assert.match(terminal.error, /session shutdown/);
    } finally {
      persisted.close();
    }
    acquireDaemonLease(dbPath).release();
  } finally {
    clearTimeout(guard);
    stream?.close();
    fault?.close();
    lines.close();
    if (child.exitCode === null && child.signalCode === null) child.kill("SIGKILL");
    await closed.catch(() => undefined);
    await fs.rm(cwd, { recursive: true, force: true });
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
  assert.match(help, /--sandbox <mode>.*read-only or workspace-write/);
  assert.match(help, /my-pie exec --json/);
}

async function verifyJsonlExec() {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-jsonl-"));
  const cli = fileURLToPath(new URL("./index.ts", import.meta.url));
  const loader = import.meta.resolve("tsx");
  const configPath = path.join(tmpDir, "models.json");
  const fixture = path.join(tmpDir, "fetch-fixture.mjs");
  const unresponsiveFixture = path.join(tmpDir, "unresponsive-fixture.mjs");
  const dbPath = path.join(tmpDir, "shared.sqlite");
  const defaultDbPath = path.join(tmpDir, "should-not-exist.sqlite");
  const envPath = path.join(tmpDir, ".env");
  const fixtureModel = "jsonl-fixture";
  const children = new Set<ReturnType<typeof spawn>>();

  function launch(args: string[], options: {
    promptInput?: string;
    stdout?: "stall" | "closed";
    stallStderr?: boolean;
    unresponsive?: boolean;
    onRecord?: (record: JsonlRecord, child: ReturnType<typeof spawn>) => void;
  } = {}) {
    const child = spawn(
      process.execPath,
      ["--import", loader, "--import", options.unresponsive ? unresponsiveFixture : fixture,
        cli, "exec", "--json", "--config", configPath, ...args],
      {
        cwd: tmpDir,
        env: {
          PATH: process.env.PATH,
          PROVIDER: "omlx",
          MODEL: fixtureModel,
          OMLX_BASE_URL: "https://fixture.invalid/v1",
          MY_PIE_DB_PATH: defaultDbPath,
          DOTENV_CONFIG_PATH: envPath,
          DOTENV_CONFIG_DEBUG: "1",
          TURN_TIMEOUT_MS: "10000",
        },
        stdio: ["pipe", "pipe", "pipe"],
      },
    );
    children.add(child);
    child.stdin.end(options.promptInput);
    child.stderr.setEncoding("utf8");
    let diagnostics = "";
    if (!options.stallStderr) child.stderr.on("data", (chunk: string) => { diagnostics += chunk; });
    const records: JsonlRecord[] = [];
    if (options.stdout === "closed") child.stdout.destroy();
    const lines = options.stdout
      ? undefined
      : createInterface({ input: child.stdout, crlfDelay: Infinity });

    return new Promise<{ records: JsonlRecord[]; code: number | null; diagnostics: string }>((resolve, reject) => {
      const timeout = setTimeout(() => {
        child.kill("SIGKILL");
        reject(new Error(`JSONL subprocess timed out: ${diagnostics}`));
      }, 6_000);

      child.once("error", reject);
      lines?.on("line", (line) => {
        try {
          const record = JSON.parse(line) as JsonlRecord;
          assert.equal(record.version, 1);
          assert.ok(record.type === "event" || record.type === "result");
          records.push(record);
          options.onRecord?.(record, child);
        } catch (err) {
          child.kill("SIGKILL");
          reject(err);
        }
      });
      child.once("close", (code, signal) => {
        clearTimeout(timeout);
        children.delete(child);
        lines?.close();
        if (signal) reject(new Error(`JSONL subprocess exited on ${signal}: ${diagnostics}`));
        else resolve({ records, code, diagnostics });
      });
    });
  }

  const resultOf = (records: JsonlRecord[]) => {
    assert.equal(records.filter((record) => record.type === "result").length, 1);
    const result = records.at(-1);
    assert.equal(result?.type, "result");
    assert.equal(result.providerId, "omlx");
    assert.equal(result.model, fixtureModel);
    return result;
  };

  try {
    await fs.writeFile(configPath, JSON.stringify({ providers: { omlx: { models: [fixtureModel] } } }));
    await fs.writeFile(envPath, "MODEL=unused\n");
    await fs.writeFile(unresponsiveFixture, unresponsiveProviderFixture);
    await fs.writeFile(fixture, `
      globalThis.fetch = async (url, options) => {
        if (String(url) !== "https://fixture.invalid/v1/chat/completions") {
          throw new Error("Unexpected provider URL " + url);
        }
        const request = JSON.parse(options.body);
        if (request.model !== "${fixtureModel}") throw new Error("Unexpected model " + request.model);
        const prompt = request.messages.findLast((message) => message.role === "user").content;
        console.log("Fixture diagnostic");
        const encoder = new TextEncoder();
        const frame = (delta, finish_reason) => encoder.encode("data: " + JSON.stringify({
          id: "fixture", object: "chat.completion.chunk", created: 1, model: request.model,
          choices: [{ index: 0, delta, finish_reason }],
        }) + "\\n\\n");
        if (prompt === "read-only write" && !request.messages.some((message) => message.role === "tool")) {
          return new Response(new ReadableStream({
            start(controller) {
              controller.enqueue(frame({ tool_calls: [{
                index: 0,
                id: "call_read_only",
                type: "function",
                function: { name: "write_file", arguments: JSON.stringify({ path: "not-created.txt", content: "unexpected" }) },
              }] }, "tool_calls"));
              controller.enqueue(encoder.encode("data: [DONE]\\n\\n"));
              controller.close();
            },
          }), { headers: { "Content-Type": "text/event-stream" } });
        }
        if (prompt === "flood" || prompt === "flood both pipes") {
          if (prompt === "flood both pipes") process.stderr.write("x".repeat(4 * 1024 * 1024));
          const delta = frame({ content: "x".repeat(64 * 1024) }, null);
          let remaining = 128;
          return new Response(new ReadableStream({
            pull(controller) {
              if (remaining-- > 0) controller.enqueue(delta);
              else controller.close();
            },
          }), { headers: { "Content-Type": "text/event-stream" } });
        }
        if (prompt === "late cancel") {
          const write = process.stdout.write;
          process.stdout.write = function(chunk, ...args) {
            const result = write.call(this, chunk, ...args);
            if (typeof chunk === "string" && chunk.includes('"type":"turn_end"')) {
              process.emit("SIGINT", "SIGINT");
              process.emit("SIGTERM", "SIGTERM");
            }
            return result;
          };
        }
        return new Response(new ReadableStream({
          start(controller) {
            controller.enqueue(frame({ role: "assistant", content: "first line\\nsecond line" }, null));
            if (prompt === "hold") {
              options.signal.addEventListener("abort", () => {
                controller.error(options.signal.reason);
              }, { once: true });
              return;
            }
            controller.enqueue(frame({}, prompt === "incomplete" ? "length" : "stop"));
            controller.enqueue(encoder.encode("data: [DONE]\\n\\n"));
            controller.close();
          },
        }), { headers: { "Content-Type": "text/event-stream" } });
      };
    `);

    const completed = await launch(["--ephemeral", "--", "-literal prompt"]);
    assert.equal(completed.code, 0, completed.diagnostics);
    assert.match(completed.diagnostics, /Fixture diagnostic/);
    const completedResult = resultOf(completed.records);
    assert.equal(completedResult.outcome.status, "completed");
    const completedEvents = completed.records.flatMap((record) => record.type === "event" ? [record.event] : []);
    assert.deepEqual(completedEvents.map((event) => event.type), [
      "user_message", "iteration_start", "text_delta", "assistant_message", "turn_end", "turn_completed",
    ]);
    const opening = completedEvents[0];
    const delta = completedEvents[2];
    assert.equal(opening?.type, "user_message");
    assert.equal(opening.content, "-literal prompt");
    assert.equal(opening.turnId, completedResult.outcome.turnId);
    assert.equal(delta?.type, "text_delta");
    assert.equal(delta.text, "first line\nsecond line");
    assert.equal(delta.seq, null);
    assert.deepEqual(completedEvents.flatMap((event) => event.seq === null ? [] : [event.seq]), [1, 2, 3, 4, 5]);
    assert.ok(completedEvents.every((event) => event.sessionId === completedResult.sessionId));

    const incomplete = await launch([], { promptInput: "  incomplete\n" });
    assert.equal(incomplete.code, 2);
    const incompleteOutcome = resultOf(incomplete.records).outcome;
    assert.equal(incompleteOutcome.status, "incomplete");
    assert.equal(incompleteOutcome.cause, "max_tokens");
    await assert.rejects(fs.access(defaultDbPath), { code: "ENOENT" });

    const missingInput = await launch([], { promptInput: " \n" });
    assert.equal(missingInput.code, 1);
    assert.deepEqual(missingInput.records, []);
    assert.match(missingInput.diagnostics, /non-empty prompt/);
    const missingConfig = await launch(["--config", path.join(tmpDir, "missing.json"), "prompt"]);
    assert.equal(missingConfig.code, 1);
    assert.deepEqual(missingConfig.records, []);
    assert.match(missingConfig.diagnostics, /Failed to read model config/);
    const help = await launch(["--help"]);
    assert.equal(help.code, 0);
    assert.deepEqual(help.records, []);
    assert.match(help.diagnostics, /my-pie exec --json/);

    const brokenPipe = await launch(["closed pipe"], { stdout: "closed" });
    assert.equal(brokenPipe.code, 1, brokenPipe.diagnostics);
    assert.match(brokenPipe.diagnostics, /broken pipe|EPIPE|ECONNRESET/i);
    const blockedPipe = await launch(["flood"], { stdout: "stall" });
    assert.equal(blockedPipe.code, 1, blockedPipe.diagnostics);
    assert.match(blockedPipe.diagnostics, /4 MiB pending output limit/);
    const blockedPipes = await launch(["flood both pipes"], { stdout: "stall", stallStderr: true });
    assert.equal(blockedPipes.code, 1);

    const workspace = path.join(tmpDir, "workspace");
    await fs.mkdir(workspace);
    const readOnly = await launch(["--sandbox=read-only", "--cwd", workspace, "read-only write"]);
    assert.equal(readOnly.code, 0, readOnly.diagnostics);
    assert.ok(readOnly.records.some((record) => record.type === "event" &&
      record.event.type === "tool_end" && record.event.denial?.toolName === "write_file"));
    await assert.rejects(fs.stat(path.join(workspace, "not-created.txt")), { code: "ENOENT" });

    new SqliteSessionStore(dbPath).close();
    let heldChild: ReturnType<typeof spawn> | undefined;
    let resolveStreamed!: () => void;
    const streamed = new Promise<void>((resolve) => { resolveStreamed = resolve; });
    const held = launch(["--db", dbPath, "--cwd", workspace, "hold"], {
      onRecord(record, child) {
        if (record.type === "event" && record.event.type === "text_delta") {
          heldChild = child;
          resolveStreamed();
        }
      },
    });
    await Promise.race([
      streamed,
      held.then(() => { throw new Error("Holding JSONL subprocess exited before streaming"); }),
    ]);
    const blocked = await launch(["--cwd", workspace, "concurrent"]);
    assert.equal(blocked.code, 1);
    assert.match(blocked.diagnostics, /overlapping workspace/);
    assert.deepEqual(blocked.records, []);
    const otherWorkspace = path.join(tmpDir, "other-workspace");
    await fs.mkdir(otherWorkspace);
    const concurrent = await launch(["--db", dbPath, "--cwd", otherWorkspace, "concurrent"]);
    assert.equal(concurrent.code, 0, concurrent.diagnostics);
    assert.ok(heldChild?.kill("SIGTERM"));
    const cancelled = await held;
    assert.equal(cancelled.code, 143, cancelled.diagnostics);
    const cancelledResult = resultOf(cancelled.records);
    assert.equal(cancelledResult.outcome.status, "cancelled");
    assert.notEqual(resultOf(concurrent.records).sessionId, cancelledResult.sessionId);

    const interrupted = await launch(["hold"], {
      onRecord(record, child) {
        if (record.type === "event" && record.event.type === "text_delta") child.kill("SIGINT");
      },
    });
    assert.equal(interrupted.code, 130);
    assert.equal(resultOf(interrupted.records).outcome.status, "cancelled");

    const lateCancellation = await launch(["late cancel"]);
    assert.equal(lateCancellation.code, 130);
    assert.equal(resultOf(lateCancellation.records).outcome.status, "cancelled");

    const forced = await launch(["--db", dbPath, "force shutdown"], {
      unresponsive: true,
      onRecord(record, child) {
        if (record.type === "event" && record.event.type === "text_delta") child.kill("SIGTERM");
      },
    });
    assert.equal(forced.code, 143, forced.diagnostics);
    const forcedResult = resultOf(forced.records);
    assert.equal(forcedResult.outcome.status, "cancelled");
    assert.match(forcedResult.outcome.error, /session shutdown/);

    const forcedFailure = await launch(["--db", dbPath, "force close after failed rollback"], { unresponsive: true });
    assert.equal(forcedFailure.code, 1, forcedFailure.diagnostics);
    const forcedFailureResult = resultOf(forcedFailure.records);
    assert.equal(forcedFailureResult.outcome.status, "failed");
    assert.match(forcedFailure.diagnostics, /fixture rollback failed once/);
    assert.equal(forcedFailure.records.at(-2)?.type, "event");
    assert.ok(forcedFailure.records.some((record) => record.type === "event" && record.event.type === "turn_failed"));

    const shutdownFaultDb = new DatabaseSync(dbPath);
    try {
      shutdownFaultDb.exec(`CREATE TRIGGER fail_jsonl_shutdown BEFORE INSERT ON session_events
        WHEN NEW.type = 'turn_failed' BEGIN SELECT RAISE(ABORT, 'injected JSONL shutdown failure'); END`);
      const failedShutdown = await launch(["--db", dbPath, "force shutdown with failing checkpoint"], {
        unresponsive: true,
        onRecord(record, child) {
          if (record.type === "event" && record.event.type === "text_delta") child.kill("SIGTERM");
        },
      });
      assert.equal(failedShutdown.code, 1, failedShutdown.diagnostics);
      assert.equal(failedShutdown.diagnostics.match(/fixture shutdown attempt/g)?.length, 1);
      assert.match(failedShutdown.diagnostics, /injected JSONL shutdown failure/);
      assert.doesNotMatch(failedShutdown.diagnostics, /UnhandledPromiseRejection|database is not open/);
      assert.equal(failedShutdown.records.some((record) => record.type === "result"), false);
    } finally {
      shutdownFaultDb.exec("DROP TRIGGER IF EXISTS fail_jsonl_shutdown");
      shutdownFaultDb.close();
    }

    const sessionStore = new SqliteSessionStore(dbPath);
    try {
      assert.equal(sessionStore.getSessionRecord(forcedResult.sessionId)?.status, "idle");
      assert.equal(sessionStore.getEvents(forcedResult.sessionId).at(-1)?.type, "turn_failed");
      assert.equal(sessionStore.getSessionRecord(forcedFailureResult.sessionId)?.status, "idle");
      const persisted = sessionStore.getSession(cancelledResult.sessionId);
      assert.equal(persisted?.record.cwd, workspace);
      assert.equal(persisted.record.status, "idle");
      assert.deepEqual(persisted.state.messages, []);
      const terminalEvent = sessionStore.getEvents(cancelledResult.sessionId).at(-1);
      assert.equal(terminalEvent?.type, "turn_failed");
      assert.equal(terminalEvent.turnId, cancelledResult.outcome.turnId);
      assert.equal(terminalEvent.rolledBack, true);
    } finally {
      sessionStore.close();
    }

    const db = new DatabaseSync(dbPath);
    try {
      db.exec(`
        CREATE TRIGGER reject_completion BEFORE INSERT ON session_events
        WHEN NEW.type = 'turn_completed'
        BEGIN SELECT RAISE(ABORT, 'injected terminal write failure'); END;
      `);
    } finally {
      db.close();
    }
    const writeFailure = await launch(["--db", dbPath, "write failure"]);
    assert.equal(writeFailure.code, 1);
    assert.match(writeFailure.diagnostics, /injected terminal write failure/);
    const failureResult = resultOf(writeFailure.records);
    assert.equal(failureResult.outcome.status, "failed");
    const emitted = writeFailure.records.at(-2);
    assert.equal(emitted?.type, "event");
    assert.equal(emitted.event.type, "turn_failed");
    assert.equal(emitted.event.rolledBack, true);
  } finally {
    for (const child of children) child.kill("SIGKILL");
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
}

async function verifyScopedFileRestoreExperiment() {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-file-restore-"));
  const tools = createCoreTools();
  const writeFile = tools.find((tool) => tool.name === "write_file");
  const editFile = tools.find((tool) => tool.name === "edit_file");
  const bash = tools.find((tool) => tool.name === "bash");
  assert.ok(writeFile?.execute && editFile?.execute && bash?.execute);
  const effects: Parameters<typeof previewScopedFileRestore>[1][number][] = [];
  const checkpoints: FileCheckpoint[] = [];
  const read = (file: string) => fs.readFile(path.join(cwd, file), "utf8");
  const write = (file: string, content: string) => fs.writeFile(path.join(cwd, file), content);

  const capture = async (file: string, content: string, replace?: string) => {
    const invocationId = String(effects.length + 1);
    const before = await readFileImage(cwd, file);
    if (replace) {
      await editFile.execute({ path: file, target: replace, replacement: content, replaceAll: false }, { cwd });
    } else {
      await writeFile.execute({ path: file, content }, { cwd });
    }
    const after = await readFileImage(cwd, file);
    assert.ok(after);
    checkpoints.push({ invocationId, before, after });
    effects.push({
      invocationId,
      tool: replace ? "edit_file" : "write_file",
      action: { kind: "file", requestedPath: file },
      status: "confirmed",
    });
  };

  try {
    await capture("created.txt", "agent created");
    await write("edited.txt", "original");
    await fs.chmod(path.join(cwd, "edited.txt"), 0o751);
    await capture("edited.txt", "one", "original");
    await capture("edited.txt", "two", "one");
    await capture("user.txt", "agent");
    await write("user.txt", "user changes");
    await capture("late-edit.txt", "agent");
    await write("failure.txt", "original");
    await capture("failure.txt", "agent", "original");
    await capture("remaining.txt", "agent");
    await bash.execute({ command: "printf shell-only > shell.txt" }, { cwd });
    effects.push({ invocationId: "bash", tool: "bash", action: { kind: "command" }, status: "possible" });

    const preview = await previewScopedFileRestore(cwd, effects, checkpoints);
    assert.deepEqual(preview.entries.filter((entry) => entry.status === "ready").map(({ path, operation }) => [path, operation]), [
      ["created.txt", "remove"],
      ["edited.txt", "replace"],
      ["late-edit.txt", "remove"],
      ["failure.txt", "replace"],
      ["remaining.txt", "remove"],
    ]);
    assert.equal(preview.entries.find((entry) => entry.path === "user.txt")?.status, "conflict");
    assert.ok(preview.entries.some((entry) => entry.status === "skipped" && entry.invocationId === "bash"));
    assert.equal(await read("created.txt"), "agent created", "Preview must leave all files intact");
    assert.equal(await read("edited.txt"), "two");

    const result = await preview.apply({
      async beforeCommit(file) {
        if (file === "created.txt") {
          await assert.rejects(preview.apply(), { code: "EEXIST" });
        } else if (file === "late-edit.txt") {
          await write(file, "late user changes");
        } else if (file === "failure.txt") {
          throw new Error("Injected failure publishing the staged restore");
        }
      },
    });
    assert.deepEqual(result.entries.map(({ path, status }) => [path, status]), [
      ["created.txt", "applied"],
      ["edited.txt", "applied"],
      ["late-edit.txt", "conflict"],
      ["failure.txt", "failed"],
      ["remaining.txt", "not_applied"],
    ]);
    assert.deepEqual(result.cleanupErrors, []);
    await assert.rejects(read("created.txt"), { code: "ENOENT" });
    assert.equal(await read("edited.txt"), "original");
    assert.equal((await fs.stat(path.join(cwd, "edited.txt"))).mode & 0o777, 0o751);
    assert.equal(await read("user.txt"), "user changes");
    assert.equal(await read("late-edit.txt"), "late user changes");
    assert.equal(await read("failure.txt"), "agent");
    assert.equal(await read("remaining.txt"), "agent");
    assert.equal(await read("shell.txt"), "shell-only");
    assert.equal((await fs.readdir(cwd)).some((file) => file.startsWith(".my-pie-restore")), false);

    const afterPartialFailure = await previewScopedFileRestore(cwd, effects, checkpoints);
    const controller = new AbortController();
    const cancelled = await afterPartialFailure.apply({
      signal: controller.signal,
      beforeCommit: () => controller.abort(),
    });
    assert.ok(cancelled.entries.length > 0);
    assert.ok(cancelled.entries.every((entry) => entry.status === "not_applied"));
    assert.deepEqual(cancelled.cleanupErrors, []);
    assert.equal(await read("failure.txt"), "agent");
    assert.equal(await read("remaining.txt"), "agent");
    assert.equal((await fs.readdir(cwd)).some((file) => file.startsWith(".my-pie-restore")), false);
  } finally {
    await fs.rm(cwd, { recursive: true, force: true });
  }
}

async function verifyToolOutputReferences() {
  const workspace = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-output-ref-"));
  const dbPath = path.join(workspace, "sessions.db");
  const original = "original observation ".repeat(220) + "final marker";
  const huge = "overflow ".repeat(20_000);
  const provider: LLMProvider = {
    id: "output-ref-fixture",
    async *streamTurn(request) {
      const latest = request.messages.at(-1);
      assert.ok(latest);
      const toolCalls = latest.role !== "user"
        ? []
        : latest.content === "capture bash output"
          ? [{ id: "observe", name: "bash", input: { command: "printf x >> counter; cat observed.txt" } }]
          : latest.content === "capture oversized output"
            ? [{ id: "oversize", name: "oversize_fixture", input: {} }]
            : [{ id: "retrieve", name: "read_file", input: { path: latest.content } }];
      yield {
        type: "response_complete",
        assistantMessage: { role: "assistant", text: toolCalls.length ? "" : "Done.", toolCalls },
        stopReason: toolCalls.length ? "tool_use" : "end_turn",
        usage: ZERO_USAGE,
      };
    },
  };
  const createManager = (store: SqliteSessionStore) => new SessionManager({
    store,
    resolveProvider: () => provider,
    createTools: () => ({
      tools: [
        ...createCoreTools(),
        defineTool({
          name: "oversize_fixture",
          description: "Returns a large text fixture.",
          access: "read",
          inputSchema: z.object({}),
          execute: () => huge,
        }),
      ],
      deferredHint: "",
    }),
  });
  const createSession = (manager: SessionManager) => manager.createSession({
    provider, model: "fixture", cwd: workspace, contextWindowOverride: 1_000_000,
  });
  let manager = createManager(new SqliteSessionStore(dbPath));
  try {
    await fs.writeFile(path.join(workspace, "observed.txt"), original);
    const session = createSession(manager);
    const other = createSession(manager);
    const peer = new SqliteSessionStore(dbPath, { ownerPid: process.pid + 1 });
    let captureAtCallback: ReturnType<SqliteSessionStore["getToolOutput"]> = null;
    let crossOwnerRejected = false;
    const unsubscribe = session.subscribe((event) => {
      if (event.type !== "tool_end" || !event.outputRef) return;
      captureAtCallback = peer.getToolOutput(session.id, event.outputRef);
      try {
        peer.appendEvent(session.id, { ...event, outputRef: "forged" }, {
          ref: "forged", output: "wrong connection", truncated: false,
        });
      } catch {
        crossOwnerRejected = true;
      }
    });
    let ref: string;
    try {
      assert.equal((await session.sendMessage("capture bash output")).status, "completed");
      const event = session.getEvents().find((item) => item.type === "tool_end");
      assert.equal(event?.type, "tool_end");
      assert.ok(event.outputRef);
      ref = event.outputRef;
      assert.match(event.output, /preview clipped/);
      assert.doesNotMatch(event.output, /final marker/);
      assert.deepEqual(captureAtCallback, { ref, output: original, truncated: false });
      assert.equal(crossOwnerRejected, true);
      assert.equal(peer.getToolOutput(other.id, ref), null);
    } finally {
      unsubscribe();
      peer.close();
    }

    const compacted = await session.compact();
    assert.equal(compacted.changed, true);
    const masked = session.getMessages().find((message) => message.role === "tool_results")?.results[0];
    assert.equal(masked?.toolCallId, "observe");
    assert.equal(masked.outputRef, ref);
    assert.match(formatToolOutputText(masked.output), new RegExp(`tool-output:${ref}`));
    assert.doesNotMatch(formatToolOutputText(masked.output), /re-run/);
    await manager.close();

    const store = new SqliteSessionStore(dbPath);
    manager = createManager(store);
    const reopened = manager.getSession(session.id);
    const reopenedOther = manager.getSession(other.id);
    assert.ok(reopened && reopenedOther);
    assert.deepEqual(reopened.getToolOutput(ref), { ref, output: original, truncated: false });
    assert.equal(reopenedOther.getToolOutput(ref), null);
    const address = `tool-output:${ref}`;
    await fs.writeFile(path.join(workspace, "observed.txt"), "workspace changed");
    assert.equal((await reopened.sendMessage(address)).status, "completed");
    const retrieved = reopened.getMessages().findLast((message) => message.role === "tool_results")?.results[0];
    assert.equal(retrieved?.output, original);
    assert.equal((await reopenedOther.sendMessage(address)).status, "completed");
    const denied = reopenedOther.getMessages().findLast((message) => message.role === "tool_results")?.results[0];
    assert.equal(denied?.isError, true);
    assert.match(formatToolOutputText(denied.output), /Captured output unavailable/);
    assert.equal(await fs.readFile(path.join(workspace, "counter"), "utf8"), "x");

    const legacy = createSession(manager);
    const legacyState = store.getSession(legacy.id)?.state;
    assert.ok(legacyState);
    const legacyMessages: Message[] = [{
      role: "tool_results",
      results: [{
        toolCallId: "legacy", name: "bash", isError: false,
        output: "[cleared: bash — 1,000 chars; re-run tool if exact output is needed]",
      }],
    }];
    store.commitCheckpoint(legacy.id, {
      state: {
        messages: legacyMessages,
        contextTracker: { ...legacyState.contextTracker, lastPreCompactSnapshot: legacyMessages },
      },
    });
    const reloadedLegacy = manager.getSession(legacy.id, { reload: true });
    assert.ok(reloadedLegacy);
    assert.match(JSON.stringify(reloadedLegacy.getMessages()), /original capture unavailable/);
    assert.equal(reloadedLegacy.restoreLastCompaction().restored, true);
    assert.doesNotMatch(JSON.stringify(reloadedLegacy.getMessages()), /re-run/);

    const oversized = createSession(manager);
    await oversized.sendMessage("capture oversized output");
    const oversizedRef = oversized.getMessages().find((msg) => msg.role === "tool_results")?.results[0]?.outputRef;
    assert.ok(oversizedRef);
    const bounded = oversized.getToolOutput(oversizedRef);
    assert.ok(bounded?.truncated);
    assert.ok(Buffer.byteLength(JSON.stringify(bounded.output)) <= MAX_CAPTURED_TOOL_OUTPUT_BYTES);
    await oversized.sendMessage(`tool-output:${oversizedRef}`);
    const boundedRead = oversized.getMessages().findLast((msg) => msg.role === "tool_results")?.results[0]?.output;
    assert.match(formatToolOutputText(boundedRead ?? ""), /captured output truncated/);

    const raw = new DatabaseSync(dbPath);
    try {
      raw.exec(`
        CREATE TRIGGER reject_tool_output BEFORE INSERT ON session_tool_outputs
        BEGIN SELECT RAISE(ABORT, 'injected capture failure'); END;
      `);
      const failed = createSession(manager);
      const outcome = await failed.sendMessage("observed.txt");
      assert.equal(outcome.status, "failed");
      assert.match(outcome.error, /injected capture failure/);
      assert.equal(failed.getRecord().status, "idle");
      assert.deepEqual(failed.getMessages(), []);
      assert.equal(failed.getEvents().some((event) => event.type === "tool_end"), false);
      assert.equal(raw.prepare("SELECT count(*) AS count FROM session_tool_outputs WHERE session_id = ?").get(failed.id)?.count, 0);
    } finally {
      raw.exec("DROP TRIGGER IF EXISTS reject_tool_output");
      raw.close();
    }

    assert.equal(manager.deleteSession(reopened.id), true);
    assert.equal(store.getToolOutput(reopened.id, ref), null);

    const shuttingDown = createSession(manager);
    let shutdownRef: string | undefined;
    let closing: Promise<void> | undefined;
    shuttingDown.subscribe((event) => {
      if (event.type !== "tool_end" || !event.outputRef) return;
      shutdownRef = event.outputRef;
      closing = manager.close();
    });
    assert.equal((await shuttingDown.sendMessage("observed.txt")).status, "cancelled");
    assert.ok(closing && shutdownRef);
    await closing;
    const inspection = new SqliteSessionStore(dbPath);
    try {
      assert.equal(inspection.getSession(shuttingDown.id)?.record.status, "idle");
      assert.deepEqual(inspection.getSession(shuttingDown.id)?.state.messages, []);
      assert.equal(inspection.getToolOutput(shuttingDown.id, shutdownRef)?.output, "workspace changed");
    } finally {
      inspection.close();
    }
  } finally {
    await manager.close();
    await fs.rm(workspace, { recursive: true, force: true });
  }
}

function verifyToolOutputRetention(store: SessionStore) {
  const sessionId = "output-retention";
  const turnId = "retention-turn";
  try {
    store.createSession({
      id: sessionId, cwd: process.cwd(), title: "Outputs", providerId: "test", model: "model",
      promptCaching: true, contextWindowOverride: null,
      state: { messages: [], contextTracker: new ContextTracker(1024).snapshotState() },
    });
    store.beginRun(sessionId, { turnId });
    for (let i = 0; i <= MAX_CAPTURED_TOOL_OUTPUTS_PER_SESSION; i++) {
      const ref = `ref-${i}`;
      store.appendEvent(sessionId, {
        type: "tool_end", turnId, id: `tool-${i}`, name: "read_file",
        output: "preview", isError: false, outputRef: ref,
      }, { ref, output: `original ${i}`, truncated: false });
    }
    assert.equal(store.getEvents(sessionId).length, MAX_CAPTURED_TOOL_OUTPUTS_PER_SESSION + 1);
    assert.equal(store.getToolOutput(sessionId, "ref-0"), null);
    assert.equal(store.getToolOutput(sessionId, "ref-1")?.output, "original 1");
    store.commitCheckpoint(sessionId, { status: "idle" }, { type: "turn_completed", turnId });
    store.deleteSession(sessionId);
    assert.equal(store.getToolOutput(sessionId, "ref-1"), null);
  } finally {
    store.close();
  }
}

const verificationOptions = { timeout: 30_000 };

test("The daemon lease fences owners through aliases and recovers dead PIDs", verificationOptions, verifyDaemonOwnership);
test("Local daemon orders SSE replay, fences competing turns, and drains on shutdown", verificationOptions, verifyLocalDaemon);
test("Daemon shutdown stops gap replay before it can read closed SQLite", verificationOptions, verifyDaemonClosesWithGappedSse);
test("Daemon CLI persists a cancelled streaming turn on SIGTERM", verificationOptions, (t) => verifyDaemonSigterm(t));
test("Daemon CLI fences an unresponsive provider on SIGTERM", verificationOptions, (t) => verifyDaemonSigterm(t, "unresponsive"));
test("Daemon CLI exits on a failed shutdown checkpoint and a new owner recovers", verificationOptions, (t) => verifyDaemonSigterm(t, "failing-checkpoint"));

test("Architecture checks enforce headless core and session-relative tools", verificationOptions, verifyArchitectureGuardrails);
test("CLI help documents the command and model catalog path", verificationOptions, verifyCliHelp);
test("One-shot JSONL CLI preserves framing, exit codes, cancellation, and atomic rollback", verificationOptions, verifyJsonlExec);
test("Agent loop recovers from tool errors across iterations", verificationOptions, verifyToolCallAndErrorRecovery);
test("Agent loop stops at the iteration limit", verificationOptions, verifyMaxIterationsCap);
test("Session outcomes distinguish budget caps, failure, timeout, and late cancellation", verificationOptions, verifyRunOutcomes);
test("Steering delivers once between model calls and fences stale callers", verificationOptions, verifyActiveTurnSteering);
test("Steering reports pending inputs at budget exhaustion and shutdown", verificationOptions, verifySteeringDisposition);
test("Store recovery discards only undelivered steering from the interrupted turn", verificationOptions, verifySteeringRecovery);
test("Workspace effects survive late cancellation, failed result writes, and reopening", verificationOptions, verifyWorkspaceEffects);
test("Workspace write ownership protects aliases, nested roots, and re-entrant turns", verificationOptions, verifyWorkspaceWriteOwnership);
test("Workspace leases coordinate across processes and release on process death", verificationOptions, verifyWorkspaceLeaseAcrossProcesses);
test("Workspace leases close remaining handles after a close error", verificationOptions, verifyWorkspaceLeaseCleanup);
test("Scoped file restore previews conflicts, keeps user edits, and reports partial failure", verificationOptions, verifyScopedFileRestoreExperiment);
test("Project instructions retain nested precedence across compaction and reload", verificationOptions, verifyProjectInstructions);
test("Durable follow-ups survive restart and claim FIFO entries exactly once", verificationOptions, verifyDurableFollowUps);
for (const mode of ["completed", "cancelled", "failed"] as const) {
  test(`Only the active owner can change follow-ups and it drains after a ${mode} turn`, verificationOptions,
    () => verifyFollowUpOwnership(mode));
}
test("Shutdown fences late tools and retries a failed terminal write before closing SQLite", verificationOptions, verifyShutdownDeadlineFencesRun);
test("Shutdown discards an explicit compaction whose provider misses the deadline", verificationOptions, verifyShutdownDuringExplicitCompaction);
test("Reload and delete preserve a failed terminal checkpoint claim until shutdown", verificationOptions, verifyFailedTerminalClaimRetained);
test("Explicit compaction can recover an abandoned claim", verificationOptions, verifyCompactionRecoversAbandonedClaim);
test("Coding eval baseline grades three disposable workspaces and reports missing usage", verificationOptions, () => {
  const runner = fileURLToPath(new URL("./eval/index.ts", import.meta.url));
  const output = execFileSync(process.execPath, ["--import", "tsx", runner], {
    encoding: "utf8",
    timeout: 15_000,
  });
  const trials = output.trim().split("\n").map((line) => JSON.parse(line));
  assert.deepEqual(trials.map((trial) => trial.fixture), [
    "clamp-boundaries", "case-insensitive-users", "run-regression-test",
  ]);
  for (const trial of trials) {
    assert.equal(trial.mode, "smoke");
    assert.equal(trial.providerId, "omlx");
    assert.ok(trial.model);
    assert.equal(trial.status, "completed");
    assert.equal(trial.passed, true);
    assert.ok(trial.elapsedMs > 0);
  }
  assert.equal(trials[0].usage.promptTokens.tokens, null);
  assert.equal(trials[1].usage.promptTokens.tokens, 200);
  assert.equal(trials[1].usage.cacheReadTokens.tokens, null);
  assert.equal(trials[2].verification, true);
});
test("Provider comparison grades the same fixtures through both OpenAI protocols", verificationOptions, () => {
  const runner = fileURLToPath(new URL("./eval/index.ts", import.meta.url));
  const output = execFileSync(process.execPath, ["--import", "tsx", runner, "--compare"], {
    encoding: "utf8",
    timeout: 15_000,
  });
  const trials = output.trim().split("\n").map((line) => JSON.parse(line));
  assert.equal(trials.length, 6);
  for (let i = 0; i < trials.length; i += 2) {
    const [chat, responses] = trials.slice(i, i + 2);
    assert.equal(chat.providerId, "openai");
    assert.equal(responses.providerId, "openai-responses");
    assert.equal(chat.fixture, responses.fixture);
    assert.equal(chat.model, responses.model);
    assert.equal(chat.passed, true);
    assert.equal(responses.passed, true);
    assert.deepEqual(chat.usage, responses.usage);
  }
  assert.equal(trials[2].usage.cacheReadTokens.tokens, 40);
});
test("Provider comparison retains failed trials and rejects unrelated results with reused tool IDs", verificationOptions, async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "my-pie-eval-failures-"));
  try {
    const preloader = path.join(dir, "inject-failures.mjs");
    const runner = fileURLToPath(new URL("./eval/index.ts", import.meta.url));
    const usageLine = JSON.stringify({
      version: 1,
      type: "event",
      event: { type: "turn_end", usage: { ...ZERO_USAGE, promptTokens: 40, unreported: ["cacheReadTokens"] } },
    });
    await fs.writeFile(preloader, `
      import childProcess from "node:child_process";
      import { syncBuiltinESMExports } from "node:module";

      const realSpawn = childProcess.spawnSync;
      const usage = ${JSON.stringify(usageLine)};
      childProcess.spawnSync = function (command, args, options) {
        const { MY_PIE_EVAL_FIXTURE: fixture, PROVIDER: provider } = options?.env ?? {};
        const result = { status: 0, signal: null, stdout: usage + "\\n", stderr: "" };
        if (fixture === "clamp-boundaries") {
          return provider === "openai"
            ? { ...result, status: 1, stdout: "", stderr: "configuration unavailable" }
            : { ...result, status: null, signal: "SIGKILL", error: Object.assign(new Error("spawn timed out"), { code: "ETIMEDOUT" }) };
        }
        if (fixture === "case-insensitive-users") {
          result.stdout += provider === "openai"
            ? "{invalid\\n" + usage + "\\n"
            : '{"version":1,"type":"event","event":{"type":"turn_end"}}\\n';
          return result;
        }
        const run = realSpawn(command, args, options);
        if (fixture === "run-regression-test" && provider === "openai" && run.status === 0) {
          // Keep the repaired files and completed turn. In the transcript, an
          // unrelated successful Bash invocation shares the failed test's ID.
          run.stdout = run.stdout.trim().split("\\n").map((line) => {
            const record = JSON.parse(line);
            const event = record.event;
            if (event?.type === "tool_start" || event?.type === "tool_end") {
              event.id = "call_0";
              if (event.name === "write_file") {
                event.name = "bash";
                if (event.type === "tool_start") event.input = { command: "true" };
              } else if (event.type === "tool_end" && event.name === "bash") {
                event.isError = true;
              }
            }
            return JSON.stringify(record);
          }).join("\\n") + "\\n";
        }
        return run;
      };
      syncBuiltinESMExports();
    `);
    const command = spawnSync(process.execPath, ["--import", "tsx", "--import", preloader, runner, "--compare"], {
      encoding: "utf8",
      timeout: 15_000,
    });
    assert.ifError(command.error);
    assert.equal(command.status, 1, command.stderr);
    const trials = command.stdout.trim().split("\n").map((line) => JSON.parse(line));
    assert.equal(trials.length, 6);
    assert.deepEqual(trials.map((trial) => trial.passed), [false, false, false, false, false, true]);
    assert.equal(trials[4].status, "completed");
    assert.equal(trials[4].graderError, null);
    assert.equal(trials[4].verification, false);
    assert.equal(trials[5].verification, true);
    assert.deepEqual(trials.map((trial) => trial.providerId), [
      "openai", "openai-responses", "openai", "openai-responses", "openai", "openai-responses",
    ]);
    assert.deepEqual(trials.map((trial) => trial.usage.promptTokens.tokens), [null, 40, 80, 40, 300, 300]);
    assert.equal(trials[1].usage.cacheReadTokens.tokens, null);
    assert.equal(trials[1].usage.cacheReadTokens.totalIterations, 1);
    assert.equal(trials[3].usage.promptTokens.totalIterations, 2);
    assert.equal(trials[3].usage.promptTokens.reportedIterations, 1);
    assert.match(trials[0].trialError.message, /configuration unavailable/);
    assert.match(trials[1].trialError.message, /timed out/);
    assert.match(trials[2].trialError.message, /Malformed JSONL/);
    assert.match(trials[3].trialError.message, /no version 1 terminal result/);
    for (const trial of trials.slice(0, 4)) {
      assert.ok(trial.fixture);
      assert.equal(trial.model, "eval-fixture");
      assert.equal(trial.status, "failed");
      assert.ok(Number.isFinite(trial.elapsedMs) && trial.elapsedMs >= 0);
    }
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
});
test("Agent loop preserves history across provider switches", verificationOptions, verifyMidConversationProviderSwitch);
test("Anthropic requests set three prompt cache breakpoints", verificationOptions, verifyAnthropicPromptCaching);
test("OpenAI-compatible requests set provider-specific cache options", verificationOptions, verifyOpenAICompatibleAndOpenRouterCaching);
test("Anthropic streams text, tool arguments, and cache usage", verificationOptions, verifyAnthropicStream);
test("OpenAI-compatible streams reassemble tool calls and report final usage", verificationOptions, verifyOpenAICompatibleStream);
test("OpenAI Responses scopes opaque continuation to matching checkpoints and tool history", verificationOptions, verifyOpenAIResponsesContinuation);
test("Provider SDK timeouts stay identifiable after streaming starts", verificationOptions, verifyProviderSdkTimeouts);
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
test("OpenAI Responses aborts an active response stream", verificationOptions, (t) =>
  verifyProviderStreamAbort(t,
    () => createOpenAIResponsesProvider({ apiKey: fixtureKey, baseURL: "https://responses.fixture.invalid/v1" }),
    responsesFrame({ type: "response.output_text.delta", delta: "Reading " }),
  ),
);
test("Deferred tools preserve the prompt cache prefix", verificationOptions, verifyHybridDeferredToolsPreserveCache);
test("Tool policy authorizes resolved capabilities and blocks cancelled dispatch", verificationOptions, verifyResolvedToolPolicy);
test("Core tools read, write, edit, and search workspace files", verificationOptions, verifyCoreFileTools);
test("Chalk renderer formats and flushes streamed output", verificationOptions, verifyChalkRenderer);
test("Terminal streams Markdown and preserves raw piped output", verificationOptions, verifyTerminalMarkdown);
test("Agent loop rolls back an aborted multi-iteration turn", verificationOptions, verifyAbortAndAtomicRollback);
test("Context tracking, compaction, and restore preserve conversation state", verificationOptions, verifyContextTrackingAndCompaction);
test("Tool output references survive compaction, restart, and shutdown without rerunning Bash", verificationOptions, verifyToolOutputReferences);
test("Tool output retention is bounded in the SQLite and in-memory stores", verificationOptions, () => {
  verifyToolOutputRetention(new SqliteSessionStore(":memory:"));
  verifyToolOutputRetention(new InMemorySessionStore());
});
test("Tools use the session working directory and propagate aborts", verificationOptions, verifyToolContextAndSignalAbort);
test("SQLite preserves sessions and event replay across restarts", verificationOptions, verifyHybridSqliteStoreAndRestartSurvival);
test("SQLite satisfies the session store contract across connections", verificationOptions, () =>
  verifySessionStoreContract((dbPath, options) => ({
    store: new SqliteSessionStore(dbPath, options),
    peer: new SqliteSessionStore(dbPath, options),
  })),
);
test("In-memory storage satisfies the session store contract across callers", verificationOptions, () =>
  verifySessionStoreContract((_dbPath, options) => {
    const store = new InMemorySessionStore(options);
    return { store, peer: store };
  }),
);
test("SQLite rolls back the event when a checkpoint write fails", verificationOptions, verifySqliteCheckpointRollback);
test("Parallel sessions isolate turns and recover interrupted runs", verificationOptions, verifyParallelSessionsAndCrashRecovery);
test("Session ownership protects concurrent turns, rollback, and shutdown", verificationOptions, verifySessionHardeningRegressions);
test("Core tools enforce symlink containment and handle file boundaries", verificationOptions, verifyFiveToolCoreSurfaceAndSymlinkContainment);
test("Image tool results survive provider translation, compaction, and persistence", verificationOptions, verifyMultimodalReadFileProvidersCompactionAndPersistence);
test("Bash handles process-group cancellation, timeouts, and output spill", verificationOptions, verifyBashToolLifecycleAndAdversarialCases);
test("Bash filters environment and fails closed with required Seatbelt isolation", verificationOptions, verifyBashSandbox);
test("Model catalog validates configuration and provider availability", verificationOptions, verifyModelCatalogAndSeedConfig);
test("Catalog enforcement and store concurrency guards handle stale sessions", verificationOptions, verifyCatalogEnforcementAndConcurrencyGuards);
test("Interactive picker handles key input, signals, and terminal restoration", verificationOptions, verifyInteractivePickerAndRenderer);
test("Session events stay ordered during replay, deletion, and shutdown", verificationOptions, verifySessionEventOrderingDeleteAndShutdownBehavior);
