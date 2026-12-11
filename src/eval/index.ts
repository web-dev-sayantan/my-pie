import { spawnSync } from "node:child_process";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { randomUUID } from "node:crypto";
import { z } from "zod";
import { getProviderEntry, loadModelCatalog } from "../model-catalog.js";
import { TOKEN_USAGE_FIELDS, type TokenUsage } from "../types.js";
import { fixtures } from "./fixtures.js";

const root = fileURLToPath(new URL("../../", import.meta.url));
const cli = fileURLToPath(new URL("../index.ts", import.meta.url));
const mock = fileURLToPath(new URL("./mock-provider.ts", import.meta.url));
const runTimeoutMs = 180_000;
const gradeTimeoutMs = 15_000;

function command(executable: string, args: string[], timeout: number, env = process.env) {
  return spawnSync(executable, args, {
    cwd: root,
    env,
    encoding: "utf8",
    timeout,
    maxBuffer: 8 * 1024 * 1024,
    stdio: ["ignore", "pipe", "pipe"],
    killSignal: "SIGKILL",
  });
}

function docker(image: string, options: string[], args: string[], timeout: number) {
  const name = `my-pie-eval-${randomUUID()}`;
  const uid = process.getuid?.();
  const gid = process.getgid?.();
  try {
    return command("docker", [
      "run", "--rm", "--name", name, "--read-only", "--cap-drop=ALL",
      "--security-opt=no-new-privileges", "--pids-limit=128", "--memory=512m",
      "--tmpfs", "/tmp:rw,nosuid,nodev,size=128m", "--env", "HOME=/tmp",
      ...(uid === undefined || gid === undefined ? [] : ["--user", `${uid}:${gid}`]),
      ...options, image, ...args,
    ], timeout);
  } finally {
    // A killed docker client can leave its container running.
    spawnSync("docker", ["rm", "--force", name], { stdio: "ignore", timeout: 5_000 });
  }
}

function collectUsage(entries: (TokenUsage | undefined)[]) {
  return Object.fromEntries(TOKEN_USAGE_FIELDS.map((field) => {
    const present = entries.filter((entry): entry is TokenUsage =>
      entry !== undefined && !entry.unreported?.includes(field),
    );
    return [field, {
      tokens: present.length ? present.reduce((sum, entry) => sum + entry[field], 0) : null,
      reportedIterations: present.length,
      totalIterations: entries.length,
    }];
  }));
}

const usageSchema = z.object({
  inputTokens: z.number().nonnegative(),
  promptTokens: z.number().nonnegative(),
  outputTokens: z.number().nonnegative(),
  cacheReadTokens: z.number().nonnegative(),
  cacheWriteTokens: z.number().nonnegative(),
  unreported: z.array(z.enum(TOKEN_USAGE_FIELDS)).optional(),
});

// Read only the fields the grader uses from the CLI protocol.
const recordSchema = z.discriminatedUnion("type", [
  z.object({
    version: z.literal(1),
    type: z.literal("event"),
    event: z.object({
      type: z.string(),
      name: z.string().optional(),
      id: z.string().optional(),
      input: z.unknown().optional(),
      isError: z.boolean().optional(),
      usage: usageSchema.optional(),
    }),
  }),
  z.object({
    version: z.literal(1),
    type: z.literal("result"),
    providerId: z.string().min(1),
    model: z.string().min(1),
    outcome: z.object({
      status: z.enum(["completed", "incomplete", "cancelled", "failed"]),
    }),
  }),
]);

type TrialRecord = z.infer<typeof recordSchema>;
type TrialEvent = Extract<TrialRecord, { type: "event" }>["event"];
type TrialResultRecord = Extract<TrialRecord, { type: "result" }>;

function ranVerification(events: TrialEvent[], command: string): boolean {
  // The loop executes tools serially. Providers can reuse an ID for a later call.
  let start: TrialEvent | undefined;
  for (const event of events) {
    if (event.type === "tool_start") {
      start = event;
    } else if (event.type === "tool_end") {
      const input = start?.input;
      if (start?.name === "bash" && event.name === start.name && start.id && event.id === start.id &&
          event.isError === false && input && typeof input === "object" && "command" in input && input.command === command) {
        return true;
      }
      start = undefined;
    }
  }
  return false;
}

function readOutput(stdout: string) {
  const events: TrialEvent[] = [];
  let result: TrialResultRecord | undefined;
  let protocolError: string | undefined;
  for (const [index, line] of stdout.trim().split("\n").entries()) {
    if (!line.trim()) continue;
    let value: unknown;
    try {
      value = JSON.parse(line);
    } catch {
      protocolError ??= `Malformed JSONL on stdout line ${index + 1}.`;
      continue;
    }
    const parsed = recordSchema.safeParse(value);
    if (!parsed.success) {
      protocolError ??= `Invalid version 1 record on stdout line ${index + 1}.`;
      continue;
    }
    if (result) protocolError ??= "Output continued after the terminal result.";
    if (parsed.data.type === "result") {
      result ??= parsed.data;
    } else {
      events.push(parsed.data.event);
    }
  }
  return { events, result, protocolError };
}

function processError(result: ReturnType<typeof command>, label: string, timeout: number) {
  if (result.error) {
    if ("code" in result.error && result.error.code === "ETIMEDOUT") {
      return `${label} timed out after ${timeout} ms.`;
    }
    return result.error.message;
  }
  if (result.signal) return `${label} terminated by ${result.signal}.`;
}

type EvalProvider = "omlx" | "openai" | "openai-responses";
type TrialStage = "setup" | "run" | "protocol" | "grade";

function runTrial(fixture: (typeof fixtures)[number], providerId: EvalProvider, image?: string) {
  const compare = providerId !== "omlx";
  let model = image ? process.env.MODEL?.trim() || null : compare ? "eval-fixture" : null;
  let temp: string | undefined;
  let started = performance.now();
  let elapsedMs: number | undefined;
  let exitCode: number | null = null;
  let events: TrialEvent[] = [];
  let stage: TrialStage = "setup";
  const usage = () => collectUsage(events
    .filter((event) => event.type === "turn_end")
    .map((event) => event.usage));
  const failed = (stage: TrialStage, message: string) => ({
    fixture: fixture.id,
    providerId,
    model,
    status: "failed",
    exitCode,
    passed: false,
    elapsedMs: elapsedMs ?? Math.round(performance.now() - started),
    verification: null,
    graderError: null,
    trialError: { stage, message },
    usage: usage(),
  });

  try {
    if (!image && !compare) {
      const catalog = loadModelCatalog({ env: {} });
      model = catalog.default?.provider === providerId
        ? catalog.default.model
        : getProviderEntry(catalog, providerId)?.models[0]?.id ?? null;
    }
    temp = mkdtempSync(path.join(tmpdir(), "my-pie-eval-"));
    const workspace = path.join(temp, "workspace");
    const grader = path.join(temp, "grade.mjs");
    const config = path.join(temp, "models.json");
    mkdirSync(workspace);
    for (const [name, content] of Object.entries(fixture.files)) {
      writeFileSync(path.join(workspace, name), content);
    }
    writeFileSync(grader, `
      import assert from "node:assert/strict";
      import { join } from "node:path";
      import { pathToFileURL } from "node:url";
      const load = (file) => import(pathToFileURL(join(process.argv[2], file)).href);
      ${fixture.assertions}
    `);
    if (compare) {
      writeFileSync(config, JSON.stringify({
        default: { provider: providerId, model },
        providers: { [providerId]: { models: [model] } },
      }));
    }
    stage = "run";
    started = performance.now();
    const run = image
      ? docker(image, [
          "--mount", `type=bind,src=${workspace},dst=/workspace`,
          "--env", `PROVIDER=${providerId}`, "--env", "MODEL",
          ...(compare ? [
            "--mount", `type=bind,src=${config},dst=/eval-models.json,readonly`,
            "--env", "OPENAI_BASE_URL", "--env", "OPENAI_API_KEY=eval-placeholder",
          ] : ["--env", "OMLX_BASE_URL"]),
        ], ["node", "--import", "tsx", "src/index.ts", "exec", "--json", "--ephemeral",
          "--cwd", "/workspace", ...(compare ? ["--config", "/eval-models.json"] : []), "--", fixture.prompt], runTimeoutMs)
      : command(process.execPath, [
          "--import", "tsx", "--import", mock, cli, "exec", "--json", "--ephemeral",
          "--cwd", workspace, ...(compare ? ["--config", config] : []), "--", fixture.prompt,
        ], runTimeoutMs, {
          PATH: process.env.PATH,
          DOTENV_CONFIG_PATH: path.join(temp, "unused.env"),
          PROVIDER: providerId,
          OMLX_BASE_URL: "https://eval.fixture.invalid",
          OPENAI_BASE_URL: "https://eval.fixture.invalid/v1",
          OPENAI_API_KEY: "eval-placeholder",
          MY_PIE_EVAL_FIXTURE: fixture.id,
        });
    elapsedMs = Math.round(performance.now() - started);
    exitCode = run.status;
    stage = "protocol";
    const output = readOutput(run.stdout ?? "");
    events = output.events;
    const result = output.result;
    model = result?.model ?? model;
    const error = processError(run, "One-shot CLI", runTimeoutMs);
    if (error) return failed("run", error);
    if (output.protocolError) return failed("protocol", output.protocolError);
    if (!result) {
      const diagnostics = run.stderr?.trim();
      if (exitCode !== 0) {
        return failed("run", diagnostics || `One-shot CLI exited with status ${exitCode} before emitting a terminal result.`);
      }
      return failed("protocol", "One-shot CLI produced no version 1 terminal result.");
    }
    stage = "grade";
    const graderResult = image
      ? docker(image, [
          "--network=none",
          "--mount", `type=bind,src=${workspace},dst=/workspace,readonly`,
          "--mount", `type=bind,src=${grader},dst=/grade.mjs,readonly`,
        ], ["node", "/grade.mjs", "/workspace"], gradeTimeoutMs)
      : command(process.execPath, [grader, workspace], gradeTimeoutMs);
    const expectedCommand = fixture.verificationCommand;
    const passedVerification = !expectedCommand || ranVerification(events, expectedCommand);
    const gradeError = processError(graderResult, "Grader", gradeTimeoutMs);
    const graderError = gradeError ?? (graderResult.status === 0
      ? null
      : graderResult.stderr?.trim() || `Grader exited with status ${graderResult.status}.`);
    return {
      fixture: fixture.id,
      providerId: result.providerId,
      model: result.model,
      status: result.outcome.status,
      exitCode,
      passed: result.outcome.status === "completed" && exitCode === 0 &&
        graderError === null && passedVerification,
      elapsedMs,
      verification: expectedCommand ? passedVerification : null,
      graderError,
      usage: usage(),
    };
  } catch (error) {
    return failed(stage, error instanceof Error ? error.message : String(error));
  } finally {
    if (temp) rmSync(temp, { recursive: true, force: true });
  }
}

function main(args: string[]) {
  const compare = args[0] === "--compare";
  const live = compare ? args.slice(1) : args;
  const image = live[0] === "--live" ? live[1] : undefined;
  if (!(live.length === 0 || (live.length === 2 && image && /^[a-z0-9][a-z0-9.:/_@-]*$/i.test(image)))) {
    throw new Error("Usage: pnpm eval [--compare] [--live <my-pie-docker-image>]");
  }
  if (image) {
    if (compare) {
      if (!process.env.OPENAI_BASE_URL || !process.env.MODEL) {
        throw new Error("Set OPENAI_BASE_URL to a credential-free relay and MODEL to the shared comparison model.");
      }
    } else if (!process.env.OMLX_BASE_URL) {
      throw new Error("Set OMLX_BASE_URL to a provider URL reachable from the container.");
    }
    const daemon = command("docker", ["info", "--format", "{{.ServerVersion}}"], 5_000);
    const error = processError(daemon, "Docker", 5_000);
    if (error || daemon.status !== 0) throw new Error(`Docker is unavailable. ${error ?? daemon.stderr?.trim()}`);
  }
  const providers: EvalProvider[] = compare ? ["openai", "openai-responses"] : ["omlx"];
  for (const fixture of fixtures) {
    for (const provider of providers) {
      const result = runTrial(fixture, provider, image);
      process.stdout.write(JSON.stringify({ mode: image ? "live" : "smoke", ...result }) + "\n");
      if (!result.passed) process.exitCode = 1;
    }
  }
}

try {
  main(process.argv.slice(2));
} catch (error) {
  process.stderr.write((error instanceof Error ? error.message : String(error)) + "\n");
  process.exitCode = 1;
}
