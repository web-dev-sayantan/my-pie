import { Console } from "node:console";
import { once } from "node:events";
import path from "node:path";
import { stderr, stdin as input, stdout as output } from "node:process";
import { config as loadEnv } from "dotenv";
import { DEFAULT_COMPACT_THRESHOLD, parseCompactArgs } from "./context.js";
import {
  getAllowedModels,
  getProviderAvailability,
  getProviderEntry,
  loadModelCatalog,
  resolveStartupSelection,
  type ModelCatalog,
} from "./model-catalog.js";
import { createProviderById } from "./providers/registry.js";
import { AgentSession, SessionManager } from "./session.js";
import { SqliteSessionStore, defaultSessionDbPath } from "./store.js";
import { startLocalDaemon, type LocalDaemon } from "./transport/daemon.js";
import type { ToolPolicy } from "./types.js";
import { createChalkRenderer } from "./ui/chalk-renderer.js";
import { runJsonlExec } from "./ui/jsonl.js";
import {
  pickModelForProvider,
  pickProviderAndModel,
} from "./ui/picker.js";
import type { Renderer } from "./ui/renderer.js";
import { TerminalController } from "./ui/terminal.js";

const args = process.argv.slice(process.argv[2] === "--" ? 3 : 2);
const execMode = args[0] === "exec";
const serveMode = args[0] === "serve";
if (execMode || serveMode) {
  // The CLI owns stdout in machine mode, including when SDK logging is enabled.
  globalThis.console = new Console(stderr, stderr);
  loadEnv({ quiet: true, debug: false });
} else {
  await import("dotenv/config");
}

const DEFAULT_TURN_TIMEOUT_MS = Number(process.env.TURN_TIMEOUT_MS) || 120_000;
const ENV_CONTEXT_WINDOW = Number(process.env.CONTEXT_WINDOW) || undefined;
const COMPACT_THRESHOLD =
  Number(process.env.COMPACT_THRESHOLD) || DEFAULT_COMPACT_THRESHOLD;
const sessionDefaults = {
  defaultTurnTimeoutMs: DEFAULT_TURN_TIMEOUT_MS,
  defaultCompactThreshold: COMPACT_THRESHOLD,
  defaultContextWindowOverride: ENV_CONTEXT_WINDOW,
  env: process.env,
};

interface CliOptions {
  resumeId?: string;
  continueLatest: boolean;
  cwd?: string;
  dbPath?: string;
  configPath?: string;
  prompt?: string;
  json?: boolean;
  ephemeral?: boolean;
  toolPolicy?: ToolPolicy;
  port?: number;
  help: boolean;
}

function parseCliArgs(argv: string[], mode: "interactive" | "exec" | "serve"): CliOptions {
  const exec = mode === "exec";
  const opts: CliOptions = { continueLatest: false, help: false };
  const setPrompt = (value: string) => {
    if (opts.prompt !== undefined) throw new Error("Pass the prompt as one argument or through stdin.");
    opts.prompt = value;
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === "--help" || arg === "-h") {
      opts.help = true;
    } else if (exec && arg === "--json") {
      opts.json = true;
    } else if (exec && arg === "--ephemeral") {
      opts.ephemeral = true;
    } else if (exec && arg === "--") {
      const rest = argv.slice(i + 1);
      if (rest.length > 1) throw new Error("Pass the prompt as one argument or through stdin.");
      if (rest[0] !== undefined) setPrompt(rest[0]);
      break;
    } else if (mode === "interactive" && (arg === "--continue" || arg === "-c")) {
      opts.continueLatest = true;
    } else if (mode === "interactive" && (arg === "--resume" || arg === "-r")) {
      const value = argv[++i];
      if (!value) throw new Error(`Missing session id after ${arg}`);
      opts.resumeId = value;
    } else if (mode === "interactive" && arg.startsWith("--resume=")) {
      const value = arg.slice("--resume=".length).trim();
      if (!value) throw new Error("Missing session id in --resume=<id>");
      opts.resumeId = value;
    } else if (arg === "--cwd") {
      const value = argv[++i];
      if (!value) throw new Error("Missing directory path after --cwd");
      opts.cwd = value;
    } else if (arg.startsWith("--cwd=")) {
      const value = arg.slice("--cwd=".length).trim();
      if (!value) throw new Error("Missing directory path in --cwd=<dir>");
      opts.cwd = value;
    } else if (arg === "--db") {
      const value = argv[++i];
      if (!value) throw new Error("Missing database path after --db");
      opts.dbPath = value;
    } else if (arg.startsWith("--db=")) {
      const value = arg.slice("--db=".length).trim();
      if (!value) throw new Error("Missing database path in --db=<path>");
      opts.dbPath = value;
    } else if (arg === "--config") {
      const value = argv[++i];
      if (!value) throw new Error("Missing config path after --config");
      opts.configPath = value;
    } else if (arg.startsWith("--config=")) {
      const value = arg.slice("--config=".length).trim();
      if (!value) throw new Error("Missing config path in --config=<path>");
      opts.configPath = value;
    } else if (mode === "serve" && (arg === "--port" || arg.startsWith("--port="))) {
      const value = arg === "--port" ? argv[++i] : arg.slice("--port=".length);
      const port = Number(value);
      if (!value || !/^\d+$/.test(value) || !Number.isSafeInteger(port) || port > 65_535) {
        throw new Error("--port requires an integer between 0 and 65535.");
      }
      opts.port = port;
    } else if (arg === "--sandbox" || arg.startsWith("--sandbox=")) {
      const mode = arg === "--sandbox" ? argv[++i] : arg.slice("--sandbox=".length);
      if (mode !== "read-only" && mode !== "workspace-write") {
        throw new Error("--sandbox requires read-only or workspace-write.");
      }
      opts.toolPolicy = { mode, shellSandbox: "required" };
    } else if (exec && !arg.startsWith("-")) {
      setPrompt(arg);
    } else {
      throw new Error(`Unknown CLI argument: ${arg}`);
    }
  }
  if (exec && !opts.help && !opts.json) throw new Error("Specify --json with exec.");
  if (opts.ephemeral && opts.dbPath) throw new Error("Use either --ephemeral or --db.");
  return opts;
}

function printUsage(stream: NodeJS.WriteStream = output): void {
  stream.write(
    [
      "Usage: my-pie [options]",
      "",
      "Options:",
      "  -r, --resume <id>   Resume a saved session by full ID or unique prefix",
      "  -c, --continue      Resume the most recently updated session",
      "  --cwd <dir>         Working directory for a new session (default: cwd)",
      "  --db <path>         SQLite session database path (default: ~/.my-pie/sessions.db)",
      "  --config <path>     Model catalog config path (default: bundled models.json)",
      "  --sandbox <mode>    Require macOS Bash sandbox (read-only or workspace-write)",
      "  -h, --help          Show this help message",
      "",
      "One-shot JSONL mode:",
      "  my-pie exec --json [--cwd <dir>] [--config <path>] [--sandbox <mode>] [--db <path> | --ephemeral] [--] [prompt]",
      "  Omit the prompt to read from piped stdin. The session is ephemeral unless --db is set.",
      "Local HTTP and SSE daemon:",
      "  my-pie serve [--port <port>] [--cwd <dir>] [--db <path>] [--config <path>] [--sandbox <mode>]",
      "",
    ].join("\n"),
  );
}

async function main() {
  if (serveMode) {
    try {
      const cli = parseCliArgs(args.slice(1), "serve");
      if (cli.help) printUsage();
      else process.exitCode = await runDaemonCli(cli);
    } catch (err) {
      // A fatal shutdown error may leave an unresponsive adapter holding the
      // event loop open. Give the diagnostic a bounded flush before exiting.
      const exit = () => process.exit(1);
      setTimeout(exit, 1_000);
      stderr.write(`${err instanceof Error ? err.message : String(err)}\n`, exit);
    }
    return;
  }
  if (execMode) {
    try {
      const cli = parseCliArgs(args.slice(1), "exec");
      if (cli.help) printUsage(stderr);
      else process.exitCode = await runJsonlExec(cli, { ...sessionDefaults, toolPolicy: cli.toolPolicy });
    } catch (err) {
      stderr.write(`${err instanceof Error ? err.message : String(err)}\n`);
      process.exitCode = 1;
    }
    return;
  }

  const renderer: Renderer = createChalkRenderer();

  let cli: CliOptions;
  try {
    cli = parseCliArgs(args, "interactive");
  } catch (err) {
    renderer.renderError(err instanceof Error ? err.message : String(err));
    printUsage();
    process.exit(1);
  }

  if (cli.help) {
    printUsage();
    return;
  }

  let catalog: ModelCatalog;
  try {
    catalog = loadModelCatalog({
      configPath: cli.configPath,
      env: process.env,
    });
  } catch (err) {
    renderer.renderError(err instanceof Error ? err.message : String(err));
    process.exit(1);
  }

  const dbPath = cli.dbPath ?? defaultSessionDbPath(process.env);
  const store = new SqliteSessionStore(dbPath);
  const manager = new SessionManager({
    store,
    ...sessionDefaults,
    modelCatalog: catalog,
    toolPolicy: cli.toolPolicy,
  });

  if (manager.recoveredInterruptedCount > 0) {
    renderer.renderInfo(
      `Recovered ${manager.recoveredInterruptedCount} interrupted session${manager.recoveredInterruptedCount === 1 ? "" : "s"} from previous exit.`,
    );
  }

  let activeSession: AgentSession;
  let resumed = false;

  try {
    if (cli.resumeId) {
      const found = manager.getSession(cli.resumeId);
      if (!found) {
        throw new Error(`Session "${cli.resumeId}" not found.`);
      }
      activeSession = found;
      resumed = true;
    } else if (cli.continueLatest) {
      const latest = manager.listSessions({ limit: 1 })[0];
      if (latest) {
        const found = manager.getSession(latest.id);
        if (!found) {
          throw new Error(`Failed to load latest session "${latest.id}".`);
        }
        activeSession = found;
        resumed = true;
      } else {
        activeSession = createInitialSession(manager, catalog, cli.cwd);
      }
    } else {
      activeSession = createInitialSession(manager, catalog, cli.cwd);
    }
  } catch (err) {
    await manager.close();
    renderer.renderError(err instanceof Error ? err.message : String(err));
    process.exit(1);
  }

  const terminal = new TerminalController(input, output, {
    onInterrupt: () => activeSession.cancel(),
  });
  let unsubscribe: (() => void) | undefined;

  const detachSession = () => {
    unsubscribe?.();
    unsubscribe = undefined;
  };

  const attachSession = (
    session: AgentSession,
    options: { showRecap?: boolean } = {},
  ) => {
    detachSession();
    activeSession = session;
    unsubscribe = activeSession.subscribe((event) => {
      switch (event.type) {
        case "iteration_start":
        case "text_delta":
        case "tool_start":
        case "tool_end":
        case "compaction":
        case "turn_end":
          renderer.renderEvent(event);
          break;
        default:
          break;
      }
    });

    const record = activeSession.getRecord();
    renderer.renderBanner({
      sessionId: record.id,
      title: record.title,
      cwd: record.cwd,
      providerId: record.providerId,
      model: record.model,
      promptCaching: record.promptCaching,
      exposedToolCount: activeSession.exposedToolCount,
      contextWindow: activeSession.contextLimit,
    });

    if (options.showRecap) {
      renderResumeRecap(renderer, activeSession);
    }
    if (activeSession.providerUnavailableReason) {
      renderer.renderInfo(
        `Saved provider "${record.providerId}" is currently unavailable (${activeSession.providerUnavailableReason}). Run /use to switch before sending a message.`,
      );
    } else if (!activeSession.isCurrentModelAllowed()) {
      renderer.renderInfo(
        `Saved model "${record.providerId}:${record.model}" is not enabled in models.json. Run /use or /model to switch before sending a message.`,
      );
    }
  };

  attachSession(activeSession, { showRecap: resumed });

  const shutdownController = new AbortController();
  let shutdownSignal: NodeJS.Signals | null = null;
  const onSigTerm = () => {
    shutdownSignal = "SIGTERM";
    shutdownController.abort();
    activeSession.cancel();
    terminal.close();
  };
  process.once("SIGTERM", onSigTerm);

  try {
    while (!shutdownController.signal.aborted) {
      const promptRecord = activeSession.getRecord();
      const rawInput = await terminal.readLine(
        renderer.promptLabel({
          providerId: promptRecord.providerId,
          model: promptRecord.model,
        }),
      );
      if (rawInput === null) {
        // readline closed (Ctrl+C at idle prompt or Ctrl+D)
        break;
      }
      const userInput = rawInput.trim();
      if (!userInput) continue;

      if (["/exit", "/close", "/quit", "/q"].includes(userInput)) {
        break;
      }

      if (userInput === "/sessions") {
        renderer.renderSessions(
          manager.listSessions({ limit: 20 }),
          activeSession.id,
        );
        continue;
      }

      if (userInput === "/instructions") {
        const { root, sources } = activeSession.getProjectInstructions();
        if (sources.length === 0) renderer.renderInfo(`No AGENTS.md instructions under ${root}.`);
        else {
          renderer.renderInfo(`Project instructions under ${root}, in precedence order:`);
          for (const source of sources) {
            const note = source.skipped ?? (source.truncated ? "truncated" : undefined);
            renderer.renderInfo(`  ${source.path}${note ? ` (${note})` : ""}`);
          }
        }
        continue;
      }

      if (userInput === "/new" || userInput.startsWith("/new ")) {
        const cwdArg = userInput.slice("/new".length).trim();
        const current = activeSession.getRecord();
        const nextCwd = cwdArg
          ? path.resolve(current.cwd, cwdArg)
          : current.cwd;
        try {
          const next = activeSession.isCurrentModelAllowed()
            ? manager.createSession({
                providerId: current.providerId,
                model: current.model,
                cwd: nextCwd,
                promptCaching: current.promptCaching,
                contextWindowOverride: current.contextWindowOverride,
              })
            : createInitialSession(manager, catalog, nextCwd);
          attachSession(next);
        } catch (err) {
          renderer.renderError(
            err instanceof Error ? err.message : String(err),
          );
        }
        continue;
      }

      if (userInput === "/resume" || userInput.startsWith("/resume ")) {
        const arg = userInput.slice("/resume".length).trim();
        if (!arg) {
          renderer.renderInfo("Usage: /resume <session_id_or_prefix>");
          continue;
        }
        try {
          const found = manager.getSession(arg, { reload: true });
          if (!found) {
            renderer.renderError(`Session "${arg}" not found.`);
            continue;
          }
          attachSession(found, { showRecap: true });
        } catch (err) {
          renderer.renderError(
            err instanceof Error ? err.message : String(err),
          );
        }
        continue;
      }

      if (userInput.startsWith("/title ")) {
        const nextTitle = userInput.slice("/title ".length).trim();
        try {
          const updated = activeSession.setTitle(nextTitle);
          renderer.renderInfo(`Renamed session → "${updated.title}"`);
        } catch (err) {
          renderer.renderError(
            err instanceof Error ? err.message : String(err),
          );
        }
        continue;
      }

      if (userInput === "/clear") {
        try {
          activeSession.clear();
          renderer.renderInfo("Conversation cleared.");
        } catch (err) {
          renderer.renderError(
            err instanceof Error ? err.message : String(err),
          );
        }
        continue;
      }

      if (userInput === "/restore") {
        try {
          const { restored: didRestore, messageCount } =
            activeSession.restoreLastCompaction();
          if (!didRestore) {
            renderer.renderInfo("No compaction snapshot available to restore.");
          } else {
            renderer.renderInfo(
              `Restored pre-compaction history (${messageCount} messages).`,
            );
          }
        } catch (err) {
          renderer.renderError(
            err instanceof Error ? err.message : String(err),
          );
        }
        continue;
      }

      if (userInput === "/context" || userInput.startsWith("/context ")) {
        const arg = userInput.slice("/context".length).trim();
        try {
          if (arg) {
            const parsed = Number(arg);
            if (!Number.isFinite(parsed) || parsed < 1024) {
              renderer.renderError("Usage: /context [window_tokens >= 1024]");
              continue;
            }
            activeSession.setContextWindow(parsed);
          }
          renderer.renderContext(
            activeSession.getContextBreakdown(),
            activeSession.compactionThreshold,
          );
        } catch (err) {
          renderer.renderError(
            err instanceof Error ? err.message : String(err),
          );
        }
        continue;
      }

      if (userInput === "/compact" || userInput.startsWith("/compact ")) {
        const parsed = parseCompactArgs(userInput.slice("/compact".length));
        if (!parsed.ok) {
          renderer.renderError(parsed.error);
          continue;
        }
        const { forceSummarize, focus } = parsed;

        try {
          const result = await activeSession.compact({
            forceSummarize,
            focus,
            keepRecentToolMessages: 0,
          });
          if (!result.changed) {
            renderer.renderInfo(
              result.skippedSummaryReason ??
                "Nothing to compact yet (no large tool outputs or multi-turn history to condense).",
            );
          } else if (result.skippedSummaryReason) {
            renderer.renderInfo(result.skippedSummaryReason);
          } else {
            renderer.renderTurnSeparator();
          }
        } catch (err) {
          renderer.renderError(
            `Compaction failed: ${err instanceof Error ? err.message : String(err)}`,
          );
        }
        continue;
      }

      if (userInput.startsWith("/cache")) {
        const arg = userInput.split(/\s+/)[1]?.toLowerCase();
        const current = activeSession.getRecord().promptCaching;
        const next = arg === "on" ? true : arg === "off" ? false : !current;
        try {
          activeSession.setPromptCaching(next);
          renderer.renderInfo(`Prompt caching: ${next ? "on" : "off"}`);
        } catch (err) {
          renderer.renderError(
            err instanceof Error ? err.message : String(err),
          );
        }
        continue;
      }

      if (userInput === "/models" || userInput.startsWith("/models ")) {
        const rawArgs = userInput.slice("/models".length).trim();
        const parts = rawArgs ? rawArgs.split(/\s+/) : [];
        let showAll = false;
        const filterTokens: string[] = [];
        for (const part of parts) {
          if (part === "--all" || part === "-a") {
            showAll = true;
          } else {
            filterTokens.push(part);
          }
        }
        const filter = filterTokens.join(" ") || undefined;

        const record = activeSession.getRecord();
        const allowedModels = getAllowedModels(catalog, record.providerId);
        const allowedIds = new Set(allowedModels.map((m) => m.id));
        try {
          const models = await activeSession.listModels({
            signal: AbortSignal.timeout(10_000),
          });
          if (!models) {
            renderer.renderInfo(
              `Provider "${record.providerId}" does not support live /models discovery.`,
            );
            if (allowedModels.length > 0) {
              renderer.renderModels(
                record.providerId,
                allowedModels.map((m) => m.id),
                record.model,
                {
                  allowedModelIds: allowedIds,
                  source: "configured",
                  filter,
                  showAll,
                },
              );
            }
            continue;
          }
          renderer.renderModels(record.providerId, models, record.model, {
            allowedModelIds: allowedIds,
            source: "live",
            filter,
            showAll,
          });
        } catch (err) {
          renderer.renderError(
            `Failed to list live models: ${err instanceof Error ? err.message : String(err)}`,
          );
          if (allowedModels.length > 0) {
            renderer.renderModels(
              record.providerId,
              allowedModels.map((m) => m.id),
              record.model,
              {
                allowedModelIds: allowedIds,
                source: "configured",
                filter,
                showAll,
              },
            );
          }
        }
        continue;
      }

      if (userInput === "/model") {
        const record = activeSession.getRecord();
        const allowedModels = getAllowedModels(catalog, record.providerId);
        if (allowedModels.length === 0) {
          renderer.renderError(
            `Provider "${record.providerId}" has no enabled models in models.json. Use /use to select an enabled provider.`,
          );
          continue;
        }
        if (!terminal.isInteractive) {
          renderer.renderInfo(
            `Usage: /model <name> (allowed for ${record.providerId}: ${allowedModels.map((m) => m.id).join(", ")})`,
          );
          continue;
        }
        const picked = await terminal.withExclusiveInput(() =>
          pickModelForProvider({
            catalog,
            providerId: record.providerId,
            activeModel: record.model,
            input,
            output,
            signal: shutdownController.signal,
          }),
        );
        if (
          shutdownController.signal.aborted ||
          (picked.status === "aborted" && picked.reason === "sigterm")
        ) {
          break;
        }
        if (picked.status === "confirmed") {
          try {
            const updated = activeSession.setModel(picked.value);
            renderer.renderInfo(
              `Switched model → ${updated.providerId}:${updated.model}`,
            );
          } catch (err) {
            renderer.renderError(
              err instanceof Error ? err.message : String(err),
            );
          }
        }
        continue;
      }

      if (userInput.startsWith("/model ")) {
        const nextModel = userInput.slice("/model ".length).trim();
        if (!nextModel) {
          renderer.renderInfo("Usage: /model [name]");
          continue;
        }
        try {
          const updated = activeSession.setModel(nextModel);
          renderer.renderInfo(
            `Switched model → ${updated.providerId}:${updated.model}`,
          );
        } catch (err) {
          renderer.renderError(
            err instanceof Error ? err.message : String(err),
          );
        }
        continue;
      }

      if (userInput === "/use") {
        const record = activeSession.getRecord();
        if (!terminal.isInteractive) {
          const summary = getProviderAvailability(catalog, process.env)
            .map((p) => {
              const models = p.models.map((m) => m.id).join(", ");
              const status = p.available ? "" : ` (${p.unavailableReason})`;
              return `${p.id}${status}: ${models}`;
            })
            .join(" | ");
          renderer.renderInfo(`Usage: /use <provider> [model] — ${summary}`);
          continue;
        }
        const choice = await terminal.withExclusiveInput(() =>
          pickProviderAndModel({
            catalog,
            env: process.env,
            activeProviderId: record.providerId,
            activeModel: record.model,
            historyMessageCount: record.messageCount,
            input,
            output,
            signal: shutdownController.signal,
          }),
        );
        if (
          shutdownController.signal.aborted ||
          (choice.status === "aborted" && choice.reason === "sigterm")
        ) {
          break;
        }
        if (choice.status === "confirmed") {
          try {
            const next = createProviderById(choice.value.providerId, process.env);
            const updated = activeSession.setProvider(
              next.provider,
              choice.value.model,
            );
            renderer.renderInfo(
              `Switched → ${updated.providerId}:${updated.model} (kept ${updated.messageCount} history messages)`,
            );
          } catch (err) {
            renderer.renderError(
              err instanceof Error ? err.message : String(err),
            );
          }
        }
        continue;
      }

      if (userInput.startsWith("/use ")) {
        const [, nextProviderId, nextModel] = userInput.split(/\s+/);
        if (!nextProviderId) {
          const allowed = getProviderAvailability(catalog, process.env)
            .map((p) => p.id)
            .join("|");
          renderer.renderInfo(`Usage: /use <${allowed}> [model]`);
          continue;
        }
        try {
          const providerEntry = getProviderEntry(catalog, nextProviderId);
          if (!providerEntry) {
            const allowed = getProviderAvailability(catalog, process.env)
              .map((p) => p.id)
              .join(", ");
            throw new Error(
              `Provider "${nextProviderId}" is not enabled in models.json. Allowed providers: ${allowed}`,
            );
          }
          const resolvedModel =
            nextModel ??
            (catalog.default?.provider === providerEntry.id
              ? catalog.default.model
              : providerEntry.models[0]!.id);
          const next = createProviderById(providerEntry.id, process.env);
          const updated = activeSession.setProvider(next.provider, resolvedModel);
          renderer.renderInfo(
            `Switched → ${updated.providerId}:${updated.model} (kept ${updated.messageCount} history messages)`,
          );
        } catch (err) {
          renderer.renderError(
            err instanceof Error ? err.message : String(err),
          );
        }
        continue;
      }

      try {
        const outcome = await activeSession.sendMessage(userInput);
        if (outcome.status === "incomplete") {
          const limit = outcome.cause === "max_tokens" ? "model output limit" : "iteration limit";
          renderer.renderInfo(`Reached the ${limit}. Partial progress was saved.`);
        } else if (!outcome.ok) {
          if (outcome.status === "cancelled") {
            renderer.renderInfo("Turn cancelled (history rolled back).");
          } else if (outcome.timedOut) {
            renderer.renderError(
              `Model turn timed out after ${Math.round(DEFAULT_TURN_TIMEOUT_MS / 1000)}s (history rolled back).`,
            );
          } else {
            renderer.renderError(`${outcome.error} (history rolled back)`);
          }
        }
      } catch (err) {
        renderer.renderError(err instanceof Error ? err.message : String(err));
      }

      renderer.renderTurnSeparator();
    }
  } finally {
    process.off("SIGTERM", onSigTerm);
    detachSession();
    terminal.close();
    await manager.close();
  }

  if (shutdownSignal) {
    process.kill(process.pid, shutdownSignal);
  }
}

async function runDaemonCli(cli: CliOptions): Promise<number> {
  const catalog = loadModelCatalog({ configPath: cli.configPath, env: process.env });
  const shutdown = new AbortController();
  let exitCode = 0;
  const stop = (code: number) => {
    if (shutdown.signal.aborted) return;
    exitCode = code;
    shutdown.abort();
  };
  const onInt = () => stop(130);
  const onTerm = () => stop(143);
  process.on("SIGINT", onInt);
  process.on("SIGTERM", onTerm);

  let daemon: LocalDaemon | undefined;
  try {
    daemon = await startLocalDaemon({
      dbPath: cli.dbPath ?? defaultSessionDbPath(process.env),
      port: cli.port,
      signal: shutdown.signal,
      createManager: (dbPath) => {
        const store = new SqliteSessionStore(dbPath);
        try {
          return new SessionManager({
            store,
            ...sessionDefaults,
            modelCatalog: catalog,
            toolPolicy: cli.toolPolicy,
          });
        } catch (err) {
          store.close();
          throw err;
        }
      },
      createSession: (manager, cwd) => createInitialSession(manager, catalog, cwd ?? cli.cwd),
    });
    if (!shutdown.signal.aborted) {
      output.write(`${JSON.stringify({ url: daemon.url })}\n`);
      await once(shutdown.signal, "abort");
    }
  } catch (err) {
    if (!shutdown.signal.aborted) throw err;
  } finally {
    try {
      await daemon?.close();
    } finally {
      process.off("SIGINT", onInt);
      process.off("SIGTERM", onTerm);
    }
  }
  if (daemon?.didForceClose) process.exit(exitCode);
  return exitCode;
}

function createInitialSession(
  manager: SessionManager,
  catalog: ModelCatalog,
  cwd?: string,
): AgentSession {
  const resolved = resolveStartupSelection(catalog, process.env);

  return manager.createSession({
    provider: resolved.provider,
    model: resolved.model,
    cwd: cwd ?? process.cwd(),
    promptCaching: true,
  });
}

function renderResumeRecap(renderer: Renderer, session: AgentSession): void {
  const record = session.getRecord();
  const messages = session.getMessages();
  renderer.renderInfo(
    `Resumed ${record.id} ("${record.title}") — ${messages.length} messages, last seq #${record.lastSeq}.`,
  );

  // Show the last couple of user/assistant exchanges as a quick reminder
  const recent = messages
    .filter((m) => m.role === "user" || (m.role === "assistant" && m.text.trim()))
    .slice(-4);
  for (const msg of recent) {
    if (msg.role === "tool_results") continue;
    const label = msg.role === "user" ? "you" : "assistant";
    const text = msg.role === "user" ? msg.content : msg.text;
    const singleLine = text.replace(/\s+/g, " ").trim();
    const preview =
      singleLine.length > 100 ? `${singleLine.slice(0, 97)}...` : singleLine;
    renderer.renderInfo(`  [${label}] ${preview}`);
  }
}

main();
