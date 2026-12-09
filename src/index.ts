import "dotenv/config";
import path from "node:path";
import { stdin as input, stdout as output } from "node:process";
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
import { createChalkRenderer } from "./ui/chalk-renderer.js";
import {
  pickModelForProvider,
  pickProviderAndModel,
} from "./ui/picker.js";
import type { Renderer } from "./ui/renderer.js";
import { TerminalController } from "./ui/terminal.js";

const DEFAULT_TURN_TIMEOUT_MS = Number(process.env.TURN_TIMEOUT_MS) || 120_000;
const ENV_CONTEXT_WINDOW = Number(process.env.CONTEXT_WINDOW) || undefined;
const COMPACT_THRESHOLD =
  Number(process.env.COMPACT_THRESHOLD) || DEFAULT_COMPACT_THRESHOLD;

interface CliOptions {
  resumeId?: string;
  continueLatest: boolean;
  cwd?: string;
  dbPath?: string;
  configPath?: string;
  help: boolean;
}

function parseCliArgs(argv: string[]): CliOptions {
  const opts: CliOptions = { continueLatest: false, help: false };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === "--" && i === 0) {
      continue;
    }
    if (arg === "--help" || arg === "-h") {
      opts.help = true;
    } else if (arg === "--continue" || arg === "-c") {
      opts.continueLatest = true;
    } else if (arg === "--resume" || arg === "-r") {
      const value = argv[++i];
      if (!value) throw new Error(`Missing session id after ${arg}`);
      opts.resumeId = value;
    } else if (arg.startsWith("--resume=")) {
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
    } else {
      throw new Error(`Unknown CLI argument: ${arg}`);
    }
  }
  return opts;
}

function printUsage(): void {
  output.write(
    [
      "Usage: my-pie [options]",
      "",
      "Options:",
      "  -r, --resume <id>   Resume a saved session by full ID or unique prefix",
      "  -c, --continue      Resume the most recently updated session",
      "  --cwd <dir>         Working directory for a new session (default: cwd)",
      "  --db <path>         SQLite session database path (default: ~/.my-pie/sessions.db)",
      "  --config <path>     Model catalog config path (default: bundled models.json)",
      "  -h, --help          Show this help message",
      "",
    ].join("\n"),
  );
}

async function main() {
  const renderer: Renderer = createChalkRenderer();

  let cli: CliOptions;
  try {
    cli = parseCliArgs(process.argv.slice(2));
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
    defaultTurnTimeoutMs: DEFAULT_TURN_TIMEOUT_MS,
    defaultCompactThreshold: COMPACT_THRESHOLD,
    defaultContextWindowOverride: ENV_CONTEXT_WINDOW,
    modelCatalog: catalog,
    env: process.env,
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
        case "max_iterations":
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
        if (!outcome.ok) {
          if (outcome.aborted) {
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
