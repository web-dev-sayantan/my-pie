import { statSync } from "node:fs";
import path from "node:path";
import { stderr, stdin, stdout } from "node:process";
import { addAbortSignal } from "node:stream";
import { text } from "node:stream/consumers";
import { loadModelCatalog, resolveStartupSelection } from "../model-catalog.js";
import { SessionManager, type AgentSession, type SessionManagerOptions, type TurnOutcome } from "../session.js";
import { InMemorySessionStore, SqliteSessionStore, type SessionEvent } from "../store.js";

export type JsonlRecord =
  | { version: 1; type: "event"; event: SessionEvent }
  | {
      version: 1;
      type: "result";
      sessionId: string;
      providerId: string;
      model: string;
      outcome: TurnOutcome;
    };

interface ExecOptions {
  prompt?: string;
  cwd?: string;
  dbPath?: string;
  configPath?: string;
}

const signalExitCodes = { SIGINT: 130, SIGTERM: 143 } as const;
const MAX_PENDING_OUTPUT_BYTES = 4 * 1024 * 1024;
const OUTPUT_FLUSH_TIMEOUT_MS = 5_000;
const DIAGNOSTIC_FLUSH_TIMEOUT_MS = 1_000;

async function flushOutput(
  stream: typeof stdout | typeof stderr,
  message: string,
  timeoutMs: number,
): Promise<void> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    await new Promise<void>((resolve, reject) => {
      timer = setTimeout(() => reject(new Error("Timed out flushing JSONL output.")), timeoutMs);
      stream.write(message, (error) => error ? reject(error) : resolve());
    });
  } finally {
    clearTimeout(timer);
  }
}

export async function runJsonlExec(
  options: ExecOptions,
  defaults: Omit<SessionManagerOptions, "store" | "modelCatalog">,
): Promise<number> {
  const controller = new AbortController();
  let session: AgentSession | undefined;
  let manager: SessionManager | undefined;
  let shutdownSignal: keyof typeof signalExitCodes | undefined;
  let outputError: Error | undefined;
  let closing: Promise<void> | undefined;
  let notifyShutdown!: () => void;
  const shutdownRequested = new Promise<void>((resolve) => { notifyShutdown = resolve; });

  const requestShutdown = () => {
    controller.abort();
    if (manager && !closing) {
      closing = manager.close();
      void closing.catch(() => {});
    }
    notifyShutdown();
  };

  const onSignal = (signal: keyof typeof signalExitCodes) => {
    if (shutdownSignal) return;
    shutdownSignal = signal;
    requestShutdown();
  };
  const onOutputError = (err: Error) => {
    if (outputError) return;
    outputError = err;
    requestShutdown();
  };
  const write = (record: JsonlRecord) => {
    if (outputError) return;
    try {
      const line = `${JSON.stringify(record)}\n`;
      if (stdout.writableLength + Buffer.byteLength(line) > MAX_PENDING_OUTPUT_BYTES) {
        throw new Error("JSONL stdout exceeded the 4 MiB pending output limit.");
      }
      stdout.write(line);
    } catch (err) {
      onOutputError(err instanceof Error ? err : new Error(String(err)));
    }
  };

  process.on("SIGINT", onSignal);
  process.on("SIGTERM", onSignal);
  stdout.on("error", onOutputError);
  const ignoreDiagnosticError = () => {};
  stderr.on("error", ignoreDiagnosticError);
  try {
    if (options.prompt === undefined && stdin.isTTY) {
      throw new Error("Supply a prompt argument or pipe a prompt to stdin.");
    }
    const prompt = options.prompt ?? await text(addAbortSignal(controller.signal, stdin));
    if (!prompt.trim()) throw new Error("Supply a non-empty prompt.");

    const env = defaults.env ?? process.env;
    const catalog = loadModelCatalog({ configPath: options.configPath, env });
    const { provider, providerId, model } = resolveStartupSelection(catalog, env);
    const cwd = path.resolve(options.cwd ?? process.cwd());
    if (!statSync(cwd).isDirectory()) throw new Error(`Working directory is not a directory: ${cwd}`);

    controller.signal.throwIfAborted();
    const store = options.dbPath
      ? new SqliteSessionStore(options.dbPath)
      : new InMemorySessionStore();
    let unsubscribe: (() => void) | undefined;
    let outcome: TurnOutcome;
    try {
      manager = new SessionManager({ ...defaults, store, modelCatalog: catalog });
      session = manager.createSession({ cwd, provider, model });
      let turnId: string | undefined;
      unsubscribe = session.subscribe((event) => {
        if (event.type === "user_message") turnId = event.turnId;
        write({ version: 1, type: "event", event });
      });
      try {
        const turn = session.sendMessage(prompt);
        outcome = await Promise.race([turn, shutdownRequested.then(async () => {
          await closing;
          return turn;
        })]);
      } catch (err) {
        // A claim failure starts no turn. A terminal write failure still needs
        // a correlated result, even if the store could not record rollback.
        if (!turnId) throw err;
        outcome = {
          status: "failed", ok: false, turnId,
          error: err instanceof Error ? err.message : String(err),
          aborted: false, timedOut: false,
        };
      }
    } finally {
      try {
        if (manager) await (closing ??= manager.close());
        else store.close();
      } finally {
        unsubscribe?.();
      }
    }

    write({ version: 1, type: "result", sessionId: session.id, providerId, model, outcome });
    if (outputError) throw outputError;
    // Flush through the final record before releasing the stdout error handler.
    try {
      await flushOutput(stdout, "", OUTPUT_FLUSH_TIMEOUT_MS);
    } catch (err) {
      onOutputError(err instanceof Error ? err : new Error(String(err)));
    }
    if (outputError) throw outputError;

    let code: number;
    switch (outcome.status) {
      case "completed": code = 0; break;
      case "incomplete": code = 2; break;
      case "cancelled": code = shutdownSignal ? signalExitCodes[shutdownSignal] : 130; break;
      case "failed":
        code = 1;
        try {
          await flushOutput(stderr, `${outcome.error}\n`, DIAGNOSTIC_FLUSH_TIMEOUT_MS);
        } catch {
          process.exit(code);
        }
        break;
    }
    if (manager.didForceClose) process.exit(code);
    return code;
  } catch (err) {
    if (outputError) {
      // The manager is closed. A stalled stdio pipe can keep Node alive even
      // after setting exitCode, so give the diagnostic a bounded flush.
      await flushOutput(stderr, `${outputError.message}\n`, DIAGNOSTIC_FLUSH_TIMEOUT_MS).catch(() => {});
      process.exit(1);
    }
    if (shutdownSignal && !session) return signalExitCodes[shutdownSignal];
    if (shutdownSignal) {
      const message = err instanceof Error ? err.message : String(err);
      await flushOutput(stderr, `${message}\n`, DIAGNOSTIC_FLUSH_TIMEOUT_MS).catch(() => {});
      process.exit(1);
    }
    throw err;
  } finally {
    process.off("SIGINT", onSignal);
    process.off("SIGTERM", onSignal);
    stdout.off("error", onOutputError);
    stderr.off("error", ignoreDiagnosticError);
  }
}
