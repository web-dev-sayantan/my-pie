import { execFile } from "node:child_process";
import { mkdtempSync, realpathSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { promisify } from "node:util";
import type { ToolPolicyMode } from "./types.js";

const sandboxExec = "/usr/bin/sandbox-exec";
const sandboxProbe = promisify(execFile);
const inheritedKeys = ["PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TZ"] as const;

export interface BashLaunch {
  file: string;
  args: string[];
  env: NodeJS.ProcessEnv;
  cleanup?: () => void;
}

function bashEnvironment(): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {};
  for (const key of inheritedKeys) {
    if (process.env[key] !== undefined) env[key] = process.env[key];
  }
  return env;
}

export class BashSandboxUnavailableError extends Error {}

/** Prepare and probe the required OS profile before handing Bash any command. */
export async function prepareBashLaunch({
  command,
  cwd,
  rootDir,
  mode,
  requiresSandbox,
  signal,
}: {
  command: string;
  cwd: string;
  rootDir: string;
  mode?: ToolPolicyMode;
  requiresSandbox: boolean;
  signal?: AbortSignal;
}): Promise<BashLaunch> {
  signal?.throwIfAborted();
  const env = bashEnvironment();

  if (!requiresSandbox) {
    if (mode === "read-only") {
      throw new BashSandboxUnavailableError("Read-only Bash requires an OS sandbox.");
    }
    // Ordinary toolchains use HOME and TMPDIR to find installed tooling and caches.
    return {
      file: "bash",
      args: ["-c", command],
      env: { ...env, HOME: process.env.HOME, TMPDIR: process.env.TMPDIR },
    };
  }

  if (process.platform !== "darwin") {
    throw new BashSandboxUnavailableError("Required Bash sandbox is unavailable. Seatbelt is supported on macOS.");
  }

  let scratch: string | undefined;
  const cleanup = () => {
    if (scratch === undefined) return;
    try {
      rmSync(scratch, { recursive: true, force: true });
    } catch {
      // Cleanup must preserve the command's result, especially an abort.
    }
  };
  try {
    const canonicalTmp = realpathSync(os.tmpdir());
    signal?.throwIfAborted();
    scratch = mkdtempSync(path.join(canonicalTmp, "my-pie-shell-"));
    const workspaceWrite = mode !== "read-only";
    const profile = [
      "(version 1)",
      "(deny default)",
      "(allow process-exec process-fork)",
      "(allow signal process-info* (target same-sandbox))",
      "(allow sysctl-read)",
      "(allow file-read*)",
      '(allow file-write-data (literal "/dev/null"))',
      '(allow file-write* (subpath (param "SCRATCH")))',
      ...(workspaceWrite ? ['(allow file-write* (subpath (param "WORKSPACE")))'] : []),
    ].join("\n");
    const sandboxArgs = ["-D", `SCRATCH=${scratch}`, "-p", profile];
    if (workspaceWrite) sandboxArgs.unshift("-D", `WORKSPACE=${rootDir}`);
    const sandboxEnv = { ...env, HOME: scratch, TMPDIR: scratch, TMP: scratch, TEMP: scratch };
    signal?.throwIfAborted();
    await sandboxProbe(sandboxExec, [...sandboxArgs, "/usr/bin/true"], {
      cwd,
      env: sandboxEnv,
      signal,
      timeout: 2_000,
    });
    signal?.throwIfAborted();
    return {
      file: sandboxExec,
      args: [...sandboxArgs, "/bin/bash", "-c", command],
      env: sandboxEnv,
      cleanup,
    };
  } catch (error) {
    cleanup();
    signal?.throwIfAborted();
    const stderr = error instanceof Error && "stderr" in error ? error.stderr : undefined;
    const detail = typeof stderr === "string" ? stderr.trim() : undefined;
    throw new BashSandboxUnavailableError(`Required Bash sandbox is unavailable${detail ? `: ${detail}` : "."}`);
  }
}
