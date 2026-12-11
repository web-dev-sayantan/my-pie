import { lstatSync, mkdirSync, statSync, utimesSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { workspaceDirectories } from "./project-instructions.js";
import { SessionRunConflictError } from "./store.js";

const SQLITE_BUSY = 5;
const ANCESTOR_BUSY_TIMEOUT_MS = 100;

function lockDirectory(): string {
  const uid = process.getuid?.();
  // Use a fixed location on Unix so sessions with different TMPDIR or DB settings
  // still coordinate. Keep lock files outside user worktrees.
  const directory = uid === undefined
    ? path.join(tmpdir(), "my-pie-workspace-locks")
    : path.join("/tmp", `my-pie-workspace-locks-${uid}`);
  mkdirSync(directory, { recursive: true, mode: 0o700 });
  const stat = lstatSync(directory);
  if (!stat.isDirectory() || (uid !== undefined && (stat.uid !== uid || (stat.mode & 0o077) !== 0))) {
    throw new Error(`Workspace locks need a private directory owned by this user: ${directory}`);
  }
  return directory;
}

/** One writer per worktree or standalone directory, including overlapping roots. */
export function acquireWorkspaceLease(cwd: string): { cwd: string; release: () => void } {
  const workspace = workspaceDirectories(cwd);
  const root = workspace.at(-1)!;
  const ancestors: string[] = [];
  for (let directory = root; ; directory = path.dirname(directory)) {
    ancestors.push(directory);
    if (path.dirname(directory) === directory) break;
  }
  const directory = lockDirectory();
  const handles: DatabaseSync[] = [];
  const release = () => {
    const failures: unknown[] = [];
    while (handles.length > 0) {
      try {
        handles.pop()!.close();
      } catch (error) {
        failures.push(error);
      }
    }
    if (failures.length > 0) throw new AggregateError(failures, "Could not close workspace lease handles.");
  };
  try {
    for (const ancestor of ancestors.reverse()) {
      const stat = statSync(ancestor, { bigint: true });
      if (!stat.isDirectory()) throw new Error(`Workspace path is not a directory: ${ancestor}`);
      const exclusive = ancestor === root;
      const lockFile = path.join(directory, `${stat.dev}-${stat.ino}.sqlite`);
      // An unsuccessful exclusive attempt can briefly block sibling readers
      // at a common ancestor. Allow its pending lock to clear.
      const handle = new DatabaseSync(lockFile, { timeout: exclusive ? 0 : ANCESTOR_BUSY_TIMEOUT_MS });
      handles.push(handle);
      // Rollback-mode SQLite locks are shared on ancestors and exclusive at
      // the workspace root. They are released by closing the connection or
      // by the OS on process exit. Never unlink these coordination files.
      handle.exec(exclusive ? "BEGIN EXCLUSIVE" : "BEGIN; PRAGMA user_version");
      const now = new Date();
      utimesSync(lockFile, now, now);
    }
    return { cwd: workspace[0]!, release };
  } catch (error) {
    try {
      release();
    } catch (cleanupError) {
      throw new AggregateError([error, cleanupError], "Could not acquire and clean up the workspace lease.");
    }
    if (typeof error === "object" && error !== null && "errcode" in error &&
        typeof error.errcode === "number" && (error.errcode & 0xff) === SQLITE_BUSY) {
      throw new SessionRunConflictError(
        `A write-capable turn is already running in "${root}" or an overlapping workspace. Retry after it settles or use another worktree.`,
      );
    }
    throw error;
  }
}
