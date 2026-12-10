import { randomUUID } from "node:crypto";
import { constants } from "node:fs";
import fs, { type FileHandle } from "node:fs/promises";
import path from "node:path";
import type { WorkspaceEffect } from "../workspace-effects.js";

const lockName = ".my-pie-restore.lock";
const maxFileBytes = 1024 * 1024;

export interface FileImage {
  bytes: Buffer;
  mode: number;
}

export interface FileCheckpoint {
  invocationId: string;
  before: FileImage | null;
  after: FileImage;
}

type PreviewEntry =
  | { path: string; status: "ready"; operation: "remove" | "replace"; currentBytes: number; restoredBytes: number | null }
  | { path?: string; invocationId: string; status: "conflict" | "skipped"; reason: string };

type RestoreEntry =
  | { path: string; status: "applied" }
  | { path: string; status: "conflict" | "failed" | "not_applied"; reason: string };

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function filePath(root: string, requestedPath: string): string {
  const normalized = path.normalize(requestedPath);
  if (path.isAbsolute(normalized) || normalized === "." || normalized === ".." ||
      normalized.startsWith(`..${path.sep}`) || normalized === lockName) {
    throw new Error("Expected a file path within the workspace.");
  }
  return path.join(root, normalized);
}

async function readImage(target: string): Promise<FileImage | null> {
  const parent = path.dirname(target);
  if (await fs.realpath(parent) !== parent) {
    throw new Error("A parent directory resolves through a symlink.");
  }
  let file: FileHandle;
  try {
    file = await fs.open(target, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw error;
  }
  try {
    const stat = await file.stat();
    if (!stat.isFile() || stat.nlink !== 1 || stat.size > maxFileBytes || (stat.mode & 0o7000) !== 0) {
      throw new Error("Expected a regular file of up to 1 MiB without special mode bits or hard links.");
    }
    const bytes = Buffer.alloc(stat.size + 1);
    let length = 0;
    while (length < bytes.length) {
      const { bytesRead } = await file.read(bytes, length, bytes.length - length);
      if (bytesRead === 0) break;
      length += bytesRead;
    }
    if (length !== stat.size) throw new Error("The file changed size while being read.");
    return { bytes: bytes.subarray(0, length), mode: stat.mode & 0o777 };
  } finally {
    await file.close();
  }
}

/** Capture a preimage or postimage during an isolated experiment. */
export async function readFileImage(cwd: string, requestedPath: string): Promise<FileImage | null> {
  return readImage(filePath(await fs.realpath(cwd), requestedPath));
}

function sameImage(a: FileImage | null, b: FileImage | null): boolean {
  if (!a || !b) return a === b;
  return a.mode === b.mode && a.bytes.equals(b.bytes);
}

function copyImage(image: FileImage): FileImage {
  return { bytes: Buffer.from(image.bytes), mode: image.mode };
}

/** Experiment for a single turn in an isolated workspace. Preview performs no writes. */
export async function previewScopedFileRestore(
  cwd: string,
  effects: readonly WorkspaceEffect[],
  checkpoints: readonly FileCheckpoint[],
) {
  const root = await fs.realpath(cwd);
  const identity = await fs.stat(root);
  const entries: PreviewEntry[] = [];
  const snapshots = new Map(checkpoints.map((checkpoint) => [checkpoint.invocationId, checkpoint]));
  const changes = new Map<string, {
    before: FileImage | null;
    after: FileImage | null;
    invocationId: string;
  }>();
  const ready: Array<{
    path: string;
    target: string;
    before: FileImage | null;
    after: FileImage;
  }> = [];

  for (const { invocationId, tool, action, status } of effects) {
    if (action.kind !== "file" || (tool !== "write_file" && tool !== "edit_file")) {
      entries.push({ invocationId, status: "skipped", reason: `No file checkpoint for ${tool}.` });
      continue;
    }
    try {
      const target = filePath(root, action.requestedPath);
      const change = changes.get(target);
      const image = status === "confirmed" ? snapshots.get(invocationId) : undefined;
      const continuous = image && (!change || (change.after && sameImage(change.after, image.before)));
      // A missing postimage keeps the path blocked even if later edits were recorded.
      changes.set(target, {
        before: change ? change.before : image?.before ? copyImage(image.before) : null,
        after: continuous ? copyImage(image.after) : null,
        invocationId,
      });
    } catch (error) {
      entries.push({ path: action.requestedPath, invocationId, status: "conflict", reason: errorMessage(error) });
    }
  }

  for (const [target, change] of changes) {
    const relativePath = path.relative(root, target);
    try {
      if (!change.after) throw new Error("The turn has no continuous record of this file's changes.");
      if (!sameImage(await readImage(target), change.after)) throw new Error("The file changed after its checkpoint.");
      entries.push({
        path: relativePath,
        status: "ready",
        operation: change.before ? "replace" : "remove",
        currentBytes: change.after.bytes.length,
        restoredBytes: change.before?.bytes.length ?? null,
      });
      ready.push({ path: relativePath, target, before: change.before, after: change.after });
    } catch (error) {
      entries.push({ path: relativePath, invocationId: change.invocationId, status: "conflict", reason: errorMessage(error) });
    }
  }

  return {
    entries,
    async apply(options: {
      signal?: AbortSignal;
      /** Experiment seam for a pause or injected failure before publishing a file. */
      beforeCommit?: (path: string) => Promise<void> | void;
    } = {}) {
      const { signal } = options;
      const results: RestoreEntry[] = [];
      const cleanupErrors: string[] = [];
      const lockPath = path.join(root, lockName);
      let lock: FileHandle | undefined;
      let stopped: string | undefined;
      try {
        const currentRoot = await fs.lstat(root);
        if (!currentRoot.isDirectory() || currentRoot.dev !== identity.dev || currentRoot.ino !== identity.ino) {
          throw new Error("The restore workspace changed after preview.");
        }
        signal?.throwIfAborted();
        lock = await fs.open(lockPath, "wx", 0o600);

        for (const candidate of ready) {
          const { path: relativePath, target, before, after } = candidate;
          if (stopped || signal?.aborted) {
            results.push({ path: relativePath, status: "not_applied", reason: stopped ?? "Restore cancelled." });
            continue;
          }
          let temporary: string | undefined;
          try {
            // Check the path before staging, then compare again immediately before publication.
            if (!sameImage(await readImage(target), after)) {
              results.push({ path: relativePath, status: "conflict", reason: "The file changed after preview." });
              continue;
            }
            if (before) {
              const stagingPath = path.join(path.dirname(target), `.my-pie-restore-${randomUUID()}`);
              signal?.throwIfAborted();
              const staged = await fs.open(stagingPath, "wx", 0o600);
              temporary = stagingPath;
              try {
                signal?.throwIfAborted();
                await staged.writeFile(before.bytes);
                signal?.throwIfAborted();
                await staged.chmod(before.mode);
                await staged.sync();
              } finally {
                await staged.close();
              }
            }
            await options.beforeCommit?.(relativePath);
            if (!sameImage(await readImage(target), after)) {
              results.push({ path: relativePath, status: "conflict", reason: "The file changed during restore." });
              continue;
            }
            signal?.throwIfAborted();
            if (temporary) await fs.rename(temporary, target);
            else await fs.unlink(target);
            temporary = undefined;
            results.push({ path: relativePath, status: "applied" });
          } catch (error) {
            stopped = signal?.aborted ? "Restore cancelled." : errorMessage(error);
            results.push({ path: relativePath, status: signal?.aborted ? "not_applied" : "failed", reason: stopped });
          } finally {
            if (temporary) await fs.rm(temporary, { force: true }).catch((error) => cleanupErrors.push(errorMessage(error)));
          }
        }
      } finally {
        if (lock) {
          await lock.close().catch((error) => cleanupErrors.push(errorMessage(error)));
          await fs.unlink(lockPath).catch((error) => cleanupErrors.push(errorMessage(error)));
        }
      }
      return { entries: results, cleanupErrors };
    },
  };
}
