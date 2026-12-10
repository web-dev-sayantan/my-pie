import { spawn } from "node:child_process";
import crypto from "node:crypto";
import fsSync from "node:fs";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { z } from "zod";
import { toolOutputRefFromPath } from "./tool-output.js";
import { prepareBashLaunch, type BashLaunch } from "./bash-sandbox.js";
import {
  formatByteSize,
  type ExecutableToolDefinition,
  type ImageMediaType,
  type ToolContentBlock,
  type ToolContext,
  type ToolDefinition,
} from "./types.js";

const IGNORED_DIRS = new Set(["node_modules", ".git", "dist"]);
const MAX_READ_CHARS = 20_000;
const MAX_TEXT_FILE_BYTES = 10 * 1024 * 1024;
const MAX_IMAGE_BYTES = 5 * 1024 * 1024;
const MAX_GREP_MATCHES = 100;
const MAX_GREP_FILE_BYTES = 1_000_000;

export const DEFAULT_BASH_TIMEOUT_MS = 30_000;
export const MAX_BASH_TIMEOUT_MS = 300_000;
export const MAX_BASH_OUTPUT_CHARS = 16_000;
const BASH_HEAD_CHARS = 8_000;
const BASH_TAIL_CHARS = 8_000;
const MAX_BASH_SPILL_BYTES = 5 * 1024 * 1024;
const BASH_SIGKILL_GRACE_MS = 300;
const BINARY_SNIFF_BYTES = 8_192;

/**
 * Helper to preserve strong inference between a tool's Zod schema and `execute`.
 */
export function defineTool<TInput>(
  tool: ExecutableToolDefinition<TInput>,
): ExecutableToolDefinition<TInput> {
  return tool;
}

/**
 * Convert a tool's Zod schema into a plain, provider-neutral JSON Schema object.
 * Each provider adapter wraps this in its own wire format.
 */
export function toToolJsonSchema(
  tool: ToolDefinition<any>,
): Record<string, unknown> {
  const jsonSchema = z.toJSONSchema(tool.inputSchema) as Record<
    string,
    unknown
  >;
  const { $schema: _ignored, ...plainSchema } = jsonSchema;
  return plainSchema;
}

function resolveToolRoot(
  pinnedRootDir: string | undefined,
  ctx: ToolContext,
): string {
  const root = pinnedRootDir ?? ctx.cwd;
  if (!root) {
    throw new Error("ToolContext.cwd is required.");
  }
  return root;
}

function isRelativeOutsideRoot(root: string, candidate: string): boolean {
  const rel = path.relative(root, candidate);
  return rel.startsWith("..") || path.isAbsolute(rel);
}

function resolveInsideRoot(rootDir: string, relativePath: string): string {
  const resolvedRoot = path.resolve(rootDir);
  const target = path.resolve(resolvedRoot, relativePath);

  if (isRelativeOutsideRoot(resolvedRoot, target)) {
    throw new Error(`Path escapes workspace root: ${relativePath}`);
  }
  return target;
}

async function assertExistingPathInsideRoot(
  rootDir: string,
  targetPath: string,
  displayPath: string,
): Promise<string> {
  const realRoot = await fs.realpath(path.resolve(rootDir));
  const realTarget = await fs.realpath(targetPath);
  if (isRelativeOutsideRoot(realRoot, realTarget)) {
    throw new Error(`Path escapes workspace root via symlink: ${displayPath}`);
  }
  return realTarget;
}

async function assertWritablePathInsideRoot(
  rootDir: string,
  targetPath: string,
  displayPath: string,
): Promise<void> {
  const realRoot = await fs.realpath(path.resolve(rootDir));

  // If the target itself already exists (including as a dangling symlink), verify its destination.
  try {
    const lstat = await fs.lstat(targetPath);
    if (lstat.isSymbolicLink()) {
      const realParent = await fs.realpath(path.dirname(targetPath));
      const linkTarget = await fs.readlink(targetPath);
      const resolvedLink = path.resolve(realParent, linkTarget);
      if (isRelativeOutsideRoot(realRoot, resolvedLink)) {
        throw new Error(
          `Path escapes workspace root via symlink: ${displayPath}`,
        );
      }
      try {
        const realLink = await fs.realpath(targetPath);
        if (isRelativeOutsideRoot(realRoot, realLink)) {
          throw new Error(
            `Path escapes workspace root via symlink: ${displayPath}`,
          );
        }
      } catch (err) {
        if ((err as NodeJS.ErrnoException).code !== "ENOENT") {
          throw err;
        }
      }
    }
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code !== "ENOENT") {
      throw err;
    }
  }

  // Walk upward to the nearest existing ancestor and verify it stays inside `realRoot`.
  let cursor = path.dirname(targetPath);
  while (true) {
    try {
      const realAncestor = await fs.realpath(cursor);
      if (isRelativeOutsideRoot(realRoot, realAncestor)) {
        throw new Error(
          `Path escapes workspace root via symlink: ${displayPath}`,
        );
      }
      return;
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code !== "ENOENT") {
        throw err;
      }
      const parent = path.dirname(cursor);
      if (parent === cursor) {
        throw new Error(`Path escapes workspace root: ${displayPath}`);
      }
      cursor = parent;
    }
  }
}

/**
 * Detect supported vision image formats strictly from magic bytes
 * (never trusting file extensions alone, which could send corrupted or HTML
 * bytes as base64 image blocks and trigger provider HTTP 400 errors).
 */
export function detectImageMediaType(header: Buffer): ImageMediaType | null {
  // PNG: 89 50 4E 47 0D 0A 1A 0A
  if (
    header.length >= 8 &&
    header[0] === 0x89 &&
    header[1] === 0x50 &&
    header[2] === 0x4e &&
    header[3] === 0x47 &&
    header[4] === 0x0d &&
    header[5] === 0x0a &&
    header[6] === 0x1a &&
    header[7] === 0x0a
  ) {
    return "image/png";
  }

  // JPEG: FF D8 FF
  if (
    header.length >= 3 &&
    header[0] === 0xff &&
    header[1] === 0xd8 &&
    header[2] === 0xff
  ) {
    return "image/jpeg";
  }

  // GIF: GIF87a or GIF89a
  if (header.length >= 6) {
    const sig = header.subarray(0, 6).toString("ascii");
    if (sig === "GIF87a" || sig === "GIF89a") {
      return "image/gif";
    }
  }

  // WebP: RIFF....WEBP
  if (
    header.length >= 12 &&
    header.subarray(0, 4).toString("ascii") === "RIFF" &&
    header.subarray(8, 12).toString("ascii") === "WEBP"
  ) {
    return "image/webp";
  }

  return null;
}

function looksBinary(buf: Buffer): boolean {
  const sampleLen = Math.min(buf.length, BINARY_SNIFF_BYTES);
  for (let i = 0; i < sampleLen; i++) {
    if (buf[i] === 0x00) return true;
  }
  return false;
}

function splitTextLines(content: string): string[] {
  if (content.length === 0) return [];
  const raw = content.split(/\r?\n/);
  if (raw.length > 1 && raw.at(-1) === "") {
    raw.pop();
  }
  return raw;
}

function truncateText(text: string, maxChars: number, hint?: string): string {
  if (text.length <= maxChars) return text;
  const suffix = hint ? `; ${hint}` : "";
  return `${text.slice(0, maxChars)}\n\n... [truncated at ${maxChars} chars${suffix}]`;
}

async function readFileHeaderBytes(
  filePath: string,
  maxBytes: number,
): Promise<Buffer> {
  const handle = await fs.open(filePath, "r");
  try {
    const buf = Buffer.alloc(maxBytes);
    const { bytesRead } = await handle.read(buf, 0, maxBytes, 0);
    return buf.subarray(0, bytesRead);
  } finally {
    await handle.close();
  }
}

function createAbortError(reason?: unknown): Error {
  if (reason instanceof Error) {
    if (reason.name === "AbortError" || reason.name === "APIUserAbortError") {
      return reason;
    }
    const err = new Error(reason.message);
    err.name = "AbortError";
    return err;
  }
  const err = new Error(
    typeof reason === "string" && reason ? reason : "Aborted",
  );
  err.name = "AbortError";
  return err;
}

function signalProcessGroup(
  pid: number,
  sig: NodeJS.Signals,
): void {
  try {
    if (process.platform === "win32") {
      process.kill(pid, sig);
    } else {
      // Negative PID targets the entire detached process group so child
      // processes spawned by bash (e.g. `sleep`, test runners) are killed too.
      process.kill(-pid, sig);
    }
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code;
    if (code !== "ESRCH") {
      try {
        process.kill(pid, sig);
      } catch {
        // Process already exited.
      }
    }
  }
}

interface BashOutputCollector {
  append(chunk: string): void;
  close(): void;
  discard(): void;
  format(): string;
}

function createBashOutputCollector(): BashOutputCollector {
  let fullBuffer = "";
  let truncated = false;
  let head = "";
  let tail = "";
  let totalChars = 0;
  let spillPath: string | null = null;
  let spillFd: number | null = null;
  let spillBytes = 0;
  let spillCapped = false;

  const writeSpill = (text: string): void => {
    if (spillFd === null || spillCapped) return;
    const buf = Buffer.from(text, "utf8");
    const remaining = MAX_BASH_SPILL_BYTES - spillBytes;
    if (remaining <= 0) {
      spillCapped = true;
      return;
    }
    try {
      if (buf.length <= remaining) {
        fsSync.writeSync(spillFd, buf);
        spillBytes += buf.length;
      } else {
        fsSync.writeSync(spillFd, buf.subarray(0, remaining));
        spillBytes += remaining;
        spillCapped = true;
      }
    } catch {
      // Best-effort spill; never crash command capture if tmpdir is unavailable.
      closeSpill();
    }
  };

  const openSpill = (initialContent: string): void => {
    try {
      const spillDir = path.join(os.tmpdir(), "my-pie-bash");
      fsSync.mkdirSync(spillDir, { recursive: true, mode: 0o700 });
      const fileName = `bash-${Date.now()}-${crypto.randomBytes(4).toString("hex")}.log`;
      spillPath = path.join(spillDir, fileName);
      spillFd = fsSync.openSync(spillPath, "w", 0o600);
      writeSpill(initialContent);
    } catch {
      spillPath = null;
      spillFd = null;
    }
  };

  const closeSpill = (): void => {
    if (spillFd !== null) {
      try {
        fsSync.closeSync(spillFd);
      } catch {
        // Ignore close errors.
      }
      spillFd = null;
    }
  };

  return {
    append(chunk: string): void {
      if (!chunk) return;
      totalChars += chunk.length;

      if (!truncated) {
        if (fullBuffer.length + chunk.length <= MAX_BASH_OUTPUT_CHARS) {
          fullBuffer += chunk;
          return;
        }
        // Transition into bounded head+tail mode and spill full output to disk.
        truncated = true;
        const combined = fullBuffer + chunk;
        openSpill(combined);
        head = combined.slice(0, BASH_HEAD_CHARS);
        tail = combined.slice(-BASH_TAIL_CHARS);
        fullBuffer = "";
        return;
      }

      writeSpill(chunk);
      if (head.length < BASH_HEAD_CHARS) {
        head += chunk.slice(0, BASH_HEAD_CHARS - head.length);
      }
      if (chunk.length >= BASH_TAIL_CHARS) {
        tail = chunk.slice(-BASH_TAIL_CHARS);
      } else {
        tail = (tail + chunk).slice(-BASH_TAIL_CHARS);
      }
    },

    close(): void {
      closeSpill();
    },

    discard(): void {
      closeSpill();
      if (spillPath) {
        try {
          fsSync.rmSync(spillPath, { force: true });
        } catch {
          // Best-effort cleanup of temp spill file on abort.
        }
        spillPath = null;
      }
    },

    format(): string {
      closeSpill();
      if (!truncated) {
        return fullBuffer.trimEnd();
      }
      const omitted = Math.max(0, totalChars - head.length - tail.length);
      const spillNote = spillPath
        ? `; full output${spillCapped ? ` (first ${formatByteSize(MAX_BASH_SPILL_BYTES)})` : ""} saved to ${spillPath}`
        : "";
      return [
        head.trimEnd(),
        `\n... [truncated ${omitted.toLocaleString("en-US")} chars of ${totalChars.toLocaleString("en-US")} total${spillNote}] ...\n`,
        tail.trimEnd(),
      ].join("\n");
    },
  };
}

async function runBashCommand(params: {
  launch: BashLaunch;
  cwd: string;
  timeoutMs: number;
  signal?: AbortSignal;
}): Promise<string> {
  const { launch, cwd, timeoutMs, signal } = params;
  signal?.throwIfAborted();

  return new Promise<string>((resolve, reject) => {
    if (signal?.aborted) {
      reject(createAbortError(signal.reason));
      return;
    }

    const child = spawn(launch.file, launch.args, {
      cwd,
      env: launch.env,
      detached: process.platform !== "win32",
      stdio: ["ignore", "pipe", "pipe"],
    });

    const collector = createBashOutputCollector();
    let settled = false;
    let timedOut = false;
    let abortedBySignal = false;
    let terminating = false;
    let timeoutTimer: ReturnType<typeof setTimeout> | undefined;
    let killGraceTimer: ReturnType<typeof setTimeout> | undefined;
    let forceSettleTimer: ReturnType<typeof setTimeout> | undefined;

    const cleanup = () => {
      if (timeoutTimer) {
        clearTimeout(timeoutTimer);
        timeoutTimer = undefined;
      }
      if (killGraceTimer) {
        clearTimeout(killGraceTimer);
        killGraceTimer = undefined;
      }
      if (forceSettleTimer) {
        clearTimeout(forceSettleTimer);
        forceSettleTimer = undefined;
      }
      signal?.removeEventListener("abort", onAbort);
      collector.close();
    };

    const finish = (fn: () => void) => {
      if (settled) return;
      settled = true;
      cleanup();
      fn();
    };

    const terminateGroup = () => {
      if (terminating) return;
      terminating = true;
      const pid = child.pid;
      if (pid) {
        signalProcessGroup(pid, "SIGTERM");
        killGraceTimer = setTimeout(() => {
          signalProcessGroup(pid, "SIGKILL");
          child.stdout?.destroy();
          child.stderr?.destroy();
        }, BASH_SIGKILL_GRACE_MS);
        killGraceTimer.unref?.();
      } else {
        child.stdout?.destroy();
        child.stderr?.destroy();
      }

      // Bounded backstop in case a grandchild somehow kept pipes open after SIGKILL.
      forceSettleTimer = setTimeout(() => {
        if (abortedBySignal || signal?.aborted) {
          collector.discard();
          finish(() => reject(createAbortError(signal?.reason)));
        } else if (timedOut) {
          const partial = collector.format();
          finish(() =>
            reject(
              new Error(
                `Command timed out after ${timeoutMs}ms${partial ? `\n${partial}` : ""}`,
              ),
            ),
          );
        }
      }, BASH_SIGKILL_GRACE_MS + 500);
      forceSettleTimer.unref?.();
    };

    const onAbort = () => {
      abortedBySignal = true;
      terminateGroup();
    };

    signal?.addEventListener("abort", onAbort, { once: true });

    timeoutTimer = setTimeout(() => {
      timedOut = true;
      terminateGroup();
    }, timeoutMs);
    timeoutTimer.unref?.();

    child.stdout?.setEncoding("utf8");
    child.stderr?.setEncoding("utf8");
    child.stdout?.on("data", (chunk: string) => collector.append(chunk));
    child.stderr?.on("data", (chunk: string) => collector.append(chunk));

    child.on("error", (err) => {
      if (abortedBySignal || signal?.aborted) {
        collector.discard();
        finish(() => reject(createAbortError(signal?.reason ?? err)));
        return;
      }
      finish(() => reject(err));
    });

    child.on("close", (code, exitSignal) => {
      if (abortedBySignal || signal?.aborted) {
        collector.discard();
        finish(() => reject(createAbortError(signal?.reason)));
        return;
      }

      const output = collector.format();

      if (timedOut) {
        finish(() =>
          reject(
            new Error(
              `Command timed out after ${timeoutMs}ms${output ? `\n${output}` : ""}`,
            ),
          ),
        );
        return;
      }

      if (code !== 0) {
        const status =
          code !== null
            ? `code ${code}`
            : `signal ${exitSignal ?? "unknown"}`;
        finish(() =>
          reject(
            new Error(
              `Command exited with ${status}${output ? `\n${output}` : ""}`,
            ),
          ),
        );
        return;
      }

      finish(() => resolve(output || "(no output)"));
    });
  });
}

/**
 * The 5-tool minimal coding core:
 *   1. `read_file`  — UTF-8 text (with optional `offset`/`limit`) + multimodal images (PNG/JPEG/GIF/WebP)
 *   2. `write_file` — create or overwrite UTF-8 files safely inside the workspace root
 *   3. `edit_file`  — exact-match string replacement with uniqueness checks
 *   4. `grep`       — fast read-only substring search across workspace text files
 *   5. `bash`       — general-purpose shell execution (git, ls, tests, scripts) with
 *                     process-group cancellation, timeout, and head+tail output spill
 *
 * When `pinnedRootDir` is omitted, each tool dynamically uses `ctx.cwd`,
 * allowing a single toolset to serve parallel sessions in different directories.
 */
export function createCoreTools(pinnedRootDir?: string): ExecutableToolDefinition<any>[] {
  const readFile = defineTool({
    name: "read_file",
    access: "read",
    description:
      "Read workspace text or an image (PNG, JPEG, GIF, WebP), or retrieve a captured result in this session using its tool-output: path.",
    inputSchema: z.object({
      path: z.string().describe("Relative file path or session-scoped tool-output:<ref>"),
      offset: z
        .number()
        .int()
        .min(1)
        .optional()
        .describe("Optional 1-based starting line number (text files only)"),
      limit: z
        .number()
        .int()
        .min(1)
        .optional()
        .describe("Optional maximum number of lines to return (text files only)"),
    }),
    async execute({ path: filePath, offset, limit }, ctx) {
      ctx.signal?.throwIfAborted();
      const ref = toolOutputRefFromPath(filePath);
      if (ref) {
        if (offset !== undefined || limit !== undefined) {
          throw new Error("Line offsets and limits apply only to workspace files.");
        }
        const capture = ctx.getToolOutput?.(ref);
        if (!capture) throw new Error(`Captured output unavailable for "${filePath}".`);
        const notice = "[captured output truncated to the archive limit]";
        if (!capture.truncated) return capture.output;
        return typeof capture.output === "string"
          ? `${capture.output}\n${notice}`
          : [...capture.output, { type: "text", text: notice }];
      }
      const rootDir = resolveToolRoot(pinnedRootDir, ctx);
      const lexicalTarget = resolveInsideRoot(rootDir, filePath);
      const target = await assertExistingPathInsideRoot(
        rootDir,
        lexicalTarget,
        filePath,
      );

      const stat = await fs.stat(target);
      if (stat.isDirectory()) {
        throw new Error(
          `"${filePath}" is a directory; use bash (e.g. ls) or grep to inspect directories.`,
        );
      }

      const header = await readFileHeaderBytes(target, 16);
      const imageMediaType = detectImageMediaType(header);

      if (imageMediaType) {
        if (stat.size > MAX_IMAGE_BYTES) {
          throw new Error(
            `Image "${filePath}" is ${formatByteSize(stat.size)}, exceeding the ${formatByteSize(MAX_IMAGE_BYTES)} limit. Resize it with bash before reading.`,
          );
        }
        ctx.signal?.throwIfAborted();
        const bytes = await fs.readFile(target);
        const blocks: ToolContentBlock[] = [
          {
            type: "text",
            text: `Read image ${filePath} (${imageMediaType}, ${formatByteSize(bytes.length)})`,
          },
          {
            type: "image",
            mediaType: imageMediaType,
            data: bytes.toString("base64"),
            byteLength: bytes.length,
            path: filePath,
          },
        ];
        return blocks;
      }

      if (stat.size > MAX_TEXT_FILE_BYTES) {
        throw new Error(
          `File "${filePath}" is ${formatByteSize(stat.size)}, exceeding the ${formatByteSize(MAX_TEXT_FILE_BYTES)} text read limit. Use bash (e.g. head, tail, sed, rg) to inspect large files.`,
        );
      }

      ctx.signal?.throwIfAborted();
      const rawBytes = await fs.readFile(target);
      if (looksBinary(rawBytes)) {
        throw new Error(
          `"${filePath}" appears to be a binary file (${formatByteSize(stat.size)}). Supported image formats for read_file are PNG, JPEG, GIF, and WebP.`,
        );
      }

      const content = rawBytes.toString("utf8");

      if (offset === undefined && limit === undefined) {
        if (content.length <= MAX_READ_CHARS) {
          return content;
        }
        const totalLines = splitTextLines(content).length;
        return truncateText(
          content,
          MAX_READ_CHARS,
          `${content.length.toLocaleString("en-US")} chars / ${totalLines} lines total; pass offset and limit to read specific line ranges`,
        );
      }

      const lines = splitTextLines(content);
      if (lines.length === 0) {
        return "(empty file)";
      }

      const startLine = offset ?? 1;
      if (startLine > lines.length) {
        return `File "${filePath}" has ${lines.length} lines; requested offset ${startLine} is past EOF.`;
      }

      const endLine =
        limit !== undefined
          ? Math.min(lines.length, startLine + limit - 1)
          : lines.length;
      const slice = lines.slice(startLine - 1, endLine).join("\n");
      const rangeHeader = `[Lines ${startLine}-${endLine} of ${lines.length}]`;
      return truncateText(
        `${rangeHeader}\n${slice}`,
        MAX_READ_CHARS,
        "narrow limit to read a smaller slice",
      );
    },
  });

  const writeFile = defineTool({
    name: "write_file",
    access: "write",
    fileEffectPath: ({ path }) => path,
    description:
      "Create or overwrite a UTF-8 file relative to the workspace root (creates parent directories as needed).",
    inputSchema: z.object({
      path: z.string().describe("Relative path to write"),
      content: z.string().describe("Full UTF-8 content to write to the file"),
    }),
    async execute({ path: filePath, content }, ctx) {
      ctx.signal?.throwIfAborted();
      const rootDir = resolveToolRoot(pinnedRootDir, ctx);
      const target = resolveInsideRoot(rootDir, filePath);
      await assertWritablePathInsideRoot(rootDir, target, filePath);
      ctx.signal?.throwIfAborted();
      await fs.mkdir(path.dirname(target), { recursive: true });
      ctx.signal?.throwIfAborted();
      await fs.writeFile(target, content, "utf8");
      return `Wrote ${content.length} chars to ${filePath}`;
    },
  });

  const editFile = defineTool({
    name: "edit_file",
    access: "write",
    fileEffectPath: ({ path }) => path,
    description:
      "Replace an exact string inside a file relative to the workspace root. Fails if the target is missing or matches multiple times unless replaceAll is true.",
    inputSchema: z.object({
      path: z.string().describe("Relative path to the file to edit"),
      target: z.string().min(1).describe("Exact existing text to replace"),
      replacement: z.string().describe("Replacement text"),
      replaceAll: z
        .boolean()
        .default(false)
        .describe(
          "Replace every occurrence when true; otherwise requires a unique match",
        ),
    }),
    async execute({ path: filePath, target, replacement, replaceAll }, ctx) {
      ctx.signal?.throwIfAborted();
      const rootDir = resolveToolRoot(pinnedRootDir, ctx);
      const lexicalTarget = resolveInsideRoot(rootDir, filePath);
      const resolved = await assertExistingPathInsideRoot(
        rootDir,
        lexicalTarget,
        filePath,
      );

      if (target === replacement) {
        throw new Error(`Target and replacement text are identical in ${filePath}.`);
      }

      const raw = await fs.readFile(resolved);
      if (looksBinary(raw)) {
        throw new Error(`Cannot edit binary file "${filePath}".`);
      }

      const original = raw.toString("utf8");
      const occurrences = original.split(target).length - 1;

      if (occurrences === 0) {
        throw new Error(`Target text not found in ${filePath}`);
      }
      if (!replaceAll && occurrences > 1) {
        throw new Error(
          `Target text matched ${occurrences} times in ${filePath}. Provide more surrounding context or set replaceAll=true.`,
        );
      }

      const updated = replaceAll
        ? original.split(target).join(replacement)
        : original.replace(target, replacement);

      ctx.signal?.throwIfAborted();
      await fs.writeFile(resolved, updated, "utf8");
      const count = replaceAll ? occurrences : 1;
      return `Edited ${filePath} (${count} replacement${count === 1 ? "" : "s"})`;
    },
  });

  const grep = defineTool({
    name: "grep",
    access: "read",
    description:
      "Search for a substring across text files in the workspace and return matching file:line entries.",
    inputSchema: z.object({
      query: z.string().min(1).describe("Text substring to search for"),
      path: z
        .string()
        .default(".")
        .describe(
          "Relative directory or file path to search within (defaults to '.')",
        ),
      caseSensitive: z
        .boolean()
        .default(false)
        .describe("Match case exactly when true"),
    }),
    async execute({ query, path: startPath, caseSensitive }, ctx) {
      ctx.signal?.throwIfAborted();
      const rootDir = resolveToolRoot(pinnedRootDir, ctx);
      const realRoot = await fs.realpath(path.resolve(rootDir));
      const lexicalStart = resolveInsideRoot(rootDir, startPath);
      const startTarget = await assertExistingPathInsideRoot(
        rootDir,
        lexicalStart,
        startPath,
      );

      const needle = caseSensitive ? query : query.toLowerCase();
      const matches: string[] = [];

      async function walk(current: string): Promise<void> {
        ctx.signal?.throwIfAborted();
        if (matches.length >= MAX_GREP_MATCHES) return;
        const stat = await fs.stat(current);

        if (stat.isDirectory()) {
          const entries = await fs.readdir(current, { withFileTypes: true });
          for (const entry of entries.sort((a, b) =>
            a.name.localeCompare(b.name),
          )) {
            if (IGNORED_DIRS.has(entry.name)) continue;
            // Skip symlinks during recursive walk to prevent symlink cycles or escapes
            if (entry.isSymbolicLink()) continue;
            await walk(path.join(current, entry.name));
            if (matches.length >= MAX_GREP_MATCHES) return;
          }
          return;
        }

        if (stat.size > MAX_GREP_FILE_BYTES) return;

        const raw = await fs.readFile(current);
        if (looksBinary(raw)) return;

        const content = raw.toString("utf8");
        const relPath = path.relative(realRoot, current);
        const lines = content.split(/\r?\n/);
        for (let i = 0; i < lines.length; i++) {
          const line = lines[i] ?? "";
          const haystack = caseSensitive ? line : line.toLowerCase();
          if (haystack.includes(needle)) {
            matches.push(`${relPath}:${i + 1}: ${line.trim()}`);
            if (matches.length >= MAX_GREP_MATCHES) return;
          }
        }
      }

      await walk(startTarget);

      if (matches.length === 0) return `No matches found for "${query}".`;
      const suffix =
        matches.length >= MAX_GREP_MATCHES
          ? `\n... [stopped at ${MAX_GREP_MATCHES} matches]`
          : "";
      return `${matches.join("\n")}${suffix}`;
    },
  });

  const bash = defineTool({
    name: "bash",
    access: "shell",
    sandboxedShell: true,
    description:
      "Run a shell command via bash in the workspace (for listing directories, git, tests, builds, scripts, and CLI tools). Non-zero exit codes and timeouts return errors with captured output.",
    inputSchema: z.object({
      command: z.string().min(1).describe("Shell command to execute via bash"),
      cwd: z
        .string()
        .optional()
        .describe(
          "Optional subdirectory relative to the workspace root to run the command in",
        ),
      timeoutMs: z
        .number()
        .int()
        .min(100)
        .max(MAX_BASH_TIMEOUT_MS)
        .optional()
        .describe(
          `Optional command timeout in milliseconds (default ${DEFAULT_BASH_TIMEOUT_MS}, max ${MAX_BASH_TIMEOUT_MS})`,
        ),
    }),
    async execute({ command, cwd: subDir, timeoutMs }, ctx) {
      ctx.signal?.throwIfAborted();
      const lexicalRoot = path.resolve(resolveToolRoot(pinnedRootDir, ctx));
      const rootDir = await fs.realpath(lexicalRoot);
      let execCwd = rootDir;

      if (subDir) {
        const lexicalSubDir = resolveInsideRoot(lexicalRoot, subDir);
        const relativeSubDir = path.relative(lexicalRoot, lexicalSubDir);
        execCwd = await fs.realpath(path.join(rootDir, relativeSubDir));
        if (isRelativeOutsideRoot(rootDir, execCwd)) {
          throw new Error(`Path escapes workspace root via symlink: ${subDir}`);
        }
      }

      const stat = await fs.stat(execCwd);
      if (!stat.isDirectory()) {
        throw new Error(`bash cwd is not a directory: ${subDir ?? execCwd}`);
      }

      const launch = await prepareBashLaunch({
        command,
        cwd: execCwd,
        rootDir,
        mode: ctx.toolMode,
        requiresSandbox: ctx.shellSandbox === "required",
        signal: ctx.signal,
      });
      try {
        return await runBashCommand({
          launch,
          cwd: execCwd,
          timeoutMs: timeoutMs ?? DEFAULT_BASH_TIMEOUT_MS,
          signal: ctx.signal,
        });
      } finally {
        launch.cleanup?.();
      }
    },
  });

  return [readFile, writeFile, editFile, grep, bash];
}
