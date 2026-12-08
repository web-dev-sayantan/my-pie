import { execFile as execFileCb } from "node:child_process";
import fs from "node:fs/promises";
import path from "node:path";
import { promisify } from "node:util";
import { z } from "zod";
import type { ToolContext, ToolDefinition } from "./types.js";

const execFile = promisify(execFileCb);

const IGNORED_DIRS = new Set(["node_modules", ".git", "dist"]);
const MAX_READ_CHARS = 20_000;
const MAX_GREP_MATCHES = 100;
const MAX_DIFF_CHARS = 20_000;

/**
 * Helper to preserve strong inference between a tool's Zod schema and `execute`.
 */
export function defineTool<TInput>(
  tool: ToolDefinition<TInput>,
): ToolDefinition<TInput> {
  return tool;
}

/**
 * Convert a tool's Zod schema into a plain, provider-neutral JSON Schema object.
 * Each provider adapter wraps this in its own wire format.
 */
export function toToolJsonSchema(tool: ToolDefinition<any>): Record<string, unknown> {
  const jsonSchema = z.toJSONSchema(tool.inputSchema) as Record<string, unknown>;
  const { $schema: _ignored, ...plainSchema } = jsonSchema;
  return plainSchema;
}

function resolveInsideRoot(rootDir: string, relativePath: string): string {
  const resolvedRoot = path.resolve(rootDir);
  const target = path.resolve(resolvedRoot, relativePath);
  const rel = path.relative(resolvedRoot, target);

  if (rel.startsWith("..") || path.isAbsolute(rel)) {
    throw new Error(`Path escapes workspace root: ${relativePath}`);
  }
  return target;
}

function truncate(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  return `${text.slice(0, maxChars)}\n\n... [truncated at ${maxChars} chars]`;
}

function resolveToolRoot(
  pinnedRootDir: string | undefined,
  ctx?: ToolContext,
): string {
  return pinnedRootDir ?? ctx?.cwd ?? process.cwd();
}

async function runGit(
  rootDir: string,
  args: string[],
  signal?: AbortSignal,
): Promise<string> {
  const { stdout } = await execFile("git", args, {
    cwd: rootDir,
    maxBuffer: 2 * 1024 * 1024,
    signal,
  });
  return stdout.trim();
}

/**
 * Eager core coding tools: declared directly in `request.tools` from turn 1.
 * Small token footprint, cached once and read cheaply on every subsequent turn,
 * zero discovery latency, and native provider schema enforcement.
 *
 * When `pinnedRootDir` is omitted, each tool dynamically uses `ctx.cwd`,
 * allowing a single toolset to serve parallel sessions in different directories.
 */
export function createCoreTools(pinnedRootDir?: string): ToolDefinition<any>[] {
  const listFiles = defineTool({
    name: "list_files",
    description: "List files and directories inside a directory relative to the workspace root.",
    inputSchema: z.object({
      path: z
        .string()
        .default(".")
        .describe("Relative directory path to list (defaults to '.')"),
    }),
    async execute({ path: dirPath }, ctx) {
      const rootDir = resolveToolRoot(pinnedRootDir, ctx);
      const target = resolveInsideRoot(rootDir, dirPath);
      const entries = await fs.readdir(target, { withFileTypes: true });
      const lines = entries
        .filter((e) => !IGNORED_DIRS.has(e.name))
        .sort((a, b) => a.name.localeCompare(b.name))
        .map((e) => (e.isDirectory() ? `${e.name}/` : e.name));

      return lines.length > 0 ? lines.join("\n") : "(empty directory)";
    },
  });

  const readFile = defineTool({
    name: "read_file",
    description: "Read the UTF-8 contents of a file relative to the workspace root.",
    inputSchema: z.object({
      path: z.string().describe("Relative path to the file to read"),
    }),
    async execute({ path: filePath }, ctx) {
      const rootDir = resolveToolRoot(pinnedRootDir, ctx);
      const target = resolveInsideRoot(rootDir, filePath);
      const content = await fs.readFile(target, "utf8");
      return truncate(content, MAX_READ_CHARS);
    },
  });

  const grep = defineTool({
    name: "grep",
    description:
      "Search for a substring across text files in the workspace and return matching file:line entries.",
    inputSchema: z.object({
      query: z.string().min(1).describe("Text substring to search for"),
      path: z
        .string()
        .default(".")
        .describe("Relative directory or file path to search within (defaults to '.')"),
      caseSensitive: z
        .boolean()
        .default(false)
        .describe("Match case exactly when true"),
    }),
    async execute({ query, path: startPath, caseSensitive }, ctx) {
      const root = path.resolve(resolveToolRoot(pinnedRootDir, ctx));
      const startTarget = resolveInsideRoot(root, startPath);
      const needle = caseSensitive ? query : query.toLowerCase();
      const matches: string[] = [];

      async function walk(current: string): Promise<void> {
        ctx?.signal?.throwIfAborted();
        if (matches.length >= MAX_GREP_MATCHES) return;
        const stat = await fs.stat(current);

        if (stat.isDirectory()) {
          const entries = await fs.readdir(current, { withFileTypes: true });
          for (const entry of entries.sort((a, b) => a.name.localeCompare(b.name))) {
            if (IGNORED_DIRS.has(entry.name)) continue;
            await walk(path.join(current, entry.name));
            if (matches.length >= MAX_GREP_MATCHES) return;
          }
          return;
        }

        // Skip very large files (> 1 MB) during text search
        if (stat.size > 1_000_000) return;

        const content = await fs.readFile(current, "utf8");
        if (content.includes("\u0000")) return; // binary file

        const relPath = path.relative(root, current);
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

  const writeFile = defineTool({
    name: "write_file",
    description:
      "Create or overwrite a UTF-8 file relative to the workspace root (creates parent directories as needed).",
    inputSchema: z.object({
      path: z.string().describe("Relative path to write"),
      content: z.string().describe("Full UTF-8 content to write to the file"),
    }),
    async execute({ path: filePath, content }, ctx) {
      const rootDir = resolveToolRoot(pinnedRootDir, ctx);
      const target = resolveInsideRoot(rootDir, filePath);
      await fs.mkdir(path.dirname(target), { recursive: true });
      await fs.writeFile(target, content, "utf8");
      return `Wrote ${content.length} chars to ${filePath}`;
    },
  });

  const editFile = defineTool({
    name: "edit_file",
    description:
      "Replace an exact string inside a file relative to the workspace root. Fails if the target is missing or matches multiple times unless replaceAll is true.",
    inputSchema: z.object({
      path: z.string().describe("Relative path to the file to edit"),
      target: z.string().min(1).describe("Exact existing text to replace"),
      replacement: z.string().describe("Replacement text"),
      replaceAll: z
        .boolean()
        .default(false)
        .describe("Replace every occurrence when true; otherwise requires a unique match"),
    }),
    async execute({ path: filePath, target, replacement, replaceAll }, ctx) {
      const rootDir = resolveToolRoot(pinnedRootDir, ctx);
      const resolved = resolveInsideRoot(rootDir, filePath);
      const original = await fs.readFile(resolved, "utf8");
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

      await fs.writeFile(resolved, updated, "utf8");
      return `Edited ${filePath} (${replaceAll ? occurrences : 1} replacement${occurrences > 1 && replaceAll ? "s" : ""})`;
    },
  });

  return [listFiles, readFile, grep, writeFile, editFile];
}

/**
 * Example deferred tools (long-tail capabilities not needed on every turn).
 * Exposed via `tool_search` + `tool_call` so their schemas consume zero upfront
 * context tokens until the model explicitly asks for them.
 */
export function createDeferredTools(
  pinnedRootDir?: string,
): Array<{ tool: ToolDefinition<any>; category: string }> {
  const gitStatus = defineTool({
    name: "git_status",
    description: "Show concise git working tree status (`git status --short`).",
    inputSchema: z.object({}),
    async execute(_input, ctx) {
      const rootDir = resolveToolRoot(pinnedRootDir, ctx);
      const out = await runGit(rootDir, ["status", "--short"], ctx?.signal);
      return out || "(working tree clean)";
    },
  });

  const gitDiff = defineTool({
    name: "git_diff",
    description: "Show git diff for the workspace or a specific relative path.",
    inputSchema: z.object({
      path: z.string().optional().describe("Optional relative file or directory path"),
      staged: z.boolean().default(false).describe("Show staged changes (--cached) when true"),
    }),
    async execute({ path: targetPath, staged }, ctx) {
      const rootDir = resolveToolRoot(pinnedRootDir, ctx);
      const args = ["diff"];
      if (staged) args.push("--cached");
      if (targetPath) {
        resolveInsideRoot(rootDir, targetPath);
        args.push("--", targetPath);
      }
      const out = await runGit(rootDir, args, ctx?.signal);
      return out ? truncate(out, MAX_DIFF_CHARS) : "(no diff)";
    },
  });

  const gitLog = defineTool({
    name: "git_log",
    description: "Show recent git commit history (`git log --oneline`).",
    inputSchema: z.object({
      limit: z
        .number()
        .int()
        .min(1)
        .max(50)
        .default(10)
        .describe("Maximum number of commits to return (1-50)"),
    }),
    async execute({ limit }, ctx) {
      const rootDir = resolveToolRoot(pinnedRootDir, ctx);
      const out = await runGit(
        rootDir,
        ["log", "-n", String(limit), "--oneline"],
        ctx?.signal,
      );
      return out || "(no commits)";
    },
  });

  return [
    { tool: gitStatus, category: "git" },
    { tool: gitDiff, category: "git" },
    { tool: gitLog, category: "git" },
  ];
}

/** Backwards-compatible alias for core starter tools. */
export const createStarterTools = createCoreTools;
