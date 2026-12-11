import {
  closeSync,
  constants,
  fstatSync,
  lstatSync,
  openSync,
  readSync,
  realpathSync,
} from "node:fs";
import path from "node:path";

const maxFileBytes = 8 * 1024;
const maxTotalBytes = 24 * 1024;

export interface ProjectInstructionSource {
  path: string;
  truncated: boolean;
  skipped?: string;
}

/** Physical working directory through its closest Git root, deepest first. */
export function workspaceDirectories(cwd: string): string[] {
  const directories: string[] = [];
  let current = realpathSync(cwd);
  while (true) {
    directories.push(current);
    const git = lstatSync(path.join(current, ".git"), { throwIfNoEntry: false });
    if (git?.isFile() || git?.isDirectory()) return directories;
    const parent = path.dirname(current);
    if (parent === current) return directories.slice(0, 1);
    current = parent;
  }
}

/** Load only regular files inside the nearest Git root, or inside cwd outside Git. */
export function loadProjectInstructions(cwd: string): {
  root: string;
  sources: ProjectInstructionSource[];
  prompt: string;
} {
  let directories: string[];
  try {
    directories = workspaceDirectories(cwd);
  } catch {
    return { root: cwd, sources: [], prompt: "" };
  }
  const root = directories.at(-1)!;
  let bytesLeft = maxTotalBytes;
  const sources: ProjectInstructionSource[] = [];
  const sections: string[] = [];

  // Reserve space for the most specific guidance first, then present it last.
  for (const directory of directories) {
    const file = path.join(directory, "AGENTS.md");
    const source: ProjectInstructionSource = { path: path.relative(root, file), truncated: false };
    let fd: number | undefined;
    try {
      const stat = lstatSync(file, { throwIfNoEntry: false });
      if (!stat) continue;
      if (!stat.isFile() || realpathSync(directory) !== directory) {
        source.skipped = "Expected a regular file inside the workspace.";
      } else {
        fd = openSync(file, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
        if (!fstatSync(fd).isFile() || realpathSync(directory) !== directory) {
          source.skipped = "Expected a regular file inside the workspace.";
        } else {
          const budget = Math.min(maxFileBytes, bytesLeft);
          const bytes = Buffer.alloc(budget + 1);
          const count = readSync(fd, bytes, 0, bytes.length, 0);
          source.truncated = count > budget;
          bytesLeft -= Math.min(count, budget);
          const text = new TextDecoder().decode(bytes.subarray(0, Math.min(count, budget)), {
            stream: source.truncated,
          }).trim();
          if (text) sections.push(`### ${source.path}\n${text}${source.truncated ? "\n[Instructions truncated]" : ""}`);
        }
      }
    } catch {
      source.skipped = "The instruction file could not be read.";
    } finally {
      if (fd !== undefined) closeSync(fd);
    }
    sources.push(source);
  }

  return {
    root,
    sources: sources.reverse(),
    prompt: sections.length ? [
      "## Project instructions",
      "When project instructions conflict, follow the more specific file shown later. Tool access is set by the session policy.",
      ...sections.reverse(),
    ].join("\n\n") : "",
  };
}
