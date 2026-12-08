import { z } from "zod";
import {
  createCoreTools,
  createDeferredTools,
  defineTool,
  toToolJsonSchema,
} from "./tools.js";
import type { ToolDefinition } from "./types.js";

interface DeferredEntry {
  tool: ToolDefinition<any>;
  category: string;
}

/**
 * Hybrid tool registry implementing "Eager Core + Deferred Long Tail".
 *
 * - Eager tools are declared directly in `request.tools` from turn 1.
 * - Deferred tools are hidden behind two tiny meta-tools (`tool_search` and
 *   `tool_call`). Because `request.tools` never mutates mid-conversation,
 *   provider prompt caches stay 100% intact when the model discovers tools.
 *
 * Notice: `src/loop.ts` doesn't need any special logic for deferred tools —
 * `tool_search` and `tool_call` are ordinary `ToolDefinition`s.
 */
export class ToolRegistry {
  private readonly eagerTools: ToolDefinition<any>[] = [];
  private readonly deferredEntries = new Map<string, DeferredEntry>();

  eager(tool: ToolDefinition<any>): this {
    this.assertUniqueName(tool.name);
    this.eagerTools.push(tool);
    return this;
  }

  deferred(tool: ToolDefinition<any>, category = "general"): this {
    this.assertUniqueName(tool.name);
    this.deferredEntries.set(tool.name, { tool, category });
    return this;
  }

  private assertUniqueName(name: string): void {
    if (
      this.eagerTools.some((t) => t.name === name) ||
      this.deferredEntries.has(name) ||
      name === "tool_search" ||
      name === "tool_call"
    ) {
      throw new Error(`Duplicate or reserved tool name: "${name}"`);
    }
  }

  /**
   * Short, deterministic summary for the system prompt so the model knows
   * what deferred categories exist without paying for full JSON schemas upfront.
   */
  deferredSummary(): string {
    if (this.deferredEntries.size === 0) return "";

    const byCategory = new Map<string, string[]>();
    for (const { tool, category } of this.deferredEntries.values()) {
      const list = byCategory.get(category) ?? [];
      list.push(tool.name);
      byCategory.set(category, list);
    }

    const lines = [...byCategory.entries()]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([cat, names]) => `- ${cat}: ${names.sort().join(", ")}`);

    return [
      "Additional deferred tools are available via `tool_search` (to inspect their input schema) and `tool_call` (to invoke them):",
      ...lines,
    ].join("\n");
  }

  /**
   * Build the immutable tool list to pass to `runAgentLoop`.
   * Deterministic ordering preserves prefix prompt caching across turns.
   */
  toLoopTools(): ToolDefinition<any>[] {
    if (this.deferredEntries.size === 0) {
      return [...this.eagerTools];
    }

    const toolSearch = defineTool({
      name: "tool_search",
      description:
        "Search deferred tools by keyword, category, or exact name (or pass '*' to list all) and return their descriptions and JSON input schemas.",
      inputSchema: z.object({
        query: z
          .string()
          .describe(
            "Keyword, category, exact tool name, or '*' to list all deferred tools",
          ),
      }),
      execute: ({ query }) => {
        const needle = query.trim().toLowerCase();
        const matches = [...this.deferredEntries.values()].filter(
          ({ tool, category }) => {
            if (!needle || needle === "*") return true;
            return (
              tool.name.toLowerCase().includes(needle) ||
              tool.description.toLowerCase().includes(needle) ||
              category.toLowerCase().includes(needle)
            );
          },
        );

        if (matches.length === 0) {
          const categories = [
            ...new Set([...this.deferredEntries.values()].map((e) => e.category)),
          ].sort();
          return `No deferred tools matched "${query}". Available categories: ${categories.join(", ")}`;
        }

        const payload = matches.map(({ tool, category }) => ({
          name: tool.name,
          category,
          description: tool.description,
          input_schema: toToolJsonSchema(tool),
        }));

        return JSON.stringify(payload, null, 2);
      },
    });

    const toolCall = defineTool({
      name: "tool_call",
      description:
        "Invoke a deferred tool by exact name. Call `tool_search` first if you need its argument schema.",
      inputSchema: z.object({
        name: z.string().describe("Exact name of the deferred tool to invoke"),
        arguments: z
          .record(z.string(), z.unknown())
          .default({})
          .describe("JSON arguments object matching the deferred tool's schema"),
      }),
      execute: async ({ name, arguments: rawArgs }, ctx) => {
        const entry = this.deferredEntries.get(name);
        if (!entry) {
          throw new Error(
            `Unknown deferred tool "${name}". Use tool_search to see available deferred tools.`,
          );
        }

        const parsed = entry.tool.inputSchema.safeParse(rawArgs);
        if (!parsed.success) {
          throw new Error(
            `Invalid arguments for deferred tool "${name}": ${parsed.error.message}`,
          );
        }

        return entry.tool.execute(parsed.data, ctx);
      },
    });

    return [...this.eagerTools, toolSearch, toolCall];
  }
}

/**
 * Convenience builder for the default hybrid toolset:
 *   - Eager core coding tools (`list_files`, `read_file`, `grep`, `write_file`, `edit_file`)
 *   - Deferred long-tail tools (`git_status`, `git_diff`, `git_log`) behind `tool_search`/`tool_call`
 */
export function createDefaultToolRegistry(
  pinnedRootDir?: string,
): ToolRegistry {
  const registry = new ToolRegistry();
  for (const tool of createCoreTools(pinnedRootDir)) {
    registry.eager(tool);
  }
  for (const { tool, category } of createDeferredTools(pinnedRootDir)) {
    registry.deferred(tool, category);
  }
  return registry;
}
