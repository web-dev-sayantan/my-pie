import { z } from "zod";
import { createCoreTools, defineTool, toToolJsonSchema } from "./tools.js";
import type {
  ExecutableToolDefinition,
  RoutedToolDefinition,
  ToolDefinition,
} from "./types.js";

interface DeferredEntry {
  tool: ExecutableToolDefinition<any>;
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
 * The dispatcher uses a generic route to resolve `tool_call`.
 */
export class ToolRegistry {
  private readonly eagerTools: ExecutableToolDefinition<any>[] = [];
  private readonly deferredEntries = new Map<string, DeferredEntry>();

  eager(tool: ExecutableToolDefinition<any>): this {
    this.assertUniqueName(tool.name);
    this.eagerTools.push(tool);
    return this;
  }

  deferred(tool: ExecutableToolDefinition<any>, category = "general"): this {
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
      access: "read",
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

    const toolCallSchema = z.object({
      name: z.string().describe("Exact name of the deferred tool to invoke"),
      arguments: z
        .record(z.string(), z.unknown())
        .default({})
        .describe("JSON arguments object matching the deferred tool's schema"),
    });
    const toolCall: RoutedToolDefinition<z.output<typeof toolCallSchema>> = {
      name: "tool_call",
      description:
        "Invoke a deferred tool by exact name. Call `tool_search` first if you need its argument schema.",
      inputSchema: toolCallSchema,
      resolve: ({ name, arguments: rawArgs }) => {
        const entry = this.deferredEntries.get(name);
        if (!entry) {
          throw new Error(
            `Unknown deferred tool "${name}". Use tool_search to see available deferred tools.`,
          );
        }

        return { tool: entry.tool, input: rawArgs };
      },
    };

    return [...this.eagerTools, toolSearch, toolCall];
  }
}

/**
 * Convenience builder for the default 5-tool coding core:
 *   - Eager core tools (`read_file`, `write_file`, `edit_file`, `grep`, `bash`)
 *   - Zero default deferred tools (so `toLoopTools()` exposes strictly the 5 core
 *     tools without `tool_search`/`tool_call` overhead until MCP/external tools
 *     are registered via `.deferred(...)`).
 */
export function createDefaultToolRegistry(
  pinnedRootDir?: string,
): ToolRegistry {
  const registry = new ToolRegistry();
  for (const tool of createCoreTools(pinnedRootDir)) {
    registry.eager(tool);
  }
  return registry;
}
