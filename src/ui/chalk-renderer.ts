import { stripVTControlCharacters } from "node:util";
import chalk from "chalk";
import { createMarkdownStreamer, render } from "markdansi";
import type { ContextBreakdown } from "../context.js";
import type { SessionRecord } from "../store.js";
import type { ContextSnapshot, LoopEvent, TokenUsage } from "../types.js";
import type {
  BannerInfo,
  PromptContext,
  RenderModelsOptions,
  Renderer,
} from "./renderer.js";

export interface WritableOutput {
  readonly isTTY?: boolean;
  readonly columns?: number;
  write(chunk: string): unknown;
}

export interface ChalkRendererOptions {
  out?: WritableOutput;
  err?: WritableOutput;
  maxToolPreviewLines?: number;
  maxToolPreviewLineChars?: number;
}

function formatNumber(n: number): string {
  return n.toLocaleString("en-US");
}

function formatCompactTokens(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}

function formatToolArgs(input: unknown): string {
  if (input === null || input === undefined) return "";
  if (typeof input !== "object") return String(input);

  const entries = Object.entries(input as Record<string, unknown>);
  if (entries.length === 0) return "";

  const compact = entries
    .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
    .join(", ");

  return compact.length > 140 ? `${compact.slice(0, 140)}…` : compact;
}

function truncateLine(line: string, maxChars: number): string {
  return line.length <= maxChars ? line : `${line.slice(0, maxChars)}…`;
}

function formatToolOutputLines(
  rawOutput: string,
  maxLines: number,
  maxLineChars: number,
): { inline?: string; totalLines: number; previewLines: string[]; remainingLines: number } {
  const clean = stripVTControlCharacters(rawOutput).replace(/\r\n/g, "\n");
  if (!clean.trim()) {
    return { inline: "(empty)", totalLines: 0, previewLines: [], remainingLines: 0 };
  }

  const lines = clean.split("\n");
  // Drop a single trailing empty line produced by trailing newline at EOF
  if (lines.length > 1 && lines.at(-1) === "") {
    lines.pop();
  }

  if (lines.length === 1) {
    return {
      inline: truncateLine(lines[0] ?? "", maxLineChars),
      totalLines: 1,
      previewLines: [],
      remainingLines: 0,
    };
  }

  const previewLines = lines
    .slice(0, maxLines)
    .map((line) => truncateLine(line, maxLineChars));
  const remainingLines = Math.max(0, lines.length - maxLines);

  return {
    totalLines: lines.length,
    previewLines,
    remainingLines,
  };
}

function formatUsageLine(
  usage: TokenUsage,
  context?: ContextSnapshot,
): string {
  const parts = [
    chalk.dim(`in ${formatNumber(usage.inputTokens)}`),
    chalk.dim(`out ${formatNumber(usage.outputTokens)}`),
  ];

  if (usage.cacheReadTokens > 0 || usage.cacheWriteTokens > 0) {
    const readText = `cache read ${formatNumber(usage.cacheReadTokens)}`;
    parts.push(
      usage.cacheReadTokens > 0 ? chalk.green(readText) : chalk.dim(readText),
    );
    parts.push(chalk.dim(`cache write ${formatNumber(usage.cacheWriteTokens)}`));
  }

  if (context) {
    const ctxText = `ctx ${formatCompactTokens(context.usedTokens)}/${formatCompactTokens(context.limitTokens)} (${context.percent}%)`;
    const styledCtx =
      context.percent >= 80
        ? chalk.red(ctxText)
        : context.percent >= 65
          ? chalk.yellow(ctxText)
          : chalk.dim(ctxText);
    parts.push(styledCtx);
  }

  return `${chalk.dim("↳")} ${parts.join(chalk.dim(" · "))}`;
}

/**
 * Simple, readable chalk-based terminal renderer implementing `Renderer`.
 */
export function createChalkRenderer(
  options: ChalkRendererOptions = {},
): Renderer {
  const out = options.out ?? process.stdout;
  const err = options.err ?? process.stderr;
  const maxToolPreviewLines = options.maxToolPreviewLines ?? 3;
  const maxToolPreviewLineChars = options.maxToolPreviewLineChars ?? 140;
  const markdown = out.isTTY
    ? createMarkdownStreamer({
        render: (source) => render(stripVTControlCharacters(source), {
          width: out.columns ?? 80,
          color: chalk.level > 0,
          hyperlinks: false,
          codeBox: false,
          codeWrap: false,
        }),
      })
    : undefined;

  let streamedTextInIteration = false;

  const writeLine = (stream: WritableOutput, line = "") => {
    stream.write(`${line}\n`);
  };

  /** Finish assistant output before printing a tool, status, or prompt. */
  const flushStreamLine = () => {
    if (streamedTextInIteration) {
      streamedTextInIteration = false;
      if (markdown) {
        const tail = markdown.finish();
        markdown.reset();
        if (tail) out.write(tail);
      } else {
        writeLine(out);
      }
    }
  };

  return {
    promptLabel(context?: PromptContext): string {
      const base = `${chalk.bold.cyan("you")} ${chalk.dim("›")} `;
      if (!context) return base;
      return `${chalk.dim(`${context.providerId}:${context.model}`)}\n${base}`;
    },

    renderBanner(info: BannerInfo): void {
      flushStreamLine();
      const title = chalk.bold.white("my-pie");
      const metaParts = [
        ...(info.sessionId
          ? [`${chalk.dim("session:")} ${chalk.magenta(info.sessionId)}`]
          : []),
        `${chalk.dim("provider:")} ${chalk.cyan(info.providerId)}`,
        `${chalk.dim("model:")} ${chalk.white(info.model)}`,
        `${chalk.dim("cache:")} ${info.promptCaching ? chalk.green("on") : chalk.yellow("off")}`,
        `${chalk.dim("ctx:")} ${chalk.white(formatCompactTokens(info.contextWindow))}`,
        `${chalk.dim("tools:")} ${chalk.white(String(info.exposedToolCount))}`,
      ];
      const meta = metaParts.join(chalk.dim("  |  "));

      writeLine(out, `\n${title}  ${meta}`);
      if (info.cwd || info.title) {
        const details: string[] = [];
        if (info.title) details.push(`${chalk.dim("title:")} ${info.title}`);
        if (info.cwd) details.push(`${chalk.dim("cwd:")} ${chalk.dim(info.cwd)}`);
        writeLine(out, `  ${details.join(chalk.dim("  |  "))}`);
      }
      writeLine(
        out,
        chalk.dim(
          "Commands: /sessions · /new [cwd] · /resume <id> · /title <text> · /use [provider] [model] · /model [name] · /models [--all|filter] · /context [size] · /compact [--summarize] · /restore · /cache on|off · /clear · /exit",
        ),
      );
      writeLine(out, chalk.dim("─".repeat(72)));
      writeLine(out);
    },

    renderEvent(event: LoopEvent): void {
      switch (event.type) {
        case "iteration_start":
          flushStreamLine();
          break;

        case "text_delta":
          if (!event.text) break;
          if (!streamedTextInIteration) {
            out.write(`\n${chalk.bold.green("assistant")} ${chalk.dim("›")}${markdown ? "\n" : " "}`);
            streamedTextInIteration = true;
          }
          const text = markdown ? markdown.push(event.text) : event.text;
          if (text) out.write(text);
          break;

        case "tool_start": {
          flushStreamLine();
          const args = formatToolArgs(event.input);
          const formattedArgs = args ? ` ${chalk.dim(`(${args})`)}` : "";
          writeLine(
            out,
            `\n  ${chalk.yellow("▸")} ${chalk.bold.yellow(event.name)}${formattedArgs}`,
          );
          break;
        }

        case "tool_end": {
          flushStreamLine();
          const icon = event.isError ? chalk.red("✗") : chalk.green("✓");
          const name = event.isError
            ? chalk.red(event.name)
            : chalk.dim(event.name);
          const styleText = event.isError ? chalk.red : chalk.dim;
          const formatted = formatToolOutputLines(
            event.output,
            maxToolPreviewLines,
            maxToolPreviewLineChars,
          );

          if (formatted.inline !== undefined) {
            writeLine(
              out,
              `  ${icon} ${name} ${chalk.dim("→")} ${styleText(formatted.inline)}`,
            );
            break;
          }

          writeLine(
            out,
            `  ${icon} ${name} ${chalk.dim(`(${formatNumber(formatted.totalLines)} lines)`)}`,
          );
          for (const line of formatted.previewLines) {
            writeLine(out, `    ${chalk.dim("│")} ${styleText(line)}`);
          }
          if (formatted.remainingLines > 0) {
            writeLine(
              out,
              `    ${chalk.dim(`… (+${formatNumber(formatted.remainingLines)} more lines)`)}`,
            );
          }
          break;
        }

        case "compaction": {
          flushStreamLine();
          const details: string[] = [];
          if (event.clearedToolResults > 0) {
            details.push(`cleared ${event.clearedToolResults} tool outputs`);
          }
          if (event.summarizedMessages > 0) {
            details.push(`summarized ${event.summarizedMessages} messages`);
          }
          const detailText = details.length > 0 ? ` (${details.join(", ")})` : "";
          writeLine(
            out,
            `\n  ${chalk.magenta("⚡")} ${chalk.magenta(`compacted [${event.stage}]`)} ${chalk.dim(`${formatCompactTokens(event.beforeTokens)} → ${formatCompactTokens(event.afterTokens)} tokens${detailText}`)}`,
          );
          break;
        }

        case "turn_end":
          flushStreamLine();
          writeLine(out, `  ${formatUsageLine(event.usage, event.context)}`);
          break;

        case "max_iterations":
          flushStreamLine();
          writeLine(
            out,
            `\n${chalk.yellow("⚠")} ${chalk.yellow(`Stopped after reaching maxIterations (${event.iterations}).`)}`,
          );
          break;
      }
    },

    renderModels(
      providerId: string,
      models: string[],
      activeModel: string,
      options?: RenderModelsOptions,
    ): void {
      flushStreamLine();
      if (models.length === 0) {
        this.renderInfo(`No models returned by ${providerId}.`);
        return;
      }

      const allowedModelIds = options?.allowedModelIds;
      const source = options?.source ?? "live";
      const filter = options?.filter?.trim();
      const showAll = Boolean(options?.showAll || filter);

      const matched = filter
        ? (() => {
            const tokens = filter.toLowerCase().split(/\s+/).filter(Boolean);
            return models.filter((id) => {
              const lower = id.toLowerCase();
              return tokens.every((tok) => lower.includes(tok));
            });
          })()
        : models;

      if (matched.length === 0) {
        this.renderInfo(`No models matching "${filter}" on ${providerId}.`);
        return;
      }

      // Pin configured/allowed models to the top when a provider returns hundreds
      // (e.g. OpenRouter) so exact allowed IDs are always immediately visible.
      const ordered = allowedModelIds
        ? [
            ...matched.filter((id) => allowedModelIds.has(id)),
            ...matched.filter((id) => !allowedModelIds.has(id)),
          ]
        : matched;

      const limit = showAll ? ordered.length : 30;
      const allowedCount = allowedModelIds
        ? models.filter((id) => allowedModelIds.has(id)).length
        : undefined;

      let summary: string;
      if (source === "configured") {
        summary = `${models.length} configured in models.json`;
      } else if (allowedCount !== undefined) {
        summary = `${models.length} live · ${allowedCount} enabled in models.json`;
      } else {
        summary = `${models.length} total`;
      }
      if (filter) {
        summary += ` · ${matched.length} matching "${filter}"`;
      }

      const heading =
        source === "configured"
          ? `Configured models on ${providerId}`
          : `Available models on ${providerId}`;

      writeLine(out, `\n${chalk.bold(heading)} ${chalk.dim(`(${summary})`)}`);
      for (const id of ordered.slice(0, limit)) {
        const isActive = id === activeModel;
        const isAllowed = allowedModelIds ? allowedModelIds.has(id) : true;
        if (isActive) {
          const tag =
            allowedModelIds && !isAllowed
              ? ` ${chalk.yellow("[active · not in models.json]")}`
              : ` ${chalk.green("[active]")}`;
          writeLine(out, `  ${chalk.green("●")} ${chalk.bold.white(id)}${tag}`);
        } else if (allowedModelIds && isAllowed) {
          writeLine(
            out,
            `  ${chalk.cyan("◆")} ${chalk.white(id)} ${chalk.cyan("[enabled]")}`,
          );
        } else {
          writeLine(out, `  ${chalk.dim("○")} ${chalk.dim(id)}`);
        }
      }
      if (ordered.length > limit) {
        writeLine(
          out,
          chalk.dim(
            `  … and ${ordered.length - limit} more (use /models --all or /models <filter>)`,
          ),
        );
      }
      writeLine(out);
    },

    renderSessions(sessions: SessionRecord[], activeSessionId?: string): void {
      flushStreamLine();
      if (sessions.length === 0) {
        this.renderInfo("No saved sessions yet.");
        return;
      }

      writeLine(
        out,
        `\n${chalk.bold("Saved sessions")} ${chalk.dim(`(${sessions.length})`)}`,
      );
      for (const s of sessions) {
        const isActive = s.id === activeSessionId;
        const marker = isActive ? chalk.green("●") : chalk.dim("○");
        const idText = isActive ? chalk.bold.magenta(s.id) : chalk.magenta(s.id);
        const statusBadge =
          s.status === "running"
            ? ` ${chalk.yellow("[running]")}`
            : s.status === "error"
              ? ` ${chalk.red("[error]")}`
              : "";
        const titleText = isActive ? chalk.bold.white(s.title) : chalk.white(s.title);
        const meta = chalk.dim(
          `${s.providerId}:${s.model} · ${s.messageCount} msgs · ${s.updatedAt.slice(0, 19).replace("T", " ")}Z`,
        );
        writeLine(out, `  ${marker} ${idText}${statusBadge}  ${titleText}`);
        writeLine(out, `      ${meta}`);
      }
      writeLine(out);
    },

    renderContext(info: ContextBreakdown, thresholdRatio: number): void {
      flushStreamLine();
      const barWidth = 24;
      const filled = Math.min(
        barWidth,
        Math.round((info.percent / 100) * barWidth),
      );
      const barColor =
        info.percent >= 80
          ? chalk.red
          : info.percent >= 65
            ? chalk.yellow
            : chalk.green;
      const bar = `${barColor("█".repeat(filled))}${chalk.dim("░".repeat(barWidth - filled))}`;

      writeLine(
        out,
        `\n${chalk.bold("Context Window")}  ${bar}  ${barColor(`${info.percent}%`)} ${chalk.dim(`(${formatCompactTokens(info.totalTokens)} / ${formatCompactTokens(info.limitTokens)})`)}`,
      );
      writeLine(
        out,
        `  ${chalk.dim("system:")} ~${formatCompactTokens(info.systemTokens)}   ${chalk.dim("tools:")} ~${formatCompactTokens(info.toolTokens)}   ${chalk.dim("messages:")} ~${formatCompactTokens(info.messageTokens)}`,
      );
      writeLine(
        out,
        `  ${chalk.dim("auto-compact at:")} ${Math.round(thresholdRatio * 100)}%   ${chalk.dim("source:")} ${info.source}`,
      );
      if (info.compactions.count > 0) {
        const restoreHint = info.canRestore
          ? `   ${chalk.dim("(/restore available)")}`
          : "";
        writeLine(
          out,
          `  ${chalk.dim("compactions:")} ${info.compactions.count}   ${chalk.dim("saved:")} ~${formatCompactTokens(info.compactions.tokensSaved)} tokens   ${chalk.dim("cleared tools:")} ${info.compactions.clearedToolResults}${restoreHint}`,
        );
      }
      writeLine(out);
    },

    renderInfo(message: string): void {
      flushStreamLine();
      writeLine(out, `${chalk.dim("•")} ${chalk.dim(message)}\n`);
    },

    renderError(message: string): void {
      flushStreamLine();
      writeLine(
        err,
        `\n${chalk.bold.red("error")} ${chalk.dim("›")} ${chalk.red(message)}\n`,
      );
    },

    renderTurnSeparator(): void {
      flushStreamLine();
      writeLine(out);
    },
  };
}
