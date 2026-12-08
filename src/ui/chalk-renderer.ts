import { stripVTControlCharacters } from "node:util";
import chalk from "chalk";
import type { LoopEvent, TokenUsage } from "../types.js";
import type { BannerInfo, Renderer } from "./renderer.js";

export interface WritableOutput {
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

function formatUsageLine(usage: TokenUsage): string {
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

  let streamedTextInIteration = false;

  const writeLine = (stream: WritableOutput, line = "") => {
    stream.write(`${line}\n`);
  };

  /** Ensure any in-progress streamed text line is closed before other output starts. */
  const flushStreamLine = () => {
    if (streamedTextInIteration) {
      writeLine(out);
      streamedTextInIteration = false;
    }
  };

  return {
    promptLabel(): string {
      return `${chalk.bold.cyan("you")} ${chalk.dim("›")} `;
    },

    renderBanner(info: BannerInfo): void {
      flushStreamLine();
      const title = chalk.bold.white("my-pie");
      const meta = [
        `${chalk.dim("provider:")} ${chalk.cyan(info.providerId)}`,
        `${chalk.dim("model:")} ${chalk.white(info.model)}`,
        `${chalk.dim("cache:")} ${info.promptCaching ? chalk.green("on") : chalk.yellow("off")}`,
        `${chalk.dim("tools:")} ${chalk.white(String(info.exposedToolCount))}`,
      ].join(chalk.dim("  |  "));

      writeLine(out, `\n${title}  ${meta}`);
      writeLine(
        out,
        chalk.dim(
          "Commands: /use <provider> [model] · /models · /model <name> · /cache on|off · /clear · /exit",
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
          if (!streamedTextInIteration) {
            out.write(`\n${chalk.bold.green("assistant")} ${chalk.dim("›")} `);
            streamedTextInIteration = true;
          }
          out.write(event.text);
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

        case "turn_end":
          flushStreamLine();
          writeLine(out, `  ${formatUsageLine(event.usage)}`);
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
    ): void {
      flushStreamLine();
      if (models.length === 0) {
        this.renderInfo(`No models returned by ${providerId}.`);
        return;
      }

      const limit = 30;
      writeLine(
        out,
        `\n${chalk.bold(`Available models on ${providerId}`)} ${chalk.dim(`(${models.length} total)`)}`,
      );
      for (const id of models.slice(0, limit)) {
        if (id === activeModel) {
          writeLine(out, `  ${chalk.green("●")} ${chalk.bold.white(id)}`);
        } else {
          writeLine(out, `  ${chalk.dim("○")} ${id}`);
        }
      }
      if (models.length > limit) {
        writeLine(out, chalk.dim(`  … and ${models.length - limit} more`));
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
