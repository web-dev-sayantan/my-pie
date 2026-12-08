import "dotenv/config";
import path from "node:path";
import readline from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import { fileURLToPath } from "node:url";
import chalk from "chalk";
import { runAgentLoop } from "../src/loop.js";
import { createProviderById } from "../src/providers/registry.js";
import { createDefaultToolRegistry } from "../src/tool-registry.js";
import type {
  LLMProvider,
  Message,
  ModelTurnRequest,
  ProviderStreamEvent,
} from "../src/types.js";

const DEMO_DIR = path.dirname(fileURLToPath(import.meta.url));
const SANDBOX_CWD = path.join(DEMO_DIR, "sandbox-app");
const DEFAULT_MODEL = process.env.MODEL || "Qwen3.6-35B-A3B";
const DEFAULT_PROVIDER = process.env.PROVIDER || "omlx";
const DEFAULT_PROMPT =
  "Read app.js and explain in 2 short plain-English sentences why picking a tip makes the total go down. Do not edit any files.";

interface XRayOptions {
  providerId: string;
  model: string;
  prompt: string;
  stepMode: boolean;
  mock: boolean;
}

function parseArgs(argv: string[]): XRayOptions {
  const opts: XRayOptions = {
    providerId: DEFAULT_PROVIDER,
    model: DEFAULT_MODEL,
    prompt: DEFAULT_PROMPT,
    stepMode: false,
    mock: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === "--") continue;
    if (arg === "--step") {
      opts.stepMode = true;
    } else if (arg === "--mock") {
      opts.mock = true;
    } else if (arg === "--provider") {
      opts.providerId = argv[++i] ?? opts.providerId;
    } else if (arg === "--model") {
      opts.model = argv[++i] ?? opts.model;
    } else if (arg === "--prompt") {
      opts.prompt = argv[++i] ?? opts.prompt;
    }
  }
  return opts;
}

function summarizeMessageForAudience(msg: Message, index: number): string {
  const n = index + 1;
  if (msg.role === "user") {
    const preview =
      msg.content.length > 76 ? `${msg.content.slice(0, 73)}...` : msg.content;
    return `  ${chalk.dim(`${n}.`)} ${chalk.cyan("You:")} "${preview}"`;
  }
  if (msg.role === "assistant") {
    if (msg.toolCalls.length > 0) {
      const calls = msg.toolCalls
        .map((c) => `${c.name}(${JSON.stringify(c.input)})`)
        .join(", ");
      return `  ${chalk.dim(`${n}.`)} ${chalk.yellow("Brain:")} asked laptop to run ${chalk.bold(calls)}`;
    }
    const preview =
      msg.text.length > 76 ? `${msg.text.slice(0, 73)}...` : msg.text;
    return `  ${chalk.dim(`${n}.`)} ${chalk.yellow("Brain:")} "${preview}"`;
  }
  const summary = msg.results
    .map((r) => {
      const chars =
        typeof r.output === "string" ? r.output.length : JSON.stringify(r.output).length;
      return `${r.name} -> ${chars} chars`;
    })
    .join(", ");
  return `  ${chalk.dim(`${n}.`)} ${chalk.green("Laptop result:")} ${summary}`;
}

function createMockProvider(): LLMProvider {
  let callCount = 0;
  return {
    id: "omlx-mock",
    async *streamTurn(_request: ModelTurnRequest): AsyncGenerator<ProviderStreamEvent> {
      callCount++;
      if (callCount === 1) {
        yield {
          type: "response_complete",
          assistantMessage: {
            role: "assistant",
            text: "",
            toolCalls: [
              {
                id: "xray_call_1",
                name: "read_file",
                input: { path: "app.js", offset: 1, limit: 25 },
              },
            ],
          },
          stopReason: "tool_use",
          usage: {
            inputTokens: 420,
            promptTokens: 420,
            outputTokens: 28,
            cacheReadTokens: 0,
            cacheWriteTokens: 0,
          },
        };
        return;
      }

      const answer =
        "In app.js, calculateSummary() writes `subtotal - tipAmount` instead of `subtotal + tipAmount`, so adding a higher tip actually subtracts money from the bill. Flipping that minus sign to a plus fixes the total immediately.";
      for (const word of answer.split(" ")) {
        yield { type: "text_delta", text: `${word} ` };
      }
      yield {
        type: "response_complete",
        assistantMessage: {
          role: "assistant",
          text: answer,
          toolCalls: [],
        },
        stopReason: "end_turn",
        usage: {
          inputTokens: 890,
          promptTokens: 890,
          outputTokens: 52,
          cacheReadTokens: 420,
          cacheWriteTokens: 0,
        },
      };
    },
  };
}

function wrapWithXRay(
  inner: LLMProvider,
  pause: (label: string) => Promise<void>,
): LLMProvider {
  let callNumber = 0;
  return {
    id: inner.id,
    async *streamTurn(request: ModelTurnRequest): AsyncGenerator<ProviderStreamEvent> {
      callNumber++;
      console.log("");
      console.log(
        chalk.bgBlue.white.bold(
          ` STEP ${callNumber}A · HARNESS -> BRAIN (Stateless API Call #${callNumber}) `,
        ),
      );
      console.log(
        chalk.dim(
          callNumber === 1
            ? "  Reminder: The AI has ZERO memory and CANNOT see your files. We hand it:"
            : "  Notice! The AI forgot Call #1. We quietly re-send the ENTIRE script from line 1:",
        ),
      );
      console.log(
        chalk.dim(
          `  • System rules + ${request.tools.length} tool descriptions (${request.tools.map((t) => t.name).join(", ")})`,
        ),
      );
      console.log(
        chalk.dim(`  • Full message history (${request.messages.length} item${request.messages.length === 1 ? "" : "s"}):`),
      );
      for (let i = 0; i < request.messages.length; i++) {
        console.log(summarizeMessageForAudience(request.messages[i]!, i));
      }

      await pause("Send this stack to the local brain");

      console.log("");
      console.log(
        chalk.bgYellow.black.bold(
          ` STEP ${callNumber}B · BRAIN -> HARNESS (Just Text Output!) `,
        ),
      );

      let streamed = false;
      for await (const event of inner.streamTurn(request)) {
        if (event.type === "text_delta") {
          if (!streamed) {
            process.stdout.write("  ");
            streamed = true;
          }
          process.stdout.write(chalk.white(event.text));
        } else if (event.type === "response_complete") {
          if (streamed) console.log("");
          if (event.stopReason === "tool_use" && event.assistantMessage.toolCalls.length > 0) {
            console.log(
              chalk.yellow(
                "  The brain did NOT touch your disk. It just handed back a sticky note:",
              ),
            );
            for (const call of event.assistantMessage.toolCalls) {
              console.log(
                `  ${chalk.bold.yellow("Sticky note:")} ${chalk.cyan(call.name)}(${chalk.white(JSON.stringify(call.input))})`,
              );
            }
            console.log(
              `  ${chalk.bold("stop_reason:")} ${chalk.bgYellow.black(' "tool_use" ')} ${chalk.dim("<- This single string keeps the while loop spinning!")}`,
            );
          } else {
            console.log(
              `  ${chalk.bold("stop_reason:")} ${chalk.bgGreen.black(' "end_turn" ')} ${chalk.dim("<- No tools requested. The while loop exits!")}`,
            );
          }

          if (event.usage.cacheReadTokens > 0) {
            console.log(
              chalk.green(
                `  KV-cache reuse: ${event.usage.cacheReadTokens} tokens already read -> instant prefill!`,
              ),
            );
          }
        }
        yield event;
      }
    },
  };
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const rl = opts.stepMode ? readline.createInterface({ input, output }) : null;

  const pause = async (label: string) => {
    if (!rl) return;
    await rl.question(chalk.dim(`\n  [Press Enter -> ${label}] `));
  };

  console.log("");
  console.log(chalk.bold.cyan("================================================================"));
  console.log(chalk.bold.white("  GLASS BOX X-RAY — Peeling the Magic Off a Coding Harness"));
  console.log(chalk.bold.cyan("================================================================"));
  console.log(
    `  Runtime: ${chalk.bold(opts.mock ? "Offline Mock (deterministic)" : `${opts.providerId} · ${opts.model}`)}`,
  );
  console.log(`  Folder:  ${chalk.dim(SANDBOX_CWD)}`);
  console.log(
    `  Cloud:   ${chalk.green.bold("0 calls")}   Cost: ${chalk.green.bold("$0.00")}   Engine: ${chalk.dim("src/loop.ts (real my-pie core)")}`,
  );
  console.log(chalk.bold.cyan("================================================================"));

  const baseProvider = opts.mock
    ? createMockProvider()
    : createProviderById(opts.providerId, process.env).provider;
  const provider = wrapWithXRay(baseProvider, pause);
  const registry = createDefaultToolRegistry();
  const tools = registry.toLoopTools();

  const messages: Message[] = [{ role: "user", content: opts.prompt }];
  const system =
    "You are inside a live Glass Box demo showing how coding agents work. Keep your final explanation crisp, friendly, and 2 sentences max. Never edit files unless explicitly asked.";

  let iterations = 0;
  let toolExecutions = 0;

  try {
    for await (const event of runAgentLoop({
      provider,
      model: opts.model,
      system,
      messages,
      tools,
      cwd: SANDBOX_CWD,
      maxIterations: 6,
      promptCaching: true,
    })) {
      if (event.type === "iteration_start") {
        iterations = event.iteration;
      } else if (event.type === "tool_start") {
        toolExecutions++;
        await pause(`Let YOUR LAPTOP execute ${event.name}()`);
        console.log("");
        console.log(
          chalk.bgGreen.black.bold(
            ` HARNESS HANDS · YOUR LAPTOP RUNS ${event.name}() (NOT THE AI!) `,
          ),
        );
        console.log(
          `  Running local TypeScript code in ${chalk.dim("src/tools.ts")} with ${chalk.cyan(JSON.stringify(event.input))}`,
        );
      } else if (event.type === "tool_end") {
        const lineCount = event.output.split("\n").length;
        const preview = event.output.split("\n").slice(0, 3).join(" | ");
        console.log(
          `  ${chalk.green("Result captured:")} ${lineCount} lines (${event.output.length} chars) appended to messages[]`,
        );
        console.log(
          chalk.dim(
            `  Preview: ${preview.length > 90 ? `${preview.slice(0, 87)}...` : preview}`,
          ),
        );
      }
    }

    console.log("");
    console.log(chalk.bold.cyan("----------------------------------------------------------------"));
    console.log(
      chalk.bold.green(
        `  REVEAL COMPLETE: ${iterations} loop turns · ${toolExecutions} local tool run${toolExecutions === 1 ? "" : "s"} · 0 cloud calls · $0.00`,
      ),
    );
    console.log(
      chalk.dim(
        "  That's the entire secret of Claude Code, Cursor, Codex, and my-pie: one while loop.",
      ),
    );
    console.log(chalk.bold.cyan("----------------------------------------------------------------\n"));
  } finally {
    rl?.close();
  }
}

main().catch((err) => {
  console.error(
    chalk.red(
      `\nX-Ray failed: ${err instanceof Error ? err.message : String(err)}`,
    ),
  );
  console.error(
    chalk.dim(
      "Tip: Start oMLX locally (http://127.0.0.1:8000/v1), or run `pnpm demo:xray -- --mock` for an instant offline walkthrough.",
    ),
  );
  process.exit(1);
});
