import "dotenv/config";
import readline from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import { runAgentLoop } from "./loop.js";
import {
  createProviderById,
  resolveInitialProvider,
} from "./providers/registry.js";
import { createDefaultToolRegistry } from "./tool-registry.js";
import type { LLMProvider, Message, TokenUsage } from "./types.js";

const BASE_SYSTEM_PROMPT = [
  "You are a concise, helpful coding assistant running inside a minimal first-principles agent harness.",
  "Use the available tools when you need to inspect or edit files in the workspace rather than guessing.",
].join(" ");

function formatUsage(usage: TokenUsage): string {
  const parts = [`in=${usage.inputTokens}`, `out=${usage.outputTokens}`];
  if (usage.cacheReadTokens > 0 || usage.cacheWriteTokens > 0) {
    parts.push(
      `cache_read=${usage.cacheReadTokens}`,
      `cache_write=${usage.cacheWriteTokens}`,
    );
  }
  return parts.join(" ");
}

async function main() {
  let provider: LLMProvider;
  let model: string;

  try {
    ({ provider, model } = resolveInitialProvider(process.env));
  } catch (err) {
    console.error(err instanceof Error ? err.message : String(err));
    process.exit(1);
  }

  let promptCaching = true;
  if (model === "default" && provider.listModels) {
    try {
      const available = await provider.listModels();
      if (available[0]) {
        model = available[0];
      }
    } catch {
      // Server may not be running yet; keep "default" and let the user inspect with /models
    }
  }

  const toolRegistry = createDefaultToolRegistry(process.cwd());
  const tools = toolRegistry.toLoopTools();
  const deferredHint = toolRegistry.deferredSummary();
  const systemPrompt = deferredHint
    ? `${BASE_SYSTEM_PROMPT}\n\n${deferredHint}`
    : BASE_SYSTEM_PROMPT;

  const messages: Message[] = [];

  const rl = readline.createInterface({ input, output });

  console.log(
    `my-pie harness (provider: ${provider.id}, model: ${model}, cache: on, exposed tools: ${tools.length})`,
  );
  console.log(
    "Commands: `/use <provider> [model]`, `/models`, `/model <name>`, `/cache on|off`, `/clear`, `/exit` (`/close`, `/quit`, `/q`)\n",
  );

  try {
    while (true) {
      const userInput = (await rl.question("you> ")).trim();
      if (!userInput) continue;

      if (["/exit", "/close", "/quit", "/q"].includes(userInput)) {
        break;
      }

      if (userInput === "/clear") {
        messages.length = 0;
        console.log("(conversation cleared)\n");
        continue;
      }

      if (userInput.startsWith("/cache")) {
        const arg = userInput.split(/\s+/)[1]?.toLowerCase();
        if (arg === "on") promptCaching = true;
        else if (arg === "off") promptCaching = false;
        else promptCaching = !promptCaching;
        console.log(`(prompt caching: ${promptCaching ? "on" : "off"})\n`);
        continue;
      }

      if (userInput === "/models") {
        if (!provider.listModels) {
          console.log(`(provider "${provider.id}" does not support /models)\n`);
          continue;
        }
        try {
          const models = await provider.listModels();
          if (models.length === 0) {
            console.log(`(no models returned by ${provider.id})\n`);
          } else {
            const limit = 30;
            console.log(`Available models on ${provider.id} (${models.length} total):`);
            for (const id of models.slice(0, limit)) {
              const marker = id === model ? "*" : " ";
              console.log(`  ${marker} ${id}`);
            }
            if (models.length > limit) {
              console.log(`  ... and ${models.length - limit} more`);
            }
            console.log("");
          }
        } catch (err) {
          console.error(
            `[error] Failed to list models: ${err instanceof Error ? err.message : String(err)}\n`,
          );
        }
        continue;
      }

      if (userInput.startsWith("/model ")) {
        const nextModel = userInput.slice("/model ".length).trim();
        if (nextModel) {
          model = nextModel;
          console.log(`(switched model -> ${provider.id}:${model})\n`);
        }
        continue;
      }

      if (userInput.startsWith("/use ")) {
        const [, nextProviderId, nextModel] = userInput.split(/\s+/);
        if (!nextProviderId) {
          console.log(
            "Usage: /use <anthropic|openrouter|openai|omlx|ollama> [model]\n",
          );
          continue;
        }
        try {
          const next = createProviderById(nextProviderId, process.env);
          provider = next.provider;
          model = nextModel ?? next.defaultModel;
          if (!nextModel && model === "default" && provider.listModels) {
            try {
              const available = await provider.listModels();
              if (available[0]) model = available[0];
            } catch {
              // Keep "default" if the local server isn't reachable yet
            }
          }
          console.log(
            `(switched -> ${provider.id}:${model}; kept ${messages.length} history messages)\n`,
          );
        } catch (err) {
          console.error(
            `[error] ${err instanceof Error ? err.message : String(err)}\n`,
          );
        }
        continue;
      }

      messages.push({ role: "user", content: userInput });

      let streamedTextInIteration = false;

      try {
        for await (const event of runAgentLoop({
          provider,
          model,
          system: systemPrompt,
          messages,
          tools,
          promptCaching,
        })) {
          switch (event.type) {
            case "iteration_start":
              streamedTextInIteration = false;
              break;

            case "text_delta":
              if (!streamedTextInIteration) {
                output.write("\nassistant> ");
                streamedTextInIteration = true;
              }
              output.write(event.text);
              break;

            case "tool_start":
              if (streamedTextInIteration) output.write("\n");
              console.log(
                `\n[tool:start] ${event.name}(${JSON.stringify(event.input)})`,
              );
              streamedTextInIteration = false;
              break;

            case "tool_end": {
              const preview =
                event.output.length > 200
                  ? `${event.output.slice(0, 200)}...`
                  : event.output;
              const label = event.isError ? "tool:error" : "tool:done";
              console.log(`[${label}] ${event.name} -> ${preview}`);
              break;
            }

            case "turn_end":
              if (streamedTextInIteration) output.write("\n");
              console.log(`[tokens] ${formatUsage(event.usage)}`);
              break;

            case "max_iterations":
              console.log(
                `\n[loop] Stopped after reaching maxIterations (${event.iterations}).`,
              );
              break;
          }
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        console.error(`\n[error] ${message}`);
        if (messages.at(-1)?.role === "user") {
          messages.pop();
        }
      }

      output.write("\n");
    }
  } finally {
    rl.close();
  }
}

main();
