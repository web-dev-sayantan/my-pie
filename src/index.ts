import "dotenv/config";
import readline from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import { runAgentLoop } from "./loop.js";
import {
  createProviderById,
  resolveInitialProvider,
} from "./providers/registry.js";
import { createDefaultToolRegistry } from "./tool-registry.js";
import type { LLMProvider, Message } from "./types.js";
import { createChalkRenderer } from "./ui/chalk-renderer.js";
import type { Renderer } from "./ui/renderer.js";

const BASE_SYSTEM_PROMPT = [
  "You are a concise, helpful coding assistant running inside a minimal first-principles agent harness.",
  "Use the available tools when you need to inspect or edit files in the workspace rather than guessing.",
].join(" ");

const DEFAULT_TURN_TIMEOUT_MS = Number(process.env.TURN_TIMEOUT_MS) || 120_000;

function isAbortError(err: unknown): boolean {
  return (
    err instanceof Error &&
    (err.name === "AbortError" || err.name === "APIUserAbortError")
  );
}

async function main() {
  const renderer: Renderer = createChalkRenderer();

  let provider: LLMProvider;
  let model: string;

  try {
    ({ provider, model } = resolveInitialProvider(process.env));
  } catch (err) {
    renderer.renderError(err instanceof Error ? err.message : String(err));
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
  let activeTurnController: AbortController | null = null;

  rl.on("SIGINT", () => {
    if (activeTurnController) {
      activeTurnController.abort(new Error("Cancelled by user"));
    } else {
      rl.close();
    }
  });

  renderer.renderBanner({
    providerId: provider.id,
    model,
    promptCaching,
    exposedToolCount: tools.length,
  });

  try {
    while (true) {
      let rawInput: string;
      try {
        rawInput = await rl.question(renderer.promptLabel());
      } catch {
        // readline closed (Ctrl+C at idle prompt or Ctrl+D)
        break;
      }
      const userInput = rawInput.trim();
      if (!userInput) continue;

      if (["/exit", "/close", "/quit", "/q"].includes(userInput)) {
        break;
      }

      if (userInput === "/clear") {
        messages.length = 0;
        renderer.renderInfo("Conversation cleared.");
        continue;
      }

      if (userInput.startsWith("/cache")) {
        const arg = userInput.split(/\s+/)[1]?.toLowerCase();
        if (arg === "on") promptCaching = true;
        else if (arg === "off") promptCaching = false;
        else promptCaching = !promptCaching;
        renderer.renderInfo(`Prompt caching: ${promptCaching ? "on" : "off"}`);
        continue;
      }

      if (userInput === "/models") {
        if (!provider.listModels) {
          renderer.renderInfo(
            `Provider "${provider.id}" does not support /models.`,
          );
          continue;
        }
        try {
          const models = await provider.listModels();
          renderer.renderModels(provider.id, models, model);
        } catch (err) {
          renderer.renderError(
            `Failed to list models: ${err instanceof Error ? err.message : String(err)}`,
          );
        }
        continue;
      }

      if (userInput.startsWith("/model ")) {
        const nextModel = userInput.slice("/model ".length).trim();
        if (nextModel) {
          model = nextModel;
          renderer.renderInfo(`Switched model → ${provider.id}:${model}`);
        }
        continue;
      }

      if (userInput.startsWith("/use ")) {
        const [, nextProviderId, nextModel] = userInput.split(/\s+/);
        if (!nextProviderId) {
          renderer.renderInfo(
            "Usage: /use <anthropic|openrouter|openai|omlx|ollama> [model]",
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
          renderer.renderInfo(
            `Switched → ${provider.id}:${model} (kept ${messages.length} history messages)`,
          );
        } catch (err) {
          renderer.renderError(
            err instanceof Error ? err.message : String(err),
          );
        }
        continue;
      }

      const checkpoint = messages.length;
      messages.push({ role: "user", content: userInput });

      const controller = new AbortController();
      activeTurnController = controller;

      try {
        for await (const event of runAgentLoop({
          provider,
          model,
          system: systemPrompt,
          messages,
          tools,
          promptCaching,
          signal: controller.signal,
          turnTimeoutMs: DEFAULT_TURN_TIMEOUT_MS,
        })) {
          renderer.renderEvent(event);
        }
      } catch (err) {
        // Atomic turn rollback: never leave half-completed tool loops or
        // back-to-back user messages in history after an error or cancel.
        messages.length = checkpoint;

        if (controller.signal.aborted || isAbortError(err)) {
          renderer.renderInfo("Turn cancelled (history rolled back).");
        } else if (err instanceof Error && err.name === "TimeoutError") {
          renderer.renderError(
            `Model turn timed out after ${Math.round(DEFAULT_TURN_TIMEOUT_MS / 1000)}s.`,
          );
        } else {
          renderer.renderError(err instanceof Error ? err.message : String(err));
        }
      } finally {
        activeTurnController = null;
      }

      renderer.renderTurnSeparator();
    }
  } finally {
    rl.close();
  }
}

main();
