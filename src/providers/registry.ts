import type { LLMProvider } from "../types.js";
import { createAnthropicProvider } from "./anthropic.js";
import { createOpenAICompatibleProvider } from "./openai-compatible.js";
import { createOpenAIResponsesProvider } from "./openai-responses.js";

export type ProviderId = "anthropic" | "openrouter" | "openai" | "openai-responses" | "omlx" | "ollama";

export interface ProviderPreset {
  id: ProviderId;
  defaultModel: string;
  envKey?: string;
  create: (env: NodeJS.ProcessEnv) => LLMProvider;
}

/**
 * OpenRouter forwards explicit `cache_control: { type: "ephemeral" }` breakpoints
 * for Anthropic Claude and Google Gemini models; OpenAI/DeepSeek/xAI models on
 * OpenRouter cache prefixes automatically without explicit breakpoints.
 */
export function openRouterUsesExplicitCache(model: string): boolean {
  return model.startsWith("anthropic/") || model.startsWith("google/");
}

function requireEnv(env: NodeJS.ProcessEnv, key: string, providerId: string): string {
  const value = env[key];
  if (!value) {
    throw new Error(
      `Missing ${key} for provider "${providerId}". Add it to your .env file.`,
    );
  }
  return value;
}

export const PROVIDER_PRESETS: Record<ProviderId, ProviderPreset> = {
  anthropic: {
    id: "anthropic",
    defaultModel: "claude-sonnet-4-5",
    envKey: "ANTHROPIC_API_KEY",
    create: (env) =>
      createAnthropicProvider({
        apiKey: requireEnv(env, "ANTHROPIC_API_KEY", "anthropic"),
      }),
  },

  openrouter: {
    id: "openrouter",
    defaultModel: "deepseek/deepseek-v4.1-flash-1017",
    envKey: "OPENROUTER_API_KEY",
    create: (env) =>
      createOpenAICompatibleProvider({
        id: "openrouter",
        apiKey: requireEnv(env, "OPENROUTER_API_KEY", "openrouter"),
        baseURL: "https://openrouter.ai/api/v1",
        defaultHeaders: {
          "HTTP-Referer": env.OPENROUTER_REFERER ?? "https://localhost/my-pie",
          "X-Title": env.OPENROUTER_APP_NAME ?? "my-pie",
        },
        explicitCacheControl: openRouterUsesExplicitCache,
      }),
  },

  openai: {
    id: "openai",
    defaultModel: "gpt-4.1",
    envKey: "OPENAI_API_KEY",
    create: (env) =>
      createOpenAICompatibleProvider({
        id: "openai",
        apiKey: requireEnv(env, "OPENAI_API_KEY", "openai"),
        baseURL: env.OPENAI_BASE_URL,
        useMaxCompletionTokens: true,
        explicitCacheControl: false,
      }),
  },

  "openai-responses": {
    id: "openai-responses",
    defaultModel: "gpt-4.1",
    envKey: "OPENAI_API_KEY",
    create: (env) =>
      createOpenAIResponsesProvider({
        apiKey: requireEnv(env, "OPENAI_API_KEY", "openai-responses"),
        baseURL: env.OPENAI_BASE_URL,
      }),
  },

  omlx: {
    id: "omlx",
    defaultModel: "default",
    create: (env) =>
      createOpenAICompatibleProvider({
        id: "omlx",
        apiKey: env.OMLX_API_KEY ?? "omlx",
        baseURL: env.OMLX_BASE_URL ?? "http://127.0.0.1:8000/v1",
        explicitCacheControl: false,
      }),
  },

  ollama: {
    id: "ollama",
    defaultModel: "qwen2.5-coder:14b",
    create: (env) =>
      createOpenAICompatibleProvider({
        id: "ollama",
        apiKey: "ollama",
        baseURL: env.OLLAMA_BASE_URL ?? "http://localhost:11434/v1",
        explicitCacheControl: false,
      }),
  },
};

export function isProviderId(value: string): value is ProviderId {
  return Object.hasOwn(PROVIDER_PRESETS, value);
}

export function createProviderById(
  id: string,
  env: NodeJS.ProcessEnv = process.env,
): { provider: LLMProvider; defaultModel: string } {
  if (!isProviderId(id)) {
    const valid = Object.keys(PROVIDER_PRESETS).join(", ");
    throw new Error(`Unknown provider "${id}". Available providers: ${valid}`);
  }
  const preset = PROVIDER_PRESETS[id];
  return {
    provider: preset.create(env),
    defaultModel: preset.defaultModel,
  };
}

/**
 * Pick the initial provider & model from `.env`:
 *   1. Explicit `PROVIDER` (and optional `MODEL`)
 *   2. Otherwise auto-detect the first configured API key (OpenRouter -> Anthropic -> OpenAI)
 */
export function resolveInitialProvider(
  env: NodeJS.ProcessEnv = process.env,
): { provider: LLMProvider; model: string } {
  let chosenId: ProviderId | undefined;

  if (env.PROVIDER) {
    if (!isProviderId(env.PROVIDER)) {
      const valid = Object.keys(PROVIDER_PRESETS).join(", ");
      throw new Error(
        `Invalid PROVIDER="${env.PROVIDER}". Available providers: ${valid}`,
      );
    }
    chosenId = env.PROVIDER;
  } else if (env.OPENROUTER_API_KEY) {
    chosenId = "openrouter";
  } else if (env.ANTHROPIC_API_KEY) {
    chosenId = "anthropic";
  } else if (env.OPENAI_API_KEY) {
    chosenId = "openai";
  }

  if (!chosenId) {
    throw new Error(
      "No API key found. Copy .env.example to .env and set OPENROUTER_API_KEY, ANTHROPIC_API_KEY, or OPENAI_API_KEY (or set PROVIDER=omlx / PROVIDER=ollama).",
    );
  }

  const { provider, defaultModel } = createProviderById(chosenId, env);
  return {
    provider,
    model: env.MODEL ?? env.ANTHROPIC_MODEL ?? defaultModel,
  };
}
