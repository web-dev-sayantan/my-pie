import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { z } from "zod";
import {
  PROVIDER_PRESETS,
  createProviderById,
  isProviderId,
  type ProviderId,
} from "./providers/registry.js";
import type { LLMProvider } from "./types.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

export interface CatalogModelEntry {
  id: string;
  label?: string;
  contextWindow?: number;
}

export interface CatalogProviderEntry {
  id: ProviderId;
  enabled: boolean;
  models: CatalogModelEntry[];
}

export interface ModelCatalog {
  sourcePath?: string;
  default?: {
    provider: ProviderId;
    model: string;
  };
  providers: CatalogProviderEntry[];
}

export interface ProviderAvailability {
  id: ProviderId;
  available: boolean;
  unavailableReason?: string;
  models: CatalogModelEntry[];
}

const rawModelEntrySchema = z.union([
  z.string(),
  z
    .object({
      id: z.string(),
      label: z.string().optional(),
      contextWindow: z.number().int().min(1024).optional(),
    })
    .strict(),
]);

const rawProviderConfigSchema = z
  .object({
    enabled: z.boolean().optional(),
    models: z.array(rawModelEntrySchema),
  })
  .strict();

const rawCatalogSchema = z
  .object({
    default: z
      .object({
        provider: z.string(),
        model: z.string(),
      })
      .strict()
      .optional(),
    providers: z.record(z.string(), rawProviderConfigSchema),
  })
  .strict();

export function defaultModelConfigPath(
  env: NodeJS.ProcessEnv = process.env,
): string {
  const fromEnv = env.MY_PIE_CONFIG?.trim();
  if (fromEnv) {
    return path.resolve(fromEnv);
  }
  return path.resolve(REPO_ROOT, "models.json");
}

function formatCatalogLocation(sourcePath?: string): string {
  return sourcePath ? ` (${sourcePath})` : "";
}

/**
 * Parse and strictly validate a raw model catalog JSON object.
 * Ensures every provider exists in `PROVIDER_PRESETS`, model IDs are unique
 * and non-empty, enabled providers declare at least one model, and `default`
 * (when present) points to an enabled provider/model pair.
 */
export function parseModelCatalog(
  raw: unknown,
  sourcePath?: string,
): ModelCatalog {
  const loc = formatCatalogLocation(sourcePath);
  const parsed = rawCatalogSchema.safeParse(raw);
  if (!parsed.success) {
    const details = parsed.error.issues
      .map((issue) => `${issue.path.join(".") || "root"}: ${issue.message}`)
      .join("; ");
    throw new Error(`Invalid model config${loc}: ${details}`);
  }

  const validProviders = Object.keys(PROVIDER_PRESETS).join(", ");
  const providers: CatalogProviderEntry[] = [];

  for (const [providerKey, cfg] of Object.entries(parsed.data.providers)) {
    if (!isProviderId(providerKey)) {
      throw new Error(
        `Invalid model config${loc}: unknown provider "${providerKey}". Registered providers: ${validProviders}`,
      );
    }

    const enabled = cfg.enabled ?? true;
    const seenModels = new Set<string>();
    const models: CatalogModelEntry[] = [];

    for (const rawModel of cfg.models) {
      const id = (typeof rawModel === "string" ? rawModel : rawModel.id).trim();
      if (!id) {
        throw new Error(
          `Invalid model config${loc}: provider "${providerKey}" contains an empty model id.`,
        );
      }
      if (seenModels.has(id)) {
        throw new Error(
          `Invalid model config${loc}: duplicate model "${id}" under provider "${providerKey}".`,
        );
      }
      seenModels.add(id);

      if (typeof rawModel === "string") {
        models.push({ id });
      } else {
        const label = rawModel.label?.trim();
        models.push({
          id,
          ...(label ? { label } : {}),
          ...(rawModel.contextWindow !== undefined
            ? { contextWindow: rawModel.contextWindow }
            : {}),
        });
      }
    }

    if (enabled && models.length === 0) {
      throw new Error(
        `Invalid model config${loc}: enabled provider "${providerKey}" must define at least one model.`,
      );
    }

    providers.push({
      id: providerKey,
      enabled,
      models,
    });
  }

  const enabledProviders = providers.filter((p) => p.enabled);
  if (enabledProviders.length === 0) {
    throw new Error(
      `Invalid model config${loc}: at least one provider must be enabled.`,
    );
  }

  let defaultPair: ModelCatalog["default"];
  if (parsed.data.default) {
    const defProviderRaw = parsed.data.default.provider.trim();
    const defModel = parsed.data.default.model.trim();
    if (!isProviderId(defProviderRaw)) {
      throw new Error(
        `Invalid model config${loc}: default.provider "${defProviderRaw}" is not a registered provider.`,
      );
    }
    const providerEntry = enabledProviders.find((p) => p.id === defProviderRaw);
    if (!providerEntry) {
      throw new Error(
        `Invalid model config${loc}: default.provider "${defProviderRaw}" is not enabled in providers.`,
      );
    }
    if (!providerEntry.models.some((m) => m.id === defModel)) {
      const allowed = providerEntry.models.map((m) => m.id).join(", ");
      throw new Error(
        `Invalid model config${loc}: default.model "${defModel}" is not allowed for provider "${defProviderRaw}" (allowed: ${allowed}).`,
      );
    }
    defaultPair = { provider: defProviderRaw, model: defModel };
  }

  return {
    ...(sourcePath ? { sourcePath } : {}),
    ...(defaultPair ? { default: defaultPair } : {}),
    providers,
  };
}

export function loadModelCatalog(options?: {
  configPath?: string;
  env?: NodeJS.ProcessEnv;
}): ModelCatalog {
  const resolvedPath = options?.configPath
    ? path.resolve(options.configPath)
    : defaultModelConfigPath(options?.env);

  let rawText: string;
  try {
    rawText = fs.readFileSync(resolvedPath, "utf8");
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new Error(`Failed to read model config at "${resolvedPath}": ${msg}`);
  }

  let parsedJson: unknown;
  try {
    parsedJson = JSON.parse(rawText);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new Error(`Failed to parse JSON in model config "${resolvedPath}": ${msg}`);
  }

  return parseModelCatalog(parsedJson, resolvedPath);
}

export function getEnabledProviders(catalog: ModelCatalog): CatalogProviderEntry[] {
  return catalog.providers.filter((p) => p.enabled);
}

export function getProviderEntry(
  catalog: ModelCatalog,
  providerId: string,
): CatalogProviderEntry | undefined {
  return catalog.providers.find((p) => p.enabled && p.id === providerId);
}

export function getAllowedModels(
  catalog: ModelCatalog,
  providerId: string,
): CatalogModelEntry[] {
  return getProviderEntry(catalog, providerId)?.models ?? [];
}

export function isProviderAllowed(
  catalog: ModelCatalog,
  providerId: string,
): boolean {
  return getProviderEntry(catalog, providerId) !== undefined;
}

export function isModelAllowed(
  catalog: ModelCatalog,
  providerId: string,
  modelId: string,
): boolean {
  const cleaned = modelId.trim();
  const entry = getProviderEntry(catalog, providerId);
  if (!entry) return false;
  return entry.models.some((m) => m.id === cleaned);
}

export function assertAllowedSelection(
  catalog: ModelCatalog,
  providerId: string,
  modelId: string,
): CatalogModelEntry {
  const entry = getProviderEntry(catalog, providerId);
  if (!entry) {
    const allowedProviders = getEnabledProviders(catalog)
      .map((p) => p.id)
      .join(", ");
    throw new Error(
      `Provider "${providerId}" is not allowed by model config${formatCatalogLocation(catalog.sourcePath)}. Allowed providers: ${allowedProviders}`,
    );
  }

  const cleaned = modelId.trim();
  const model = entry.models.find((m) => m.id === cleaned);
  if (!model) {
    const allowedModels = entry.models.map((m) => m.id).join(", ");
    throw new Error(
      `Model "${cleaned || modelId}" is not allowed for provider "${providerId}" by model config${formatCatalogLocation(catalog.sourcePath)}. Allowed models: ${allowedModels}`,
    );
  }
  return model;
}

export function resolveCatalogContextWindow(
  catalog: ModelCatalog | undefined,
  providerId: string,
  modelId: string,
): number | undefined {
  if (!catalog) return undefined;
  const entry = getProviderEntry(catalog, providerId);
  const match = entry?.models.find((m) => m.id === modelId);
  return match?.contextWindow;
}

/**
 * Evaluate which configured providers can actually be instantiated right now
 * given the current environment variables. Local providers (omlx, ollama) have
 * no `envKey` requirement and are always selectable.
 */
export function getProviderAvailability(
  catalog: ModelCatalog,
  env: NodeJS.ProcessEnv = process.env,
): ProviderAvailability[] {
  return getEnabledProviders(catalog).map((entry) => {
    const preset = PROVIDER_PRESETS[entry.id];
    if (preset.envKey && !env[preset.envKey]?.trim()) {
      return {
        id: entry.id,
        available: false,
        unavailableReason: `missing ${preset.envKey}`,
        models: entry.models,
      };
    }
    return {
      id: entry.id,
      available: true,
      models: entry.models,
    };
  });
}

/**
 * Resolve the initial `(provider, model)` on fresh startup using the catalog:
 *   1. Explicit `PROVIDER` (and optional `MODEL` / `ANTHROPIC_MODEL`) — validated against catalog
 *   2. Otherwise `catalog.default` (and optional `MODEL` / `ANTHROPIC_MODEL`)
 *   3. Otherwise the first enabled & available provider and its first model
 */
export function resolveStartupSelection(
  catalog: ModelCatalog,
  env: NodeJS.ProcessEnv = process.env,
): { provider: LLMProvider; providerId: ProviderId; model: string } {
  const envProvider = env.PROVIDER?.trim();
  const envModel = (env.MODEL ?? env.ANTHROPIC_MODEL)?.trim();

  let chosenProviderId: ProviderId;
  let chosenModel: string;

  if (envProvider) {
    const entry = getProviderEntry(catalog, envProvider);
    if (!entry) {
      const allowedProviders = getEnabledProviders(catalog)
        .map((p) => p.id)
        .join(", ");
      throw new Error(
        `PROVIDER="${envProvider}" is not allowed by model config${formatCatalogLocation(catalog.sourcePath)}. Allowed providers: ${allowedProviders}`,
      );
    }
    chosenProviderId = entry.id;
    chosenModel =
      envModel ||
      (catalog.default?.provider === entry.id
        ? catalog.default.model
        : entry.models[0]!.id);
  } else if (catalog.default) {
    chosenProviderId = catalog.default.provider;
    chosenModel = envModel || catalog.default.model;
  } else {
    const availability = getProviderAvailability(catalog, env);
    const firstAvailable = availability.find((p) => p.available);
    if (!firstAvailable) {
      const hints = availability
        .map((p) => `${p.id} (${p.unavailableReason ?? "unavailable"})`)
        .join(", ");
      throw new Error(
        `No configured provider is currently available: ${hints}. Set the required API key in .env or enable a local provider in models.json.`,
      );
    }
    chosenProviderId = firstAvailable.id;
    chosenModel = envModel || firstAvailable.models[0]!.id;
  }

  assertAllowedSelection(catalog, chosenProviderId, chosenModel);
  const { provider } = createProviderById(chosenProviderId, env);
  return {
    provider,
    providerId: chosenProviderId,
    model: chosenModel,
  };
}
