import type { ContextBreakdown } from "../context.js";
import type { SessionRecord } from "../store.js";
import type { LoopEvent } from "../types.js";

export interface BannerInfo {
  sessionId?: string;
  title?: string;
  cwd?: string;
  providerId: string;
  model: string;
  promptCaching: boolean;
  exposedToolCount: number;
  contextWindow: number;
}

/**
 * Narrow UI port for the REPL.
 * Swap `createChalkRenderer()` for a richer TUI (e.g., Ink), a desktop/web bridge,
 * or a silent test sink without touching `src/loop.ts`, `src/session.ts`, or `src/index.ts`.
 */
export interface PromptContext {
  providerId: string;
  model: string;
}

export interface RenderModelsOptions {
  allowedModelIds?: ReadonlySet<string>;
  source?: "live" | "configured";
  filter?: string;
  showAll?: boolean;
}

export interface Renderer {
  promptLabel(context?: PromptContext): string;
  renderBanner(info: BannerInfo): void;
  renderEvent(event: LoopEvent): void;
  renderModels(
    providerId: string,
    models: string[],
    activeModel: string,
    options?: RenderModelsOptions,
  ): void;
  renderSessions(sessions: SessionRecord[], activeSessionId?: string): void;
  renderContext(info: ContextBreakdown, thresholdRatio: number): void;
  renderInfo(message: string): void;
  renderError(message: string): void;
  renderTurnSeparator(): void;
}
