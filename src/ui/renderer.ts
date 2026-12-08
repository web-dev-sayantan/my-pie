import type { LoopEvent } from "../types.js";

export interface BannerInfo {
  providerId: string;
  model: string;
  promptCaching: boolean;
  exposedToolCount: number;
}

/**
 * Narrow UI port for the REPL.
 * Swap `createChalkRenderer()` for a richer TUI (e.g., Ink), a desktop/web bridge,
 * or a silent test sink without touching `src/loop.ts` or `src/index.ts` command logic.
 */
export interface Renderer {
  promptLabel(): string;
  renderBanner(info: BannerInfo): void;
  renderEvent(event: LoopEvent): void;
  renderModels(providerId: string, models: string[], activeModel: string): void;
  renderInfo(message: string): void;
  renderError(message: string): void;
  renderTurnSeparator(): void;
}
