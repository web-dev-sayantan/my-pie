import readline from "node:readline";
import { stripVTControlCharacters } from "node:util";
import chalk from "chalk";
import {
  getAllowedModels,
  getProviderAvailability,
  type CatalogModelEntry,
  type ModelCatalog,
} from "../model-catalog.js";
import type { ProviderId } from "../providers/registry.js";

export interface PickerOption<T = string> {
  value: T;
  label: string;
  detail?: string;
  badge?: string;
  disabled?: boolean;
  disabledReason?: string;
}

export interface PickerKeyInput {
  name?: string;
  sequence?: string;
  ctrl?: boolean;
  meta?: boolean;
}

export interface PickerState<T = string> {
  title: string;
  subtitle?: string;
  notice?: string;
  options: PickerOption<T>[];
  filter: string;
  filterable: boolean;
  cursor: number;
  scrollOffset: number;
  maxVisible: number;
  status: "open" | "confirmed" | "cancelled" | "aborted";
  selectedValue?: T;
}

export interface PickerInputStream {
  isTTY?: boolean;
  isRaw?: boolean;
  setRawMode?: (mode: boolean) => void;
  resume?: () => void;
  pause?: () => void;
  on(event: string, listener: (...args: any[]) => void): unknown;
  off?(event: string, listener: (...args: any[]) => void): unknown;
  removeListener?(event: string, listener: (...args: any[]) => void): unknown;
}

export interface PickerOutputStream {
  write(chunk: string): unknown;
  rows?: number;
  columns?: number;
}

export type PickerResult<T> =
  | { status: "confirmed"; value: T }
  | { status: "cancelled" }
  | { status: "aborted" };

export function filterPickerOptions<T>(
  options: readonly PickerOption<T>[],
  filter: string,
): PickerOption<T>[] {
  const query = filter.trim().toLowerCase();
  if (!query) return [...options];
  const tokens = query.split(/\s+/).filter(Boolean);
  return options.filter((opt) => {
    const haystack = `${opt.label} ${opt.detail ?? ""} ${String(opt.value)}`.toLowerCase();
    return tokens.every((tok) => haystack.includes(tok));
  });
}

function findFirstEnabledIndex<T>(options: readonly PickerOption<T>[]): number {
  return options.findIndex((o) => !o.disabled);
}

function findNextEnabledIndex<T>(
  options: readonly PickerOption<T>[],
  fromIndex: number,
  delta: 1 | -1,
): number {
  const len = options.length;
  if (len === 0) return -1;
  const start = fromIndex < 0 ? (delta === 1 ? -1 : 0) : fromIndex;
  for (let step = 1; step <= len; step++) {
    const idx = (start + delta * step + len * 2) % len;
    if (!options[idx]?.disabled) {
      return idx;
    }
  }
  return -1;
}

function clampScrollOffset(
  cursor: number,
  currentOffset: number,
  total: number,
  maxVisible: number,
): number {
  if (total <= maxVisible || cursor < 0) return 0;
  let offset = Math.max(0, Math.min(currentOffset, total - maxVisible));
  if (cursor < offset) {
    offset = cursor;
  } else if (cursor >= offset + maxVisible) {
    offset = cursor - maxVisible + 1;
  }
  return offset;
}

export function createPickerState<T>(params: {
  title: string;
  subtitle?: string;
  notice?: string;
  options: PickerOption<T>[];
  initialValue?: T;
  filterable?: boolean;
  maxVisible?: number;
}): PickerState<T> {
  const maxVisible = Math.max(1, params.maxVisible ?? 10);
  let initialCursor = -1;
  if (params.initialValue !== undefined) {
    const matchIdx = params.options.findIndex(
      (o) => !o.disabled && o.value === params.initialValue,
    );
    if (matchIdx !== -1) initialCursor = matchIdx;
  }
  if (initialCursor === -1) {
    initialCursor = findFirstEnabledIndex(params.options);
  }
  const scrollOffset = clampScrollOffset(
    initialCursor,
    0,
    params.options.length,
    maxVisible,
  );

  return {
    title: params.title,
    ...(params.subtitle ? { subtitle: params.subtitle } : {}),
    ...(params.notice ? { notice: params.notice } : {}),
    options: params.options,
    filter: "",
    filterable: params.filterable ?? true,
    cursor: initialCursor,
    scrollOffset,
    maxVisible,
    status: "open",
  };
}

export function reducePickerKey<T>(
  state: PickerState<T>,
  key: PickerKeyInput,
): PickerState<T> {
  if (state.status !== "open") return state;

  const filtered = filterPickerOptions(state.options, state.filter);

  if (key.ctrl && key.name === "c") {
    return { ...state, status: "aborted" };
  }

  if (key.name === "escape") {
    return { ...state, status: "cancelled" };
  }

  if (key.name === "up" || (key.ctrl && key.name === "p")) {
    const nextCursor = findNextEnabledIndex(filtered, state.cursor, -1);
    return {
      ...state,
      cursor: nextCursor,
      scrollOffset: clampScrollOffset(
        nextCursor,
        state.scrollOffset,
        filtered.length,
        state.maxVisible,
      ),
    };
  }

  if (key.name === "down" || (key.ctrl && key.name === "n")) {
    const nextCursor = findNextEnabledIndex(filtered, state.cursor, 1);
    return {
      ...state,
      cursor: nextCursor,
      scrollOffset: clampScrollOffset(
        nextCursor,
        state.scrollOffset,
        filtered.length,
        state.maxVisible,
      ),
    };
  }

  if (key.name === "return" || key.name === "enter") {
    const current = state.cursor >= 0 ? filtered[state.cursor] : undefined;
    if (!current || current.disabled) {
      return state;
    }
    return {
      ...state,
      status: "confirmed",
      selectedValue: current.value,
    };
  }

  if (state.filterable && key.name === "backspace") {
    if (!state.filter) return state;
    const nextFilter = state.filter.slice(0, -1);
    const nextFiltered = filterPickerOptions(state.options, nextFilter);
    const nextCursor = findFirstEnabledIndex(nextFiltered);
    return {
      ...state,
      filter: nextFilter,
      cursor: nextCursor,
      scrollOffset: clampScrollOffset(
        nextCursor,
        0,
        nextFiltered.length,
        state.maxVisible,
      ),
    };
  }

  if (
    state.filterable &&
    !key.ctrl &&
    !key.meta &&
    key.sequence &&
    key.sequence.length === 1 &&
    key.sequence >= " " &&
    key.sequence !== "\x7f"
  ) {
    const nextFilter = state.filter + key.sequence;
    const nextFiltered = filterPickerOptions(state.options, nextFilter);
    const nextCursor = findFirstEnabledIndex(nextFiltered);
    return {
      ...state,
      filter: nextFilter,
      cursor: nextCursor,
      scrollOffset: clampScrollOffset(
        nextCursor,
        0,
        nextFiltered.length,
        state.maxVisible,
      ),
    };
  }

  return state;
}

export function renderPickerLines<T>(state: PickerState<T>): string[] {
  const lines: string[] = [];
  lines.push(`${chalk.bold.white(state.title)}${state.subtitle ? `  ${chalk.dim(state.subtitle)}` : ""}`);
  if (state.notice) {
    lines.push(chalk.yellow(`  ! ${state.notice}`));
  }
  if (state.filterable && state.filter) {
    lines.push(`  ${chalk.dim("filter:")} ${chalk.cyan(state.filter)}`);
  }

  const filtered = filterPickerOptions(state.options, state.filter);
  if (filtered.length === 0) {
    lines.push(`  ${chalk.dim("(no matching options)")}`);
  } else {
    const start = state.scrollOffset;
    const end = Math.min(filtered.length, start + state.maxVisible);
    if (start > 0) {
      lines.push(chalk.dim(`  ↑ ${start} more`));
    }
    for (let i = start; i < end; i++) {
      const opt = filtered[i]!;
      const isSelected = i === state.cursor && !opt.disabled;
      const pointer = opt.disabled
        ? chalk.dim("×")
        : isSelected
          ? chalk.cyan("❯")
          : " ";
      const label = opt.disabled
        ? chalk.dim(opt.label)
        : isSelected
          ? chalk.bold.cyan(opt.label)
          : chalk.white(opt.label);
      const detail = opt.detail ? ` ${chalk.dim(opt.detail)}` : "";
      const badge = opt.badge ? ` ${chalk.green(`[${opt.badge}]`)}` : "";
      const disabledReason =
        opt.disabled && opt.disabledReason
          ? ` ${chalk.yellow(`(${opt.disabledReason})`)}`
          : "";
      lines.push(`  ${pointer} ${label}${detail}${badge}${disabledReason}`);
    }
    if (end < filtered.length) {
      lines.push(chalk.dim(`  ↓ ${filtered.length - end} more`));
    }
  }

  const hint = state.filterable
    ? "↑/↓ move · type to filter · Enter select · Esc cancel"
    : "↑/↓ move · Enter select · Esc cancel";
  lines.push(chalk.dim(`  ${hint}`));
  return lines;
}

export function countPhysicalRows(
  lines: readonly string[],
  columns?: number,
): number {
  const width = columns && columns > 0 ? Math.floor(columns) : 80;
  let total = 0;
  for (const line of lines) {
    const visibleLen = stripVTControlCharacters(line).length;
    total += Math.max(1, Math.ceil(visibleLen / width));
  }
  return total;
}

function removeListener(
  emitter: PickerInputStream,
  event: string,
  listener: (...args: any[]) => void,
): void {
  if (emitter.off) {
    emitter.off(event, listener);
  } else if (emitter.removeListener) {
    emitter.removeListener(event, listener);
  }
}

export async function runSelectPicker<T>(params: {
  title: string;
  subtitle?: string;
  notice?: string;
  options: PickerOption<T>[];
  initialValue?: T;
  filterable?: boolean;
  input: PickerInputStream;
  output: PickerOutputStream;
  /** Internal testing hook: skip `readline.emitKeypressEvents` when passing a mock emitter. */
  skipEmitKeypressEvents?: boolean;
}): Promise<PickerResult<T>> {
  const { input, output } = params;
  const maxVisible = Math.max(4, Math.min(12, (output.rows ?? 24) - 8));

  let state = createPickerState({
    title: params.title,
    subtitle: params.subtitle,
    notice: params.notice,
    options: params.options,
    initialValue: params.initialValue,
    filterable: params.filterable ?? true,
    maxVisible,
  });

  if (!params.skipEmitKeypressEvents) {
    readline.emitKeypressEvents(input as NodeJS.ReadableStream);
  }

  const hadRawMode = Boolean(input.isRaw);
  const canSetRaw = typeof input.setRawMode === "function" && Boolean(input.isTTY);
  let renderedLines = 0;

  const clearFrame = () => {
    if (renderedLines > 0) {
      output.write(`\x1b[${renderedLines}A\r\x1b[J`);
      renderedLines = 0;
    }
  };

  const drawFrame = () => {
    clearFrame();
    const lines = renderPickerLines(state);
    output.write(`${lines.join("\n")}\n`);
    renderedLines = countPhysicalRows(lines, output.columns);
  };

  if (canSetRaw) {
    input.setRawMode!(true);
  }
  input.resume?.();
  output.write("\x1b[?25l");

  try {
    drawFrame();

    return await new Promise<PickerResult<T>>((resolve) => {
      const cleanup = () => {
        removeListener(input, "keypress", onKeypress);
        process.off("SIGTERM", onSigTerm);
      };

      const onSigTerm = () => {
        cleanup();
        resolve({ status: "aborted" });
      };

      const onKeypress = (str: string | undefined, key: PickerKeyInput | undefined) => {
        const normalized: PickerKeyInput = {
          name: key?.name,
          sequence: key?.sequence ?? str,
          ctrl: key?.ctrl,
          meta: key?.meta,
        };
        const next = reducePickerKey(state, normalized);
        state = next;

        if (state.status === "confirmed") {
          cleanup();
          resolve({ status: "confirmed", value: state.selectedValue as T });
          return;
        }
        if (state.status === "cancelled") {
          cleanup();
          resolve({ status: "cancelled" });
          return;
        }
        if (state.status === "aborted") {
          cleanup();
          resolve({ status: "aborted" });
          return;
        }
        drawFrame();
      };

      input.on("keypress", onKeypress);
      process.once("SIGTERM", onSigTerm);
    });
  } finally {
    clearFrame();
    output.write("\x1b[?25h");
    if (canSetRaw) {
      input.setRawMode!(hadRawMode);
    }
  }
}

function formatModelOption(
  entry: CatalogModelEntry,
  activeModel?: string,
): PickerOption<string> {
  const detailParts: string[] = [];
  if (entry.label && entry.label !== entry.id) {
    detailParts.push(entry.id);
  }
  if (entry.contextWindow) {
    detailParts.push(`${Math.round(entry.contextWindow / 1000)}k ctx`);
  }
  return {
    value: entry.id,
    label: entry.label ?? entry.id,
    ...(detailParts.length > 0 ? { detail: detailParts.join(" · ") } : {}),
    ...(entry.id === activeModel ? { badge: "current" } : {}),
  };
}

export async function pickModelForProvider(params: {
  catalog: ModelCatalog;
  providerId: string;
  activeModel?: string;
  notice?: string;
  input: PickerInputStream;
  output: PickerOutputStream;
  skipEmitKeypressEvents?: boolean;
}): Promise<PickerResult<string>> {
  const models = getAllowedModels(params.catalog, params.providerId);
  const options = models.map((m) => formatModelOption(m, params.activeModel));
  return runSelectPicker<string>({
    title: `Select model (${params.providerId})`,
    subtitle: `${models.length} configured`,
    notice: params.notice,
    options,
    initialValue: params.activeModel,
    filterable: true,
    input: params.input,
    output: params.output,
    skipEmitKeypressEvents: params.skipEmitKeypressEvents,
  });
}

export async function pickProviderAndModel(params: {
  catalog: ModelCatalog;
  env?: NodeJS.ProcessEnv;
  activeProviderId?: string;
  activeModel?: string;
  historyMessageCount?: number;
  input: PickerInputStream;
  output: PickerOutputStream;
  skipEmitKeypressEvents?: boolean;
}): Promise<{ providerId: ProviderId; model: string } | null> {
  const providers = getProviderAvailability(params.catalog, params.env);
  let highlightProvider: ProviderId | undefined =
    params.activeProviderId as ProviderId | undefined;

  while (true) {
    const providerOptions: PickerOption<ProviderId>[] = providers.map((p) => ({
      value: p.id,
      label: p.id,
      detail: `${p.models.length} model${p.models.length === 1 ? "" : "s"}`,
      badge: p.id === params.activeProviderId ? "current" : undefined,
      disabled: !p.available,
      disabledReason: p.unavailableReason,
    }));

    const providerChoice = await runSelectPicker<ProviderId>({
      title: "Select provider",
      subtitle: params.catalog.sourcePath ? "from models.json" : undefined,
      options: providerOptions,
      initialValue: highlightProvider,
      filterable: false,
      input: params.input,
      output: params.output,
      skipEmitKeypressEvents: params.skipEmitKeypressEvents,
    });

    if (providerChoice.status !== "confirmed") {
      return null;
    }

    const chosenProvider = providerChoice.value;
    highlightProvider = chosenProvider;

    const isCrossProvider =
      params.activeProviderId !== undefined &&
      chosenProvider !== params.activeProviderId;
    const historyCount = params.historyMessageCount ?? 0;
    const notice =
      isCrossProvider && historyCount > 0
        ? `Next turn will send ${historyCount} existing history message${historyCount === 1 ? "" : "s"} to ${chosenProvider}.`
        : undefined;

    const modelChoice = await pickModelForProvider({
      catalog: params.catalog,
      providerId: chosenProvider,
      activeModel:
        chosenProvider === params.activeProviderId ? params.activeModel : undefined,
      notice,
      input: params.input,
      output: params.output,
      skipEmitKeypressEvents: params.skipEmitKeypressEvents,
    });

    if (modelChoice.status === "confirmed") {
      return { providerId: chosenProvider, model: modelChoice.value };
    }
    if (modelChoice.status === "aborted") {
      return null;
    }
    // `cancelled` (Esc) on model step loops back to provider picker!
  }
}
