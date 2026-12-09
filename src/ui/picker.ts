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

export type PickerAbortReason = "ctrl_c" | "sigterm" | "signal";

export type PickerResult<T> =
  | { status: "confirmed"; value: T }
  | { status: "cancelled" }
  | { status: "aborted"; reason?: PickerAbortReason };

export interface PickerViewport {
  columns?: number;
  rows?: number;
}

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

const GRAPHEME_SEGMENTER = new Intl.Segmenter(undefined, {
  granularity: "grapheme",
});
const ZERO_WIDTH_GRAPHEME_RE =
  /^[\p{Cc}\p{Cf}\p{Mn}\p{Me}\u200B-\u200D\uFE0E\uFE0F\uFEFF]+$/u;
const EMOJI_PRESENTATION_RE = /\p{Emoji_Presentation}/u;
const EXTENDED_PICTOGRAPHIC_RE = /\p{Extended_Pictographic}/u;
const REGIONAL_INDICATOR_PAIR_RE = /^\p{Regional_Indicator}{2}$/u;
const KEYCAP_SEQUENCE_RE = /^[0-9#*]\uFE0F?\u20E3$/u;
const ANSI_ESCAPE_RE = /\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))/g;

function isEastAsianWideCodePoint(cp: number): boolean {
  return (
    (cp >= 0x1100 && cp <= 0x115f) ||
    cp === 0x2329 ||
    cp === 0x232a ||
    (cp >= 0x2e80 && cp <= 0x303e) ||
    (cp >= 0x3040 && cp <= 0x3247) ||
    (cp >= 0x3250 && cp <= 0x4dbf) ||
    (cp >= 0x4e00 && cp <= 0xa4c6) ||
    (cp >= 0xa960 && cp <= 0xa97c) ||
    (cp >= 0xac00 && cp <= 0xd7a3) ||
    (cp >= 0xf900 && cp <= 0xfaff) ||
    (cp >= 0xfe10 && cp <= 0xfe19) ||
    (cp >= 0xfe30 && cp <= 0xfe6b) ||
    (cp >= 0xff01 && cp <= 0xff60) ||
    (cp >= 0xffe0 && cp <= 0xffe6) ||
    (cp >= 0x1b000 && cp <= 0x1b001) ||
    (cp >= 0x1f200 && cp <= 0x1f251) ||
    (cp >= 0x20000 && cp <= 0x3fffd)
  );
}

function graphemeDisplayWidth(grapheme: string): number {
  if (!grapheme || ZERO_WIDTH_GRAPHEME_RE.test(grapheme)) {
    return 0;
  }
  if (grapheme.includes("\uFE0E")) {
    const cp = grapheme.codePointAt(0);
    return cp !== undefined && isEastAsianWideCodePoint(cp) ? 2 : 1;
  }
  if (
    REGIONAL_INDICATOR_PAIR_RE.test(grapheme) ||
    KEYCAP_SEQUENCE_RE.test(grapheme) ||
    EMOJI_PRESENTATION_RE.test(grapheme) ||
    (EXTENDED_PICTOGRAPHIC_RE.test(grapheme) &&
      (grapheme.includes("\uFE0F") || grapheme.includes("\u200D")))
  ) {
    return 2;
  }
  const cp = grapheme.codePointAt(0);
  if (cp !== undefined && isEastAsianWideCodePoint(cp)) {
    return 2;
  }
  return 1;
}

export function stringDisplayWidth(text: string): number {
  const plain = stripVTControlCharacters(text);
  let width = 0;
  for (const { segment } of GRAPHEME_SEGMENTER.segment(plain)) {
    width += graphemeDisplayWidth(segment);
  }
  return width;
}

function countSingleLinePhysicalRows(line: string, width: number): number {
  const plain = stripVTControlCharacters(line);
  let rows = 1;
  let col = 0;
  for (const { segment } of GRAPHEME_SEGMENTER.segment(plain)) {
    const w = graphemeDisplayWidth(segment);
    if (w === 0) continue;
    if (col + w > width && col > 0) {
      rows++;
      col = w;
    } else {
      col += w;
    }
  }
  return rows;
}

export function countPhysicalRows(
  lines: readonly string[],
  columns?: number,
): number {
  const width = columns && columns > 0 ? Math.floor(columns) : 80;
  let total = 0;
  for (const line of lines) {
    total += countSingleLinePhysicalRows(line, width);
  }
  return total;
}

/**
 * Truncate an ANSI-styled line so that it occupies at most `maxRows` physical
 * rows in a terminal of `width` columns, appending `…` without splitting
 * grapheme clusters or leaking ANSI color codes.
 */
export function truncateToPhysicalRows(
  line: string,
  width: number,
  maxRows: number,
): string {
  const safeWidth = Math.max(1, Math.floor(width));
  const safeMaxRows = Math.max(1, Math.floor(maxRows));
  if (countSingleLinePhysicalRows(line, safeWidth) <= safeMaxRows) {
    return line;
  }
  if (safeWidth === 1 && safeMaxRows === 1) {
    return "…";
  }

  let out = "";
  let row = 1;
  let col = 0;
  let hasAnsi = false;
  let truncated = false;

  const appendTextChunk = (chunk: string): boolean => {
    for (const { segment } of GRAPHEME_SEGMENTER.segment(chunk)) {
      const w = graphemeDisplayWidth(segment);
      if (w === 0) {
        out += segment;
        continue;
      }

      let nextRow = row;
      let nextCol = col;
      if (nextCol + w > safeWidth && nextCol > 0) {
        nextRow++;
        nextCol = w;
      } else {
        nextCol += w;
      }

      // Reserve 1 column on the final allowed row for the ellipsis `…`.
      const exceedsBudget =
        nextRow > safeMaxRows ||
        (nextRow === safeMaxRows && nextCol > safeWidth - 1);
      if (exceedsBudget) {
        truncated = true;
        return false;
      }

      out += segment;
      row = nextRow;
      col = nextCol;
    }
    return true;
  };

  ANSI_ESCAPE_RE.lastIndex = 0;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = ANSI_ESCAPE_RE.exec(line)) !== null) {
    if (match.index > lastIndex) {
      if (!appendTextChunk(line.slice(lastIndex, match.index))) {
        break;
      }
    }
    hasAnsi = true;
    out += match[0];
    lastIndex = match.index + match[0].length;
  }
  if (!truncated && lastIndex < line.length) {
    appendTextChunk(line.slice(lastIndex));
  }

  if (truncated) {
    out += "…";
    if (hasAnsi) {
      out += "\x1b[0m";
    }
  }
  return out;
}

function formatPickerOptionLine<T>(
  opt: PickerOption<T>,
  isSelected: boolean,
): string {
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
  return `  ${pointer} ${label}${detail}${badge}${disabledReason}`;
}

export function renderPickerLines<T>(
  state: PickerState<T>,
  viewport?: PickerViewport,
): string[] {
  const width =
    viewport?.columns && viewport.columns > 0
      ? Math.floor(viewport.columns)
      : 80;
  const hasRowBudget =
    viewport?.rows !== undefined &&
    Number.isFinite(viewport.rows) &&
    viewport.rows > 0;
  const maxFrameRows = hasRowBudget
    ? Math.max(1, Math.floor(viewport!.rows!) - 1)
    : Number.POSITIVE_INFINITY;

  let titleLine: string | null =
    `${chalk.bold.white(state.title)}${state.subtitle ? `  ${chalk.dim(state.subtitle)}` : ""}`;
  let noticeLine: string | null = state.notice
    ? chalk.yellow(`  ! ${state.notice}`)
    : null;
  let filterLine: string | null =
    state.filterable && state.filter
      ? `  ${chalk.dim("filter:")} ${chalk.cyan(state.filter)}`
      : null;
  const hintText = state.filterable
    ? "↑/↓ move · type to filter · Enter select · Esc cancel"
    : "↑/↓ move · Enter select · Esc cancel";
  let hintLine: string | null = chalk.dim(`  ${hintText}`);

  const rowCost = (line: string | null): number =>
    line === null ? 0 : countSingleLinePhysicalRows(line, width);

  const chromeRows = (): number =>
    rowCost(titleLine) +
    rowCost(noticeLine) +
    rowCost(filterLine) +
    rowCost(hintLine);

  const filtered = filterPickerOptions(state.options, state.filter);

  if (!hasRowBudget) {
    const lines: string[] = [titleLine];
    if (noticeLine) lines.push(noticeLine);
    if (filterLine) lines.push(filterLine);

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
        lines.push(formatPickerOptionLine(opt, i === state.cursor && !opt.disabled));
      }
      if (end < filtered.length) {
        lines.push(chalk.dim(`  ↓ ${filtered.length - end} more`));
      }
    }

    lines.push(hintLine);
    return lines;
  }

  // Fit chrome within `maxFrameRows`, reserving at least 1 row for options when possible.
  if (maxFrameRows === 1) {
    return [truncateToPhysicalRows(titleLine, width, 1)];
  }

  if (chromeRows() + 1 > maxFrameRows) {
    hintLine = truncateToPhysicalRows(hintLine, width, 1);
  }
  if (chromeRows() + 1 > maxFrameRows) {
    titleLine = truncateToPhysicalRows(titleLine, width, 1);
    if (filterLine) filterLine = truncateToPhysicalRows(filterLine, width, 1);
    if (noticeLine) noticeLine = truncateToPhysicalRows(noticeLine, width, 1);
  }
  if (chromeRows() + 1 > maxFrameRows) {
    hintLine = null;
  }
  if (chromeRows() + 1 > maxFrameRows) {
    noticeLine = null;
  }
  if (chromeRows() + 1 > maxFrameRows) {
    filterLine = null;
  }

  const optionBudget = Math.max(1, maxFrameRows - chromeRows());
  const optionSection: string[] = [];

  if (filtered.length === 0) {
    optionSection.push(
      truncateToPhysicalRows(`  ${chalk.dim("(no matching options)")}`, width, optionBudget),
    );
  } else {
    const formatted = filtered.map((opt, idx) =>
      formatPickerOptionLine(opt, idx === state.cursor && !opt.disabled),
    );
    const formattedRows = formatted.map((line) =>
      countSingleLinePhysicalRows(line, width),
    );

    const anchor =
      state.cursor >= 0 && state.cursor < filtered.length
        ? state.cursor
        : Math.max(0, Math.min(state.scrollOffset, filtered.length - 1));
    const preferredStart = Math.max(0, Math.min(state.scrollOffset, anchor));

    const topIndicator = (s: number): string | null =>
      s > 0 ? chalk.dim(`  ↑ ${s} more`) : null;
    const bottomIndicator = (e: number): string | null =>
      e < filtered.length ? chalk.dim(`  ↓ ${filtered.length - e} more`) : null;

    const windowRowCost = (s: number, e: number): number => {
      let sum = rowCost(topIndicator(s)) + rowCost(bottomIndicator(e));
      for (let i = s; i < e; i++) {
        sum += formattedRows[i]!;
      }
      return sum;
    };

    let start = anchor;
    let end = anchor + 1;

    if (windowRowCost(start, end) <= optionBudget) {
      // Expand back toward `preferredStart` to preserve stable scroll position.
      while (
        start > preferredStart &&
        end - start < state.maxVisible &&
        windowRowCost(start - 1, end) <= optionBudget
      ) {
        start--;
      }
      // Expand downward within the remaining physical row budget.
      while (
        end < filtered.length &&
        end - start < state.maxVisible &&
        windowRowCost(start, end + 1) <= optionBudget
      ) {
        end++;
      }
      // Use any remaining vertical room above `start`.
      while (
        start > 0 &&
        end - start < state.maxVisible &&
        windowRowCost(start - 1, end) <= optionBudget
      ) {
        start--;
      }

      const topLine = topIndicator(start);
      if (topLine) optionSection.push(topLine);
      for (let i = start; i < end; i++) {
        optionSection.push(formatted[i]!);
      }
      const bottomLine = bottomIndicator(end);
      if (bottomLine) optionSection.push(bottomLine);
    } else {
      // Even the anchored option plus overflow indicators exceeds `optionBudget`:
      // keep indicators only if they still leave >= 1 row for the active option,
      // and truncate the active option to fit the remaining rows.
      let topLine = topIndicator(start);
      let bottomLine = bottomIndicator(end);
      if (topLine) topLine = truncateToPhysicalRows(topLine, width, 1);
      if (bottomLine) bottomLine = truncateToPhysicalRows(bottomLine, width, 1);

      while (rowCost(topLine) + rowCost(bottomLine) + 1 > optionBudget) {
        if (bottomLine) {
          bottomLine = null;
        } else if (topLine) {
          topLine = null;
        } else {
          break;
        }
      }

      const anchorBudget = Math.max(
        1,
        optionBudget - rowCost(topLine) - rowCost(bottomLine),
      );
      if (topLine) optionSection.push(topLine);
      optionSection.push(
        truncateToPhysicalRows(formatted[anchor]!, width, anchorBudget),
      );
      if (bottomLine) optionSection.push(bottomLine);
    }
  }

  const lines: string[] = [titleLine];
  if (noticeLine) lines.push(noticeLine);
  if (filterLine) lines.push(filterLine);
  lines.push(...optionSection);
  if (hintLine) lines.push(hintLine);
  return lines;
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
  signal?: AbortSignal;
  /** Internal testing hook: skip `readline.emitKeypressEvents` when passing a mock emitter. */
  skipEmitKeypressEvents?: boolean;
  /** Internal testing hook: override default `process.kill(process.pid, sig)` when re-raising standalone SIGTERM. */
  onTerminateSignal?: (signal: NodeJS.Signals) => void;
}): Promise<PickerResult<T>> {
  const { input, output } = params;
  if (params.signal?.aborted) {
    return { status: "aborted", reason: "signal" };
  }

  const maxVisible = Math.max(1, Math.min(12, (output.rows ?? 24) - 6));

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
  let sigtermReceived = false;

  const clearFrame = () => {
    if (renderedLines > 0) {
      output.write(`\x1b[${renderedLines}A\r\x1b[J`);
      renderedLines = 0;
    }
  };

  const drawFrame = () => {
    clearFrame();
    const lines = renderPickerLines(state, {
      columns: output.columns ?? 80,
      rows: output.rows ?? 24,
    });
    output.write(`${lines.join("\n")}\n`);
    renderedLines = countPhysicalRows(lines, output.columns ?? 80);
  };

  if (canSetRaw) {
    input.setRawMode!(true);
  }
  input.resume?.();
  output.write("\x1b[?25l");

  let result: PickerResult<T>;
  try {
    drawFrame();

    result = await new Promise<PickerResult<T>>((resolve) => {
      let settled = false;
      const finish = (res: PickerResult<T>) => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve(res);
      };

      const cleanup = () => {
        removeListener(input, "keypress", onKeypress);
        process.off("SIGTERM", onSigTerm);
        params.signal?.removeEventListener("abort", onAbort);
      };

      const onSigTerm = () => {
        sigtermReceived = true;
        finish({ status: "aborted", reason: "sigterm" });
      };

      const onAbort = () => {
        finish({ status: "aborted", reason: "signal" });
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
          finish({ status: "confirmed", value: state.selectedValue as T });
          return;
        }
        if (state.status === "cancelled") {
          finish({ status: "cancelled" });
          return;
        }
        if (state.status === "aborted") {
          finish({ status: "aborted", reason: "ctrl_c" });
          return;
        }
        drawFrame();
      };

      input.on("keypress", onKeypress);
      process.once("SIGTERM", onSigTerm);
      params.signal?.addEventListener("abort", onAbort, { once: true });
    });
  } finally {
    clearFrame();
    output.write("\x1b[?25h");
    if (canSetRaw) {
      input.setRawMode!(hadRawMode);
    }
  }

  // If SIGTERM arrived and no caller-level SIGTERM handler remains to finish
  // shutdown, re-deliver SIGTERM now that the terminal has been restored.
  if (sigtermReceived && process.listenerCount("SIGTERM") === 0) {
    const deliver =
      params.onTerminateSignal ??
      ((sig: NodeJS.Signals) => {
        process.kill(process.pid, sig);
      });
    deliver("SIGTERM");
  }

  return result;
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
  signal?: AbortSignal;
  skipEmitKeypressEvents?: boolean;
  onTerminateSignal?: (signal: NodeJS.Signals) => void;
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
    signal: params.signal,
    skipEmitKeypressEvents: params.skipEmitKeypressEvents,
    onTerminateSignal: params.onTerminateSignal,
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
  signal?: AbortSignal;
  skipEmitKeypressEvents?: boolean;
  onTerminateSignal?: (signal: NodeJS.Signals) => void;
}): Promise<PickerResult<{ providerId: ProviderId; model: string }>> {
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
      signal: params.signal,
      skipEmitKeypressEvents: params.skipEmitKeypressEvents,
      onTerminateSignal: params.onTerminateSignal,
    });

    if (providerChoice.status === "cancelled") {
      return { status: "cancelled" };
    }
    if (providerChoice.status === "aborted") {
      return { status: "aborted", reason: providerChoice.reason };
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
      signal: params.signal,
      skipEmitKeypressEvents: params.skipEmitKeypressEvents,
      onTerminateSignal: params.onTerminateSignal,
    });

    if (modelChoice.status === "confirmed") {
      return {
        status: "confirmed",
        value: { providerId: chosenProvider, model: modelChoice.value },
      };
    }
    if (modelChoice.status === "aborted") {
      return { status: "aborted", reason: modelChoice.reason };
    }
    // `cancelled` (Esc) on model step loops back to provider picker!
  }
}
