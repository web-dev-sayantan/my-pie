import readline from "node:readline/promises";

export type TerminalInputStream = NodeJS.ReadableStream & {
  isTTY?: boolean;
  isRaw?: boolean;
  setRawMode?: (mode: boolean) => void;
};

export type TerminalOutputStream = NodeJS.WritableStream & {
  isTTY?: boolean;
  rows?: number;
  columns?: number;
};

/**
 * Coordinates exclusive ownership of `stdin` between line-oriented `readline`
 * prompts and raw-mode interactive pickers.
 *
 * - In interactive TTY mode, `rl.question(prompt, { signal })` is used and
 *   aborted explicitly whenever `readline` closes (e.g. `Ctrl+C` or `Ctrl+D`),
 *   preventing Node's `readline/promises` from hanging indefinitely on close.
 *   `readline` is closed before entering raw-mode pickers (preserving command
 *   history across recreations) to avoid keypress/echo collisions.
 * - In non-TTY (piped) mode, an async line iterator on `readline` is used so
 *   multi-line piped input is never dropped when stdin reaches EOF early.
 */
export class TerminalController {
  private readonly input: TerminalInputStream;
  private readonly output: TerminalOutputStream;
  private readonly onInterrupt?: () => boolean;
  private rl: readline.Interface | null = null;
  private nonTtyIterator: AsyncIterator<string> | null = null;
  private pendingQuestionAbort: AbortController | null = null;
  private history: string[] = [];
  private closed = false;

  constructor(
    input: TerminalInputStream,
    output: TerminalOutputStream,
    options?: { onInterrupt?: () => boolean },
  ) {
    this.input = input;
    this.output = output;
    this.onInterrupt = options?.onInterrupt;
  }

  get isInteractive(): boolean {
    return Boolean(this.input.isTTY && this.output.isTTY);
  }

  /**
   * Read one line from the user.
   * Returns `null` on EOF (`Ctrl+D`) or `Ctrl+C` at the idle prompt.
   */
  async readLine(prompt: string): Promise<string | null> {
    if (this.closed) return null;

    if (!this.isInteractive) {
      this.output.write(prompt);
      const iter = this.ensureNonTtyIterator();
      try {
        const next = await iter.next();
        if (next.done) return null;
        return next.value;
      } catch {
        return null;
      }
    }

    const rl = this.ensureReadline();
    const controller = new AbortController();
    this.pendingQuestionAbort = controller;
    try {
      return await rl.question(prompt, { signal: controller.signal });
    } catch {
      return null;
    } finally {
      if (this.pendingQuestionAbort === controller) {
        this.pendingQuestionAbort = null;
      }
    }
  }

  /**
   * Temporarily release `readline`'s listeners on `stdin` so an interactive
   * raw-mode widget (such as the provider/model picker) has exclusive input
   * control, then allow the next `readLine()` to resume cleanly with history.
   */
  async withExclusiveInput<T>(fn: () => Promise<T>): Promise<T> {
    this.suspendReadline();
    try {
      return await fn();
    } finally {
      if (this.input.isTTY && this.input.isRaw) {
        this.input.setRawMode?.(false);
      }
    }
  }

  close(): void {
    this.closed = true;
    this.suspendReadline();
  }

  private ensureNonTtyIterator(): AsyncIterator<string> {
    if (!this.nonTtyIterator) {
      const rl = this.ensureReadline();
      this.nonTtyIterator = rl[Symbol.asyncIterator]();
    }
    return this.nonTtyIterator;
  }

  private ensureReadline(): readline.Interface {
    if (this.rl) return this.rl;
    const rl = readline.createInterface({
      input: this.input,
      output: this.isInteractive ? this.output : undefined,
      terminal: this.isInteractive,
      history: this.history,
    });
    rl.on("history", (nextHistory) => {
      this.history = [...nextHistory];
    });
    rl.on("SIGINT", () => {
      if (this.onInterrupt?.()) {
        return;
      }
      rl.close();
    });
    rl.on("close", () => {
      if (this.rl === rl) {
        this.rl = null;
      }
      this.pendingQuestionAbort?.abort();
    });
    this.rl = rl;
    return rl;
  }

  private suspendReadline(): void {
    this.nonTtyIterator = null;
    this.pendingQuestionAbort?.abort();
    this.pendingQuestionAbort = null;
    if (!this.rl) return;
    const active = this.rl;
    this.rl = null;
    active.close();
  }
}
