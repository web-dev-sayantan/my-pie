import "dotenv/config";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { ContextTracker } from "../src/context.js";
import { DEFAULT_BASE_SYSTEM_PROMPT } from "../src/session.js";
import { SqliteSessionStore } from "../src/store.js";
import { createDefaultToolRegistry } from "../src/tool-registry.js";
import type { Message } from "../src/types.js";

const DEMO_DIR = path.dirname(fileURLToPath(import.meta.url));
const DB_PATH = path.join(DEMO_DIR, "demo.db");
const SANDBOX_CWD = path.join(DEMO_DIR, "sandbox-app");
const PROVIDER_ID = process.env.PROVIDER || "omlx";
const MODEL = process.env.MODEL || "Qwen3.6-35B-A3B";

function removeIfExists(filePath: string) {
  if (fs.existsSync(filePath)) {
    fs.unlinkSync(filePath);
  }
}

function makeBulkyFileDump(filename: string, lines: number): string {
  const rows: string[] = [];
  for (let i = 1; i <= lines; i++) {
    rows.push(
      `${String(i).padStart(4, " ")} | export function moduleStep_${i}(input: Record<string, unknown>) { return { ok: true, step: ${i}, file: "${filename}", summary: "Verbose historical code read kept in raw tool output" }; }`,
    );
  }
  return rows.join("\n");
}

function makeBulkyTestLog(entries: number): string {
  const rows: string[] = [];
  for (let i = 1; i <= entries; i++) {
    rows.push(
      `[11:42:${String(i % 60).padStart(2, "0")}] PASS spec_${i}: verified receipt subtotal, tip rounding, currency formatting, and theme toggle state transition (${12 + (i % 19)}ms)`,
    );
  }
  return rows.join("\n");
}

function seedBloatedCompactionSession(store: SqliteSessionStore) {
  const windowLimit = 16_384;
  const tools = createDefaultToolRegistry().toLoopTools();

  const messages: Message[] = [
    {
      role: "user",
      content:
        "Audit the entire TabSplit codebase, inspect all stylesheets and scripts, and summarize every function.",
    },
    {
      role: "assistant",
      text: "Let me read the core application files and styles first.",
      toolCalls: [
        { id: "seed_call_1", name: "read_file", input: { path: "app.js" } },
        { id: "seed_call_2", name: "read_file", input: { path: "styles.css" } },
      ],
    },
    {
      role: "tool_results",
      results: [
        {
          toolCallId: "seed_call_1",
          name: "read_file",
          output: makeBulkyFileDump("app.js", 78),
          isError: false,
        },
        {
          toolCallId: "seed_call_2",
          name: "read_file",
          output: makeBulkyFileDump("styles.css", 78),
          isError: false,
        },
      ],
    },
    {
      role: "assistant",
      text: "I inspected `app.js` and `styles.css`. `calculateSummary()` handles subtotal, tip, total, and per-person split, while `styles.css` defines the daylight and `body.theme-evening` variables.",
      toolCalls: [],
    },
    {
      role: "user",
      content:
        "Now run a full verbose search and diagnostic log dump across the workspace so we have all references.",
    },
    {
      role: "assistant",
      text: "Running workspace grep and full verbose verification logs now.",
      toolCalls: [
        { id: "seed_call_3", name: "grep", input: { query: "theme" } },
        { id: "seed_call_4", name: "bash", input: { command: "node check.mjs --verbose" } },
      ],
    },
    {
      role: "tool_results",
      results: [
        {
          toolCallId: "seed_call_3",
          name: "grep",
          output: makeBulkyFileDump("grep-matches.txt", 60),
          isError: false,
        },
        {
          toolCallId: "seed_call_4",
          name: "bash",
          output: makeBulkyTestLog(78),
          isError: false,
        },
      ],
    },
    {
      role: "assistant",
      text: "Finished the verbose audit. All findings are distilled above — the raw tool outputs are still sitting in conversation history and taking up most of our 16k local context window.",
      toolCalls: [],
    },
  ];

  const tracker = new ContextTracker(windowLimit);
  const breakdown = tracker.breakdown({
    system: DEFAULT_BASE_SYSTEM_PROMPT,
    tools,
    messages,
  });

  store.createSession({
    id: "demo_compact",
    title: "Act II: Context Compaction Demo (~82% full)",
    cwd: SANDBOX_CWD,
    providerId: PROVIDER_ID,
    model: MODEL,
    promptCaching: true,
    contextWindowOverride: windowLimit,
    state: {
      messages,
      contextTracker: tracker.snapshotState(),
    },
  });

  return breakdown;
}

function seedBackupCompletedSession(store: SqliteSessionStore) {
  const messages: Message[] = [
    {
      role: "user",
      content:
        "Users reported two bugs in TabSplit: picking a tip makes the total go down instead of up, and the Evening Mode button does nothing. Find and fix both, then run node check.mjs.",
    },
    {
      role: "assistant",
      text: "Let me inspect `app.js` and `styles.css` to trace both issues.",
      toolCalls: [
        { id: "bak_1", name: "read_file", input: { path: "app.js", offset: 1, limit: 30 } },
        { id: "bak_2", name: "grep", input: { query: "theme-evening" } },
      ],
    },
    {
      role: "tool_results",
      results: [
        {
          toolCallId: "bak_1",
          name: "read_file",
          output:
            "const total = subtotal - tipAmount;\nexport const EVENING_THEME_CLASS = \"dark-mode\";",
          isError: false,
        },
        {
          toolCallId: "bak_2",
          name: "grep",
          output: "styles.css:14: body.theme-evening {",
          isError: false,
        },
      ],
    },
    {
      role: "assistant",
      text: "Found both bugs! I'll fix the tip addition and align the Evening Mode class to `theme-evening`, then verify with `node check.mjs`.",
      toolCalls: [
        {
          id: "bak_3",
          name: "edit_file",
          input: {
            path: "app.js",
            old_text: "const total = subtotal - tipAmount;",
            new_text: "const total = subtotal + tipAmount;",
          },
        },
        {
          id: "bak_4",
          name: "edit_file",
          input: {
            path: "app.js",
            old_text: 'export const EVENING_THEME_CLASS = "dark-mode";',
            new_text: 'export const EVENING_THEME_CLASS = "theme-evening";',
          },
        },
        { id: "bak_5", name: "bash", input: { command: "node check.mjs" } },
      ],
    },
    {
      role: "tool_results",
      results: [
        { toolCallId: "bak_3", name: "edit_file", output: "Updated app.js", isError: false },
        { toolCallId: "bak_4", name: "edit_file", output: "Updated app.js", isError: false },
        {
          toolCallId: "bak_5",
          name: "bash",
          output: "PASS: TabSplit math and Evening Mode theme class verified!",
          isError: false,
        },
      ],
    },
    {
      role: "assistant",
      text: "Both bugs are fixed and verified with `node check.mjs`:\n1. Changed `subtotal - tipAmount` to `subtotal + tipAmount` in `calculateSummary()`.\n2. Updated `EVENING_THEME_CLASS` to `\"theme-evening\"` to match `styles.css`.",
      toolCalls: [],
    },
  ];

  const tracker = new ContextTracker(32_768);
  store.createSession({
    id: "demo_backup",
    title: "Backup Save: TabSplit Fixed & Verified",
    cwd: SANDBOX_CWD,
    providerId: PROVIDER_ID,
    model: MODEL,
    promptCaching: true,
    contextWindowOverride: 32_768,
    state: {
      messages,
      contextTracker: tracker.snapshotState(),
    },
  });
}

function main() {
  removeIfExists(DB_PATH);
  removeIfExists(`${DB_PATH}-wal`);
  removeIfExists(`${DB_PATH}-shm`);

  const store = new SqliteSessionStore(DB_PATH);
  try {
    const compactBreakdown = seedBloatedCompactionSession(store);
    seedBackupCompletedSession(store);

    console.log(`Seeded demo SQLite database at: ${DB_PATH}`);
    console.log(`  Provider / Model: ${PROVIDER_ID} / ${MODEL}`);
    console.log(
      `  1) demo_compact -> ${compactBreakdown.totalTokens.toLocaleString()} / ${compactBreakdown.limitTokens.toLocaleString()} tokens (${compactBreakdown.percent.toFixed(1)}% full — ready for /context, /compact, /restore)`,
    );
    console.log("  2) demo_backup  -> Clean completed TabSplit fix session");
  } finally {
    store.close();
  }
}

main();
