import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { EVENING_THEME_CLASS, calculateSummary } from "./app.js";

const dir = path.dirname(fileURLToPath(import.meta.url));
const css = fs.readFileSync(path.join(dir, "styles.css"), "utf8");

// 1. Verify tip is ADDED to subtotal (not subtracted).
const sampleItems = [
  { name: "Oat Cortado", price: 5.5 },
  { name: "Almond Croissant", price: 6.5 },
  { name: "Cold Brew Flight", price: 8.0 },
];
const summary = calculateSummary(sampleItems, 20, 2);

assert.equal(summary.subtotal, 20, "Subtotal should be $20.00");
assert.equal(summary.tipAmount, 4, "20% tip on $20 should be $4.00");
assert.equal(
  summary.total,
  24,
  `Expected total to be $24.00 ($20 + $4 tip), got $${summary.total}`,
);
assert.equal(
  summary.perPerson,
  12,
  `Expected per-person share to be $12.00, got $${summary.perPerson}`,
);

// 2. Verify Evening Mode toggles the exact CSS class styled in styles.css.
assert.ok(
  css.includes(`body.${EVENING_THEME_CLASS}`),
  `EVENING_THEME_CLASS is "${EVENING_THEME_CLASS}", but styles.css does not define body.${EVENING_THEME_CLASS}`,
);

console.log("PASS: TabSplit math and Evening Mode theme class verified!");
