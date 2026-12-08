import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const demoDir = path.dirname(fileURLToPath(import.meta.url));
const appPath = path.join(demoDir, "sandbox-app", "app.js");

let content = fs.readFileSync(appPath, "utf8");

// Restore Bug 1: subtract tip instead of adding it
content = content.replace(
  /const total = subtotal \+ tipAmount;/,
  "const total = subtotal - tipAmount;",
);

// Restore Bug 2: wrong CSS class name for Evening Mode
content = content.replace(
  /export const EVENING_THEME_CLASS = "theme-evening";/,
  'export const EVENING_THEME_CLASS = "dark-mode";',
);

fs.writeFileSync(appPath, content, "utf8");
console.log("Reset demo/sandbox-app/app.js back to the two intentional demo bugs.");
console.log("Run `node demo/sandbox-app/check.mjs` to confirm it fails before the live demo.");
