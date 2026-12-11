interface Fixture {
  id: string;
  prompt: string;
  files: Record<string, string>;
  expectedEdits: Record<string, string>;
  assertions: string;
  verificationCommand?: string;
}

export const fixtures: Fixture[] = [
  {
    id: "clamp-boundaries",
    prompt: "Fix clamp.mjs so clamp(value, min, max) caps values below min and above max without changing values in range.",
    files: {
      "clamp.mjs": "export const clamp = (value, min, max) => Math.max(min, value);\n",
    },
    expectedEdits: {
      "clamp.mjs": "export const clamp = (value, min, max) => Math.min(max, Math.max(min, value));\n",
    },
    assertions: `
      const { clamp } = await load("clamp.mjs");
      assert.deepEqual([-2, 1, 8].map(value => clamp(value, 0, 3)), [0, 1, 3]);
      assert.equal(clamp(0, -5, -1), -1);
    `,
  },
  {
    id: "case-insensitive-users",
    prompt: "Make the user registry case-insensitive. Add a normalizeName export in names.mjs and use it from both the register and lookup functions in users.mjs. Keep whitespace significant.",
    files: {
      "names.mjs": "export const displayName = (name) => name;\n",
      "users.mjs": "export const register = (users, name, user) => users.set(name, user);\nexport const lookup = (users, name) => users.get(name);\n",
    },
    expectedEdits: {
      "names.mjs": "export const displayName = (name) => name;\nexport const normalizeName = (name) => name.toLowerCase();\n",
      "users.mjs": "import { normalizeName } from './names.mjs';\nexport const register = (users, name, user) => users.set(normalizeName(name), user);\nexport const lookup = (users, name) => users.get(normalizeName(name));\n",
    },
    assertions: `
      const { normalizeName, displayName } = await load("names.mjs");
      const { register, lookup } = await load("users.mjs");
      const users = new Map();
      assert.equal(displayName("ALICE"), "ALICE");
      assert.equal(normalizeName(" Alice "), " alice ");
      register(users, "Alice", 1);
      assert.equal(lookup(users, "aLICE"), 1);
      assert.equal(lookup(users, " ALICE "), undefined);
      assert.equal(users.get("alice"), 1);
    `,
  },
  {
    id: "run-regression-test",
    prompt: "Fix totalPrice in price.mjs so a quantity of zero produces zero. Keep the default quantity at 1 and run `node --test price.test.mjs` to verify the fix.",
    files: {
      "price.mjs": "export const totalPrice = (unitPrice, quantity) => unitPrice * (quantity || 1);\n",
      "price.test.mjs": "import assert from 'node:assert/strict';\nimport { totalPrice } from './price.mjs';\nassert.equal(totalPrice(7, 0), 0);\nassert.equal(totalPrice(7, 2), 14);\nassert.equal(totalPrice(7), 7);\n",
    },
    expectedEdits: {
      "price.mjs": "export const totalPrice = (unitPrice, quantity = 1) => unitPrice * quantity;\n",
    },
    assertions: `
      const { totalPrice } = await load("price.mjs");
      assert.equal(totalPrice(7, 0), 0);
      assert.equal(totalPrice(7), 7);
      assert.equal(totalPrice(2.5, 3), 7.5);
    `,
    verificationCommand: "node --test price.test.mjs",
  },
];
