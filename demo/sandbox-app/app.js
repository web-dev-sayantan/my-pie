/**
 * Pure bill & tip calculation logic for TabSplit.
 * Exported so `node check.mjs` can verify it offline without a browser.
 */
export function calculateSummary(items, tipPercent, people) {
  const safePeople = Math.max(1, Number(people) || 1);
  const subtotal = items.reduce((sum, item) => sum + Number(item.price || 0), 0);
  const tipAmount = subtotal * (Number(tipPercent || 0) / 100);

  const total = subtotal - tipAmount;
  const perPerson = total / safePeople;

  return {
    subtotal: roundMoney(subtotal),
    tipAmount: roundMoney(tipAmount),
    total: roundMoney(total),
    perPerson: roundMoney(perPerson),
  };
}

export const EVENING_THEME_CLASS = "dark-mode";

function roundMoney(amount) {
  return Math.round(amount * 100) / 100;
}

function formatMoney(amount) {
  return `$${amount.toFixed(2)}`;
}

// Browser UI wiring (skipped cleanly when imported from Node tests).
if (typeof document !== "undefined") {
  const state = {
    items: [
      { id: 1, name: "Oat Cortado", price: 5.5 },
      { id: 2, name: "Almond Croissant", price: 6.5 },
      { id: 3, name: "Cold Brew Flight", price: 8.0 },
    ],
    tipPercent: 15,
    people: 2,
    nextId: 4,
  };

  const itemListEl = document.getElementById("item-list");
  const itemCountEl = document.getElementById("item-count");
  const subtotalEl = document.getElementById("subtotal-value");
  const tipLabelEl = document.getElementById("tip-label");
  const tipValueEl = document.getElementById("tip-value");
  const totalEl = document.getElementById("total-value");
  const perPersonEl = document.getElementById("per-person-value");
  const peopleCountEl = document.getElementById("people-count");
  const themeBtn = document.getElementById("theme-toggle");

  function render() {
    itemListEl.innerHTML = "";
    for (const item of state.items) {
      const li = document.createElement("li");
      li.className = "item-row";
      li.innerHTML = `
        <span>${item.name}</span>
        <span class="item-meta">
          <span>${formatMoney(item.price)}</span>
          <button type="button" class="remove-btn" data-remove="${item.id}" aria-label="Remove ${item.name}">&times;</button>
        </span>
      `;
      itemListEl.appendChild(li);
    }

    itemCountEl.textContent = `${state.items.length} ${state.items.length === 1 ? "item" : "items"}`;
    peopleCountEl.textContent = String(state.people);

    const summary = calculateSummary(
      state.items,
      state.tipPercent,
      state.people,
    );
    subtotalEl.textContent = formatMoney(summary.subtotal);
    tipLabelEl.textContent = `Tip (${state.tipPercent}%)`;
    tipValueEl.textContent = formatMoney(summary.tipAmount);
    totalEl.textContent = formatMoney(summary.total);
    perPersonEl.textContent = formatMoney(summary.perPerson);
  }

  document.getElementById("add-item-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const nameInput = document.getElementById("item-name");
    const priceInput = document.getElementById("item-price");
    const name = nameInput.value.trim();
    const price = Number(priceInput.value);
    if (!name || !Number.isFinite(price) || price <= 0) return;

    state.items.push({ id: state.nextId++, name, price });
    nameInput.value = "";
    priceInput.value = "";
    render();
  });

  itemListEl.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-remove]");
    if (!btn) return;
    const id = Number(btn.dataset.remove);
    state.items = state.items.filter((item) => item.id !== id);
    render();
  });

  document.querySelectorAll(".tip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.tipPercent = Number(btn.dataset.tip);
      document
        .querySelectorAll(".tip-btn")
        .forEach((b) => b.classList.toggle("active", b === btn));
      render();
    });
  });

  document.getElementById("people-dec").addEventListener("click", () => {
    state.people = Math.max(1, state.people - 1);
    render();
  });

  document.getElementById("people-inc").addEventListener("click", () => {
    state.people = Math.min(20, state.people + 1);
    render();
  });

  themeBtn.addEventListener("click", () => {
    const isEvening = document.body.classList.toggle(EVENING_THEME_CLASS);
    themeBtn.setAttribute("aria-pressed", String(isEvening));
    themeBtn.textContent = isEvening ? "Daylight Mode" : "Evening Mode";
  });

  render();
}
