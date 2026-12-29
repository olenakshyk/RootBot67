// Карта наказу (waiting_for = "order_card", AUT-1): масть і вартість крафту.
// Які масті й символи бувають, береться з бота (GET /meta); тут лише назви, кольори й значки.
// Чи є в колоді карта з такою вартістю крафту, перевіряє бот: інакше він відповідає помилкою.

import { useRef, useState } from "preact/hooks";
import { html, Icon, SendButton } from "./ui.js";

const SUIT_LOOK = {
  fox: { name: "Fox", color: "var(--fox)" },
  rabbit: { name: "Rabbit", color: "var(--rabbit)" },
  mouse: { name: "Mouse", color: "var(--mouse)" },
  bird: { name: "Bird", color: "var(--bird)" },
  any: { name: "Any", color: "var(--any)" },
};
const look = (k) => SUIT_LOOK[k] ?? { name: k, color: "var(--muted)" };

function CardPreview({ suit, cost, cardRef }) {
  const s = suit && look(suit);
  return html`
    <div class="card-stage" aria-hidden="true">
      <div class=${suit ? "card face-up" : "card"} ref=${cardRef}>
        <div class="card-face" style=${s ? `--c:${s.color}` : ""}>
          <header>${s && html`<${Icon} name=${suit} />`}<span>${s?.name}</span></header>
          <div class="card-art">${s && html`<${Icon} name=${suit} />`}</div>
          <div class="card-cost">
            ${cost.length
              ? cost.map((k, i) => html`<b key=${i} style=${`--c:${look(k).color}`}><${Icon} name=${k} /></b>`)
              : html`<small>no cost</small>`}
          </div>
        </div>
        <div class="card-back"><span>Pick a suit</span></div>
      </div>
    </div>
  `;
}

// Карта «летить» до табло бота: єдина анімація на сторінці, у відповідь на надсилання
function flyCard(card, target) {
  // прев'ю карти сховане (телефон): летіти нічому
  if (!card?.offsetParent || !target || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const from = card.getBoundingClientRect();
  const to = target.getBoundingClientRect();
  const ghost = card.cloneNode(true);
  ghost.classList.add("flying");
  Object.assign(ghost.style, { left: `${from.left}px`, top: `${from.top}px`, width: `${from.width}px`, margin: 0 });
  document.body.appendChild(ghost);
  requestAnimationFrame(() => {
    ghost.style.transform = `translate(${to.left + 10 - from.left}px, ${to.top - from.top}px) rotate(14deg) scale(0.2)`;
    ghost.style.opacity = "0.2";
  });
  setTimeout(() => ghost.remove(), 720);
}

export function OrderCardForm({ meta, sender, botRef }) {
  const [suit, setSuit] = useState(null);
  const [cost, setCost] = useState([]);
  const cardRef = useRef(null);
  const suitsRef = useRef(null);

  const suits = meta?.suits ?? [];
  const symbols = meta?.craft_symbols ?? [];
  const maxCost = meta?.max_craft_cost ?? 0;
  const invalid = !suit;

  const pickSuit = (k) => {
    setSuit(k);
    // фокус лишається на вибраній масті (roving tabindex)
    requestAnimationFrame(() => suitsRef.current?.querySelector(`[data-suit="${k}"]`)?.focus());
  };

  const onSuitKey = (e) => {
    const keys = suits;
    const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!d) return;
    e.preventDefault();
    const i = keys.indexOf(suit ?? keys[0]);
    pickSuit(keys[(i + d + keys.length) % keys.length]);
  };

  const submit = async (e) => {
    e.preventDefault();
    if (invalid || sender.busy) return;
    const ok = await sender.send("order-card", { suit, craft_cost: cost });
    if (ok) flyCard(cardRef.current, botRef.current);
  };

  return html`
    <form onSubmit=${submit} novalidate>
      <div class="sheet-grid">
        <${CardPreview} suit=${suit} cost=${cost} cardRef=${cardRef} />

        <fieldset class="suit-field">
          <legend>Card suit</legend>
          <div class="suits" role="radiogroup" aria-label="Card suit" ref=${suitsRef} onKeyDown=${onSuitKey}>
            ${suits.map(
              (k) => html`
                <button
                  key=${k}
                  type="button"
                  class="suit"
                  role="radio"
                  data-suit=${k}
                  aria-checked=${String(suit === k)}
                  tabindex=${suit === k || (!suit && k === suits[0]) ? 0 : -1}
                  onClick=${() => pickSuit(k)}
                >
                  <span class="token" style=${`--c:${look(k).color}`}><${Icon} name=${k} /></span>
                  <span>${look(k).name}</span>
                </button>
              `,
            )}
          </div>
        </fieldset>

        <fieldset class="cost-field">
          <legend>Crafting cost</legend>
          <p class="hint">The circles in the card's bottom-left corner. Tap a circle here to remove it.</p>
          <div class="cost-row">
            <div class="slots" aria-live="polite">
              ${cost.map(
                (k, i) => html`<button
                  key=${`c${i}`}
                  type="button"
                  class="slot filled"
                  style=${`--c:${look(k).color}`}
                  aria-label=${`Remove ${look(k).name}`}
                  onClick=${() => setCost(cost.filter((_, j) => j !== i))}
                >
                  <${Icon} name=${k} />
                </button>`,
              )}
              ${Array.from(
                { length: Math.max(maxCost - cost.length, 0) },
                (_, i) => html`<span key=${`e${i}`} class="slot" aria-hidden="true"></span>`,
              )}
            </div>
            ${cost.length > 0 && html`<button type="button" class="link" onClick=${() => setCost([])}>Clear</button>`}
          </div>
          <div class="adders">
            ${symbols.map(
              (k) => html`<button
                key=${k}
                type="button"
                class="chip"
                disabled=${cost.length >= maxCost}
                onClick=${() => setCost([...cost, k])}
              >
                <i style=${`--c:${look(k).color}`}><${Icon} name=${k} /></i>${look(k).name}
              </button>`,
            )}
          </div>
        </fieldset>

      </div>

      <div class="send-dock">
        <${SendButton}
          type="submit"
          label="Send card"
          busyLabel="Card sent"
          inflight=${sender.inflight}
          disabled=${invalid}
          busy=${sender.busy}
        />
        ${sender.error && html`<p class="send-error" role="alert">${sender.error}</p>`}
      </div>
    </form>
  `;
}
