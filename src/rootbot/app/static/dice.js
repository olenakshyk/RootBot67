// Бій (waiting_for = "dice", AUT-2, AUT-3).
// game.dice: software — кубики кинув бот (state.battle.rolls). Оператор (для Бродяги — спершу його мечі) натискає
// «Roll the dice», два 12-гранні кубики котяться по лотку до кидка бота. Коли обидва впали, захисник може скинути
// Armorers чи Sappers (вирішує, вже бачачи кидок); оператор позначає їх і надсилає кидок назад боту
// (POST /signals/dice). Перезавантаження сторінки кидка не змінює: він у бота.
// game.dice: manual (battle.rolls = null) — люди кидають справжні кубики й вибирають тут, що випало, і карти.
// Хто скільки влучив, рахує бот (game/marquise_bot.resolve_battle).

import { useEffect, useRef, useState } from "preact/hooks";
import { BOT, FACTIONS, factionName, html, SendButton } from "./ui.js";

const SWORDS = [0, 1, 2, 3, 4, 5, 6, 7]; // непошкоджені мечі Бродяги; більше в партії не буває
const DEFAULT_DIE_MAX = 3; // поки довідники бота (GET /meta) не прийшли
const ROLL_MS = 1500; // скільки котиться перший кубик
const STAGGER_MS = 260; // другий падає трохи пізніше
// Карти, які захисник може скинути в бою бота (docs/game-rules.md, «Карти гравців проти бота»)
const DEFENDER_CARDS = [
  { key: "armorers", name: "Armorers", effect: "Ignores the rolled hits the defender takes" },
  { key: "sappers", name: "Sappers", effect: "Deals the bot 1 extra hit" },
];
const NO_CARDS = { armorers: false, sappers: false };

// Додекаедр спереду: десятикутний контур, п'ятикутна грань посередині й п'ять граней навколо
const R = 46;
const r = 25;
const pt = (radius, deg) => {
  const a = (deg * Math.PI) / 180;
  return [50 + radius * Math.cos(a), 50 + radius * Math.sin(a)];
};
const OUTER = Array.from({ length: 10 }, (_, i) => pt(R, -90 + i * 36));
const INNER = Array.from({ length: 5 }, (_, i) => pt(r, -90 + i * 72));
const poly = (pts) => pts.map((p) => p.map((n) => n.toFixed(1)).join(",")).join(" ");
const FACETS = INNER.map((p, i) =>
  poly([p, INNER[(i + 1) % 5], OUTER[(2 * i + 2) % 10], OUTER[2 * i + 1], OUTER[2 * i]]),
);
const SHADES = ["#e9dcb8", "#dccb9f", "#cfbb8a", "#d6c393", "#e3d4ab"]; // світло зліва згори

function D12({ value, rolling, index, onLanded, dieMax }) {
  const ref = useRef(null);
  const [shown, setShown] = useState(null);

  useEffect(() => {
    if (!rolling) return;
    const duration = ROLL_MS + index * STAGGER_MS;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setShown(value);
      onLanded();
      return;
    }
    // числа мелькають, щораз повільніше, поки кубик котиться
    const start = performance.now();
    let timer = 0;
    const flicker = () => {
      const p = (performance.now() - start) / duration;
      if (p >= 0.82) return setShown(value);
      setShown(Math.floor(Math.random() * (dieMax + 1)));
      timer = setTimeout(flicker, 45 + p * p * 260);
    };
    flicker();

    const dir = index ? 1 : -1;
    const spin = dir * (620 + Math.random() * 300);
    const x0 = -170 - index * 40;
    const anim = ref.current.animate(
      [
        { transform: `translate(${x0}px, -70px) rotate(${spin}deg) scale(0.85)`, offset: 0 },
        { transform: `translate(${x0 * 0.45}px, 6px) rotate(${spin * 0.45}deg) scale(1)`, offset: 0.38 },
        { transform: `translate(${x0 * 0.2}px, -26px) rotate(${spin * 0.18}deg)`, offset: 0.56 },
        { transform: `translate(${x0 * 0.06}px, 3px) rotate(${dir * 14}deg)`, offset: 0.74 },
        { transform: `translate(0, -6px) rotate(${-dir * 4}deg)`, offset: 0.87 },
        { transform: "translate(0, 0) rotate(0deg)", offset: 1 },
      ],
      { duration, easing: "cubic-bezier(0.25, 0.7, 0.35, 1)", fill: "both" },
    );
    anim.onfinish = () => {
      setShown(value);
      onLanded();
    };
    return () => {
      clearTimeout(timer);
      anim.onfinish = null;
    };
  }, [rolling]);

  const label = shown === null ? "Not rolled yet" : `Die shows ${shown}`;
  return html`
    <div class="die" ref=${ref} role="img" aria-label=${label}>
      <svg viewBox="0 0 100 100" aria-hidden="true">
        <polygon points=${poly(OUTER)} fill="#c3ad79" stroke="var(--ink)" stroke-width="3" stroke-linejoin="round" />
        ${FACETS.map(
          (f, i) => html`<polygon
            key=${i}
            points=${f}
            fill=${SHADES[i]}
            stroke="var(--ink)"
            stroke-width="1.6"
            stroke-linejoin="round"
          />`,
        )}
        <polygon points=${poly(INNER)} fill="#f6ecd2" stroke="var(--ink)" stroke-width="2" stroke-linejoin="round" />
        <text x="50" y="62" text-anchor="middle" class="die-value">${shown ?? "?"}</text>
      </svg>
    </div>
  `;
}

function Plate({ faction }) {
  const f = FACTIONS[faction] ?? { name: faction, color: "var(--muted)" };
  return html`<div class="plate torn" style=${`--faction:${f.color}`}>${f.name}</div>`;
}

// Ряд кнопок-значень (мечі Бродяги, грань кубика)
function Faces({ legend, hint, label, values, value, onChange, locked, kind = "swords" }) {
  return html`
    <fieldset class=${kind}>
      <legend>${legend}</legend>
      ${hint && html`<p class="hint">${hint}</p>`}
      <div class="faces" role="radiogroup" aria-label=${label}>
        ${values.map(
          (v) => html`<button
            key=${v}
            type="button"
            class="face"
            role="radio"
            aria-checked=${String(value === v)}
            aria-disabled=${String(locked)}
            onClick=${() => !locked && onChange(v)}
          >
            ${v}
          </button>`,
        )}
      </div>
    </fieldset>
  `;
}

function Swords({ value, onChange, locked }) {
  return html`<${Faces}
    legend="Vagabond's swords"
    hint="Undamaged swords: the Vagabond deals at most that many hits."
    label="Undamaged swords"
    values=${SWORDS}
    value=${value}
    onChange=${onChange}
    locked=${locked}
  />`;
}

function Versus({ battle }) {
  return html`<div class="versus" aria-label=${`Marquise bot attacks the ${factionName(battle.defender)}`}>
    <${Plate} faction=${BOT} />
    <span class="vs" aria-hidden="true">VS</span>
    <${Plate} faction=${battle.defender} />
  </div>`;
}

export function DiceForm({ battle, meta, sender }) {
  const dieMax = meta?.die_max ?? DEFAULT_DIE_MAX;
  return battle?.rolls
    ? html`<${BotRoll} battle=${battle} dieMax=${dieMax} sender=${sender} />`
    : html`<${ManualRoll} battle=${battle} dieMax=${dieMax} sender=${sender} />`;
}

function DefenderCards({ defender, cards, onToggle, locked }) {
  return html`
    <fieldset class="defender-cards">
      <legend>Cards the ${defender ? factionName(defender) : "defender"} discarded</legend>
      <p class="hint">Tap a card if the defender discarded it in this battle. None? Just send the roll.</p>
      <div class="card-toggles">
        ${DEFENDER_CARDS.map(
          (c) => html`<button
            key=${c.key}
            type="button"
            class="card-toggle"
            title=${c.effect}
            aria-pressed=${String(cards[c.key])}
            aria-disabled=${String(locked)}
            onClick=${() => !locked && onToggle(c.key)}
          >
            <b>${c.name}</b>
            <small>${c.effect}</small>
          </button>`,
        )}
      </div>
    </fieldset>
  `;
}

function useDefenderCards() {
  const [cards, setCards] = useState(NO_CARDS);
  const toggle = (key) => setCards((now) => ({ ...now, [key]: !now[key] }));
  return [cards, toggle];
}

// Кидок людей (game.dice: manual): що випало на двох кубиках і чи скинув захисник карти
function ManualRoll({ battle, dieMax, sender }) {
  const [swords, setSwords] = useState(null);
  const [rolls, setRolls] = useState([null, null]);
  const [cards, toggleCard] = useDefenderCards();
  const vagabond = battle?.defender === "vagabond";
  const faces = Array.from({ length: dieMax + 1 }, (_, i) => i);
  const ready = rolls.every((r) => r !== null) && (!vagabond || swords !== null);
  const pick = (i) => (v) => setRolls(rolls.map((r, j) => (j === i ? v : r)));
  const send = () =>
    ready && !sender.busy && sender.send("dice", { rolls, vagabond_swords: vagabond ? swords : null, ...cards });

  return html`
    <div>
      ${battle && html`<${Versus} battle=${battle} />`}
      ${vagabond && html`<${Swords} value=${swords} onChange=${setSwords} locked=${false} />`}
      ${[0, 1].map(
        (i) => html`<${Faces}
          key=${i}
          kind="die-faces"
          legend=${`Die ${i + 1}`}
          label=${`Die ${i + 1} shows`}
          values=${faces}
          value=${rolls[i]}
          onChange=${pick(i)}
          locked=${false}
        />`,
      )}
      <${DefenderCards} defender=${battle?.defender} cards=${cards} onToggle=${toggleCard} locked=${sender.busy} />
      <div class="send-dock">
        <${SendButton}
          label="Send the roll"
          busyLabel="Roll sent"
          inflight=${sender.inflight}
          disabled=${!ready}
          busy=${sender.busy}
          onClick=${send}
        />
        ${sender.error && html`<p class="send-error" role="alert">${sender.error}</p>`}
      </div>
    </div>
  `;
}

// Кидок бота (game.dice: software). phase: ready -> rolling -> landed (кидок іде назад боту)
function BotRoll({ battle, dieMax, sender }) {
  const [swords, setSwords] = useState(null);
  const [phase, setPhase] = useState("ready");
  const [cards, toggleCard] = useDefenderCards();
  const landed = useRef(0);
  const rolls = battle.rolls;
  const vagabond = battle.defender === "vagabond";
  const canRoll = phase === "ready" && (!vagabond || swords !== null) && !sender.busy;

  const send = () => !sender.busy && sender.send("dice", { rolls, vagabond_swords: vagabond ? swords : null, ...cards });

  const roll = () => {
    if (!canRoll) return;
    landed.current = 0;
    setPhase("rolling");
  };

  const onLanded = () => {
    landed.current += 1;
    if (landed.current === 2) setPhase("landed");
  };

  let status = null;
  if (phase === "rolling") status = "Rolling…";
  else if (phase === "landed" && sender.busy && !sender.inflight)
    status = `Rolled ${rolls[0]} and ${rolls[1]}. The bot works out the hits.`;
  else if (phase === "landed") status = `Rolled ${rolls[0]} and ${rolls[1]}.`;

  return html`
    <div>
      <${Versus} battle=${battle} />
      ${vagabond && html`<${Swords} value=${swords} onChange=${setSwords} locked=${phase !== "ready"} />`}

      <div class="tray" aria-live="polite">
        <div class="tray-dice">
          ${[0, 1].map(
            (i) => html`<${D12}
              key=${i}
              index=${i}
              value=${phase === "ready" ? null : rolls[i]}
              rolling=${phase !== "ready"}
              onLanded=${onLanded}
              dieMax=${dieMax}
            />`,
          )}
        </div>
        <p class="tray-status">${status ?? "Roll to see the bot's dice."}</p>
      </div>

      ${phase === "landed" &&
      html`<${DefenderCards} defender=${battle.defender} cards=${cards} onToggle=${toggleCard} locked=${sender.busy} />`}

      <div class="send-dock">
        ${phase === "landed"
          ? html`<${SendButton}
              label=${sender.error ? "Send the roll again" : "Send to the bot"}
              busyLabel="Sent"
              inflight=${sender.inflight}
              busy=${sender.busy}
              type="button"
              onClick=${send}
            />`
          : html`<button
              type="button"
              class="slab torn primary"
              aria-disabled=${String(!canRoll)}
              onClick=${roll}
            >
              ${phase === "rolling" ? "Rolling…" : vagabond && swords === null ? "Pick the swords first" : "Roll the dice"}
            </button>`}
        ${sender.error && html`<p class="send-error" role="alert">${sender.error}</p>`}
      </div>
    </div>
  `;
}
