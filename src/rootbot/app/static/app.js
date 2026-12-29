// Застосунок оператора (ADR 0006, #26): Preact + htm, без збірки.
// Раз на секунду питає GET /state і показує екран за полями стану (step — лише підпис):
//   game_over                  -> кінець гри, «Play again»;   notice -> повідомлення бота;
//   waiting_for = "supply"     -> підготовка: розмістити воїнів запасу;
//   waiting_for = "order_card" -> карта наказу;   waiting_for = "dice" -> бій;
//   waiting_for = "your_turn"  -> stuck_on: доробити крок руками; phase: зняти втрати після боїв;
//                                 error: хід перервано; інакше хід людей;
//   waiting_for = null         -> бот ходить (або готується).
// Шляхи API: docs/requirements/operator-server.md -> HTTP API.

import { render } from "preact";
import { useCallback, useEffect, useRef, useState } from "preact/hooks";
import { signal, useBotState, useMeta } from "./api.js";
import { DiceForm } from "./dice.js";
import { startForest } from "./forest.js";
import { setSkyTime } from "./sky.js";
import { OrderCardForm } from "./order-card.js";
import {
  BirdsongNotice,
  BotMoving,
  Connecting,
  EndGameDialog,
  GameOver,
  LossesRemoval,
  NeedsHelp,
  OtherSignals,
  PHASE_NAME,
  PlayersTurn,
  Starting,
  SupplyPlacement,
} from "./screens.js";
import { Banner, factionName, html, Scores, Todo, Wordmark } from "./ui.js";

const SENT_TIMEOUT_MS = 8000; // скільки чекати, поки бот відреагує на сигнал, перш ніж знову дати кнопку
const TOAST_MS = 3500;

function viewOf(state) {
  if (!state) return "connecting";
  if (state.game_over) return "game_over";
  if (state.notice?.kind === "birdsong") return "notice";
  if (state.waiting_for === "supply") return "supply";
  if (state.waiting_for === "order_card") return "order_card";
  if (state.waiting_for === "dice") return "dice";
  if (state.waiting_for === "your_turn") {
    if (state.stuck_on || state.error) return "help"; // доробити крок або хід перервано
    return state.phase ? "losses" : "players";
  }
  if (state.step === "starting") return "starting"; // BotStatus за замовчуванням: Orchestrator ще не почав
  return "moving";
}

// Надсилання сигналів. Після сигналу, що чекає відповіді бота, кнопки неактивні,
// доки стан не зміниться (або SENT_TIMEOUT_MS), щоб не надіслати двічі.
function useSender(state, offline, toast) {
  const [inflight, setInflight] = useState(false);
  const [error, setError] = useState(null);
  const [sentKey, setSentKey] = useState(null);
  const key = state ? `${state.step}|${state.waiting_for}|${state.error}` : null;

  useEffect(() => setError(null), [key]);
  useEffect(() => {
    if (sentKey === null) return;
    const t = setTimeout(() => setSentKey(null), SENT_TIMEOUT_MS);
    return () => clearTimeout(t);
  }, [sentKey]);

  // note: сигнал без відповіді бота (карта): лише сповіщення, кнопки не блокуються
  const send = async (name, body, note) => {
    if (offline) return false;
    setInflight(true);
    if (!note) setError(null);
    try {
      await signal(name, body);
      if (note) toast(note);
      else setSentKey(key);
      return true;
    } catch (e) {
      if (note) toast(e.message);
      else setError(e.message);
      return false;
    } finally {
      setInflight(false);
    }
  };

  return { send, inflight, error, busy: offline || inflight || (sentKey !== null && sentKey === key) };
}

function useToast() {
  const [toast, setToast] = useState(null);
  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), TOAST_MS);
    return () => clearTimeout(t);
  }, [toast]);
  const show = useCallback((text) => setToast({ text, id: Date.now() }), []);
  return [toast, show];
}

function Main({ view, state, meta, sender, botRef }) {
  switch (view) {
    case "connecting":
      return html`<${Connecting} />`;
    case "starting":
      return html`<${Starting} />`;
    case "supply":
      return html`<${SupplyPlacement} state=${state} sender=${sender} />`;
    case "players":
      return html`<${PlayersTurn} sender=${sender} />`;
    case "losses":
      return html`<${LossesRemoval} sender=${sender} />`;
    case "notice":
      return html`<${BirdsongNotice} notice=${state.notice} />`;
    case "order_card":
      return html`<${OrderCardForm} meta=${meta} sender=${sender} botRef=${botRef} />`;
    case "dice":
      return html`<${DiceForm} battle=${state.battle} meta=${meta} sender=${sender} />`;
    case "help":
      return html`<${NeedsHelp} state=${state} sender=${sender} />`;
    case "game_over":
      return html`<${GameOver} state=${state} sender=${sender} />`;
    default:
      return html`<${BotMoving} state=${state} />`;
  }
}

// Пора доби на небі: фаза ходу бота; хід людей, підготовка й кінець гри — ніч
const PHASE_TIME = { Birdsong: "morning", Daylight: "day", Evening: "evening" };

const phaseOf = (state) => PHASE_NAME[state.phase] ?? null;

function timeOf(view, state) {
  if (view === "order_card" || view === "dice" || view === "losses") return "day";
  if (view === "moving" || view === "notice" || view === "help") return PHASE_TIME[phaseOf(state)] ?? "night";
  return "night";
}

function bannerOf(view, state) {
  switch (view) {
    case "connecting":
      return { title: "Connecting" };
    case "starting":
      return { title: "Getting ready" };
    case "supply":
      return { title: "Preparation", alarm: !!state.error };
    case "players":
      return { title: "Players' turn" };
    case "losses":
      return { title: "Battle losses", phase: "Daylight" };
    case "notice":
      return { title: "Birdsong", phase: "Birdsong" };
    case "order_card":
      return { title: "Order card", detail: state.day_again ? "Daylight again" : null, phase: "Daylight" };
    case "dice":
      return {
        title: "Battle",
        detail: state.battle ? `Clearing ${state.battle.clearing}` : null,
        phase: "Daylight",
      };
    case "help":
      return state.stuck_on
        ? { title: "Needs a hand", phase: phaseOf(state), alarm: true }
        : { title: "Turn stopped", alarm: true };
    case "game_over":
      return state.winner ? { title: `${factionName(state.winner)} wins!`, win: true } : { title: "Game over" };
    default:
      return { title: "Bot's turn", phase: phaseOf(state) };
  }
}

function instructionOf(view, state) {
  // day_again: попередня карта наказу була без вартості крафту (RepeatDay)
  if (view === "order_card" && state.day_again) {
    const left = state.cards_left;
    const count = left == null ? "" : ` (${left} ${left === 1 ? "card" : "cards"} left)`;
    return html`That card had no crafting cost, so Daylight starts again. Reveal the <b>next</b> card in the
      Schedule${count} and mark it here.`;
  }
  if (view === "order_card")
    return html`Reveal the <b>leftmost</b> card in the Schedule of Orders and mark it here: suit and crafting cost.`;
  if (view === "dice") {
    const where = state.battle ? `The bot attacks in clearing ${state.battle.clearing}. ` : "";
    return state.battle?.rolls
      ? `${where}The bot has rolled the dice: show the roll here.`
      : `${where}Roll both battle dice and enter what they show.`;
  }
  if (view === "losses")
    return "The bot has removed its own losses. Remove yours from every battle, then let the bot carry on.";
  return null;
}

function App() {
  const { state, offline } = useBotState();
  const meta = useMeta();
  const [toast, showToast] = useToast();
  const sender = useSender(state, offline, showToast);
  const [ending, setEnding] = useState(false);
  const botRef = useRef(null);

  const view = viewOf(state);
  const says = instructionOf(view, state);
  const playing = view !== "connecting" && view !== "game_over";

  // поки немає першого стану, небо не чіпаємо: інакше після кожного перезавантаження сонце
  // проходило б дугою від ночі до поточної пори
  const time = view === "connecting" ? null : timeOf(view, state);
  useEffect(() => {
    if (time) setSkyTime(time);
  }, [time]);

  return html`
    <div class="app">
      <header class="topbar">
        <${Wordmark} />
        <div class=${offline ? "link-state off" : "link-state"} role="status">
          <span class="lantern" aria-hidden="true"></span>${offline ? "No connection" : state ? "Connected to bot" : "Connecting…"}
        </div>
      </header>

      <div class="side">
        ${offline &&
        html`<p class="offline torn" role="alert">
          No connection to the bot. Check that this phone is on the same Wi-Fi as the laptop.
        </p>`}
        ${playing && html`<${Scores} scores=${state.scores} botRef=${botRef} />`}
        ${playing && state.supply_count != null &&
        html`<p class="supply-count">Supply: ${state.supply_count} / ${state.total_warriors}</p>`}
        <${Banner} ...${bannerOf(view, state)} />
        ${says && html`<p class="bot-says torn">${says}</p>`}
        ${playing && view !== "supply" && html`<${Todo} message=${state.message} />`}
        ${playing &&
        html`<${OtherSignals}
          meta=${meta}
          sender=${sender}
          disabled=${offline}
          onEndGame=${() => setEnding(true)}
        />`}
      </div>

      <main class="sheet torn">
        <${Main} key=${view} view=${view} state=${state} meta=${meta} sender=${sender} botRef=${botRef} />
      </main>
    </div>

    <${EndGameDialog}
      open=${ending}
      onClose=${() => setEnding(false)}
      onConfirm=${() => sender.send("end-game", null, "End of game sent.")}
    />
    ${toast && html`<div key=${toast.id} class="toast torn" role="status">${toast.text}</div>`}
  `;
}

startForest(document.getElementById("forest"));
render(html`<${App} />`, document.getElementById("root"));
