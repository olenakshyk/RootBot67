// Зв'язок із ботом: опитування GET /state, довідники GET /meta і сигнали POST /signals/... .
// Шляхи: docs/requirements/operator-server.md -> HTTP API.

import { useEffect, useState } from "preact/hooks";

const POLL_MS = 1000; // як часто питати стан бота (лише поки вкладку видно)
const META_RETRY_MS = 2000; // довідники не прийшли (немає зв'язку): спробувати знову

export async function signal(name, body) {
  let r;
  try {
    r = await fetch(`signals/${name}`, {
      method: "POST",
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new Error("No connection to the bot. Check the Wi-Fi and try again.");
  }
  if (!r.ok) throw new Error(await errorText(r));
}

// Текст помилки FastAPI: {"detail": "..."} або {"detail": [{"msg": ...}]} для 422
async function errorText(r) {
  try {
    const { detail } = await r.json();
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) return detail.map((d) => d.msg).join("; ");
  } catch {
    // тіло не JSON
  }
  return `The bot answered HTTP ${r.status}.`;
}

export function useBotState() {
  const [state, setState] = useState(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let alive = true;
    const poll = async () => {
      try {
        const r = await fetch("state", { cache: "no-store" });
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const next = await r.json();
        if (alive) {
          setState(next);
          setOffline(false);
        }
      } catch {
        if (alive) setOffline(true);
      }
    };
    // прихована вкладка чи заблокований телефон: не питати; повернулись — одразу свіжий стан
    const tick = () => document.hidden || poll();
    const onVisible = () => document.hidden || poll();
    poll();
    const id = setInterval(tick, POLL_MS);
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      alive = false;
      clearInterval(id);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, []);

  return { state, offline };
}

// Довідники бота (масті, символи вартості крафту, фракції, кубик): раз за сесію.
// null, поки не прийшли.
export function useMeta() {
  const [meta, setMeta] = useState(null);

  useEffect(() => {
    let alive = true;
    let timer = 0;
    const load = async () => {
      try {
        const r = await fetch("meta");
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const next = await r.json();
        if (alive) setMeta(next);
      } catch {
        if (alive) timer = setTimeout(load, META_RETRY_MS);
      }
    };
    load();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, []);

  return meta;
}
