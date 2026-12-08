"""Пульт руки для телефона: HTTP API над JogSession і сторінка з кнопками (jog_page.html).

Запуск: scripts/jog_phone.py. Телефон у тій самій Wi-Fi, що й ноутбук, відкриває посилання з кодом.

- Кожен запит, крім сторінки, несе код доступу (?k=...): без нього рукою керувати не можна.
  Після MAX_WRONG_CODES невдалих спроб з однієї адреси вона заблокована до перезапуску (код із
  6 цифр інакше можна перебрати). Коли в застосунку оператора (#82) з'явиться спільний код
  доступу, пульт перейде на нього.
- Одне натискання - один крок. Поки рука чи гріппер рухаються, нові команди відхиляються (busy),
  а не стають у чергу.
- STOP не чекає: зупиняє руку навіть посеред кроку (інший потік). Після нього - Resume.
"""

from __future__ import annotations

import logging
import secrets
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from rootbot.robot.arm import BelowFloorError
from rootbot.robot.gripper import GripperStepTooSmall
from rootbot.robot.jog import MOVES, STEPS, JogSession

log = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("jog_page.html")


class Target(BaseModel):
    label: str
    x: float
    y: float


SAFE_CLEARANCE_MM = 50  # «Go there» їде на висоті підлога + це
MAX_WRONG_CODES = 5  # стільки невдалих спроб коду з однієї адреси, далі вона заблокована


class JogController:
    """Потокобезпечна обгортка: один рух за раз, STOP поза чергою."""

    def __init__(self, session: JogSession) -> None:
        self.session = session
        self._busy = threading.Lock()
        self.message = "ready"
        self.stopped = False
        self.freedrive = False
        self.gripper: float | None = None
        self.targets: list[Target] = []  # цілі для «Go there» (з ноутбука)

    def run(self, action, *args):
        if self.stopped:
            raise HTTPException(409, "stopped: press Resume first")
        if self.freedrive:
            raise HTTPException(409, "the arm is free (moved by hand): tap Lock first")
        if not self._busy.acquire(blocking=False):
            raise HTTPException(409, "busy: the previous step is still moving")
        try:
            self.message = action(*args) or ""
        except HTTPException:
            raise
        except (BelowFloorError, GripperStepTooSmall) as exc:  # відмова до руху, Resume не треба
            self.message = f"refused: {exc}"
        except Exception as exc:  # ArmError, TemporaryError гріппера, ...
            # помилка контролера лишається, доки її не стерти: далі лише Resume
            self.stopped = True
            self.message = f"error: {exc}. Tap Resume to clear it"
            log.error(self.message)
            raise HTTPException(500, self.message) from exc
        finally:
            self._busy.release()
        return self.state()

    def stop(self) -> dict:
        self.stopped = True
        self.session.arm.stop()
        self.message = "STOPPED"
        return self.state()

    def set_freedrive(self, on: bool) -> dict:
        """Рука вільна (ведуть руками) або знову тримає позу. Не під час кроку."""
        if on and self.stopped:
            raise HTTPException(409, "stopped: press Resume first")
        if not self._busy.acquire(blocking=False):
            raise HTTPException(409, "busy: the previous step is still moving")
        try:
            self.session.arm.freedrive(on)
            self.freedrive = on
            self.message = "arm is FREE: move it by hand, then Lock" if on else "arm locked"
        except Exception as exc:
            self.message = f"error: {exc}"
            raise HTTPException(500, self.message) from exc
        finally:
            self._busy.release()
        return self.state()

    def resume(self) -> dict:
        self.session.arm.resume()
        self.stopped = False
        self.message = "resumed"
        return self.state()

    def state(self) -> dict:
        pose = self.session.arm.tcp_pose()
        return {
            "pose": [round(v, 1) for v in pose],
            "floor": self.session.arm.floor_z_mm,
            "step_mm": self.session.step_mm,
            "step_deg": self.session.step_deg,
            "gripper": self.gripper,
            "busy": self._busy.locked(),
            "stopped": self.stopped,
            "freedrive": self.freedrive,
            "message": self.message,
            "points": self.session.point_names(),
            "targets": [t.model_dump() for t in self.targets],
        }

    def gripper_to(self, value: float) -> str:
        self.gripper = self.session.gripper.set_position(value)
        return f"gripper {self.gripper:.3f}"


def create_app(session: JogSession, token: str | None = None) -> tuple[FastAPI, str]:
    """Застосунок і код доступу (випадковий, якщо не задано)."""
    token = token or f"{secrets.randbelow(10**6):06d}"
    ctl = JogController(session)
    app = FastAPI(title="RootBot arm jog")

    wrong: dict[str, int] = {}  # адреса -> невдалі спроби коду

    def check(request: Request, k: str) -> None:
        host = request.client.host if request.client else "?"
        if wrong.get(host, 0) >= MAX_WRONG_CODES:
            raise HTTPException(429, "too many wrong codes: restart jog_phone.py")
        if not secrets.compare_digest(k, token):
            wrong[host] = wrong.get(host, 0) + 1
            if wrong[host] == MAX_WRONG_CODES:
                log.warning(f"jog: {host} blocked after {MAX_WRONG_CODES} wrong codes")
            raise HTTPException(403, "wrong code: open the link printed by jog_phone.py")

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return PAGE.read_text(encoding="utf-8")

    @app.get("/api/state")
    def state(request: Request, k: str = Query("")) -> dict:
        check(request, k)
        return ctl.state()

    @app.post("/api/move/{key}")
    def move(key: str, request: Request, k: str = Query("")) -> dict:
        check(request, k)
        if key not in MOVES:
            raise HTTPException(400, f"unknown move {key!r}")
        return ctl.run(session.move, key)

    @app.post("/api/step/{key}")
    def step(key: str, request: Request, k: str = Query("")) -> dict:
        check(request, k)
        if key not in STEPS:
            raise HTTPException(400, f"unknown step {key!r}")
        session.set_step(key)
        return ctl.state()

    @app.post("/api/gripper/{value}")
    def gripper(value: float, request: Request, k: str = Query("")) -> dict:
        check(request, k)
        if not 0.0 <= value <= 1.0:
            raise HTTPException(400, "gripper value must be 0.0..1.0")
        return ctl.run(ctl.gripper_to, value)

    @app.post("/api/safe_height")
    def safe_height(request: Request, k: str = Query("")) -> dict:
        """Прямо вгору до безпечної висоти (підлога + SAFE_CLEARANCE_MM); x, y ті самі."""
        check(request, k)
        x, y = session.arm.tcp_pose()[:2]
        return ctl.run(session.go_above, x, y, SAFE_CLEARANCE_MM)

    @app.post("/api/tool_down")
    def tool_down(request: Request, k: str = Query("")) -> dict:
        check(request, k)
        return ctl.run(lambda: session.move_to(session.tool_down_target()))

    @app.post("/api/save/{name}")
    def save(name: str, request: Request, k: str = Query("")) -> dict:
        check(request, k)
        name = name.strip()
        if not name:
            raise HTTPException(400, "empty point name")
        return ctl.run(session.save_point, name)

    @app.post("/api/targets")
    def set_targets(body: list[Target], request: Request, k: str = Query("")) -> dict:
        """Задати цілі (з ноутбука); рука не рухається, доки на телефоні не натиснуть."""
        check(request, k)
        ctl.targets = body
        ctl.message = f"{len(body)} targets set"
        return ctl.state()

    @app.post("/api/go_target/{index}")
    def go_target(index: int, request: Request, k: str = Query("")) -> dict:
        """Над ціллю номер index (0, 1, ...)."""
        check(request, k)
        if not 0 <= index < len(ctl.targets):
            raise HTTPException(409, f"no target {index}")
        t = ctl.targets[index]
        return ctl.run(session.go_above, t.x, t.y, SAFE_CLEARANCE_MM)

    @app.post("/api/stop")
    def stop(request: Request, k: str = Query("")) -> dict:
        check(request, k)
        return ctl.stop()

    @app.post("/api/freedrive")
    def freedrive(request: Request, on: bool = Query(...), k: str = Query("")) -> dict:
        check(request, k)
        return ctl.set_freedrive(on)

    @app.post("/api/resume")
    def resume(request: Request, k: str = Query("")) -> dict:
        check(request, k)
        return ctl.resume()

    return app, token
