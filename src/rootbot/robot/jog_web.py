"""Пульт руки для телефона: HTTP API над JogSession і сторінка з кнопками (jog_page.html).

Запуск: scripts/jog_phone.py. Телефон у тій самій Wi-Fi, що й ноутбук, відкриває посилання з кодом.

- Кожен запит, крім сторінки, несе код доступу (?k=...): без нього рукою керувати не можна.
- Одне натискання - один крок. Поки рука чи гріппер рухаються, нові команди відхиляються (busy),
  а не стають у чергу.
- STOP не чекає: зупиняє руку навіть посеред кроку (інший потік). Після нього - Resume.
"""

from __future__ import annotations

import logging
import secrets
import threading
from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from rootbot.robot.arm import BelowFloorError
from rootbot.robot.jog import MOVES, STEPS, JogSession

log = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("jog_page.html")


class Key(BaseModel):
    key: str


class GripperValue(BaseModel):
    value: float


class PointName(BaseModel):
    name: str


class Action(BaseModel):
    label: str
    name: str  # ключ у словнику дій, переданому в create_app
    params: dict = {}


class Target(BaseModel):
    label: str
    x: float
    y: float


SAFE_CLEARANCE_MM = 50  # «Go there» їде на висоті підлога + це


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
        self.actions: list[Action] = []  # дії для «Run» (з ноутбука)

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
        except BelowFloorError as exc:  # відмова до руху: рука не рухалась, Resume не потрібен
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
            "outside": not self.session.workspace.contains(pose[:3]),
            "floor": getattr(self.session.arm, "floor_z_mm", None),
            "guard": (
                [self.session.gripper.below_z_mm, self.session.gripper.min_position]
                if hasattr(self.session.gripper, "below_z_mm")
                else None
            ),
            "step_mm": self.session.step_mm,
            "step_deg": self.session.step_deg,
            "gripper": self.gripper,
            "busy": self._busy.locked(),
            "stopped": self.stopped,
            "freedrive": self.freedrive,
            "message": self.message,
            "points": self.session.point_names(),
            "targets": [t.model_dump() for t in self.targets],
            "actions": [a.model_dump() for a in self.actions],
        }

    def gripper_to(self, value: float) -> str:
        self.gripper = self.session.gripper.set_position(value)
        note = " (limited: arm is low)" if getattr(self.session.gripper, "limited", False) else ""
        return f"gripper {self.gripper:.3f}{note}"


def create_app(
    session: JogSession,
    token: str | None = None,
    actions: dict[str, Callable[[dict], str]] | None = None,
) -> tuple[FastAPI, str]:
    """Застосунок і код доступу (випадковий, якщо не задано). actions: назва -> функція(params),
    що повертає текст для оператора; які з них показати й з якими params, задає ноутбук."""
    actions = actions or {}
    token = token or f"{secrets.randbelow(10**6):06d}"
    ctl = JogController(session)
    app = FastAPI(title="RootBot arm jog")

    def check(k: str) -> None:
        if not secrets.compare_digest(k, token):
            raise HTTPException(403, "wrong code: open the link printed by jog_phone.py")

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return PAGE.read_text(encoding="utf-8")

    @app.get("/api/state")
    def state(k: str = Query("")) -> dict:
        check(k)
        return ctl.state()

    @app.post("/api/move")
    def move(body: Key, k: str = Query("")) -> dict:
        check(k)
        if body.key not in MOVES:
            raise HTTPException(400, f"unknown move {body.key!r}")
        return ctl.run(session.handle, body.key)

    @app.post("/api/step")
    def step(body: Key, k: str = Query("")) -> dict:
        check(k)
        if body.key not in STEPS:
            raise HTTPException(400, f"unknown step {body.key!r}")
        session.handle(body.key)
        return ctl.state()

    @app.post("/api/gripper")
    def gripper(body: GripperValue, k: str = Query("")) -> dict:
        check(k)
        if not 0.0 <= body.value <= 1.0:
            raise HTTPException(400, "gripper value must be 0.0..1.0")
        return ctl.run(ctl.gripper_to, body.value)

    @app.post("/api/safe_height")
    def safe_height(k: str = Query("")) -> dict:
        """Прямо вгору до безпечної висоти (підлога + SAFE_CLEARANCE_MM); x, y ті самі."""
        check(k)
        x, y = session.arm.tcp_pose()[:2]
        return ctl.run(session.go_above, x, y, SAFE_CLEARANCE_MM)

    @app.post("/api/tool_down")
    def tool_down(k: str = Query("")) -> dict:
        check(k)
        return ctl.run(lambda: session.move_to(session.tool_down_target()))

    @app.post("/api/save")
    def save(body: PointName, k: str = Query("")) -> dict:
        check(k)
        name = body.name.strip()
        if not name:
            raise HTTPException(400, "empty point name")
        return ctl.run(session.save_point, name)

    @app.post("/api/targets")
    def set_targets(body: list[Target], k: str = Query("")) -> dict:
        """Задати цілі (з ноутбука); рука не рухається, доки на телефоні не натиснуть."""
        check(k)
        ctl.targets = body
        ctl.message = f"{len(body)} targets set"
        return ctl.state()

    @app.post("/api/go_target")
    def go_target(body: GripperValue, k: str = Query("")) -> dict:
        """Над ціллю номер body.value (0, 1, ...)."""
        check(k)
        i = int(body.value)
        if not 0 <= i < len(ctl.targets):
            raise HTTPException(409, f"no target {i}")
        t = ctl.targets[i]
        return ctl.run(session.go_above, t.x, t.y, SAFE_CLEARANCE_MM)

    @app.post("/api/actions")
    def set_actions(body: list[Action], k: str = Query("")) -> dict:
        check(k)
        unknown = [a.name for a in body if a.name not in actions]
        if unknown:
            raise HTTPException(400, f"unknown actions {unknown}, known: {sorted(actions)}")
        ctl.actions = body
        ctl.message = f"{len(body)} actions set"
        return ctl.state()

    @app.post("/api/run_action")
    def run_action(body: GripperValue, k: str = Query("")) -> dict:
        check(k)
        i = int(body.value)
        if not 0 <= i < len(ctl.actions):
            raise HTTPException(409, f"no action {i}")
        a = ctl.actions[i]
        ctl.message = f"running: {a.label}"
        return ctl.run(actions[a.name], a.params)

    @app.post("/api/stop")
    def stop(k: str = Query("")) -> dict:
        check(k)
        return ctl.stop()

    @app.post("/api/freedrive")
    def freedrive(body: GripperValue, k: str = Query("")) -> dict:
        check(k)
        return ctl.set_freedrive(body.value > 0)

    @app.post("/api/resume")
    def resume(k: str = Query("")) -> dict:
        check(k)
        return ctl.resume()

    return app, token
