"""Ручне керування рукою: логіка й стан пульта без інтерфейсу. HTTP над ним: app/jog_api.py,
запуск: scripts/jog_phone.py.

Кроки в системі бази робота, на швидкості robot.debug_speed_mm_s. Бічні межі тримає safety
boundary в xArm Studio. Орієнтація інструмента та сама, крім кнопок повороту (yaw) і
«інструмент вниз» (roll 180, pitch 0). Підлогу (floor_z_mm) перевіряє сама рука.

Збережені точки (save_point) пишуться в YAML: назва -> поза кінця руки, кути суглобів, позиція
гріппера. З них калібрування дошки бере точки, яких торкався кінець пальців.

Один рух за раз: поки рука чи гріппер рухаються, нова команда - JogRefused (busy), а не черга.
stop() не чекає: зупиняє руку навіть посеред кроку (інший потік). Після помилки руки чи stop()
кроки відхиляються, доки не resume().
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import yaml

from rootbot.common.types import Pose
from rootbot.robot.arm import Arm, BelowFloorError
from rootbot.robot.gripper import Gripper, GripperStepTooSmall

log = logging.getLogger(__name__)

MOVES = {  # кнопка руху -> (індекс у позі x, y, z, roll, pitch, yaw; знак)
    "w": (0, +1),
    "s": (0, -1),
    "a": (1, +1),
    "d": (1, -1),
    "r": (2, +1),
    "f": (2, -1),
    "e": (5, +1),
    "q": (5, -1),
}


class JogRefused(RuntimeError):
    """Команду не виконано, рука не рухалася: busy, stopped або рука вільна (freedrive)."""


class JogFailed(RuntimeError):
    """Рука чи гріппер видали помилку під час кроку; далі лише resume()."""


@dataclass(frozen=True)
class Target:
    """Ціль для «Go there» (задають з ноутбука): x, y у системі бази робота, мм."""

    label: str
    x: float
    y: float


def fmt(values: list[float]) -> str:
    return "[" + ", ".join(f"{v:.1f}" for v in values) + "]"


class JogSession:
    def __init__(
        self,
        arm: Arm,
        gripper: Gripper,
        speed_mm_s: float,
        points_file: Path,
        steps: list[tuple[float, float]],
        safe_mm: float,
    ) -> None:
        """steps - кнопки кроку (мм, °), на старті друга; safe_mm - безпечна висота над підлогою."""
        self.arm = arm
        self.gripper = gripper
        self.speed_mm_s = speed_mm_s
        self.points_file = points_file
        self.steps = steps
        self.safe_mm = safe_mm
        self.set_step(min(1, len(steps) - 1))
        self.message = "ready"
        self.stopped = False
        self.freedrive = False
        self.gripper_position: float | None = None
        self.targets: list[Target] = []
        self._busy = threading.Lock()

    def run(self, action: Callable[..., str | None], *args: object) -> dict:
        """Виконати один крок (рух, гріппер, точка) і повернути стан. Відмова до руху
        (підлога, замалий крок гріппера) - лише повідомлення; інша помилка - stopped."""
        self._check_can_move()
        if not self._busy.acquire(blocking=False):
            raise JogRefused("busy: the previous step is still moving")
        try:
            self.message = action(*args) or ""
        except (BelowFloorError, GripperStepTooSmall) as e:
            self.message = f"refused: {e}"
        except Exception as e:  # ArmError, TemporaryError гріппера, ...
            # помилка контролера лишається, доки її не стерти: далі лише resume()
            self.stopped = True
            self.message = f"error: {e}. Tap Resume to clear it"
            log.error(self.message)
            raise JogFailed(self.message) from e
        finally:
            self._busy.release()
        return self.state()

    def stop(self) -> dict:
        """Зупинити руку зараз, навіть посеред кроку."""
        self.stopped = True
        self.arm.stop()
        self.message = "STOPPED"
        return self.state()

    def resume(self) -> dict:
        self.arm.resume()
        self.stopped = False
        self.message = "resumed"
        return self.state()

    def set_freedrive(self, on: bool) -> dict:
        """Рука вільна (ведуть руками) або знову тримає позу. Не під час кроку."""
        if on and self.stopped:
            raise JogRefused("stopped: press Resume first")
        if not self._busy.acquire(blocking=False):
            raise JogRefused("busy: the previous step is still moving")
        try:
            self.arm.freedrive(on)
            self.freedrive = on
            self.message = "arm is FREE: move it by hand, then Lock" if on else "arm locked"
        except Exception as e:
            self.message = f"error: {e}"
            raise JogFailed(self.message) from e
        finally:
            self._busy.release()
        return self.state()

    def set_targets(self, targets: list[Target]) -> dict:
        """Цілі для «Go there»; рука не рухається, доки не натиснуть Go."""
        self.targets = list(targets)
        self.message = f"{len(targets)} targets set"
        return self.state()

    def go_target(self, index: int) -> dict:
        """Над ціллю номер index (0, 1, ...) на безпечній висоті."""
        if not 0 <= index < len(self.targets):
            raise JogRefused(f"no target {index}")
        t = self.targets[index]
        return self.run(self.go_above, t.x, t.y)

    def safe_height(self) -> dict:
        """Прямо вгору до безпечної висоти; x, y ті самі."""
        x, y = self.tcp()[:2]
        return self.run(self.go_above, x, y)

    def state(self) -> dict:
        return {
            "pose": [round(v, 1) for v in self.tcp()],
            "floor": self.arm.floor_z_mm,
            "safe_mm": self.safe_mm,
            "steps_mm": [mm for mm, _ in self.steps],
            "step_mm": self.step_mm,
            "step_deg": self.step_deg,
            "gripper": self.gripper_position,
            "busy": self._busy.locked(),
            "stopped": self.stopped,
            "freedrive": self.freedrive,
            "message": self.message,
            "points": self.point_names(),
            "targets": [asdict(t) for t in self.targets],
        }

    def _check_can_move(self) -> None:
        if self.stopped:
            raise JogRefused("stopped: press Resume first")
        if self.freedrive:
            raise JogRefused("the arm is free (moved by hand): tap Lock first")

    def tcp(self) -> list[float]:
        """Поза TCP зараз: x, y, z (мм), roll, pitch, yaw (градуси), система основи."""
        return [float(v) for v in self.arm.tcp_pose().to_xyz_rpy()]

    def status(self) -> str:
        pose = self.tcp()
        return f"pose {fmt(pose)}  step {self.step_mm:g} mm / {self.step_deg:g} deg"

    def move(self, key: str) -> str:
        """Один крок кнопкою руху (MOVES) на поточний крок (set_step)."""
        index, sign = MOVES[key]
        step = self.step_deg if index >= 3 else self.step_mm
        target = self.tcp()
        target[index] += sign * step
        return self.move_to(target)

    def set_step(self, index: int) -> None:
        """Крок номер index (0, 1, ...) з robot.jog.steps."""
        if not 0 <= index < len(self.steps):
            raise JogRefused(f"no step {index}")
        self.step_mm, self.step_deg = self.steps[index]

    def move_to(self, target: list[float]) -> str:
        self.arm.move_pose(Pose.from_xyz_rpy(*target), self.speed_mm_s)
        return self.status()

    def go_above(self, x: float, y: float) -> str:
        """Над точкою x, y на безпечній висоті: спершу вгору (якщо нижче), далі лише по x, y.
        Безпечна висота - підлога + safe_mm (без підлоги - поточна висота, лише не нижче).
        Орієнтація інструмента та сама."""
        pose = self.tcp()
        floor = self.arm.floor_z_mm
        safe_z = max(pose[2], floor + self.safe_mm) if floor is not None else pose[2]
        if safe_z > pose[2]:
            up = self.move_to([*pose[:2], safe_z, *pose[3:]])
            if up.startswith("refused"):
                return up
        return self.move_to([x, y, safe_z, *pose[3:]])

    def tool_down_target(self) -> list[float]:
        x, y, z, _, _, yaw = self.tcp()
        return [x, y, z, 180.0, 0.0, yaw]

    def gripper_to(self, value: float) -> str:
        self.gripper_position = self.gripper.set_position(value)
        return f"gripper {self.gripper_position:.3f}"

    def load_points(self) -> dict:
        if not self.points_file.exists():
            return {}
        return yaml.safe_load(self.points_file.read_text(encoding="utf-8")) or {}

    def point_names(self) -> list[str]:
        return list(self.load_points())

    def save_point(self, name: str) -> str:
        points = self.load_points()
        points[name] = {
            "tcp_pose": [round(v, 2) for v in self.tcp()],
            "joints": [round(v, 2) for v in self.arm.joints()],
            "gripper": round(self.gripper.get_position(), 3),
            "saved": datetime.now().isoformat(timespec="seconds"),
        }
        self.points_file.parent.mkdir(parents=True, exist_ok=True)
        self.points_file.write_text(
            yaml.safe_dump(points, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        return f"saved '{name}' to {self.points_file}"
