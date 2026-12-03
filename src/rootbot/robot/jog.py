"""Ручне керування рукою з клавіатури: логіка без терміналу (термінал: scripts/jog_robot.py).

Кроки в системі бази робота, на швидкості robot.debug_speed_mm_s; кожен крок перевіряє робочу
зону (robot/workspace.py) до руху. Орієнтація інструмента та сама, крім клавіш повороту (yaw) і
«інструмент вниз» (roll 180, pitch 0).

Збережені точки (save_point) пишуться в YAML: назва -> поза кінця руки, кути суглобів, позиція
гріппера. З них калібрування дошки бере точки, яких торкався кінець пальців.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import yaml

from rootbot.robot.arm import Arm
from rootbot.robot.gripper import Gripper
from rootbot.robot.workspace import Workspace

log = logging.getLogger(__name__)

STEPS = {
    "1": (1.0, 1.0),
    "2": (5.0, 5.0),
    "3": (20.0, 15.0),
    "4": (50.0, 30.0),
}  # клавіша -> (мм, °)
MOVES = {  # клавіша -> (індекс у позі x, y, z, roll, pitch, yaw; знак)
    "w": (0, +1),
    "s": (0, -1),
    "a": (1, +1),
    "d": (1, -1),
    "r": (2, +1),
    "f": (2, -1),
    "e": (5, +1),
    "q": (5, -1),
}
HELP = """\
  w / s   +X / -X        a / d   +Y / -Y        r / f   up / down (Z)
  q / e   rotate yaw -/+ (around Z)             1 / 2 / 3 / 4   step 1 / 5 / 20 / 50 mm
  o / c   gripper open / close                  g   gripper to a value 0.0..1.0
  v       tool straight down (roll 180, pitch 0), asks first
  p       save this point (asks a name)         space   print pose
  h       this help                             x   quit
  Ctrl+C  stop the arm (and the gripper) at once and quit"""


def fmt(values: list[float]) -> str:
    return "[" + ", ".join(f"{v:.1f}" for v in values) + "]"


class JogSession:
    def __init__(
        self,
        arm: Arm,
        gripper: Gripper,
        workspace: Workspace,
        speed_mm_s: float,
        points_file: Path,
    ) -> None:
        self.arm = arm
        self.gripper = gripper
        self.workspace = workspace
        self.speed_mm_s = speed_mm_s
        self.points_file = points_file
        self.step_mm, self.step_deg = STEPS["2"]

    def status(self) -> str:
        pose = self.arm.tcp_pose()
        text = f"pose {fmt(pose)}  step {self.step_mm:g} mm / {self.step_deg:g} deg"
        if not self.workspace.contains(pose[:3]):
            text += "  (outside the workspace: only moves back toward it)"
        return text

    def handle(self, key: str) -> str | None:
        """Одна клавіша -> що надрукувати. Клавіші, що питають щось (g, v, p), - окремі методи."""
        if key in MOVES:
            index, sign = MOVES[key]
            step = self.step_deg if index >= 3 else self.step_mm
            target = self.arm.tcp_pose()
            target[index] += sign * step
            return self.move_to(target)
        if key in STEPS:
            self.step_mm, self.step_deg = STEPS[key]
            return self.status()
        if key == "o":
            return f"gripper {self.gripper.set_position(1.0):.3f}"
        if key == "c":
            return f"gripper {self.gripper.set_position(0.0):.3f}"
        if key == " ":
            return f"{self.status()}  joints {fmt(self.arm.joints())}"
        if key == "h":
            return HELP
        return None

    def move_to(self, target: list[float]) -> str:
        reason = self.workspace.refusal(self.arm.tcp_pose(), target)
        if reason:
            return f"refused: {reason}"
        self.arm.move_pose(target, self.speed_mm_s)
        return self.status()

    def go_above(self, x: float, y: float, clearance_mm: float) -> str:
        """Над точкою x, y на безпечній висоті: спершу вгору (якщо нижче), далі лише по x, y.
        Безпечна висота - підлога + clearance_mm (без підлоги - поточна висота, лише не нижче).
        Орієнтація інструмента та сама."""
        pose = self.arm.tcp_pose()
        floor = getattr(self.arm, "floor_z_mm", None)
        safe_z = max(pose[2], floor + clearance_mm) if floor is not None else pose[2]
        if safe_z > pose[2]:
            up = self.move_to([*pose[:2], safe_z, *pose[3:]])
            if up.startswith("refused"):
                return up
        return self.move_to([x, y, safe_z, *pose[3:]])

    def tool_down_target(self) -> list[float]:
        x, y, z, _, _, yaw = self.arm.tcp_pose()
        return [x, y, z, 180.0, 0.0, yaw]

    def gripper_to(self, value: float) -> str:
        return f"gripper {self.gripper.set_position(value):.3f}"

    def load_points(self) -> dict:
        if not self.points_file.exists():
            return {}
        return yaml.safe_load(self.points_file.read_text(encoding="utf-8")) or {}

    def point_names(self) -> list[str]:
        return list(self.load_points())

    def save_point(self, name: str) -> str:
        points = self.load_points()
        points[name] = {
            "tcp_pose": [round(v, 2) for v in self.arm.tcp_pose()],
            "joints": [round(v, 2) for v in self.arm.joints()],
            "gripper": round(self.gripper.get_position(), 3),
            "saved": datetime.now().isoformat(timespec="seconds"),
        }
        self.points_file.parent.mkdir(parents=True, exist_ok=True)
        self.points_file.write_text(
            yaml.safe_dump(points, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        return f"saved '{name}' to {self.points_file}"
