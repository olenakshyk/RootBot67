"""Manipulator — перенесення однієї фігурки рукою.

Зовнішній опис: docs/architecture.md -> robot -> Manipulator.

Вхід — задача PieceMoveTask (звідки взяти й куди поставити, мм дошки) і поза дошки в системі
основи з останнього огляду (BoardObservation.board_pose, Orchestrator). Камери Manipulator не
знає: де дошка й фігурки, каже Detector, а точки дошки -> основа робота —
transforms.board_point_to_pos_in_base.

Кроки: відкрити гріппер -> угору на безпечну висоту (robot.heights_mm.safe над дошкою), над
source -> вниз до approach, повільно до grasp -> закрити до robot.grasp.close_position виду
фігурки -> угору -> перевірити, що щось узяли -> над target -> вниз до release -> відкрити ->
угору.

Висоти — кінчиків пальців над площиною дошки; TCP вище на robot.tool_length_mm. Нижче підлоги
(robot.floor_z_mm) рука не їде ніколи: правило одне — arm.check_floor. Найнижча поза задачі
перевіряється ним до руху, тож задача нижче підлоги відхиляється (BelowFloorError), рука стоїть.
Без robot.floor_z_mm справжня рука не стартує (create_manipulator).

Manipulator — інтерфейс (як Arm, Gripper): ArmManipulator рухає руку, MockManipulator
(robot.mock: true) лише пише задачу в лог. Orchestrator не знає, який із них.

Запас (SUPPLY) поки не переноситься: його точку має дати камера, як для галявини (Detector бачить
планшет фракції, MovePlanner обирає кота й вільне місце), тоді задача прийде з двома точками.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal, Protocol

from rootbot.common.errors import FatalError
from rootbot.common.types import BoardPoint, PieceKind, Pose
from rootbot.robot.arm import Arm, check_floor
from rootbot.robot.gripper import Gripper
from rootbot.robot.transforms import board_point_to_pos_in_base

log = logging.getLogger(__name__)

SUPPLY: Literal["supply"] = "supply"  # запас на планшеті фракції бота
Location = BoardPoint | Literal["supply"]
TOOL_DOWN = (180.0, 0.0)  # roll, pitch: інструмент дивиться вниз


@dataclass(frozen=True)
class PieceMoveTask:
    """Перенести одну фігурку."""

    source: Location  # звідки взяти: мм у системі дошки, або SUPPLY
    target: Location  # куди поставити: мм у системі дошки, або SUPPLY
    kind: PieceKind = PieceKind.WARRIOR  # що переносимо: від цього, наскільки закривати гріппер


class ManipulationError(RuntimeError):
    """Задачу не можна виконати ще до руху: поза дошки невідома, точка запасу невідома."""


class PickError(RuntimeError):
    """Гріппер закрився, але нічого не взяв."""


@dataclass(frozen=True)
class GraspSettings:
    """robot.heights_mm, robot.tool_length_mm, robot.grasp."""

    safe_mm: float  # переїзди: кінчики над дошкою
    approach_mm: float  # звідси вниз повільно
    grasp_mm: float  # кінчики при захваті
    release_mm: float  # кінчики, коли відпускаємо
    tool_length_mm: float  # кінчики пальців нижче TCP
    open_position: float
    close_position: dict[PieceKind, float] = field(default_factory=dict)
    empty_below: float = 0.03  # закрився ближче за це до close_position: нічого не взяв
    descend_speed_mm_s: float = 20.0

    @classmethod
    def from_cfg(cls, cfg: dict) -> GraspSettings:
        r = cfg["robot"]
        h, g = r["heights_mm"], r["grasp"]
        return cls(
            safe_mm=h["safe"],
            approach_mm=h["approach"],
            grasp_mm=h["grasp"],
            release_mm=h["release"],
            tool_length_mm=r["tool_length_mm"],
            open_position=g["open_position"],
            close_position={PieceKind(k): v for k, v in g["close_position"].items()},
            empty_below=g["empty_below"],
            descend_speed_mm_s=g["descend_speed_mm_s"],
        )


class Manipulator(Protocol):
    """Що вміє будь-який маніпулятор (ArmManipulator, MockManipulator, фейк у тестах)."""

    def move(self, task: PieceMoveTask, board_in_base: Pose | None) -> None:
        """Перенести одну фігурку. ManipulationError — відмова до руху, PickError — не взяли."""
        ...


class MockManipulator:
    """robot.mock: true — лише лог, рука й гріппер не рухаються."""

    def move(self, task: PieceMoveTask, board_in_base: Pose | None) -> None:
        log.info(f"MockManipulator: {task.source} -> {task.target} ({task.kind.value})")


class ArmManipulator:
    def __init__(self, arm: Arm, gripper: Gripper, settings: GraspSettings) -> None:
        self.arm = arm
        self.gripper = gripper
        self.s = settings

    def move(self, task: PieceMoveTask, board_in_base: Pose | None) -> None:
        """Взяти фігурку в task.source і поставити в task.target. Усі перевірки — до руху."""
        if board_in_base is None:
            raise ManipulationError("board pose unknown: the last scan could not estimate it")
        if SUPPLY in (task.source, task.target):
            raise ManipulationError(
                "supply point unknown: it must come from the camera like a clearing point"
            )
        if task.kind not in self.s.close_position:
            raise ManipulationError(f"robot.grasp.close_position has no {task.kind.value}")
        assert isinstance(task.source, BoardPoint) and isinstance(task.target, BoardPoint)
        lowest = min(self.s.grasp_mm, self.s.release_mm)
        for point in (task.source, task.target):
            pose = self.pose_at(point, lowest, board_in_base)
            check_floor(pose, self.arm.floor_z_mm, "Manipulator")
        held = self.pick(task.source, task.kind, board_in_base)
        self.place(task.target, board_in_base)
        log.info(
            f"Manipulator: {task.kind.value} {task.source} -> {task.target} (gripper {held:.2f})"
        )

    def pick(self, point: BoardPoint, kind: PieceKind, board_in_base: Pose) -> float:
        """Взяти фігурку в точці дошки; позиція гріппера після закриття. PickError — нічого."""
        close = self.s.close_position[kind]
        self.gripper.set_position(self.s.open_position)
        self.go_down(point, self.s.grasp_mm, board_in_base)
        self.gripper.set_position(close)
        held = self.gripper.get_position()
        self.go_up(point, board_in_base)
        if held <= close + self.s.empty_below:
            raise PickError(f"nothing in the gripper (closed to {held:.3f}, target {close})")
        return held

    def place(self, point: BoardPoint, board_in_base: Pose) -> None:
        """Поставити фігурку в точці дошки й відпустити."""
        self.go_down(point, self.s.release_mm, board_in_base)
        self.gripper.set_position(self.s.open_position)
        self.go_up(point, board_in_base)

    def go_above(self, point: BoardPoint, board_in_base: Pose) -> None:
        """Угору (якщо нижче безпечної висоти) -> над точкою на безпечній висоті."""
        here = self.arm.tcp_pose().to_xyz_rpy()
        safe = self.pose_at(point, self.s.safe_mm, board_in_base)
        if here[2] < safe[2]:
            self._move([here[0], here[1], safe[2], *here[3:]])
        self._move(safe)

    def go_down(self, point: BoardPoint, height_mm: float, board_in_base: Pose) -> None:
        """Над точкою -> до approach -> повільно до height_mm."""
        self.go_above(point, board_in_base)
        self._move(self.pose_at(point, self.s.approach_mm, board_in_base))
        target = self.pose_at(point, height_mm, board_in_base)
        self._move(target, self.s.descend_speed_mm_s)

    def go_up(self, point: BoardPoint, board_in_base: Pose) -> None:
        self._move(self.pose_at(point, self.s.safe_mm, board_in_base), self.s.descend_speed_mm_s)

    def _move(self, pose: list[float], speed_mm_s: float | None = None) -> None:
        """Лінійний рух TCP у позу x, y, z, roll, pitch, yaw (мм, градуси)."""
        self.arm.move_pose(Pose.from_xyz_rpy(*pose), speed_mm_s)

    def pose_at(self, point: BoardPoint, height_mm: float, board_in_base: Pose) -> list[float]:
        """Поза TCP, коли кінчики пальців на height_mm над точкою дошки."""
        x, y, z = board_point_to_pos_in_base(point, board_in_base, height_mm)
        yaw = self.arm.tcp_pose().to_xyz_rpy()[5]
        return [x, y, z + self.s.tool_length_mm, *TOOL_DOWN, yaw]


def create_manipulator(cfg: dict, arm: Arm, gripper: Gripper) -> Manipulator:
    """Manipulator за config: robot.mock -> MockManipulator. Справжня рука без robot.floor_z_mm —
    FatalError на старті: без підлоги захват міг би вдарити пальцями в дошку."""
    if cfg["robot"].get("mock", False):
        return MockManipulator()
    if arm.floor_z_mm is None:
        raise FatalError("robot.floor_z_mm is not set: measure the floor in jog_phone.py first")
    return ArmManipulator(arm, gripper, GraspSettings.from_cfg(cfg))
