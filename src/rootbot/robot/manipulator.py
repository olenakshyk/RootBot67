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

Висоти — кінчиків пальців: safe над площиною дошки, approach, grasp і release над поверхнею під
фігуркою (PieceMoveTask.source_surface_mm / target_surface_mm відносно площини дошки); grasp і
release — для кожного виду фігурки. TCP вище на robot.tool_length_mm. Нижче підлоги
(robot.floor_z_mm) рука не їде ніколи: правило одне — arm.check_floor. Найнижчі пози задачі
(grasp у source, release у target) перевіряються ним до руху, тож задача нижче підлоги
відхиляється (BelowFloorError), рука стоїть.
Без robot.floor_z_mm справжня рука не стартує (create_manipulator).

Manipulator — інтерфейс (як Arm, Gripper): ArmManipulator рухає руку, MockManipulator
(robot.mock: true) лише пише задачу в лог. Orchestrator не знає, який із них.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Protocol

from rootbot.common.errors import FatalError
from rootbot.common.types import BoardPoint, BoardRect, PieceKind, Pose
from rootbot.robot.arm import Arm, check_floor
from rootbot.robot.gripper import Gripper
from rootbot.robot.transforms import board_point_to_pos_in_base

log = logging.getLogger(__name__)

TOOL_DOWN = (180.0, 0.0)  # roll, pitch: інструмент дивиться вниз


@dataclass(frozen=True)
class PieceMoveTask:
    """Перенести одну фігурку."""

    source: BoardPoint  # звідки взяти, мм у системі дошки (запас — поза дошкою)
    target: BoardPoint  # куди поставити, мм у системі дошки
    kind: PieceKind = PieceKind.WARRIOR  # що переносимо: від цього захват і висоти
    # поверхня під source / target відносно площини дошки, мм (стіл під запасом нижчий)
    source_surface_mm: float = 0.0
    target_surface_mm: float = 0.0


class ManipulationError(RuntimeError):
    """Задачу не можна виконати ще до руху: поза дошки невідома, вид фігурки невідомий."""


class PickError(RuntimeError):
    """Гріппер закрився, але нічого не взяв."""


@dataclass(frozen=True)
class GraspSettings:
    """robot.heights_mm, robot.tool_length_mm, robot.workspace_mm, robot.grasp."""

    safe_mm: float  # переїзди: кінчики над дошкою
    approach_mm: float  # звідси вниз повільно, над поверхнею
    grasp_mm: dict[PieceKind, float]  # кінчики при захваті, над поверхнею, за видом фігурки
    release_mm: dict[PieceKind, float]  # кінчики, коли відпускаємо, над поверхнею, за видом
    tool_length_mm: float  # кінчики пальців нижче TCP
    workspace_mm: dict[str, list[float]]  # межі TCP {x, y, z: [min, max]}, система основи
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
            grasp_mm={PieceKind(k): v for k, v in h["grasp"].items()},
            release_mm={PieceKind(k): v for k, v in h["release"].items()},
            tool_length_mm=r["tool_length_mm"],
            workspace_mm=r["workspace_mm"],
            open_position=g["open_position"],
            close_position={PieceKind(k): v for k, v in g["close_position"].items()},
            empty_below=g["empty_below"],
            descend_speed_mm_s=g["descend_speed_mm_s"],
        )

    @property
    def lowest_mm(self) -> float:
        """Найнижча робоча висота кінчиків над поверхнею, серед усіх видів фігурок."""
        return min(*self.grasp_mm.values(), *self.release_mm.values())


class Manipulator(Protocol):
    """Що вміє будь-який маніпулятор (ArmManipulator, MockManipulator, фейк у тестах)."""

    def move(self, task: PieceMoveTask, board_in_base: Pose | None) -> None:
        """Перенести одну фігурку. ManipulationError — відмова до руху, PickError — не взяли."""
        ...

    def can_reach(self, area: BoardRect, surface_mm: float, board_in_base: Pose | None) -> bool:
        """Чи дістає рука до найдальшого від неї кута area з поверхнею на surface_mm відносно
        площини дошки (без руху). ManipulationError — поза дошки невідома, ArmError — рука
        не відповіла."""
        ...


class MockManipulator:
    """robot.mock: true — лише лог, рука й гріппер не рухаються."""

    def move(self, task: PieceMoveTask, board_in_base: Pose | None) -> None:
        log.info(f"MockManipulator: {task.source} -> {task.target} ({task.kind.value})")

    def can_reach(self, area: BoardRect, surface_mm: float, board_in_base: Pose | None) -> bool:
        return True


class ArmManipulator:
    def __init__(self, arm: Arm, gripper: Gripper, settings: GraspSettings) -> None:
        self.arm = arm
        self.gripper = gripper
        self.s = settings

    def move(self, task: PieceMoveTask, board_in_base: Pose | None) -> None:
        """Взяти фігурку в task.source і поставити в task.target. Усі перевірки — до руху."""
        board_in_base = _known(board_in_base)
        for key, values in (
            ("robot.grasp.close_position", self.s.close_position),
            ("robot.heights_mm.grasp", self.s.grasp_mm),
            ("robot.heights_mm.release", self.s.release_mm),
        ):
            if task.kind not in values:
                raise ManipulationError(f"{key} has no {task.kind.value}")
        grasp = self.s.grasp_mm[task.kind] + task.source_surface_mm
        release = self.s.release_mm[task.kind] + task.target_surface_mm
        for point, height_mm in ((task.source, grasp), (task.target, release)):
            pose = self._pose(point, height_mm, board_in_base)
            check_floor(pose, self.arm.floor_z_mm, "Manipulator")
        held = self.pick(task.source, task.kind, task.source_surface_mm, board_in_base)
        self.place(task.target, task.kind, task.target_surface_mm, board_in_base)
        log.info(
            f"Manipulator: {task.kind.value} {task.source} -> {task.target} (gripper {held:.2f})"
        )

    def can_reach(self, area: BoardRect, surface_mm: float, board_in_base: Pose | None) -> bool:
        """Найдальший від основи руки кут area: і на безпечній, і на найнижчій висоті TCP над
        поверхнею (surface_mm) у межах robot.workspace_mm, а IK руки знаходить кути суглобів."""
        board_in_base = _known(board_in_base)
        poses = [self._pose(p, self.s.safe_mm, board_in_base) for p in area.corners()]
        far = max(range(len(poses)), key=lambda i: math.hypot(*poses[i][:2]))
        low = self._pose(area.corners()[far], self.s.lowest_mm + surface_mm, board_in_base)
        for pose in (poses[far], low):
            at = [round(v) for v in pose[:3]]
            limits = [self.s.workspace_mm[axis] for axis in "xyz"]
            if not all(lo <= v <= hi for v, (lo, hi) in zip(pose[:3], limits, strict=True)):
                log.warning(f"Manipulator: {at} is outside robot.workspace_mm")
                return False
            if self.arm.inverse_kinematics(Pose.from_xyz_rpy(*pose)) is None:
                log.warning(f"Manipulator: {at} is out of reach: no IK solution")
                return False
        return True

    def pick(
        self, point: BoardPoint, kind: PieceKind, surface_mm: float, board_in_base: Pose
    ) -> float:
        """Взяти фігурку в точці дошки (поверхня на surface_mm відносно дошки); позиція гріппера
        після закриття. PickError — нічого."""
        close = self.s.close_position[kind]
        self.gripper.set_position(self.s.open_position)
        self._down_to(point, self.s.grasp_mm[kind], surface_mm, board_in_base)
        self.gripper.set_position(close)
        held = self.gripper.get_position()
        self._up(point, board_in_base)
        if held <= close + self.s.empty_below:
            raise PickError(f"nothing in the gripper (closed to {held:.3f}, target {close})")
        return held

    def place(
        self, point: BoardPoint, kind: PieceKind, surface_mm: float, board_in_base: Pose
    ) -> None:
        """Поставити фігурку в точці дошки (поверхня на surface_mm відносно дошки) й відпустити."""
        self._down_to(point, self.s.release_mm[kind], surface_mm, board_in_base)
        self.gripper.set_position(self.s.open_position)
        self._up(point, board_in_base)

    def _down_to(
        self, point: BoardPoint, height_mm: float, surface_mm: float, board_in_base: Pose
    ) -> None:
        """Угору (якщо нижче безпечної висоти) -> над точкою -> до approach -> повільно
        до height_mm; approach і height_mm — над поверхнею на surface_mm відносно дошки."""
        here = self.arm.tcp_pose().to_xyz_rpy()
        safe = self._pose(point, self.s.safe_mm, board_in_base)
        if here[2] < safe[2]:
            self._move([here[0], here[1], safe[2], *here[3:]])
        self._move(safe)
        self._move(self._pose(point, self.s.approach_mm + surface_mm, board_in_base))
        target = self._pose(point, height_mm + surface_mm, board_in_base)
        self._move(target, self.s.descend_speed_mm_s)

    def _up(self, point: BoardPoint, board_in_base: Pose) -> None:
        self._move(self._pose(point, self.s.safe_mm, board_in_base), self.s.descend_speed_mm_s)

    def _move(self, pose: list[float], speed_mm_s: float | None = None) -> None:
        """Лінійний рух TCP у позу x, y, z, roll, pitch, yaw (мм, градуси)."""
        self.arm.move_pose(Pose.from_xyz_rpy(*pose), speed_mm_s)

    def _pose(self, point: BoardPoint, height_mm: float, board_in_base: Pose) -> list[float]:
        """Поза TCP, коли кінчики пальців на height_mm над точкою дошки."""
        x, y, z = board_point_to_pos_in_base(point, board_in_base, height_mm)
        yaw = self.arm.tcp_pose().to_xyz_rpy()[5]
        return [x, y, z + self.s.tool_length_mm, *TOOL_DOWN, yaw]


def _known(board_in_base: Pose | None) -> Pose:
    """Поза дошки або ManipulationError, якщо огляд її не дав."""
    if board_in_base is None:
        raise ManipulationError("board pose unknown: the last scan could not estimate it")
    return board_in_base


def create_manipulator(cfg: dict, arm: Arm, gripper: Gripper) -> Manipulator:
    """Manipulator за config: robot.mock -> MockManipulator. Справжня рука без robot.floor_z_mm —
    FatalError на старті: без підлоги захват міг би вдарити пальцями в дошку."""
    if cfg["robot"].get("mock", False):
        return MockManipulator()
    if arm.floor_z_mm is None:
        raise FatalError("robot.floor_z_mm is not set: measure the floor in jog_phone.py first")
    return ArmManipulator(arm, gripper, GraspSettings.from_cfg(cfg))
