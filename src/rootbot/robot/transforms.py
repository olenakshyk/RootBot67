"""Мм дошки -> мм бази робота: калібрування дотиком до кутів (scripts/calibrate_board_to_robot.py).

Кінчики пальців ставлять над кутами дошки (scripts/jog_phone.py або freedrive) і зберігають позу.
Рука звітує позу фланця (TCP offset у контролері 0), тож точку кінчиків рахуємо самі:
кінчики = фланець + tool_length_mm уздовж осі інструмента. Так і нахилений інструмент (далекі кути
інакше недосяжні) дає правильну точку.

Перетворення - подібність у площині: поворот, масштаб, зсув (мінімум 2 точки, з 3+ є перевірка:
залишки). Система дошки «як на зображенні» (X праворуч, Y донизу, якщо дивитися згори) - дзеркальна
до системи бази (Z угору), тож перед поворотом y дошки змінює знак. Масштаб окремо, бо розмір
дошки в конфігу (board.size_mm) міг бути неточним.
Висота поверхні дошки - середнє z кінчиків у точках дотику.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import numpy as np
import yaml

from rootbot.common.types import BoardPoint


def tool_axis(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """Вісь інструмента (z фланця) у системі бази для пози xArm (roll, pitch, yaw, градуси).

    xArm: R = Rz(yaw) @ Ry(pitch) @ Rx(roll); вісь z фланця - третій стовпець R.
    Інструмент униз (roll 180, pitch 0) -> (0, 0, -1).
    """
    r, p, y = (math.radians(v) for v in (roll_deg, pitch_deg, yaw_deg))
    return np.array(
        [
            math.cos(y) * math.sin(p) * math.cos(r) + math.sin(y) * math.sin(r),
            math.sin(y) * math.sin(p) * math.cos(r) - math.cos(y) * math.sin(r),
            math.cos(p) * math.cos(r),
        ]
    )


def fingertip(pose: list[float], tool_length_mm: float) -> np.ndarray:
    """Точка кінчиків пальців (x, y, z у базі) для пози фланця x, y, z, roll, pitch, yaw."""
    return np.array(pose[:3], dtype=float) + tool_length_mm * tool_axis(*pose[3:6])


def flange_for(tip_xyz: list[float], rpy_deg: list[float], tool_length_mm: float) -> list[float]:
    """Поза фланця, щоб кінчики були в tip_xyz при орієнтації rpy_deg (обернене до fingertip)."""
    xyz = np.array(tip_xyz, dtype=float) - tool_length_mm * tool_axis(*rpy_deg)
    return [*map(float, xyz), *map(float, rpy_deg)]


@dataclass(frozen=True)
class BoardToRobot:
    """robot_xy = scale * R(angle) @ (x, -y) + translation; board_z_mm - поверхня дошки."""

    angle_rad: float
    scale: float
    translation_mm: tuple[float, float]
    board_z_mm: float
    tool_length_mm: float
    max_residual_mm: float = 0.0

    def to_robot(self, p: BoardPoint) -> tuple[float, float]:
        c, s = math.cos(self.angle_rad), math.sin(self.angle_rad)
        tx, ty = self.translation_mm
        x, y = p.x, -p.y  # дзеркало: див. опис модуля
        return (
            self.scale * (c * x - s * y) + tx,
            self.scale * (s * x + c * y) + ty,
        )

    def to_board(self, x: float, y: float) -> BoardPoint:
        c, s = math.cos(self.angle_rad), math.sin(self.angle_rad)
        dx, dy = x - self.translation_mm[0], y - self.translation_mm[1]
        return BoardPoint((c * dx + s * dy) / self.scale, -(-s * dx + c * dy) / self.scale)


def fit(
    board: list[BoardPoint], tips: list[np.ndarray], tool_length_mm: float
) -> tuple[BoardToRobot, list[float]]:
    """Подібність за парами «точка дошки -> кінчики» (Umeyama у 2D) і залишок кожної точки, мм."""
    if len(board) != len(tips) or len(board) < 2:
        raise ValueError("need at least 2 board points, each with a touched point")
    a = np.array([[p.x, -p.y] for p in board])  # дзеркало: див. опис модуля
    b = np.array([t[:2] for t in tips])
    ma, mb = a.mean(axis=0), b.mean(axis=0)
    a0, b0 = a - ma, b - mb
    # кут і масштаб з комплексних чисел: b0 ≈ z * a0, z = scale * e^(i*angle)
    za, zb = a0[:, 0] + 1j * a0[:, 1], b0[:, 0] + 1j * b0[:, 1]
    z = np.vdot(za, zb) / np.vdot(za, za)
    angle, scale = float(np.angle(z)), float(abs(z))
    t = mb - scale * np.array(
        [
            math.cos(angle) * ma[0] - math.sin(angle) * ma[1],
            math.sin(angle) * ma[0] + math.cos(angle) * ma[1],
        ]
    )
    board_z = float(np.mean([tip[2] for tip in tips]))
    tf = BoardToRobot(angle, scale, (float(t[0]), float(t[1])), board_z, tool_length_mm)
    residuals = [math.dist(tf.to_robot(p), tip[:2]) for p, tip in zip(board, tips, strict=True)]
    return (
        BoardToRobot(angle, scale, tf.translation_mm, board_z, tool_length_mm, max(residuals)),
        residuals,
    )


def save(tf: BoardToRobot, path: Path, points: dict[str, str]) -> None:
    data = asdict(tf)
    data["translation_mm"] = list(tf.translation_mm)
    data["points"] = points
    data["date"] = date.today().isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"board_to_robot": data}, sort_keys=False), encoding="utf-8")


def load(path: Path) -> BoardToRobot:
    d = yaml.safe_load(path.read_text(encoding="utf-8"))["board_to_robot"]
    return BoardToRobot(
        angle_rad=d["angle_rad"],
        scale=d["scale"],
        translation_mm=tuple(d["translation_mm"]),
        board_z_mm=d["board_z_mm"],
        tool_length_mm=d["tool_length_mm"],
        max_residual_mm=d.get("max_residual_mm", 0.0),
    )
