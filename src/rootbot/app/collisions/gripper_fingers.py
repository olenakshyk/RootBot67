"""Кінчики пальців схвату та їхня проєкція на дошку (docs/decisions/0009-collision-map.md)."""

from __future__ import annotations

from dataclasses import dataclass

from rootbot.app.collisions.piece_on_map import Polygon, rectangle
from rootbot.common.errors import FatalError
from rootbot.common.types import BoardPoint


@dataclass(frozen=True)
class FingerGeometry:
    """Кінчики пальців схвату, мм (конфіг robot.gripper_fingers.<схват>)."""

    tip_width_mm: float  # уздовж осі, по якій пальці сходяться
    tip_thickness_mm: float  # поперек неї
    max_opening_mm: float  # найбільший проміжок між кінчиками


def gripper_finger_projection(
    point: BoardPoint, yaw_deg: float, opening_mm: float, fingers: FingerGeometry
) -> list[Polygon]:
    """Де кінчики відкритих пальців торкнуться дошки, якщо опустити схват над `point`:
    два прямокутники по обидва боки точки вздовж осі під кутом `yaw_deg`, між ними `opening_mm`."""
    if opening_mm < 0:
        raise ValueError(f"opening_mm must not be negative, got {opening_mm}")
    inner = opening_mm / 2
    outer = inner + fingers.tip_width_mm
    thickness = fingers.tip_thickness_mm
    return [
        rectangle(point, yaw_deg, inner, outer, thickness),
        rectangle(point, yaw_deg, -outer, -inner, thickness),
    ]


def create_finger_geometry(cfg: dict) -> FingerGeometry:
    """Пальці обраного схвату (robot.gripper) з robot.gripper_fingers; без них бот не стартує."""
    gripper = cfg["robot"]["gripper"]
    values = cfg["robot"]["gripper_fingers"].get(gripper) or {}
    names = ("tip_width_mm", "tip_thickness_mm", "max_opening_mm")
    missing = [name for name in names if values.get(name) is None]
    if missing:
        raise FatalError(
            f"robot.gripper_fingers.{gripper}: no {', '.join(missing)}; "
            "set them in config/local.yaml"
        )
    return FingerGeometry(*(float(values[name]) for name in names))
