"""PieceOnMap — фігурка на карті колізій; rectangle — прямокутник на дошці.

Система дошки, мм: X вздовж довшого боку, Y вниз; кут (yaw) — від осі X дошки в бік Y
(docs/decisions/0009-collision-map.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import numpy.typing as npt

from rootbot.common.types import BoardPoint, PieceKind

Polygon = npt.NDArray[np.float64]  # вершини Nx2, мм дошки
CIRCLE_SIDES = 32  # сторін многокутника, яким малюємо коло


@dataclass(frozen=True)
class PieceOnMap:
    """Фігурка на карті: вид, центр основи й поворот.

    Розміри кожного виду зашиті тут, не в конфігу. `rotation_deg` None — поворот невідомий
    (зір його поки не дає): фігурка займає коло, що покриває її за будь-якого повороту. Коли зір
    дасть кут, фігурка стане прямокутником (ADR 0009).
    """

    kind: PieceKind
    center: BoardPoint
    rotation_deg: float | None  # кут власної осі X фігурки від осі X дошки

    # основа: (довжина вздовж власної осі X, ширина), мм.
    # ЦЕ ОЦІНКИ З СИМУЛЯЦІЇ (ml/synthetic/assets.py), А НЕ ВИМІРИ: ЗАМІНИТИ ВИМІРАМИ ЛІНІЙКОЮ
    # (ADR 0009).
    SIZES_MM: ClassVar[dict[PieceKind, tuple[float, float]]] = {
        PieceKind.WARRIOR: (16.5, 16.5),
        PieceKind.BUILDING: (16.0, 16.0),
        PieceKind.TOKEN: (16.0, 16.0),
        PieceKind.PAWN: (17.0, 17.0),
        PieceKind.KEEP: (17.0, 17.0),
        PieceKind.SCORE: (16.0, 16.0),
        PieceKind.DIE: (16.0, 16.0),
    }

    @property
    def size_mm(self) -> tuple[float, float]:
        return self.SIZES_MM[self.kind]

    @property
    def enclosing_radius_mm(self) -> float:
        """Радіус кола, що покриває основу за будь-якого повороту: половина діагоналі."""
        return math.hypot(*self.size_mm) / 2

    def outline(self) -> Polygon:
        """Контур фігурки на дошці: коло (поворот невідомий) або прямокутник."""
        if self.rotation_deg is None:
            # многокутник описаний навколо кола, тож покриває все коло
            radius = self.enclosing_radius_mm / math.cos(math.pi / CIRCLE_SIDES)
            angles = np.linspace(0, 2 * math.pi, CIRCLE_SIDES, endpoint=False)
            return np.column_stack(
                (self.center.x + radius * np.cos(angles), self.center.y + radius * np.sin(angles))
            )
        length, width = self.size_mm
        return rectangle(self.center, self.rotation_deg, -length / 2, length / 2, width)


def rectangle(
    center: BoardPoint, yaw_deg: float, x_from: float, x_to: float, thickness: float
) -> Polygon:
    """Прямокутник від `x_from` до `x_to` вздовж осі через `center`, повернутої на `yaw_deg`,
    завтовшки `thickness` поперек неї (вісь — посередині), мм дошки."""
    yaw = math.radians(yaw_deg)
    axis = np.array([math.cos(yaw), math.sin(yaw)])
    across = np.array([-math.sin(yaw), math.cos(yaw)])
    half = thickness / 2
    corners = [(x_from, -half), (x_to, -half), (x_to, half), (x_from, half)]
    origin = np.array([center.x, center.y])
    return np.array([origin + along * axis + side * across for along, side in corners])
