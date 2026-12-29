"""PieceOnMap — фігурка на карті колізій; rectangle — прямокутник на дошці.

Система дошки, мм: X вздовж довшого боку, Y вниз; кут (yaw) — від осі X дошки в бік Y
(docs/decisions/0009-collision-map.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from rootbot.common.errors import FatalError
from rootbot.common.types import BoardPoint, PieceKind

Polygon = npt.NDArray[np.float64]  # вершини Nx2, мм дошки
CIRCLE_SIDES = 32  # сторін многокутника, яким малюємо коло


@dataclass(frozen=True)
class PieceOnMap:
    """Фігурка на карті: вид, центр основи, поворот і розміри основи.

    `rotation_deg` None — поворот невідомий (зір його поки не дає): фігурка займає коло, що
    покриває її за будь-якого повороту. Коли зір дасть кут, фігурка стане прямокутником (ADR 0009).
    """

    kind: PieceKind
    center: BoardPoint
    rotation_deg: float | None  # кут власної осі X фігурки від осі X дошки
    size_mm: tuple[float, float]  # основа: (довжина вздовж власної осі X, ширина), мм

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


def create_piece_sizes(cfg: dict) -> dict[PieceKind, tuple[float, float]]:
    """Розміри основи кожного виду фігурок з board.piece_sizes_mm; без якогось виду бот не
    стартує."""
    values = cfg["board"]["piece_sizes_mm"]
    missing = [kind.value for kind in PieceKind if values.get(kind.value) is None]
    if missing:
        raise FatalError(f"board.piece_sizes_mm: no {', '.join(missing)}")
    sizes = {}
    for kind in PieceKind:
        length, width = values[kind.value]
        sizes[kind] = (float(length), float(width))
    return sizes
