"""CollisionService — колізії фігур із фігурками карти (docs/decisions/0009-collision-map.md).

Растр — 1 px = 1 мм дошки: кожна фігура й фігурка малюється на ділянці під своєю рамкою
(найменшим прямокутником уздовж осей дошки, що її вміщає). Спершу порівнюються рамки пари
«фігура — фігурка», і лише якщо вони перетинаються — пікселі на спільній частині рамок.
Колізія — спільний піксель. Растри фігурок кешуються, доки фігурка є на карті.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from rootbot.app.collisions.map2d import Map2D
from rootbot.app.collisions.piece_on_map import PieceOnMap, Polygon

# ділянка растру дошки: (x0, y0, x1, y1), пікселі, межі включно
_Box = tuple[int, int, int, int]
# многокутник, намальований на ділянці під своєю рамкою
_Raster = tuple[_Box, npt.NDArray[np.bool_]]


@dataclass(frozen=True)
class Collision:
    """Фігура запиту shapes[shape] врізалась у фігурку карти piece."""

    shape: int
    piece: PieceOnMap


class CollisionService:
    def __init__(self) -> None:
        # растр кожної фігурки карти: (рамка, пікселі); фігурки, якої на карті вже немає,
        # прибираються з кешу на наступному виклику
        self._piece_rasters: dict[tuple[PieceOnMap, tuple[float, float]], _Raster | None] = {}

    def collisions(
        self, map2d: Map2D, shapes: list[Polygon], ignore: PieceOnMap | None
    ) -> list[Collision]:
        """Усі пари «фігура запиту — фігурка карти», що перетинаються; порожньо — колізій немає.

        `ignore` — фігурка карти, яку не рахуємо (напр. ту, яку беремо). Якщо на карті кілька
        однакових фігурок, не рахуємо лише одну з них.
        """
        others = list(map2d.pieces)
        if ignore is not None:
            if ignore not in others:
                raise ValueError(f"ignored piece is not on the map: {ignore}")
            others.remove(ignore)
        self._drop_stale(map2d)
        pieces = [(p, self._piece_raster(p, map2d.board_size_mm)) for p in others]
        found = []
        for index, shape in enumerate(shapes):
            shape_raster = _raster(shape, map2d.board_size_mm)
            if shape_raster is None:
                continue  # фігура цілком поза дошкою: там фігурок немає
            for piece, piece_raster in pieces:
                if piece_raster is not None and _overlap(shape_raster, piece_raster):
                    found.append(Collision(index, piece))
        return found

    def _drop_stale(self, map2d: Map2D) -> None:
        """Прибрати з кешу фігурки, яких на карті вже немає (чи карта іншого розміру)."""
        current = {(p, map2d.board_size_mm) for p in map2d.pieces}
        for key in self._piece_rasters.keys() - current:
            del self._piece_rasters[key]

    def _piece_raster(
        self, piece: PieceOnMap, board_size_mm: tuple[float, float]
    ) -> _Raster | None:
        key = (piece, board_size_mm)
        if key not in self._piece_rasters:
            self._piece_rasters[key] = _raster(piece.outline(), board_size_mm)
        return self._piece_rasters[key]


def _pixels(polygon: Polygon) -> npt.NDArray[np.int32]:
    """Вершини в пікселях растру дошки (так їх малює cv2.fillPoly)."""
    return np.round(polygon).astype(np.int32)


def _box(polygons: list[Polygon], board_size_mm: tuple[float, float]) -> _Box | None:
    """Рамка під многокутниками, обрізана краями дошки; None — вони цілком поза дошкою."""
    points = np.vstack([_pixels(p) for p in polygons])
    width, height = (math.ceil(size) for size in board_size_mm)
    x0, y0 = np.maximum(points.min(axis=0), 0)
    x1, y1 = np.minimum(points.max(axis=0), (width - 1, height - 1))
    if x0 > x1 or y0 > y1:
        return None
    return int(x0), int(y0), int(x1), int(y1)


def _raster(polygon: Polygon, board_size_mm: tuple[float, float]) -> _Raster | None:
    """Многокутник на ділянці під своєю рамкою; None — він цілком поза дошкою."""
    box = _box([polygon], board_size_mm)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    canvas = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    cv2.fillPoly(canvas, [_pixels(polygon) - np.array([x0, y0], np.int32)], 1)
    return box, canvas.astype(bool)


def _overlap(a: _Raster, b: _Raster) -> bool:
    """Спершу рамки (AABB), потім пікселі на їхній спільній частині."""
    (ax0, ay0, ax1, ay1), a_pixels = a
    (bx0, by0, bx1, by1), b_pixels = b
    x0, y0, x1, y1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    if x0 > x1 or y0 > y1:
        return False
    a_part = a_pixels[y0 - ay0 : y1 - ay0 + 1, x0 - ax0 : x1 - ax0 + 1]
    b_part = b_pixels[y0 - by0 : y1 - by0 + 1, x0 - bx0 : x1 - bx0 + 1]
    return bool(np.any(a_part & b_part))
