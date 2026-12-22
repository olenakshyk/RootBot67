"""Геометрія кадру: піксель -> промінь камери -> точка на площині дошки (docs/calibration.md ->
«Позиція фігурки на столі»).

Поза камери (R, t) — як у cv2.solvePnP: точка X у системі світу (дошки або бази робота) переходить
у систему камери як R @ X + t. Система дошки: x, y — мм дошки (x праворуч, y донизу, до доріжки
рахунку), z — у стіл (правило правої руки), тож точка на висоті h над дошкою має z = -h.

piece_base_point — точка основи фігурки на кадрі з поправкою на висоту фігурки й нахил камери:
промінь через центр рамки перетинає площину на висоті центру фігурки (vision.piece_heights_mm),
основа — точка дошки просто під цим перетином. Під кутом це точніше за низ рамки, який
показує край фігурки, а не основу. Detector підключає її замість PieceBox.base_px, коли для
кадру відома поза камери (рука × hand-eye, ADR 0005).
"""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from rootbot.common.errors import FatalError
from rootbot.common.types import PieceKind
from rootbot.vision.piece_detector_model import PieceBox

Matrix = npt.NDArray[np.float64]
Vector = npt.NDArray[np.float64]


def pixel_to_ray(uv: tuple[float, float], camera_matrix: Matrix, dist: Vector) -> Vector:
    """Піксель -> напрям променя в системі камери (x, y, 1), дисторсію об'єктива знято."""
    point = np.array([[uv]], dtype=np.float64)
    x, y = cv2.undistortPoints(point, camera_matrix, dist)[0, 0]
    return np.array([x, y, 1.0])


def ray_to_plane(
    uv: tuple[float, float],
    camera_matrix: Matrix,
    dist: Vector,
    rotation: Matrix,
    translation: Vector,
    z: float,
) -> Vector:
    """Перетин променя з камери через піксель uv з площиною z = const у системі світу -> (x, y, z).

    Центр камери у світі C = -Rᵀt, напрям d = Rᵀ · pixel_to_ray;
    точка C + s·d з s = (z - C_z) / d_z.
    Промінь, паралельний площині (d_z = 0), — FatalError.
    """
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64).reshape(3)
    direction = rotation.T @ pixel_to_ray(uv, camera_matrix, dist)
    center = -rotation.T @ translation
    if abs(direction[2]) < 1e-12:
        raise FatalError(f"ray through pixel {uv} is parallel to the plane z = {z}")
    s = (z - center[2]) / direction[2]
    return center + s * direction


def piece_base_point(
    box: PieceBox,
    height_mm: float,
    camera_matrix: Matrix,
    dist: Vector,
    rotation: Matrix,
    translation: Vector,
) -> tuple[float, float]:
    """Піксель основи фігурки на кадрі: промінь через центр рамки -> площина на висоті height_mm
    (центр фігурки) -> точка дошки під нею (z = 0) -> назад у піксель кадру.

    Поза (rotation, translation) — дошка -> камера; результат іде в BoardHomography.to_board_mm так
    само, як PieceBox.base_px.
    """
    center_px = ((box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2)
    center = ray_to_plane(center_px, camera_matrix, dist, rotation, translation, -height_mm)
    base = np.array([[center[0], center[1], 0.0]])
    rvec, _ = cv2.Rodrigues(np.asarray(rotation, dtype=np.float64))
    tvec = np.asarray(translation, dtype=np.float64).reshape(3, 1)
    px, _ = cv2.projectPoints(base, rvec, tvec, camera_matrix, dist)
    return float(px[0, 0, 0]), float(px[0, 0, 1])


def parse_piece_heights(raw: dict[str, float]) -> dict[PieceKind, float]:
    """config vision.piece_heights_mm: {вид: висота центру над дошкою, мм} -> за PieceKind.

    Кожен PieceKind мусить мати висоту — інакше FatalError на старті.
    """
    try:
        heights = {PieceKind(kind): float(h) for kind, h in raw.items()}
    except (ValueError, TypeError) as e:
        raise FatalError(f"vision.piece_heights_mm: {e}") from e
    missing = sorted(k.value for k in PieceKind if k not in heights)
    if missing:
        raise FatalError(f"vision.piece_heights_mm: no height for {missing}")
    return heights
