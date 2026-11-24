"""Поза дошки в системі основи робота (docs/vision.md -> V1, «на кожному огляді знаємо, де дошка»).

BoardPoseEstimator — поза з одного кадру: де знайдено дошку на кадрі (BoardHomography) + поза руки
в мить знімка -> поза дошки в системі основи. Реалізація — пізніше (solvePnP за парами точок
кадр ↔ мм дошки, intrinsics камери, camera_mount); поки заглушка, що позу не знає.

get_final_pose_estimation — пози з кількох кадрів одного огляду -> одна (Detector, раз на огляд).
"""

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

from rootbot.common.errors import FatalError
from rootbot.common.types import Pose
from rootbot.vision.board_detector import BoardHomography

log = logging.getLogger(__name__)


class BoardPoseEstimator(Protocol):
    def estimate(self, view: BoardHomography, arm_pose_in_base: Pose | None) -> Pose | None:
        """Поза дошки в системі основи з одного кадру або None, якщо оцінити не можна."""
        ...


class StubBoardPoseEstimator:
    """Заглушка: позу дошки не знає (немає PnP, intrinsics і camera_mount) — завжди None."""

    def __init__(self) -> None:
        log.warning("BoardPoseEstimator: stub, the board pose is unknown")

    def estimate(self, view: BoardHomography, arm_pose_in_base: Pose | None) -> Pose | None:
        return None


def get_final_pose_estimation(
    poses: list[Pose], board_size_mm: tuple[float, float], max_spread_mm: float
) -> tuple[Pose | None, float]:
    """Пози дошки з кадрів одного огляду -> одна поза й розкид (мм).

    Розбіжність двох поз міряємо там, де вона важить для руки: на 4 кутах дошки (найбільший
    зсув кута, мм) — так поворот і зсув зводяться до одного числа. Кадри, чиї кути далі за
    max_spread_mm від медіани, відкидаються; решта усереднюється (зсув — середнє, поворот —
    найближча матриця повороту до середньої). Розкид — найбільший зсув кута залишених від
    результату. Якщо поз немає або відкинуто більше половини — (None, inf).
    """
    if not poses:
        return None, float("inf")
    w, h = board_size_mm
    corners = [(0.0, 0.0, 0.0), (w, 0.0, 0.0), (w, h, 0.0), (0.0, h, 0.0)]
    points = np.array([[p.apply(*c) for c in corners] for p in poses])  # поза × кут × xyz
    median = np.median(points, axis=0)
    off = np.linalg.norm(points - median, axis=2).max(axis=1)  # найбільший зсув кута, мм
    keep = off <= max_spread_mm
    kept = [p for p, k in zip(poses, keep, strict=True) if k]
    if len(kept) * 2 < len(poses):
        log.warning(f"board pose: no agreement between frames (corner offsets {off.round(1)} mm)")
        return None, float("inf")
    if len(kept) < len(poses):
        log.info(f"board pose: {len(poses) - len(kept)}/{len(poses)} frames dropped as outliers")
    u, _, vt = np.linalg.svd(sum(p.rotation for p in kept))
    rotation = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt  # без віддзеркалення
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = np.mean([p.translation for p in kept], axis=0)
    fused = Pose(m)
    fused_points = np.array([fused.apply(*c) for c in corners])
    spread = float(np.linalg.norm(points[keep] - fused_points, axis=2).max())
    return fused, spread


def create_board_pose_estimator(cfg: dict) -> BoardPoseEstimator:
    kind = cfg["vision"]["board_pose"]["type"]
    if kind == "stub":
        return StubBoardPoseEstimator()
    raise FatalError(f"vision.board_pose.type: unknown value {kind!r} (stub)")
