"""Поза дошки в системі основи робота (docs/vision.md -> V1, «на кожному огляді знаємо, де дошка»).

BoardPoseEstimator — поза з одного кадру: пари точок «піксель кадру ↔ точка дошки» (BoardHomography)
+ параметри камери + поза руки в мить знімка -> поза дошки в системі основи:

    board_in_base = arm_in_base @ camera_in_arm @ board_in_camera  # board_in_camera: solvePnP

«arm» — фланець руки (docs/decisions/0008-camera-pose-from-flange.md).

get_final_pose_estimation — пози з кількох кадрів одного огляду -> одна (Detector, раз на огляд).
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
import numpy.typing as npt
import yaml

from rootbot.common.types import Pose
from rootbot.config import ROOT
from rootbot.vision.board_detector import BoardHomography

log = logging.getLogger(__name__)


class BoardPoseEstimator:
    """Поза дошки в системі основи з одного кадру (solvePnP)."""

    def __init__(
        self,
        camera_matrix: npt.NDArray[np.float64],
        dist_coeffs: npt.NDArray[np.float64],
        resolution: tuple[int, int],
        camera_in_arm: Pose,
        *,
        max_reprojection_px: float,
    ) -> None:
        self.camera_matrix = camera_matrix  # 3x3: fx, fy (фокус, px), cx, cy (центр кадру, px)
        self.dist_coeffs = dist_coeffs  # викривлення лінзи (k1, k2, p1, p2, k3), як в OpenCV
        self.resolution = resolution  # кадр, для якого калібрували камеру: ширина, висота
        self.camera_in_arm = camera_in_arm  # кріплення камери: камера в системі фланця
        self.max_reprojection_px = max_reprojection_px

    def estimate(self, view: BoardHomography, arm_in_base: Pose | None) -> Pose | None:
        """board_in_base з одного кадру або None: поза руки невідома, кадр іншого розміру,
        замало точок або знайдена поза промахується повз точки кадру більше
        за max_reprojection_px."""
        if arm_in_base is None:
            return None
        if view.frame_size != self.resolution:
            log.warning(
                f"board pose: frame {view.frame_size} differs from the calibrated "
                f"{self.resolution}, pose skipped"
            )
            return None
        if len(view.frame_points_px) < 4:
            return None
        board_mm = view.board_points_px.astype(np.float64) / view.px_per_mm
        object_points = np.column_stack([board_mm, np.zeros(len(board_mm))])  # дошка плоска: z = 0
        image_points = view.frame_points_px.astype(np.float64)
        solved = solve_board_in_camera(
            object_points, image_points, self.camera_matrix, self.dist_coeffs
        )
        if solved is None:
            return None
        board_in_camera, error_px = solved
        if error_px > self.max_reprojection_px:
            log.warning(f"board pose: reprojection error {error_px:.1f} px, pose skipped")
            return None
        return arm_in_base @ self.camera_in_arm @ board_in_camera


def solve_board_in_camera(
    object_points: npt.NDArray[np.float64],
    image_points: npt.NDArray[np.float64],
    camera_matrix: npt.NDArray[np.float64],
    dist_coeffs: npt.NDArray[np.float64],
) -> tuple[Pose, float] | None:
    """Поза пласкої борди відносно камери за парами «точка борди (мм, z = 0) ↔ піксель кадру»
    і середній промах повз точки кадру, px. None, якщо solvePnP не знайшов пози."""
    # IPPE: поза пласкої борди однією формулою; RefineLM: доточити за всіма точками
    found, rvec, tvec = cv2.solvePnP(
        object_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_IPPE
    )
    if not found:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(
        object_points, image_points, camera_matrix, dist_coeffs, rvec, tvec
    )
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs)
    error_px = float(np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1).mean())
    rotation, _ = cv2.Rodrigues(rvec)  # вектор Родріга (вісь × кут) -> матриця 3x3
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = tvec.ravel()
    return Pose(m), error_px


def get_final_pose_estimation(
    poses: list[Pose], board_size_mm: tuple[float, float], max_spread_mm: float
) -> Pose | None:
    """Пози дошки з кадрів одного огляду -> одна поза.

    Розбіжність двох поз міряємо там, де вона важить для руки: на 4 кутах дошки (найбільший
    зсув кута, мм) — так поворот і зсув зводяться до одного числа. Кадри, чиї кути далі за
    max_spread_mm від медіани, відкидаються; з двох кадрів медіана — їхня середина, тож їх
    порівнюємо між собою: далі за max_spread_mm — відкидаються обидва. Решта усереднюється
    (зсув — середнє, поворот — найближча матриця повороту до середньої). Розкид — найбільший
    зсув кута залишених від результату, іде в лог. Якщо поз немає або відкинуто більше половини —
    None.
    """
    if not poses:
        return None
    w, h = board_size_mm
    corners = [(0.0, 0.0, 0.0), (w, 0.0, 0.0), (w, h, 0.0), (0.0, h, 0.0)]
    points = np.array([[p.apply(*c) for c in corners] for p in poses])  # поза × кут × xyz
    if len(poses) == 2:
        off = np.full(2, np.linalg.norm(points[0] - points[1], axis=1).max())
    else:
        median = np.median(points, axis=0)
        off = np.linalg.norm(points - median, axis=2).max(axis=1)  # найбільший зсув кута, мм
    keep = off <= max_spread_mm
    kept = [p for p, k in zip(poses, keep, strict=True) if k]
    if len(kept) * 2 < len(poses):
        log.warning(f"board pose: no agreement between frames (corner offsets {off.round(1)} mm)")
        return None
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
    log.info(f"board pose from {len(poses)} frames, spread {spread:.1f} mm")
    return fused


def create_board_pose_estimator(cfg: dict) -> BoardPoseEstimator | None:
    """Параметри камери з camera.intrinsics_file, кріплення з camera.mount_file.
    Якщо файлу немає — None: поза дошки невідома (попередження один раз, на старті)."""
    camera_path = ROOT / cfg["camera"]["intrinsics_file"]
    mount_path = ROOT / cfg["camera"]["mount_file"]
    missing = [str(p) for p in (camera_path, mount_path) if not p.exists()]
    if missing:
        log.warning(f"board pose unknown: no {', '.join(missing)}")
        return None
    camera = yaml.safe_load(camera_path.read_text())
    mount = yaml.safe_load(mount_path.read_text())["camera_in_arm"]
    return BoardPoseEstimator(
        np.array(camera["camera_matrix"], dtype=np.float64),
        np.array(camera["dist_coeffs"], dtype=np.float64),
        tuple(camera["resolution"]),
        Pose.from_xyz_rpy(*mount["xyz_mm"], *mount["rpy_deg"]),
        max_reprojection_px=cfg["vision"]["board_pose"]["max_reprojection_px"],
    )
