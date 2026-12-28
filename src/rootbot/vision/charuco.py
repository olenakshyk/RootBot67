"""Поза ChArUco-борди відносно камери з одного кадру (docs/calibration.md, крок 3).

ChArUco — шахівниця з ArUco-маркерами в білих клітинках: маркери кажуть, який саме кут клітинки
видно, тому борда може бути в кадрі й частково. Система координат борди: початок у кутку борди,
X уздовж рядка клітинок, Y уздовж стовпця, мм.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
import numpy.typing as npt
import yaml

from rootbot.common.errors import FatalError
from rootbot.common.types import Pose
from rootbot.config import ROOT
from rootbot.vision.board_pose import solve_board_in_camera
from rootbot.vision.camera import Frame

log = logging.getLogger(__name__)


class CharucoPoseEstimator:
    """Кадр -> board_in_camera (кути ChArUco + solvePnP)."""

    def __init__(
        self,
        board: cv2.aruco.CharucoBoard,
        camera_matrix: npt.NDArray[np.float64],
        dist_coeffs: npt.NDArray[np.float64],
        image_size_px: tuple[int, int],
        *,
        min_corners: int,
        max_reprojection_px: float,
    ) -> None:
        self.board = board
        self.detector = cv2.aruco.CharucoDetector(board)
        self.camera_matrix = camera_matrix  # 3x3: fx, fy (фокус, px), cx, cy (центр кадру, px)
        self.dist_coeffs = dist_coeffs  # викривлення лінзи (k1, k2, p1, p2, k3), як в OpenCV
        self.image_size_px = image_size_px  # кадр, для якого калібрували камеру: ширина, висота
        self.min_corners = min_corners
        self.max_reprojection_px = max_reprojection_px

    def estimate(self, frame: Frame) -> Pose | None:
        """board_in_camera або None: кадр іншого розміру, видно менше за min_corners кутів
        або знайдена поза промахується повз кути в середньому більше за max_reprojection_px."""
        height, width = frame.shape[:2]
        if (width, height) != self.image_size_px:
            log.warning(
                f"charuco: frame {(width, height)} differs from the calibrated "
                f"{self.image_size_px}, frame skipped"
            )
            return None
        corners, ids, _, _ = self.detector.detectBoard(frame)
        found_corners = 0 if ids is None else len(ids)
        if found_corners < self.min_corners:
            log.warning(
                f"charuco: {found_corners} corners found, need {self.min_corners}, frame skipped"
            )
            return None
        object_points = self.board.getChessboardCorners()[ids.ravel()].astype(np.float64)
        image_points = corners.reshape(-1, 2).astype(np.float64)
        solved = solve_board_in_camera(
            object_points, image_points, self.camera_matrix, self.dist_coeffs
        )
        if solved is None:
            log.warning("charuco: no pose fits the corners, frame skipped")
            return None
        board_in_camera, error_px = solved
        if error_px > self.max_reprojection_px:
            log.warning(f"charuco: reprojection error {error_px:.2f} px, frame skipped")
            return None
        log.info(f"charuco: {found_corners} corners, reprojection error {error_px:.2f} px")
        return board_in_camera


def create_charuco_board(cfg: dict) -> cv2.aruco.CharucoBoard:
    """Борда з calibration.charuco; розміри в мм, тому й поза в мм."""
    charuco = cfg["calibration"]["charuco"]
    unset = [k for k in ("squares", "square_mm", "marker_mm", "dictionary") if charuco[k] is None]
    if unset:
        raise FatalError(
            f"calibration.charuco: {', '.join(unset)} not set: measure the printed board "
            "and set them in config/local.yaml"
        )
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, charuco["dictionary"]))
    return cv2.aruco.CharucoBoard(
        tuple(charuco["squares"]), charuco["square_mm"], charuco["marker_mm"], dictionary
    )


def create_charuco_pose_estimator(cfg: dict) -> CharucoPoseEstimator:
    """Борда з calibration.charuco, параметри камери з camera.intrinsics_file."""
    charuco = cfg["calibration"]["charuco"]
    camera = yaml.safe_load((ROOT / cfg["camera"]["intrinsics_file"]).read_text())
    return CharucoPoseEstimator(
        create_charuco_board(cfg),
        np.array(camera["camera_matrix"], dtype=np.float64),
        np.array(camera["dist_coeffs"], dtype=np.float64),
        tuple(camera["image_size_px"]),
        min_corners=charuco["min_corners"],
        max_reprojection_px=charuco["max_reprojection_px"],
    )
