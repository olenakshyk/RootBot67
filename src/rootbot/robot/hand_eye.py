"""Hand-eye калібрування: де камера закріплена на фланці руки (docs/calibration.md, крок 3).

Борда нерухома, тому її поза в системі основи однакова для кожного знімка:

    board_in_base = arm_pose_in_base @ camera_in_arm @ board_in_camera

arm_pose_in_base дає рука, board_in_camera — камера (solvePnP), camera_in_arm шукаємо.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from rootbot.common.types import Pose

MIN_SAMPLES = 3


@dataclass(frozen=True)
class HandEyeSample:
    """Один знімок борди: поза фланця і поза борди відносно камери в ту саму мить."""

    arm_pose_in_base: Pose
    board_in_camera: Pose


def solve_camera_in_arm(samples: list[HandEyeSample], min_tilt_deg: float) -> Pose:
    """Кріплення камери з кількох знімків (cv2.calibrateHandEye, метод Park).

    ValueError, якщо знімків менше за MIN_SAMPLES або нахили руки замалі (tilt_deg).
    """
    if len(samples) < MIN_SAMPLES:
        raise ValueError(f"hand-eye: need at least {MIN_SAMPLES} samples, got {len(samples)}")
    tilt = tilt_deg(samples)
    if tilt < min_tilt_deg:
        raise ValueError(
            f"hand-eye: arm tilts differ by {tilt:.1f} deg, need {min_tilt_deg:.1f}: "
            "tilt the arm around different axes"
        )
    rotation, translation = cv2.calibrateHandEye(
        [s.arm_pose_in_base.rotation for s in samples],
        [s.arm_pose_in_base.translation for s in samples],
        [s.board_in_camera.rotation for s in samples],
        [s.board_in_camera.translation for s in samples],
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = translation.ravel()
    return Pose(m)


def tilt_deg(samples: list[HandEyeSample]) -> float:
    """Наскільки рука поверталася навколо другої за величиною осі, градуси (середньоквадратично).

    Повороти лише навколо однієї осі дають 0: зсув камери вздовж цієї осі з них не визначити.
    """
    first = samples[0].arm_pose_in_base.rotation
    turns = [cv2.Rodrigues(first.T @ s.arm_pose_in_base.rotation)[0].ravel() for s in samples]
    singular_values = np.linalg.svd(np.array(turns), compute_uv=False)
    return float(np.degrees(singular_values[1] / np.sqrt(len(samples))))


def board_spread_mm(
    samples: list[HandEyeSample], camera_in_arm: Pose, board_size_mm: tuple[float, float]
) -> float:
    """Похибка калібрування: найбільший відступ кута борди від його середнього місця
    в системі основи серед усіх знімків, мм."""
    w, h = board_size_mm
    corners = [(0.0, 0.0, 0.0), (w, 0.0, 0.0), (w, h, 0.0), (0.0, h, 0.0)]
    boards = [s.arm_pose_in_base @ camera_in_arm @ s.board_in_camera for s in samples]
    points = np.array([[board.apply(*c) for c in corners] for board in boards])
    return float(np.linalg.norm(points - points.mean(axis=0), axis=2).max())
