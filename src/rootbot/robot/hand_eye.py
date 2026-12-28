"""Hand-eye калібрування: де камера закріплена на фланці руки (docs/calibration.md, крок 3).

Борда нерухома, тому її поза в системі основи однакова для кожного знімка:

    board_in_base = arm_pose_in_base @ camera_in_arm @ board_in_camera

arm_pose_in_base дає рука, board_in_camera — камера (solvePnP), camera_in_arm шукаємо.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from rootbot.common.types import Pose
from rootbot.vision.camera import Frame

log = logging.getLogger(__name__)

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


def save_shot(
    folder: Path, name: str, image: Frame, arm_pose_in_base: Pose, joints_deg: list[float]
) -> None:
    """Знімок на диск: <name>.png і <name>.yaml з позою фланця й кутами суглобів."""
    cv2.imwrite(str(folder / f"{name}.png"), image)
    shot = {"arm_pose_in_base": _pose_to_dict(arm_pose_in_base), "joints_deg": joints_deg}
    (folder / f"{name}.yaml").write_text(yaml.safe_dump(shot, sort_keys=False))


def load_samples(
    folder: Path, find_board_in_camera: Callable[[Frame], Pose | None]
) -> list[HandEyeSample]:
    """Знімки з теки (save_shot), на яких знайдено борду."""
    samples = []
    for path in sorted(folder.glob("*.yaml")):
        board_in_camera = find_board_in_camera(cv2.imread(str(path.with_suffix(".png"))))
        if board_in_camera is None:
            log.warning(f"hand-eye: {path.stem} skipped, no board pose")
            continue
        pose = yaml.safe_load(path.read_text())["arm_pose_in_base"]
        arm_pose_in_base = Pose.from_xyz_rpy(*pose["xyz_mm"], *pose["rpy_deg"])
        samples.append(HandEyeSample(arm_pose_in_base, board_in_camera))
    return samples


def save_camera_mount(path: Path, camera_in_arm: Pose, source: str) -> None:
    """camera.mount_file (формат: config/calibration/example.yaml); source — звідки знімки."""
    mount = {"source": source, "camera_in_arm": _pose_to_dict(camera_in_arm)}
    path.write_text(yaml.safe_dump(mount, sort_keys=False))


def _pose_to_dict(pose: Pose) -> dict[str, list[float]]:
    x, y, z, roll, pitch, yaw = pose.to_xyz_rpy()
    return {"xyz_mm": [x, y, z], "rpy_deg": [roll, pitch, yaw]}
