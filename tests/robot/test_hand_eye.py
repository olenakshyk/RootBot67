"""hand_eye: з синтетичних знімків знаходимо кріплення камери, яке самі й задали."""

import numpy as np
import pytest

from rootbot.common.types import Pose
from rootbot.robot.hand_eye import HandEyeSample, board_spread_mm, solve_camera_in_arm

CAMERA_IN_ARM = Pose.from_xyz_rpy(60, -15, 40, 2, -3, 90)
BOARD_IN_BASE = Pose.from_xyz_rpy(400, -100, 10, 180, 0, 30)
BOARD_SIZE_MM = (210.0, 150.0)
MIN_TILT_DEG = 5.0

ARM_POSES = [
    (400, 0, 450, 180, 0, 0),
    (450, 50, 430, 200, 0, 20),
    (350, -50, 470, 160, 5, -20),
    (420, -80, 420, 180, 20, 40),
    (380, 80, 440, 175, -20, -40),
    (400, 20, 480, 195, 15, 10),
]


def sample(arm_pose_in_base: Pose) -> HandEyeSample:
    board_in_camera = (arm_pose_in_base @ CAMERA_IN_ARM).inverse() @ BOARD_IN_BASE
    return HandEyeSample(arm_pose_in_base, board_in_camera)


def test_finds_the_camera_mount():
    samples = [sample(Pose.from_xyz_rpy(*p)) for p in ARM_POSES]
    found = solve_camera_in_arm(samples, MIN_TILT_DEG)
    np.testing.assert_allclose(found.matrix, CAMERA_IN_ARM.matrix, atol=1e-4)
    assert board_spread_mm(samples, found, BOARD_SIZE_MM) == pytest.approx(0, abs=1e-3)


def test_wrong_mount_gives_a_large_spread():
    samples = [sample(Pose.from_xyz_rpy(*p)) for p in ARM_POSES]
    wrong = CAMERA_IN_ARM @ Pose.from_xyz_rpy(10, 0, 0, 0, 0, 0)
    assert board_spread_mm(samples, wrong, BOARD_SIZE_MM) > 2


def test_turns_around_one_axis_are_rejected():
    samples = [sample(Pose.from_xyz_rpy(400, 0, 450, 180, 0, yaw)) for yaw in (0, 30, 60, 90)]
    with pytest.raises(ValueError, match="tilt"):
        solve_camera_in_arm(samples, MIN_TILT_DEG)


def test_too_few_samples_are_rejected():
    samples = [sample(Pose.from_xyz_rpy(*p)) for p in ARM_POSES[:2]]
    with pytest.raises(ValueError, match="at least 3"):
        solve_camera_in_arm(samples, MIN_TILT_DEG)
