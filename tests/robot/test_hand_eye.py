"""hand_eye: з синтетичних знімків знаходимо кріплення камери, яке самі й задали."""

import numpy as np
import pytest
import yaml

from rootbot.common.types import Pose
from rootbot.config import ROOT
from rootbot.robot.hand_eye import (
    HandEyeSample,
    board_spread_mm,
    load_samples,
    save_camera_mount,
    save_shot,
    solve_camera_in_arm,
)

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


def test_saved_shots_are_read_back_without_those_where_the_board_is_not_found(tmp_path):
    poses = [Pose.from_xyz_rpy(*p) for p in ARM_POSES[:3]]
    for i, pose in enumerate(poses):
        save_shot(tmp_path, f"{i:02d}", np.full((4, 4, 3), i, np.uint8), pose, [0.0] * 7)
    boards = {0: sample(poses[0]).board_in_camera, 1: None, 2: sample(poses[2]).board_in_camera}

    samples = load_samples(tmp_path, lambda image: boards[int(image[0, 0, 0])])

    assert len(samples) == 2
    for found, i in zip(samples, (0, 2), strict=True):
        np.testing.assert_allclose(found.arm_pose_in_base.matrix, poses[i].matrix, atol=1e-9)
        assert found.board_in_camera is boards[i]


def test_camera_mount_file_has_the_format_of_the_example(tmp_path):
    path = tmp_path / "camera_mount.yaml"
    save_camera_mount(path, CAMERA_IN_ARM, "data/hand_eye/test")
    mount = yaml.safe_load(path.read_text())["camera_in_arm"]
    example = yaml.safe_load((ROOT / "config" / "calibration" / "example.yaml").read_text())
    assert mount.keys() == example["camera_in_arm"].keys()
    read_back = Pose.from_xyz_rpy(*mount["xyz_mm"], *mount["rpy_deg"])
    np.testing.assert_allclose(read_back.matrix, CAMERA_IN_ARM.matrix, atol=1e-9)
