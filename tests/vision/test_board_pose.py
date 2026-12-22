"""BoardPoseEstimator (поза з одного кадру, solvePnP на синтетичних точках) і
get_final_pose_estimation (пози з кадрів одного огляду -> одна)."""

import cv2
import numpy as np
import pytest
import yaml

from rootbot.common.types import Pose
from rootbot.vision.board_detector import BoardHomography
from rootbot.vision.board_pose import (
    BoardPoseEstimator,
    create_board_pose_estimator,
    get_final_pose_estimation,
)

BOARD_MM = (570.0, 440.0)


def board_at(x, y, yaw=0.0):
    return Pose.from_xyz_rpy(x, y, 0, 0, 0, yaw)


def test_no_poses_give_none():
    assert get_final_pose_estimation([], BOARD_MM, 5) == (None, float("inf"))


def test_two_frames_farther_apart_than_max_spread_give_no_pose():
    pose, _ = get_final_pose_estimation([board_at(100, 0), board_at(109, 0)], BOARD_MM, 5)
    assert pose is None


def test_translation_is_averaged_and_spread_reported():
    pose, spread = get_final_pose_estimation([board_at(100, 0), board_at(104, 0)], BOARD_MM, 5)
    assert pose.translation == pytest.approx((102, 0, 0))
    assert spread == pytest.approx(2)


def test_rotation_is_averaged_and_stays_a_rotation():
    pose, _ = get_final_pose_estimation(
        [board_at(0, 0, yaw=1.0), board_at(0, 0, yaw=-1.0)], BOARD_MM, 20
    )
    assert np.allclose(pose.rotation, np.eye(3), atol=1e-6)


def test_small_rotation_counts_at_the_far_corner():
    """0.5° — ~6 мм на дальньому куті дошки: такий кадр уже викид при 3 мм."""
    poses = [board_at(0, 0), board_at(0, 0), board_at(0, 0, yaw=0.5)]
    pose, spread = get_final_pose_estimation(poses, BOARD_MM, 3)
    assert np.allclose(pose.rotation, np.eye(3))
    assert spread == pytest.approx(0)


@pytest.mark.parametrize("xs", [(0, 50), (0, 50, 100)])
def test_no_agreement_gives_none(xs):
    """Кадри не погоджуються — краще не знати позу, ніж узяти випадкову."""
    assert get_final_pose_estimation([board_at(x, 0) for x in xs], BOARD_MM, 5) == (
        None,
        float("inf"),
    )


# --- BoardPoseEstimator: камера 1920x1080, дошку видно з ~500 мм ---

FRAME = (1920, 1080)
K = np.array([[1400.0, 0, 960], [0, 1400.0, 540], [0, 0, 1]])
DIST = np.array([0.08, -0.05, 0.0, 0.0, 0.0])  # трохи викривлена лінза
PX_PER_MM = 2.0
CAMERA_IN_ARM = Pose.from_xyz_rpy(60, 0, 40, 0, 0, 90)
ARM_POSE_IN_BASE = Pose.from_xyz_rpy(300, 100, 600, 180, 0, 0)  # фланець над столом, дивиться вниз
BOARD_IN_CAMERA = Pose.from_xyz_rpy(-280, -210, 520, 8, -5, 3)


def estimator(max_reprojection_px=3.0):
    return BoardPoseEstimator(
        K, DIST, FRAME, CAMERA_IN_ARM, max_reprojection_px=max_reprojection_px
    )


def view_of(board_in_camera, noise_px=0.0, frame_size=FRAME):
    """Пари точок, які дала б камера K, DIST, якби дошка стояла board_in_camera."""
    xs, ys = np.meshgrid(np.linspace(20, 550, 12), np.linspace(20, 420, 9))
    board_mm = np.column_stack([xs.ravel(), ys.ravel()])
    rvec, _ = cv2.Rodrigues(board_in_camera.rotation)
    pixels, _ = cv2.projectPoints(
        np.column_stack([board_mm, np.zeros(len(board_mm))]),
        rvec,
        board_in_camera.translation,
        K,
        DIST,
    )
    pixels = pixels.reshape(-1, 2) + np.random.default_rng(0).normal(
        0, noise_px, (len(board_mm), 2)
    )
    return BoardHomography(
        np.eye(3),  # гомографія estimator-у не потрібна
        frame_size,
        BOARD_MM,
        pixels.astype(np.float32),
        (board_mm * PX_PER_MM).astype(np.float32),
        PX_PER_MM,
    )


def test_estimate_finds_the_board_in_the_robot_base():
    board_in_base = estimator().estimate(view_of(BOARD_IN_CAMERA), ARM_POSE_IN_BASE)
    expected = ARM_POSE_IN_BASE @ CAMERA_IN_ARM @ BOARD_IN_CAMERA
    assert np.allclose(board_in_base.matrix, expected.matrix, atol=1e-3)


def test_small_pixel_noise_still_gives_a_pose_within_a_millimetre():
    board_in_base = estimator().estimate(view_of(BOARD_IN_CAMERA, noise_px=0.5), ARM_POSE_IN_BASE)
    expected = ARM_POSE_IN_BASE @ CAMERA_IN_ARM @ BOARD_IN_CAMERA
    far_corner = (BOARD_MM[0], BOARD_MM[1], 0)
    assert (
        np.linalg.norm(np.subtract(board_in_base.apply(*far_corner), expected.apply(*far_corner)))
        < 1.0
    )


def test_unknown_arm_pose_gives_none():
    assert estimator().estimate(view_of(BOARD_IN_CAMERA), None) is None


def test_frame_of_another_size_gives_none():
    """Параметри камери — для 1920x1080; на кадрі іншого розміру фокус і центр інші."""
    view = view_of(BOARD_IN_CAMERA, frame_size=(1280, 720))
    assert estimator().estimate(view, ARM_POSE_IN_BASE) is None


def test_pose_that_misses_the_points_gives_none():
    """Точки «пливуть» на десятки px (хибні пари, не та камера) — такій позі не віримо."""
    view = view_of(BOARD_IN_CAMERA, noise_px=20)
    assert estimator().estimate(view, ARM_POSE_IN_BASE) is None


def config(tmp_path):
    return {
        "camera": {
            "intrinsics_file": str(tmp_path / "camera.yaml"),
            "mount_file": str(tmp_path / "camera_mount.yaml"),
        },
        "vision": {"board_pose": {"max_reprojection_px": 3.0}},
    }


def test_no_calibration_files_means_no_estimator(tmp_path):
    assert create_board_pose_estimator(config(tmp_path)) is None


def test_estimator_is_built_from_calibration_files(tmp_path):
    (tmp_path / "camera.yaml").write_text(
        yaml.safe_dump(
            {
                "camera_matrix": K.tolist(),
                "dist_coeffs": DIST.tolist(),
                "resolution": list(FRAME),
            }
        )
    )
    (tmp_path / "camera_mount.yaml").write_text(
        yaml.safe_dump({"camera_in_arm": {"xyz_mm": [60, 0, 40], "rpy_deg": [0, 0, 90]}})
    )
    built = create_board_pose_estimator(config(tmp_path))
    board_in_base = built.estimate(view_of(BOARD_IN_CAMERA), ARM_POSE_IN_BASE)
    expected = ARM_POSE_IN_BASE @ CAMERA_IN_ARM @ BOARD_IN_CAMERA
    assert np.allclose(board_in_base.matrix, expected.matrix, atol=1e-3)
