"""CharucoPoseEstimator: малюємо борду в заданій позі й перевіряємо, що знаходимо цю позу."""

import cv2
import numpy as np
import pytest
import yaml

from rootbot.common.errors import FatalError
from rootbot.common.types import Pose
from rootbot.vision.charuco import create_charuco_board, create_charuco_pose_estimator

FRAME = (1920, 1080)
K = np.array([[1400.0, 0, 960], [0, 1400.0, 540], [0, 0, 1]])
SQUARES = (7, 5)
SQUARE_MM = 36.0
PX_PER_MM = 4
BOARD_IN_CAMERA = Pose.from_xyz_rpy(-120, -80, 450, 15, -10, 5)


@pytest.fixture
def cfg(tmp_path):
    (tmp_path / "camera.yaml").write_text(
        yaml.safe_dump(
            {
                "camera_matrix": K.tolist(),
                "dist_coeffs": [0.0] * 5,
                "image_size_px": list(FRAME),
            }
        )
    )
    return {
        "camera": {"intrinsics_file": str(tmp_path / "camera.yaml")},
        "calibration": {
            "charuco": {
                "squares": list(SQUARES),
                "square_mm": SQUARE_MM,
                "marker_mm": 27.0,
                "dictionary": "DICT_5X5_100",
                "min_corners": 12,
                "max_reprojection_px": 1.0,
            }
        },
    }


def frame_of(cfg, board_in_camera):
    """Кадр, який дала б камера K, якби борда стояла board_in_camera."""
    size_px = tuple(int(n * SQUARE_MM * PX_PER_MM) for n in SQUARES)
    printed = create_charuco_board(cfg).generateImage(size_px)
    # центр пікселя (u, v) малюнка -> точка борди, мм
    px_to_mm = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, PX_PER_MM]]) / PX_PER_MM
    r, t = board_in_camera.rotation, board_in_camera.translation
    homography = K @ np.column_stack([r[:, 0], r[:, 1], t]) @ px_to_mm
    gray = cv2.warpPerspective(printed, homography, FRAME, borderValue=255)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def test_finds_the_board_pose(cfg):
    found = create_charuco_pose_estimator(cfg).estimate(frame_of(cfg, BOARD_IN_CAMERA))
    far_corner = (SQUARES[0] * SQUARE_MM, SQUARES[1] * SQUARE_MM, 0)
    for corner in [(0, 0, 0), far_corner]:
        assert found.apply(*corner) == pytest.approx(BOARD_IN_CAMERA.apply(*corner), abs=1.0)


def test_partly_visible_board_gives_the_same_pose(cfg):
    frame = frame_of(cfg, BOARD_IN_CAMERA)
    frame[:, :750] = 255  # лівий край борди поза видимістю
    found = create_charuco_pose_estimator(cfg).estimate(frame)
    assert found.translation == pytest.approx(BOARD_IN_CAMERA.translation, abs=2.0)


def test_frame_without_the_board_gives_none(cfg):
    empty = np.full((FRAME[1], FRAME[0], 3), 255, np.uint8)
    assert create_charuco_pose_estimator(cfg).estimate(empty) is None


def test_frame_of_another_size_gives_none(cfg):
    small = cv2.resize(frame_of(cfg, BOARD_IN_CAMERA), (1280, 720))
    assert create_charuco_pose_estimator(cfg).estimate(small) is None


def test_pose_that_misses_the_corners_gives_none(cfg):
    cfg["calibration"]["charuco"]["max_reprojection_px"] = 0.0
    estimator = create_charuco_pose_estimator(cfg)
    assert estimator.estimate(frame_of(cfg, BOARD_IN_CAMERA)) is None


def test_unknown_board_size_is_an_error(cfg):
    cfg["calibration"]["charuco"]["square_mm"] = None
    with pytest.raises(FatalError, match="square_mm not set"):
        create_charuco_pose_estimator(cfg)
