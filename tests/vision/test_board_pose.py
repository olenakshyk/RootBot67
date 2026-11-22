"""get_final_pose_estimation: пози дошки з кадрів одного огляду -> одна; заглушка оцінки пози."""

import numpy as np
import pytest

from rootbot.common.types import Pose
from rootbot.vision.board_pose import StubBoardPoseEstimator, get_final_pose_estimation

BOARD_MM = (570.0, 440.0)


def board_at(x, y, yaw=0.0):
    return Pose.from_xyz_rpy(x, y, 0, 0, 0, yaw)


def test_no_poses_give_none():
    assert get_final_pose_estimation([], BOARD_MM, 5) == (None, float("inf"))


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


def test_stub_estimator_knows_nothing():
    assert StubBoardPoseEstimator().estimate(None, None) is None
