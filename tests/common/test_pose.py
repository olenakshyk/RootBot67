"""Pose: поворот + зсув, перетворення з/у xyz-rpy контролера xArm, композиція, обернена."""

import numpy as np
import pytest

from rootbot.common.types import Pose


def test_yaw_90_turns_x_into_y():
    pose = Pose.from_xyz_rpy(0, 0, 0, 0, 0, 90)
    assert pose.apply(1, 0, 0) == pytest.approx((0, 1, 0), abs=1e-9)


def test_translation_is_applied_after_rotation():
    pose = Pose.from_xyz_rpy(100, 0, 50, 0, 0, 90)
    assert pose.apply(10, 0, 0) == pytest.approx((100, 10, 50), abs=1e-9)


@pytest.mark.parametrize(
    "xyz_rpy",
    [
        (300, -5, 683, 179.8, -2.1, -89.7),  # оглядова поза з explore_poses
        (0, 0, 0, 0, 0, 0),
        (12.5, 40, -7, 30, 45, -60),
    ],
)
def test_xyz_rpy_round_trip(xyz_rpy):
    assert Pose.from_xyz_rpy(*xyz_rpy).to_xyz_rpy() == pytest.approx(xyz_rpy, abs=1e-6)


def test_composition_order():
    """a @ b: спершу b, потім a — камера в основі = фланець в основі @ камера у фланці."""
    arm_pose_in_base = Pose.from_xyz_rpy(0, 0, 500, 0, 0, 90)
    camera_in_arm = Pose.from_xyz_rpy(50, 0, 0, 0, 0, 0)
    camera_in_base = arm_pose_in_base @ camera_in_arm
    assert camera_in_base.apply(0, 0, 0) == pytest.approx((0, 50, 500), abs=1e-9)


def test_inverse_undoes_pose():
    pose = Pose.from_xyz_rpy(12.5, 40, -7, 30, 45, -60)
    assert np.allclose((pose @ pose.inverse()).matrix, np.eye(4))
    assert pose.inverse().apply(*pose.apply(1, 2, 3)) == pytest.approx((1, 2, 3), abs=1e-9)


def test_rejects_wrong_shape():
    with pytest.raises(ValueError):
        Pose(np.eye(3))


def test_pose_keeps_its_own_read_only_matrix():
    m = np.eye(4)
    pose = Pose(m)
    m[0, 3] = 100
    assert pose.translation == pytest.approx((0, 0, 0))
    with pytest.raises(ValueError):
        pose.translation[0] = 100
