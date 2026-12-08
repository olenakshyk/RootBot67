"""board_point_to_pos_in_base: точка дошки (мм) -> x, y, z в системі основи робота."""

import pytest

from rootbot.common.types import BoardPoint, Pose
from rootbot.robot import transforms
from rootbot.robot.transforms import board_point_to_pos_in_base

# Дошка лежить на столі, як її бачить робот: кут (0, 0) в (400, -200, 10) мм основи, X дошки
# вздовж X робота. Y дошки — донизу на картинці, тому в системі робота він іде в -Y, а Z дошки
# (= X × Y) — у стіл, тобто в -Z робота: поворот на 180° навколо X.
BOARD_IN_BASE = Pose.from_xyz_rpy(400, -200, 10, 180, 0, 0)


def test_board_corner_is_where_the_board_lies():
    assert board_point_to_pos_in_base(BoardPoint(0, 0), BOARD_IN_BASE) == pytest.approx(
        (400, -200, 10)
    )


def test_board_axes_map_to_robot_axes():
    assert board_point_to_pos_in_base(BoardPoint(100, 0), BOARD_IN_BASE) == pytest.approx(
        (500, -200, 10)
    )
    assert board_point_to_pos_in_base(BoardPoint(0, 100), BOARD_IN_BASE) == pytest.approx(
        (400, -300, 10)
    )


def test_height_is_above_the_board_not_into_the_table():
    """height_mm додатна — точка над дошкою, ближче до руки, а не під стільницею."""
    assert board_point_to_pos_in_base(
        BoardPoint(0, 0), BOARD_IN_BASE, height_mm=50
    ) == pytest.approx((400, -200, 60))


def test_residuals_show_a_bad_touch():
    board_in_base = Pose.from_xyz_rpy(300, 200, 10, 180, 0, 0)
    touched = [
        (BoardPoint(0, 0), board_point_to_pos_in_base(BoardPoint(0, 0), board_in_base)),
        (BoardPoint(100, 0), (400.0, 203.0, 10.0)),  # на 3 мм убік
    ]
    assert transforms.residuals_mm(board_in_base, touched) == pytest.approx([0.0, 3.0])
