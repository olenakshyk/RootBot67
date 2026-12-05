"""Дошка -> робот: дзеркало осі y, поворот, масштаб, залишки, файл."""

import math

import numpy as np
import pytest

from rootbot.common.types import BoardPoint
from rootbot.robot import transforms
from rootbot.robot.transforms import BoardToRobot

CORNERS = [BoardPoint(0, 0), BoardPoint(570, 0), BoardPoint(0, 440), BoardPoint(570, 440)]


def test_fit_recovers_a_mirrored_rotated_scaled_board():
    truth = BoardToRobot(math.radians(-89.5), 0.97, (663.0, 246.0), 110.0, 0.0)
    tips = [np.array([*truth.to_robot(p), 110.0]) for p in CORNERS[:3]]
    tf, residuals = transforms.fit(CORNERS[:3], tips, 0.0)
    assert tf.scale == pytest.approx(0.97)
    assert tf.angle_rad == pytest.approx(truth.angle_rad)
    assert max(residuals) < 1e-6 and tf.board_z_mm == pytest.approx(110)
    x, y = tf.to_robot(BoardPoint(570, 440))  # кут, якого не торкались
    assert (x, y) == pytest.approx(truth.to_robot(BoardPoint(570, 440)))


def test_board_y_is_mirrored():
    """Згори: X дошки праворуч, Y дошки донизу - як на зображенні; у базі z угору."""
    tf = BoardToRobot(0.0, 1.0, (0.0, 0.0), 0.0, 0.0)
    assert tf.to_robot(BoardPoint(10, 20)) == pytest.approx((10, -20))


def test_to_board_is_the_inverse():
    tf = BoardToRobot(0.3, 1.05, (400.0, -50.0), 100.0, 0.0)
    p = tf.to_board(*tf.to_robot(BoardPoint(123, 321)))
    assert (p.x, p.y) == pytest.approx((123, 321))


def test_bad_points_show_in_residuals():
    good = BoardToRobot(0.0, 1.0, (200.0, 300.0), 0.0, 0.0)
    tips = [np.array([*good.to_robot(p), 0.0]) for p in CORNERS]
    tips[3][0] += 20  # один кут на 2 см убік
    _, residuals = transforms.fit(CORNERS, tips, 0.0)
    assert max(residuals) > 5


def test_save_and_load(tmp_path):
    tf = BoardToRobot(0.1, 0.99, (1.0, 2.0), 3.0, 175.0, 4.0)
    transforms.save(tf, tmp_path / "b.yaml", {"TL": "a"})
    assert transforms.load(tmp_path / "b.yaml") == tf


def test_need_two_points():
    with pytest.raises(ValueError):
        transforms.fit(CORNERS[:1], [np.zeros(3)], 0.0)
