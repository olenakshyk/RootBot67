"""JogSession з MockArm і MockGripper: кроки, гріппер, збереження точок."""

import pytest
import yaml

from rootbot.common.types import Pose
from rootbot.robot.arm import BelowFloorError, MockArm
from rootbot.robot.gripper import MockGripper
from rootbot.robot.jog import JogSession

STEPS = [(1, 1), (5, 5), (20, 15), (50, 30)]


def session(tmp_path, pose=None, floor_z_mm=None):
    arm = MockArm()
    if pose:
        arm.move_pose(Pose.from_xyz_rpy(*pose))
    arm.floor_z_mm = floor_z_mm
    points = tmp_path / "p.yaml"
    return JogSession(
        arm, MockGripper(), speed_mm_s=50, points_file=points, steps=STEPS, safe_mm=80
    )


def test_keys_step_in_base_frame(tmp_path):
    s = session(tmp_path)  # MockArm starts at [300, 0, 300, 180, 0, 0], step 5 mm
    for key in "wwar":
        s.move(key)
    assert s.tcp() == pytest.approx([310, 5, 305, 180, 0, 0])
    s.set_step(2)
    s.move("f")
    s.move("e")
    assert s.tcp() == pytest.approx([310, 5, 285, 180, 0, 15])


def test_gripper(tmp_path):
    s = session(tmp_path)
    assert s.gripper_to(1.0) == "gripper 1.000"
    assert s.gripper_to(0.4) == "gripper 0.400"


def test_tool_down_keeps_position_and_yaw(tmp_path):
    s = session(tmp_path, [400, 10, 200, -89, 69, 143])
    assert s.tool_down_target() == pytest.approx([400, 10, 200, 180, 0, 143])


def test_saved_points_accumulate(tmp_path):
    s = session(tmp_path)
    s.save_point("corner_1")
    s.move("w")
    s.save_point("corner_2")
    points = yaml.safe_load((tmp_path / "p.yaml").read_text())
    assert list(points) == ["corner_1", "corner_2"]
    assert points["corner_2"]["tcp_pose"][0] == 305
    assert points["corner_1"]["gripper"] == 0.0


def test_jog_stops_at_the_floor(tmp_path):
    s = session(tmp_path, [300, 0, 33, 180, 0, 0], floor_z_mm=30)
    with pytest.raises(BelowFloorError):  # 33 - 5 = 28 < 30
        s.move("f")
    assert s.tcp()[2] == pytest.approx(33)


def test_up_button_works_below_the_floor(tmp_path):
    s = session(tmp_path, [300, 0, 10, 180, 0, 0], floor_z_mm=30)  # після freedrive
    s.move("r")
    assert s.tcp()[2] == pytest.approx(15)
    with pytest.raises(BelowFloorError):
        s.move("w")
