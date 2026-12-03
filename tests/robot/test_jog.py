"""JogSession з MockArm і MockGripper: кроки, межі зони, гріппер, збереження точок."""

import yaml

from rootbot.robot.arm import MockArm
from rootbot.robot.gripper import MockGripper
from rootbot.robot.jog import JogSession
from rootbot.robot.workspace import Workspace

WS = Workspace(x=(100, 700), y=(-450, 450), z=(-20, 400))


def session(tmp_path, pose=None):
    arm = MockArm()
    if pose:
        arm.move_pose(pose)
    return JogSession(arm, MockGripper(), WS, speed_mm_s=50, points_file=tmp_path / "p.yaml")


def test_keys_step_in_base_frame(tmp_path):
    s = session(tmp_path)  # MockArm starts at [300, 0, 300, 180, 0, 0], step 5 mm
    for key in "wwar":
        s.handle(key)
    assert s.arm.tcp_pose() == [310, 5, 305, 180, 0, 0]
    s.handle("3")
    s.handle("f")
    s.handle("e")
    assert s.arm.tcp_pose() == [310, 5, 285, 180, 0, 15]


def test_step_out_of_workspace_is_refused_and_arm_stays(tmp_path):
    s = session(tmp_path, [300, 0, 398, 180, 0, 0])
    assert "refused: z 403" in s.handle("r")
    assert s.arm.tcp_pose()[2] == 398


def test_outside_the_workspace_status_says_so(tmp_path):
    s = session(tmp_path, [540, -124, 622, -89, 69, 143])
    assert "outside the workspace" in s.status()
    s.handle("f")
    assert s.arm.tcp_pose()[2] == 617


def test_gripper_keys(tmp_path):
    s = session(tmp_path)
    assert s.handle("o") == "gripper 1.000"
    assert s.handle("c") == "gripper 0.000"
    assert s.gripper_to(0.4) == "gripper 0.400"


def test_tool_down_keeps_position_and_yaw(tmp_path):
    s = session(tmp_path, [400, 10, 200, -89, 69, 143])
    assert s.tool_down_target() == [400, 10, 200, 180, 0, 143]


def test_saved_points_accumulate(tmp_path):
    s = session(tmp_path)
    s.save_point("corner_1")
    s.handle("w")
    s.save_point("corner_2")
    points = yaml.safe_load((tmp_path / "p.yaml").read_text())
    assert list(points) == ["corner_1", "corner_2"]
    assert points["corner_2"]["tcp_pose"][0] == 305
    assert points["corner_1"]["gripper"] == 0.0


def test_unknown_key_does_nothing(tmp_path):
    s = session(tmp_path)
    assert s.handle("z") is None
    assert s.arm.tcp_pose() == [300, 0, 300, 180, 0, 0]


def test_jog_stops_at_the_floor(tmp_path):
    arm = MockArm(floor_z_mm=30)
    arm.move_pose([300, 0, 33, 180, 0, 0])
    ws = Workspace(x=(100, 700), y=(-450, 450), z=(30, 400))
    s = JogSession(arm, MockGripper(), ws, speed_mm_s=50, points_file=tmp_path / "p.yaml")
    assert "refused" in s.handle("f")  # 33 - 5 = 28 < 30
    assert arm.tcp_pose()[2] == 33
