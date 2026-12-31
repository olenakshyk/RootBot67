"""XArm з фейковим XArmAPI: справжня рука й SDK не потрібні. Безпечне завершення (stop, lift,
home спершу піднімає руку) - і для XArm, і для MockArm."""

import logging
import sys

import pytest

from rootbot.common.errors import FatalError, TemporaryError
from rootbot.common.types import Pose
from rootbot.config import load_config
from rootbot.robot import arm as arm_module
from rootbot.robot.arm import (
    ArmError,
    BelowFloorError,
    MockArm,
    UnreachableError,
    XArm,
    create_arm,
)
from rootbot.robot.ik import ControllerIK

START = [20.0, 10.0, -30.0, 130.0, 30.0, 120.0, 90.0]


class FakeAPI:
    def __init__(self, error_code=0, fail=()):
        self.error_code, self.warn_code = error_code, 0
        self.fail = set(fail)  # назви команд, що повертають ненульовий код
        self.calls = []
        self.angles = list(START)
        self.position = [431.2, 23.3, 201.9, -176.1, 18.2, -83.2]  # TCP
        self.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
        self.connected = True
        self.disconnected = False
        self.state = 2  # як у справжнього SDK: значення з потоку звітів
        self.cmd_num = 0

    def _code(self, name):
        return 1 if name in self.fail else 0

    def motion_enable(self, enable):
        self.calls.append(("motion_enable", enable))
        return self._code("motion_enable")

    def set_mode(self, mode):
        self.calls.append(("set_mode", mode))
        return self._code("set_mode")

    def set_state(self, state):
        self.calls.append(("set_state", state))
        return self._code("set_state")

    def set_tcp_offset(self, offset, is_radian):
        self.calls.append(("set_tcp_offset", offset))
        return self._code("set_tcp_offset")

    def set_tcp_load(self, weight, center_of_gravity):
        self.calls.append(("set_tcp_load", weight, center_of_gravity))
        return self._code("set_tcp_load")

    def set_collision_sensitivity(self, value):
        self.calls.append(("set_collision_sensitivity", value))
        return self._code("set_collision_sensitivity")

    def set_reduced_tcp_boundary(self, boundary):
        self.calls.append(("set_reduced_tcp_boundary", boundary))
        return self._code("set_reduced_tcp_boundary")

    def set_fence_mode(self, on):
        self.calls.append(("set_fence_mode", on))
        return self._code("set_fence_mode")

    def get_servo_angle(self, is_radian):
        return self._code("get_servo_angle"), self.angles + [0.0]  # SDK дає ще й 8-й

    def set_servo_angle(self, angle, speed, mvacc, wait, is_radian):
        self.calls.append(("set_servo_angle", angle, speed, wait))
        if "set_servo_angle" in self.fail:
            self.error_code = 31  # напр. зіткнення
            return 1
        self.angles = list(angle)
        return 0

    def get_position(self, is_radian):
        return self._code("get_position"), list(self.position)

    def set_position(self, x, y, z, roll, pitch, yaw, speed, mvacc, wait, is_radian, timeout=None):
        self.calls.append(("set_position", [x, y, z, roll, pitch, yaw], speed, wait))
        if "set_position" in self.fail:
            return 1
        self.position = [x, y, z, roll, pitch, yaw]
        return 0

    def get_inverse_kinematics(self, pose, input_is_radian, return_is_radian):
        if "get_inverse_kinematics" in self.fail:
            return 1, None
        return 0, [p / 10 for p in pose] + [0.0]

    def get_forward_kinematics(self, angles, input_is_radian, return_is_radian):
        return 0, [400.0, 0.0, angles[0], 180.0, 0.0, 0.0]  # тест: z кінця = перший кут

    def clean_error(self):
        self.calls.append(("clean_error",))
        self.error_code = 0
        return 0

    def clean_warn(self):
        self.calls.append(("clean_warn",))
        return 0

    def disconnect(self):
        self.disconnected = True


@pytest.fixture(autouse=True)
def fast_wait(monkeypatch):
    """_wait_motion без справжніх пауз."""
    monkeypatch.setattr(arm_module, "POLL_S", 0)
    monkeypatch.setattr(arm_module, "START_GRACE_S", 0)


def xarm(api, **kw):
    lift = dict(lift_mm=50, lift_speed_mm_s=30, lift_acc_mm_s2=500, max_z_mm=400)
    kw = lift | {"move_timeout_s": 60} | kw
    return XArm(
        api,
        speed_deg_s=20,
        acc_deg_s2=200,
        speed_mm_s=50,
        acc_mm_s2=500,
        home_speed_deg_s=10,
        **kw,
    )


def motions(api):
    return [c for c in api.calls if c[0] in ("set_servo_angle", "set_position", "set_state")]


def test_enables_motion_in_position_mode():
    api = FakeAPI()
    xarm(api)
    assert api.calls == [("motion_enable", True), ("set_mode", 0), ("set_state", 0)]


def test_controller_settings_at_start_before_motion():
    api = FakeAPI()
    xarm(
        api,
        tcp_offset=[0, 0, 172, 0, 0, 0],
        tcp_load={"weight_kg": 0.82, "center_mm": [0, 0, 60]},
        collision_sensitivity=3,
        walls_mm={"x": [100, 700], "y": [-450, 450], "z": [-20, 750]},
    )
    assert api.calls == [
        ("set_tcp_offset", [0, 0, 172, 0, 0, 0]),
        ("set_tcp_load", 0.82, [0, 0, 60]),
        ("set_collision_sensitivity", 3),
        ("set_reduced_tcp_boundary", [700, 100, 450, -450, 750, -20]),  # max, min по кожній осі
        ("set_fence_mode", True),
        ("motion_enable", True),
        ("set_mode", 0),
        ("set_state", 0),
    ]


def test_walls_with_zero_tcp_offset_warn(caplog):
    walls = {"x": [0, 1], "y": [0, 1], "z": [0, 1]}
    api = FakeAPI()
    api.tcp_offset = [0, 0, 0, 0, 0, 0]  # TCP offset з xArm Studio, robot.tcp_offset: null
    with caplog.at_level("WARNING"):
        xarm(api, walls_mm=walls)
    assert "TCP offset is zero" in caplog.text

    caplog.clear()
    with caplog.at_level("WARNING"):
        xarm(FakeAPI(), tcp_offset=[0, 0, 172, 0, 0, 0], walls_mm=walls)
    assert "TCP offset is zero" not in caplog.text


def test_failed_controller_setting_is_error():
    with pytest.raises(ArmError, match="set_fence_mode failed"):
        xarm(FakeAPI(fail={"set_fence_mode"}), walls_mm={"x": [0, 1], "y": [0, 1], "z": [0, 1]})


def test_controller_error_at_start():
    with pytest.raises(ArmError, match="error 22"):
        xarm(FakeAPI(error_code=22))


def test_joints_are_seven():
    assert xarm(FakeAPI()).joints() == START


def test_move_joints_waits_with_default_or_given_speed():
    api = FakeAPI()
    arm = xarm(api)
    target = [0.0] * 7
    arm.move_joints(target)
    arm.move_joints(START, speed_deg_s=10)
    moves = [c for c in api.calls if c[0] == "set_servo_angle"]
    assert moves == [("set_servo_angle", target, 20, False), ("set_servo_angle", START, 10, False)]
    assert arm.joints() == START


class MovingAPI(FakeAPI):
    """state, cmd_num: значення, які SDK покаже на наступних опитуваннях (останнє лишається)."""

    def __init__(self, states, cmd_nums=(0,), **kw):
        super().__init__(**kw)
        self._states, self._cmd_nums = list(states), list(cmd_nums)
        self.polls = 0

    @property
    def state(self):
        self.polls += 1
        return self._states.pop(0) if len(self._states) > 1 else self._states[0]

    @state.setter
    def state(self, value):
        pass

    @property
    def cmd_num(self):
        return self._cmd_nums.pop(0) if len(self._cmd_nums) > 1 else self._cmd_nums[0]

    @cmd_num.setter
    def cmd_num(self, value):
        pass


def test_move_waits_while_the_arm_moves():
    # опитування 1: ще не рушила, але команда в черзі; 2-4: рухається; 5: стала, черга порожня
    api = MovingAPI([2, 1, 1, 1, 2], cmd_nums=[1, 0])
    xarm(api).move_joints([0.0] * 7)
    assert api.polls == 5


def test_ctrl_c_during_move_reaches_the_caller(monkeypatch):
    """SDK з wait=True ковтав Ctrl+C; наш цикл його пропускає, щоб викликач зробив stop()."""
    api = MovingAPI([1])
    arm = xarm(api)

    def ctrl_c(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(arm_module.time, "sleep", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        arm.move_joints([0.0] * 7)


@pytest.mark.parametrize(
    "api, match, timeout",
    [
        (MovingAPI([1, 4]), "move_joints: the arm stopped \\(state 4\\)", 60),
        (MovingAPI([1] + [5] * 20), "stopped \\(state 5\\)", 60),
        (MovingAPI([1]), "not finished", 0),
    ],
)
def test_move_ends_with_error_when_the_arm_stops_or_hangs(api, match, timeout):
    arm = xarm(api, move_timeout_s=timeout)
    with pytest.raises(ArmError, match=match):
        arm.move_joints([0.0] * 7)


def test_controller_error_during_move():
    api = MovingAPI([1])
    arm = xarm(api)
    api.error_code = 31
    with pytest.raises(ArmError, match="controller error 31"):
        arm.move_joints([0.0] * 7)


def test_short_move_without_moving_state_ends_after_grace():
    api = MovingAPI([2])
    xarm(api).move_joints([0.0] * 7)
    assert api.polls == 1


def test_lift_waits_in_own_loop_too():
    api = MovingAPI([1, 1, 2])
    xarm(api).lift()
    assert api.polls == 3


def test_move_pose_waits_in_own_loop_too():
    api = MovingAPI([1, 2])
    arm = xarm(api)
    arm.move_pose(Pose.from_xyz_rpy(400, 0, 150, 180, 0, 0))
    arm.move_pose(Pose.from_xyz_rpy(400, 0, 150, 180, 0, 0), speed_mm_s=10)
    assert [(c[2], c[3]) for c in api.calls if c[0] == "set_position"] == [(50, False), (10, False)]
    assert api.polls >= 2


def test_move_pose_below_floor_is_refused_before_moving():
    api = FakeAPI()
    arm = xarm(api, floor_z_mm=25.0)
    with pytest.raises(BelowFloorError, match="z 24.9 mm is below the floor 25.0"):
        arm.move_pose(Pose.from_xyz_rpy(400, 0, 24.9, 180, 0, 0))
    assert not any(c[0] == "set_position" for c in api.calls)
    arm.move_pose(Pose.from_xyz_rpy(400, 0, 25, 180, 0, 0))  # ровно на підлозі можна


def test_move_joints_ending_below_floor_is_refused_before_moving():
    api = FakeAPI()
    arm = xarm(api, floor_z_mm=25.0)
    with pytest.raises(BelowFloorError, match="move_joints"):
        arm.move_joints([10.0] + [0.0] * 6)
    assert not any(c[0] == "set_servo_angle" for c in api.calls)
    arm.move_joints([30.0] + [0.0] * 6)
    assert api.angles[0] == 30.0


@pytest.mark.parametrize("lift_mm", [10, 50])  # ціль ще нижче підлоги 25 і вже вище
def test_lift_is_never_refused_by_floor(lift_mm):
    api = FakeAPI()
    api.position[2] = 10.0  # вже нижче підлоги (після freedrive): лише вгору
    xarm(api, floor_z_mm=25.0, lift_mm=lift_mm).lift()
    assert api.position[2] == pytest.approx(10.0 + lift_mm)


@pytest.mark.parametrize(
    "pose, allowed",
    [
        ([400, 0, 11, 180, 0, 90], True),
        ([400, 0, 11, -180, 0, 90], True),  # той самий кут
        ([400, 0, 10, 180, 0, 90], False),
        ([400, 0, 9, 180, 0, 90], False),
        ([405, 0, 11, 180, 0, 90], False),  # убік нижче підлоги - дряпає дошку
        ([400, 0, 11, 180, 0, 95], False),
        ([405, 0, 25, 180, 0, 90], True),
    ],
)
def test_below_the_floor_only_straight_up_is_allowed(pose, allowed):
    arm = MockArm()
    arm.move_pose(Pose.from_xyz_rpy(400, 0, 10, 180, 0, 90))
    arm.floor_z_mm = 25.0
    target = Pose.from_xyz_rpy(*pose)
    if allowed:
        arm.move_pose(target)
        assert arm.tcp_pose() is target
    else:
        with pytest.raises(BelowFloorError):
            arm.move_pose(target)


def test_mock_arm_has_the_floor_too():
    with pytest.raises(BelowFloorError):
        MockArm(floor_z_mm=25.0).move_pose(Pose.from_xyz_rpy(300, 0, 20, 180, 0, 0))


def test_create_arm_passes_floor(monkeypatch, no_real_arm):
    monkeypatch.setattr(no_real_arm, "XArmAPI", lambda ip, is_radian: FakeAPI())
    cfg = load_config()
    cfg["robot"].update(mock=False, ip="192.168.1.201", floor_z_mm=42.0)
    assert create_arm(cfg).floor_z_mm == 42.0
    cfg["robot"]["mock"] = True
    assert create_arm(cfg).floor_z_mm == 42.0


def test_failed_move_is_error_with_controller_code():
    arm = xarm(FakeAPI(fail={"set_servo_angle"}))
    with pytest.raises(ArmError, match="set_servo_angle failed: code 1, controller error 31"):
        arm.move_joints([0.0] * 7)


def test_wrong_number_of_joints():
    with pytest.raises(ValueError, match="7 joint angles"):
        xarm(FakeAPI()).move_joints([0.0] * 6)


def test_home_without_taught_pose_stays():
    api = FakeAPI()
    xarm(api).home()
    assert not any(c[0] == "set_servo_angle" for c in api.calls)


def test_home_to_taught_pose():
    api = FakeAPI()
    xarm(api, home_joints=[1.0] * 7).home()
    assert api.angles == [1.0] * 7


def test_home_lifts_first_then_moves_slowly():
    api = FakeAPI()
    arm = xarm(api, home_joints=[1.0] * 7)
    api.calls.clear()
    arm.home()
    up = [431.2, 23.3, 251.9, -176.1, 18.2, -83.2]
    assert motions(api) == [
        ("set_position", up, 30, False),
        ("set_servo_angle", [1.0] * 7, 10, False),
    ]


def test_home_without_taught_pose_still_lifts():
    api = FakeAPI()
    arm = xarm(api)
    api.calls.clear()
    arm.home()
    assert [c[0] for c in motions(api)] == ["set_position"]


def test_lift_goes_straight_up_keeping_x_y_and_orientation():
    api = FakeAPI()
    xarm(api).lift()
    assert api.position == [431.2, 23.3, 251.9, -176.1, 18.2, -83.2]


def test_lift_is_capped_at_workspace_top():
    api = FakeAPI()
    api.position[2] = 380.0
    xarm(api).lift()
    assert api.position[2] == 400


def test_no_lift_at_workspace_top():
    api = FakeAPI()
    api.position[2] = 400.0
    arm = xarm(api)
    api.calls.clear()
    arm.lift()
    assert motions(api) == []


def test_failed_lift_is_error():
    with pytest.raises(ArmError, match="set_position failed"):
        xarm(FakeAPI(fail={"set_position"})).lift()


def test_stop_only_stops_the_motion():
    api = FakeAPI()
    arm = xarm(api)
    api.calls.clear()
    arm.stop()
    assert api.calls == [("set_state", 4)]


def _arm_lines(caplog):
    return [r.getMessage() for r in caplog.records if r.name == "rootbot.robot.arm"]


def test_mock_home_lifts_first(caplog):
    caplog.set_level(logging.INFO, logger="rootbot.robot.arm")
    MockArm(lift_mm=50).home()
    assert _arm_lines(caplog) == ["MockArm: lift 50 mm", "MockArm: home"]


def test_mock_stop_does_not_move(caplog):
    caplog.set_level(logging.INFO, logger="rootbot.robot.arm")
    MockArm(lift_mm=50).stop()
    assert _arm_lines(caplog) == ["MockArm: stop"]


def test_freedrive_on_and_off():
    api = FakeAPI()
    arm = xarm(api)
    api.calls.clear()
    arm.freedrive(True)
    arm.freedrive(False)
    assert api.calls == [("set_mode", 2), ("set_state", 0), ("set_mode", 0), ("set_state", 0)]


def test_tcp_pose():
    arm = xarm(FakeAPI())
    assert arm.tcp_pose().to_xyz_rpy() == pytest.approx([431.2, 23.3, 201.9, -176.1, 18.2, -83.2])


def test_flange_is_tcp_without_the_tcp_offset():
    api = FakeAPI()
    api.position = [400.0, 0.0, 300.0, 180.0, 0.0, 0.0]  # TCP дивиться вниз
    arm = xarm(api)
    assert arm.tcp_in_arm().to_xyz_rpy() == pytest.approx([0, 0, 172, 0, 0, 0])
    assert arm.flange_pose().to_xyz_rpy() == pytest.approx([400, 0, 472, 180, 0, 0])  # вище на 172


def test_controller_ik_solves_or_says_unreachable():
    pose = Pose.from_xyz_rpy(10, 10, 10, 10, 10, 10)
    assert ControllerIK(FakeAPI()).solve(pose) == pytest.approx([1.0] * 6 + [0.0])  # 7 кутів
    assert ControllerIK(FakeAPI(fail={"get_inverse_kinematics"})).solve(pose) is None


def test_move_pose_is_linear_and_waits():
    api = FakeAPI()
    arm = xarm(api)
    arm.move_pose(Pose.from_xyz_rpy(400, 10, 650, 180, 0, 0))
    arm.move_pose(Pose.from_xyz_rpy(410, 10, 650, 180, 0, 0), speed_mm_s=20)
    assert [(c[2], c[3]) for c in api.calls if c[0] == "set_position"] == [(50, False), (20, False)]
    assert arm.tcp_pose().to_xyz_rpy() == pytest.approx([410, 10, 650, 180, 0, 0])


class NoIK:
    def solve(self, pose):
        return None


def test_unreachable_pose_is_refused_before_moving():
    api = FakeAPI()
    with pytest.raises(UnreachableError, match="did not move"):
        xarm(api, ik=NoIK()).move_pose(Pose.from_xyz_rpy(2000, 0, 0, 0, 0, 0))
    assert not any(c[0] == "set_position" for c in api.calls)


def test_pose_without_ik_solution_has_no_joints():
    api = FakeAPI()
    assert xarm(api, ik=NoIK()).inverse_kinematics(Pose.from_xyz_rpy(2000, 0, 0, 0, 0, 0)) is None
    assert not any(c[0] == "set_position" for c in api.calls)


def test_failed_linear_move_is_error():
    with pytest.raises(ArmError, match="set_position failed"):
        xarm(FakeAPI(fail={"set_position"})).move_pose(Pose.from_xyz_rpy(400, 0, 650, 180, 0, 0))


def test_close_disconnects():
    api = FakeAPI()
    xarm(api).close()
    assert api.disconnected


def test_mock_arm_remembers_joints_and_pose_but_not_the_flange():
    arm = MockArm()
    arm.move_joints(START)
    assert arm.joints() == START
    pose = Pose.from_xyz_rpy(400, 0, 650, 180, 0, 0)
    arm.move_pose(pose)
    assert arm.tcp_pose() is pose
    assert arm.flange_pose() is None  # рука не справжня: де камера, невідомо


def test_created_from_config(monkeypatch, no_real_arm):
    api = FakeAPI()
    monkeypatch.setattr(no_real_arm, "XArmAPI", lambda ip, is_radian: api)
    cfg = load_config()
    cfg["robot"].update(mock=False, ip="192.168.1.201", home_joints_deg=START)
    arm = create_arm(cfg)
    assert isinstance(arm, XArm) and arm.speed_deg_s == cfg["robot"]["joint_speed_deg_s"]
    assert arm.speed_mm_s == cfg["robot"]["speed_mm_s"]
    assert isinstance(arm.ik, ControllerIK)
    assert arm.home_joints == START
    assert arm.lift_mm == cfg["robot"]["lift_mm"]
    assert arm.move_timeout_s == cfg["robot"]["move_timeout_s"]
    assert arm.max_z_mm == cfg["robot"]["workspace_mm"]["z"][1]
    assert arm.home_speed_deg_s == cfg["robot"]["home_speed_deg_s"]


def test_controller_settings_from_config(monkeypatch, no_real_arm):
    api = FakeAPI()
    monkeypatch.setattr(no_real_arm, "XArmAPI", lambda ip, is_radian: api)
    cfg = load_config()
    r = cfg["robot"]
    r.update(mock=False, ip="192.168.1.201", tcp_offset=None, tcp_load=None)
    r.update(collision_sensitivity=4, virtual_walls=True)
    create_arm(cfg)
    walls = r["workspace_mm"]
    assert ("set_collision_sensitivity", 4) in api.calls
    assert (
        "set_reduced_tcp_boundary",
        [walls["x"][1], walls["x"][0]]
        + [walls["y"][1], walls["y"][0], walls["z"][1], walls["z"][0]],
    ) in api.calls
    assert not any(c[0] in ("set_tcp_offset", "set_tcp_load") for c in api.calls)


def test_without_virtual_walls_boundary_is_left_alone(monkeypatch, no_real_arm):
    api = FakeAPI()
    monkeypatch.setattr(no_real_arm, "XArmAPI", lambda ip, is_radian: api)
    cfg = load_config()
    cfg["robot"].update(mock=False, ip="192.168.1.201", virtual_walls=False)
    create_arm(cfg)
    assert not any(c[0] in ("set_reduced_tcp_boundary", "set_fence_mode") for c in api.calls)


@pytest.mark.parametrize(
    "setting", [{"tcp_offset": [0, 0, 172]}, {"collision_sensitivity": 6}], ids=["offset", "sens"]
)
def test_bad_controller_setting_is_fatal_and_disconnects(monkeypatch, no_real_arm, setting):
    api = FakeAPI()
    monkeypatch.setattr(no_real_arm, "XArmAPI", lambda ip, is_radian: api)
    cfg = load_config()
    cfg["robot"].update(mock=False, ip="192.168.1.201", **setting)
    with pytest.raises(FatalError, match=f"robot.{next(iter(setting))}"):
        create_arm(cfg)
    assert api.disconnected


def test_not_connected_is_temporary(monkeypatch, no_real_arm):
    api = FakeAPI()
    api.connected = False
    monkeypatch.setattr(no_real_arm, "XArmAPI", lambda ip, is_radian: api)
    cfg = load_config()
    cfg["robot"].update(mock=False, ip="192.168.1.201")
    with pytest.raises(TemporaryError, match="does not answer"):
        create_arm(cfg)


def test_controller_error_at_create_is_temporary_and_disconnects(monkeypatch, no_real_arm):
    api = FakeAPI(error_code=22)
    monkeypatch.setattr(no_real_arm, "XArmAPI", lambda ip, is_radian: api)
    cfg = load_config()
    cfg["robot"].update(mock=False, ip="192.168.1.201")
    with pytest.raises(TemporaryError, match="xArm Studio"):
        create_arm(cfg)
    assert api.disconnected


def test_without_sdk_is_fatal(monkeypatch):
    monkeypatch.setitem(sys.modules, "xarm.wrapper", None)  # import -> ImportError
    cfg = load_config()
    cfg["robot"].update(mock=False, ip="192.168.1.201")
    with pytest.raises(FatalError, match="xarm-python-sdk"):
        create_arm(cfg)


def test_placeholder_ip_is_fatal():
    cfg = load_config()
    cfg["robot"].update(mock=False, ip="192.168.1.xxx")
    with pytest.raises(FatalError, match="local.yaml"):
        create_arm(cfg)


def test_mock_from_config():
    cfg = load_config()
    cfg["robot"]["mock"] = True
    assert isinstance(arm_module.create_arm(cfg), MockArm)


def test_mock_lift_height_comes_from_config(caplog):
    cfg = load_config()
    cfg["robot"]["mock"], cfg["robot"]["lift_mm"] = True, 70
    caplog.set_level(logging.INFO, logger="rootbot.robot.arm")
    create_arm(cfg).lift()
    assert _arm_lines(caplog) == ["MockArm: lift 70 mm"]


def test_resume_clears_the_controller_error():
    api = FakeAPI()
    arm = xarm(api)
    api.error_code = 21
    api.calls.clear()
    arm.resume()
    assert api.error_code == 0
    assert api.calls[:3] == [("clean_error",), ("clean_warn",), ("motion_enable", True)]
    assert api.calls[-2:] == [("set_mode", 0), ("set_state", 0)]


def test_error_has_its_name_from_the_sdk_list(monkeypatch):
    table = {21: {"en": {"title": "Kinematic Error", "desc": "Please re-plan the path."}}}
    fake = type(sys)("x_code")
    fake.ControllerErrorCodeMap = table
    monkeypatch.setitem(sys.modules, "xarm.core.config.x_code", fake)
    assert arm_module.describe_error(21) == "21 (Kinematic Error: Please re-plan the path.)"
    assert arm_module.describe_error(999) == "999"
    assert arm_module.describe_error(0) == "0"


def test_clear_error_at_start_only_when_asked():
    with pytest.raises(ArmError, match="controller error 21"):
        xarm(FakeAPI(error_code=21))
    api = FakeAPI(error_code=21)
    xarm(api, clear_error=True)
    assert api.error_code == 0 and ("clean_error",) in api.calls


def test_clear_waits_for_the_report_to_show_no_error(monkeypatch):
    class LaggingAPI(FakeAPI):
        """Як справжній SDK: error_code у звітах стає 0 не одразу після clean_error."""

        def clean_error(self):
            self.calls.append(("clean_error",))
            self.lag = 3
            return 0

        @property
        def error_code(self):
            if getattr(self, "lag", None) is None:
                return self._err
            self.lag -= 1
            return self._err if self.lag > 0 else 0

        @error_code.setter
        def error_code(self, value):
            self._err = value

    api = LaggingAPI(error_code=21)
    xarm(api, clear_error=True)  # без очікування тут була б ArmError
    assert api.error_code == 0
