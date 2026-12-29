"""Manipulator: точки дошки -> основа за позою дошки з огляду, висоти й підлога, захват,
перевірки до руху, create_manipulator."""

from dataclasses import replace

import pytest

from rootbot.common.errors import FatalError
from rootbot.common.types import BoardPoint, BoardRect, PieceKind, Pose
from rootbot.config import load_config
from rootbot.robot.arm import ArmError, BelowFloorError, MockArm
from rootbot.robot.gripper import MockGripper
from rootbot.robot.manipulator import (
    ArmManipulator,
    GraspSettings,
    ManipulationError,
    MockManipulator,
    PickError,
    PieceMoveTask,
    create_manipulator,
)

# дошка на столі: кут (0, 0) в (400, -200, 10) мм основи, Z дошки - у стіл (як у test_transforms)
BOARD_IN_BASE = Pose.from_xyz_rpy(400, -200, 10, 180, 0, 0)
SETTINGS = GraspSettings(
    safe_mm=80,
    approach_mm=20,
    grasp_mm={PieceKind.WARRIOR: 8},
    release_mm={PieceKind.WARRIOR: 2},
    tool_length_mm=100,
    workspace_mm={"x": [100, 700], "y": [-450, 450], "z": [-20, 750]},
    open_position=1.0,
    close_position={PieceKind.WARRIOR: 0.15},
    empty_below=0.03,
    descend_speed_mm_s=20,
)
TASK = PieceMoveTask(BoardPoint(10, 20), BoardPoint(50, 60))
WITH_BUILDING = replace(  # будівля: захват на 15, відпускає на 5, гріппер до 0.2
    SETTINGS,
    grasp_mm={**SETTINGS.grasp_mm, PieceKind.BUILDING: 15},
    release_mm={**SETTINGS.release_mm, PieceKind.BUILDING: 5},
    close_position={**SETTINGS.close_position, PieceKind.BUILDING: 0.2},
)


class RecordingArm(MockArm):
    def __init__(self, floor_z_mm=None) -> None:
        super().__init__(floor_z_mm=floor_z_mm)
        self.moves: list[tuple[list[float], float | None]] = []
        self._pose = Pose.from_xyz_rpy(400, 0, 300, 180, 0, 90)

    def move_pose(self, pose, speed_mm_s=None) -> None:
        super().move_pose(pose, speed_mm_s)
        self.moves.append(([round(v, 6) for v in pose.to_xyz_rpy()], speed_mm_s))


class HoldingGripper(MockGripper):
    """Закривається на фігурці: пальці стають на held, а не на задану позицію."""

    def __init__(self, held=0.3) -> None:
        super().__init__()
        self.held = held
        self.calls: list[float] = []

    def set_position(self, position: float) -> float:
        self.calls.append(position)
        return super().set_position(max(position, self.held) if position < 1 else position)


def manipulator(arm=None, gripper=None, settings=SETTINGS) -> ArmManipulator:
    return ArmManipulator(arm or RecordingArm(), gripper or HoldingGripper(), settings)


def test_points_go_through_the_board_pose_with_heights_above_the_board():
    m = manipulator()
    m.move(TASK, BOARD_IN_BASE)
    tcp = [pose[:3] for pose, _ in m.arm.moves]
    # джерело (10, 20) -> (410, -220); TCP = дошка 10 + висота кінчиків + tool_length 100
    assert tcp[:3] == [[410, -220, 190], [410, -220, 130], [410, -220, 118]]
    assert tcp[3] == [410, -220, 190]  # угору з фігуркою
    assert tcp[4:7] == [[450, -260, 190], [450, -260, 130], [450, -260, 112]]  # release 2
    assert tcp[-1] == [450, -260, 190]
    # інструмент униз, yaw той самий
    assert all(pose[3:] == [180, 0, 90] for pose, _ in m.arm.moves)


def test_lower_surface_lowers_approach_grasp_and_release_but_not_safe():
    m = manipulator()
    m.move(replace(TASK, source_surface_mm=-3, target_surface_mm=-5), BOARD_IN_BASE)
    tcp = [pose[:3] for pose, _ in m.arm.moves]
    assert tcp[:3] == [[410, -220, 190], [410, -220, 127], [410, -220, 115]]
    assert tcp[3] == [410, -220, 190]
    assert tcp[4:7] == [[450, -260, 190], [450, -260, 125], [450, -260, 107]]
    assert tcp[-1] == [450, -260, 190]


def test_grasp_and_release_heights_are_those_of_the_piece_kind():
    m = manipulator(settings=WITH_BUILDING)
    m.move(replace(TASK, kind=PieceKind.BUILDING), BOARD_IN_BASE)
    tcp = [pose[:3] for pose, _ in m.arm.moves]
    assert tcp[2] == [410, -220, 125] and tcp[6] == [450, -260, 115]
    assert m.gripper.calls == [1.0, 0.2, 1.0]


def test_arm_below_safe_height_goes_straight_up_first():
    arm = RecordingArm()
    arm._pose = Pose.from_xyz_rpy(300, 50, 150, 180, 0, 90)
    m = manipulator(arm=arm)
    m.move(TASK, BOARD_IN_BASE)
    assert [pose[:3] for pose, _ in arm.moves[:2]] == [[300, 50, 190], [410, -220, 190]]


def test_descend_and_lift_are_slow_travel_at_arm_speed():
    m = manipulator()
    m.move(TASK, BOARD_IN_BASE)
    speeds = [speed for _, speed in m.arm.moves]
    assert speeds[:4] == [None, None, 20, 20]


def test_gripper_opens_closes_to_the_piece_value_and_opens_to_release():
    m = manipulator()
    m.move(TASK, BOARD_IN_BASE)
    assert m.gripper.calls == [1.0, 0.15, 1.0]


def test_task_below_the_floor_is_refused_by_the_arm_rule_before_any_motion():
    m = manipulator(arm=RecordingArm(floor_z_mm=125))  # захват на 118 — нижче підлоги
    with pytest.raises(BelowFloorError, match="below the floor"):
        m.move(TASK, BOARD_IN_BASE)
    assert m.arm.moves == [] and m.gripper.calls == []


def test_floor_is_checked_above_the_surface_under_the_piece():
    m = manipulator(arm=RecordingArm(floor_z_mm=110))  # release 112 на дошці, 109 на столі
    with pytest.raises(BelowFloorError, match="below the floor"):
        m.move(replace(TASK, target_surface_mm=-3), BOARD_IN_BASE)
    assert m.arm.moves == [] and m.gripper.calls == []


def test_empty_gripper_is_a_pick_error_after_going_up():
    m = manipulator(gripper=HoldingGripper(held=0.0))
    with pytest.raises(PickError, match="nothing in the gripper"):
        m.move(TASK, BOARD_IN_BASE)
    assert m.arm.moves[-1][0][2] == 190  # не лишається біля дошки


@pytest.mark.parametrize(
    ("task", "board_in_base", "match"),
    [
        (TASK, None, "board pose unknown"),
        (PieceMoveTask(TASK.source, TASK.target, PieceKind.BUILDING), BOARD_IN_BASE, "building"),
    ],
)
def test_refused_before_any_motion(task, board_in_base, match):
    m = manipulator()
    with pytest.raises(ManipulationError, match=match):
        m.move(task, board_in_base)
    assert m.arm.moves == [] and m.gripper.calls == []


@pytest.mark.parametrize("missing", ["grasp", "release"])
def test_kind_without_heights_is_refused_before_any_motion(missing):
    field = f"{missing}_mm"
    m = manipulator(settings=replace(WITH_BUILDING, **{field: getattr(SETTINGS, field)}))
    with pytest.raises(ManipulationError, match=f"robot.heights_mm.{missing} has no building"):
        m.move(replace(TASK, kind=PieceKind.BUILDING), BOARD_IN_BASE)
    assert m.arm.moves == [] and m.gripper.calls == []


class IkArm(RecordingArm):
    """Пам'ятає пози, для яких питали кути; на висоті z — розв'язку немає (error None) або
    помилка error."""

    def __init__(self, z=None, error=None) -> None:
        super().__init__()
        self.z, self.error = z, error
        self.asked: list[list[float]] = []

    def inverse_kinematics(self, pose):
        xyz_rpy = pose.to_xyz_rpy()
        self.asked.append([round(v, 6) for v in xyz_rpy])
        if round(xyz_rpy[2]) == self.z:
            if self.error:
                raise self.error
            return None
        return self.joints()


NEAR = BoardRect(-150, 50, 0, 200)  # найдальший кут (0, 200) -> (400, -400) основи


def test_reach_is_checked_at_the_farthest_corner_on_both_heights_without_moving():
    m = manipulator(arm=IkArm())
    assert m.can_reach(NEAR, 0, BOARD_IN_BASE)
    # дошка 10 + safe 80 або release 2 + tool_length 100
    assert m.arm.asked == [[400, -400, 190, 180, 0, 90], [400, -400, 112, 180, 0, 90]]
    assert m.arm.moves == []


def test_reach_low_height_is_above_the_surface():
    m = manipulator(arm=IkArm())
    assert m.can_reach(NEAR, -3, BOARD_IN_BASE)
    assert m.arm.asked == [[400, -400, 190, 180, 0, 90], [400, -400, 109, 180, 0, 90]]


def test_outside_the_workspace_is_unreachable():
    m = manipulator(arm=IkArm())
    assert not m.can_reach(BoardRect(-150, 50, 0, 260), 0, BOARD_IN_BASE)  # y -460
    assert m.arm.asked == []


@pytest.mark.parametrize("z", [190, 112])
def test_no_ik_solution_is_unreachable_but_an_arm_error_stays_an_error(z):
    assert not manipulator(arm=IkArm(z)).can_reach(NEAR, 0, BOARD_IN_BASE)
    with pytest.raises(ArmError, match="timeout"):
        manipulator(arm=IkArm(z, ArmError("timeout"))).can_reach(NEAR, 0, BOARD_IN_BASE)


def test_reach_needs_the_board_pose():
    with pytest.raises(ManipulationError, match="board pose unknown"):
        manipulator().can_reach(NEAR, 0, None)


def test_mock_manipulator_only_logs(caplog):
    assert MockManipulator().can_reach(NEAR, 0, None)
    with caplog.at_level("INFO"):
        MockManipulator().move(TASK, None)
    assert caplog.text.count("MockManipulator") == 1


def test_real_arm_without_floor_does_not_start():
    cfg = load_config()
    cfg["robot"]["mock"] = False
    with pytest.raises(FatalError, match="floor_z_mm"):
        create_manipulator(cfg, MockArm(floor_z_mm=None), MockGripper())
    m = create_manipulator(cfg, MockArm(floor_z_mm=50.0), MockGripper())
    assert isinstance(m, ArmManipulator) and m.s.close_position == {PieceKind.WARRIOR: 0.15}


def test_mock_config_gives_mock_manipulator_without_floor():
    cfg = load_config()
    cfg["robot"]["mock"] = True
    assert isinstance(create_manipulator(cfg, MockArm(), MockGripper()), MockManipulator)
