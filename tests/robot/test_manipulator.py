"""Manipulator: дошка камерою перед першим рухом, точки дошки й запас -> база робота, перевірка
зони до руху, облік запасу."""

import pytest
import yaml

from rootbot.common.errors import FatalError
from rootbot.common.types import BoardPoint, Faction
from rootbot.robot.arm import MockArm
from rootbot.robot.gripper import MockGripper
from rootbot.robot.manipulator import (
    SUPPLY,
    ManipulationError,
    Manipulator,
    PieceMoveTask,
    create_manipulator,
)
from rootbot.robot.transforms import BoardToRobot
from rootbot.robot.visual_pick import PickError
from rootbot.robot.workspace import Workspace

# дошка зсунута на (300, 100) мм від бази, без повороту; y дошки дзеркальний
BOARD = BoardToRobot(
    angle_rad=0.0, scale=1.0, translation_mm=(300.0, 100.0), board_z_mm=0.0, tool_length_mm=0.0
)


class FakePicker:
    look_z = 220.0
    yaw = 90.0

    def __init__(self, fail: bool = False) -> None:
        self.workspace = Workspace(x=(0, 800), y=(-500, 500), z=(100, 600))
        self.moves: list[tuple] = []
        self.looks: list = []
        self.fail = fail

    def locate_board(self, looks):
        self.looks.append(looks)
        return BOARD

    def move_piece(self, source, target, faction):
        if self.fail:
            raise PickError("nothing in the gripper")
        self.moves.append((source, target, faction))
        return "moved"


def manipulator(picker=None, slots=None) -> Manipulator:
    arm = MockArm(floor_z_mm=100.0)
    arm.move_pose([400, 0, 300, 180, 0, 90])
    return Manipulator(arm, MockGripper(), picker or FakePicker(), BOARD, slots)


def test_board_is_found_by_camera_once_before_the_first_move():
    picker = FakePicker()
    m = Manipulator(MockArm(), MockGripper(), picker, None, board_looks=[(350, -150), (350, 150)])
    m.move(PieceMoveTask(BoardPoint(10, 20), BoardPoint(50, 60)))
    m.move(PieceMoveTask(BoardPoint(50, 60), BoardPoint(10, 20)))
    assert picker.looks == [[(350, -150), (350, 150)]]
    assert m.board == BOARD and len(picker.moves) == 2


def test_no_board_poses_no_move():
    m = Manipulator(MockArm(), MockGripper(), FakePicker(), None)
    with pytest.raises(ManipulationError, match="board_looks_mm"):
        m.move(PieceMoveTask(BoardPoint(10, 20), BoardPoint(50, 60)))
    assert m.picker.moves == []


def test_board_points_go_to_robot_coordinates():
    m = manipulator()
    m.move(PieceMoveTask(BoardPoint(10, 20), BoardPoint(50, 60)))
    assert m.picker.moves == [((310.0, 80.0), (350.0, 40.0), Faction.MARQUISE_BOT)]


def test_supply_takes_the_last_filled_slot_and_returns_to_the_first_free():
    slots = [BoardPoint(0, 0), BoardPoint(0, 30), BoardPoint(0, 60)]
    m = manipulator(slots=slots)
    m.move(PieceMoveTask(SUPPLY, BoardPoint(100, 0)))  # з останнього слоту
    m.move(PieceMoveTask(SUPPLY, BoardPoint(100, 30)))
    m.move(PieceMoveTask(BoardPoint(100, 0), SUPPLY))  # у перший вільний = слот 1
    sources = [move[0] for move in m.picker.moves[:2]]
    assert sources == [(300.0, 40.0), (300.0, 70.0)]
    assert m.picker.moves[2][1] == (300.0, 70.0)
    assert m.supply_filled == [True, True, False]


def test_only_the_first_start_count_slots_are_filled():
    m = Manipulator(
        MockArm(), MockGripper(), FakePicker(), BOARD, [BoardPoint(0, y) for y in (0, 30, 60)], 2
    )
    assert m.supply_filled == [True, True, False]
    with pytest.raises(ValueError, match="does not fit"):
        Manipulator(MockArm(), MockGripper(), None, None, [BoardPoint(0, 0)], 2)


def test_failed_pick_does_not_change_the_supply():
    m = manipulator(FakePicker(fail=True), slots=[BoardPoint(0, 0)])
    with pytest.raises(PickError):
        m.move(PieceMoveTask(SUPPLY, BoardPoint(100, 0)))
    assert m.supply_filled == [True]


def test_empty_or_unmeasured_supply_is_refused_before_moving():
    with pytest.raises(ManipulationError, match="not measured"):
        manipulator().move(PieceMoveTask(SUPPLY, BoardPoint(100, 0)))
    m = manipulator(slots=[BoardPoint(0, 0)])
    m.move(PieceMoveTask(SUPPLY, BoardPoint(100, 0)))
    with pytest.raises(ManipulationError, match="empty"):
        m.move(PieceMoveTask(SUPPLY, BoardPoint(100, 30)))
    with pytest.raises(ManipulationError, match="full"):
        manipulator(slots=[BoardPoint(0, 0)]).move(PieceMoveTask(BoardPoint(100, 0), SUPPLY))
    assert len(m.picker.moves) == 1


def test_target_outside_the_workspace_is_refused_before_moving():
    m = manipulator()
    with pytest.raises(ManipulationError, match="target .* unreachable"):
        m.move(PieceMoveTask(BoardPoint(10, 20), BoardPoint(900, 0)))  # x робота 1200
    assert m.picker.moves == []


def test_log_mode_does_not_move():
    m = Manipulator(MockArm(), MockGripper())
    m.move(PieceMoveTask(BoardPoint(10, 20), SUPPLY))  # без запасу й калібрування — лише лог


def _cfg(tmp_path, mode, plane_file=True, looks=True):
    plane = tmp_path / "camera_plane.yaml"
    if plane_file:
        data = {"a": [0.1, 0, 0, 0.1], "c": [0, 0], "look_z_mm": 220.0, "yaw_deg": 90.0}
        plane.write_text(yaml.safe_dump({"camera_plane": data}))
    return {
        "robot": {
            "manipulator": mode,
            "camera_plane_file": str(plane),
            "board_looks_mm": [[350, -150], [350, 150]] if looks else [],
            "workspace_mm": {"x": [0, 800], "y": [-500, 500], "z": [100, 600]},
        },
        "supply": {"slots_mm": [[0, 0], [0, 30]], "start_count": 1},
    }


@pytest.fixture(autouse=True)
def no_board_reference(monkeypatch):
    """Еталона дошки в тестах немає: детектор дошки — заглушка."""
    monkeypatch.setattr("rootbot.vision.board_detector.create_board_detector", lambda cfg: object())


def test_create_log_mode_by_default():
    m = create_manipulator({"robot": {}}, MockArm(), MockGripper())
    assert m.picker is None


def test_create_camera_mode(tmp_path):
    cfg = _cfg(tmp_path, "camera")
    m = create_manipulator(
        cfg, MockArm(floor_z_mm=100.0), MockGripper(), camera=object(), model=object()
    )
    assert m.picker is not None and m.board is None  # дошку знайде камера перед першим рухом
    assert m.board_looks == [(350, -150), (350, 150)]
    assert m.supply_slots == [BoardPoint(0, 0), BoardPoint(0, 30)]
    assert m.supply_filled == [True, False]


@pytest.mark.parametrize(
    ("kwargs", "arm", "message"),
    [
        ({"looks": False}, MockArm(floor_z_mm=100.0), "board_looks_mm"),
        ({"plane_file": False}, MockArm(floor_z_mm=100.0), "camera plane"),
        ({}, MockArm(), "floor"),
    ],
)
def test_create_camera_mode_needs_calibration(tmp_path, kwargs, arm, message):
    cfg = _cfg(tmp_path, "camera", **kwargs)
    with pytest.raises(FatalError, match=message):
        create_manipulator(cfg, arm, MockGripper(), camera=object(), model=object())


def test_create_camera_mode_without_measured_supply(tmp_path):
    cfg = _cfg(tmp_path, "camera")
    cfg["supply"] = {"slots_mm": [], "start_count": 14}
    m = create_manipulator(
        cfg, MockArm(floor_z_mm=100.0), MockGripper(), camera=object(), model=object()
    )
    assert m.supply_slots == []


def test_unknown_mode(tmp_path):
    with pytest.raises(FatalError, match="unknown mode"):
        create_manipulator({"robot": {"manipulator": "vacuum"}}, MockArm(), MockGripper())
