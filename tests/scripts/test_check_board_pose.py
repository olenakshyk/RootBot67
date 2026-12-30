"""scripts/check_board_pose.py: довжина інструмента з точки дотику."""

import importlib.util
from types import SimpleNamespace

import pytest

from rootbot.common.types import ClearingId, Pose
from rootbot.config import ROOT, load_config
from rootbot.game.board import create_board

_spec = importlib.util.spec_from_file_location(
    "check_board_pose", ROOT / "scripts" / "check_board_pose.py"
)
assert _spec is not None and _spec.loader is not None
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


@pytest.mark.parametrize("roll", [180, 179])  # 179: дошка трохи нахилена
def test_tool_length_is_the_height_of_the_tcp_over_the_board_plane(roll):
    board_in_base = Pose.from_xyz_rpy(660, 280, 95, roll, 0, -90)
    x, y, z = board_in_base.apply(300, 200, 0)
    assert check.tool_length([x, y, z + 186, 180, 0, 0], board_in_base) == pytest.approx(186)


def test_tool_length_from_several_touches_prints_the_mean_and_the_spread(capsys):
    board_in_base = Pose.from_xyz_rpy(660, 280, 95, 180, 0, -90)
    points = {}
    for name, x_mm, y_mm, length in (("board_1", 20, 20, 185), ("board_2", 550, 420, 188)):
        x, y, z = board_in_base.apply(x_mm, y_mm, 0)
        points[name] = [x, y, z + length, 180, 0, 0]
    check.print_tool_length(points, board_in_base)
    out = capsys.readouterr().out
    assert "spread 3.0 mm" in out and "tool_length_mm: 186.5" in out


def test_unknown_touch_point_stops_before_the_arm(tmp_path):
    path = tmp_path / "points.yaml"
    path.write_text("board_1: {tcp_pose: [1, 2, 3, 180, 0, 0]}\n")
    cfg = {"robot": {"jog": {"points_file": str(path)}}}
    assert check.load_touch_points(["board_1"], cfg) == {"board_1": [1, 2, 3, 180, 0, 0]}
    with pytest.raises(SystemExit, match="board_2"):
        check.load_touch_points(["board_1", "board_2"], cfg)


@pytest.mark.parametrize("floor_z_mm, reached", [(96, True), (98, False)])
def test_reach_is_checked_down_to_the_release_height(floor_z_mm, reached):
    """Дошка на z 95: захват на 103, відпускання на 97 мм."""
    board_in_base = Pose.from_xyz_rpy(660, 280, 95, 180, 0, -90)
    heights = SimpleNamespace(safe_mm=80, grasp_mm=8, release_mm=2)
    manipulator = SimpleNamespace(
        s=heights,
        pose_at=lambda point, height, board: [*board.apply(point.x, point.y, -height), 180, 0, 0],
    )
    arm = SimpleNamespace(floor_z_mm=floor_z_mm, ik=SimpleNamespace(solve=lambda pose: [0] * 7))
    board = create_board(load_config())
    assert check.reaches(arm, manipulator, board, ClearingId(5), board_in_base) == reached
