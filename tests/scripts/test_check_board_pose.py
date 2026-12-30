"""scripts/check_board_pose.py: довжина інструмента з точки дотику."""

import importlib.util

import pytest

from rootbot.common.types import Pose
from rootbot.config import ROOT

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
