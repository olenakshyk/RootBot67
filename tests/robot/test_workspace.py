"""Робоча зона: точка в зоні, точка поза зоною, рух назад у зону з пози поза нею."""

import pytest

from rootbot.robot.workspace import Workspace, create_workspace

WS = Workspace(x=(100, 700), y=(-450, 450), z=(-20, 400))


def test_from_config():
    cfg = {"robot": {"workspace_mm": {"x": [100, 700], "y": [-450, 450], "z": [-20, 400]}}}
    assert create_workspace(cfg) == WS


def test_contains():
    assert WS.contains([300, 0, 100])
    assert not WS.contains([300, 0, 401])


def test_move_inside_is_allowed():
    assert WS.refusal([300, 0, 100], [305, 0, 100]) is None


@pytest.mark.parametrize("target", [[300, 0, 401], [99, 0, 100], [300, -451, 100]])
def test_move_out_is_refused(target):
    assert "outside the workspace" in WS.refusal([300, 0, 100], target)


def test_outside_the_arm_may_come_back_or_move_sideways():
    high = [540, -124, 622]
    assert WS.refusal(high, [540, -124, 600]) is None  # down, toward the zone
    assert WS.refusal(high, [545, -124, 622]) is None  # sideways, z not further
    assert "z 627" in WS.refusal(high, [540, -124, 627])  # further up


def test_floor_raises_the_bottom_of_the_zone():
    cfg = {
        "robot": {
            "workspace_mm": {"x": [100, 700], "y": [-450, 450], "z": [-20, 400]},
            "floor_z_mm": 31.5,
        }
    }
    ws = create_workspace(cfg)
    assert ws.z == (31.5, 400)
    assert "z 31 mm is outside" in ws.refusal([300, 0, 35], [300, 0, 31])
