"""Бібліотека оглядових поз: завантаження й перевірка."""

import pytest
import yaml

from rootbot.common.types import BoardPoint, Pose
from rootbot.robot.scan_poses import load_scan_poses, pose_from_list, pose_to_list

POSE = [440.0, -4.8, 683.2, 179.8, -2.1, -89.7]


def library(tmp_path, poses, **top):
    path = tmp_path / "scan_poses.yaml"
    path.write_text(yaml.safe_dump({**top, "poses": poses}))
    return path


def entry(name="a", arm_in_board=POSE):
    return {"name": name, "arm_in_board": arm_in_board, "sees": [[0, 0]], "clearings": [3]}


def test_pose_list_round_trip():
    assert pose_to_list(pose_from_list(POSE)) == pytest.approx(POSE)


def test_library_in_the_board_frame(tmp_path):
    board = [300.0, -220.0, 0.0, 180.0, 0.0, 0.0]
    lib = load_scan_poses(library(tmp_path, [entry()], board_in_base=board))
    [a] = lib.poses
    assert pose_to_list(a.arm_in_board) == pytest.approx(POSE)
    assert a.sees == [BoardPoint(0, 0)] and a.clearings == {3}
    assert isinstance(lib.board_in_base, Pose)
    assert pose_to_list(lib.board_in_base) == pytest.approx(board)


def test_library_without_board_pose(tmp_path):
    assert load_scan_poses(library(tmp_path, [entry()])).board_in_base is None


def test_library_pose_needs_six_numbers(tmp_path):
    path = library(tmp_path, [entry(arm_in_board=[0] * 7)])
    with pytest.raises(ValueError, match="'a': arm_in_board: expected x, y, z, roll, pitch, yaw"):
        load_scan_poses(path)


def test_bad_board_pose_is_value_error(tmp_path):
    with pytest.raises(ValueError, match="board_in_base: expected"):
        load_scan_poses(library(tmp_path, [entry()], board_in_base=[0, 0]))


def test_library_pose_without_keys_is_value_error(tmp_path):
    path = library(tmp_path, [{"name": "a", "arm_in_board": POSE}, {"arm_in_board": POSE}])
    with pytest.raises(
        ValueError, match="'a': no sees, clearings; pose 1: no name, sees, clearings"
    ):
        load_scan_poses(path)


def test_library_pose_names_are_unique(tmp_path):
    with pytest.raises(ValueError, match="'a' is repeated"):
        load_scan_poses(library(tmp_path, [entry(), entry()]))
