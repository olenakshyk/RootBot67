"""Бібліотека оглядових поз: завантаження й перевірка."""

import pytest
import yaml

from rootbot.robot.scan_poses import joint_step, load_scan_poses


def test_joint_step_is_the_largest_turn():
    assert joint_step([0, 10, 0], [5, -20, 1]) == 30


def library(tmp_path, poses):
    path = tmp_path / "scan_poses.yaml"
    path.write_text(yaml.safe_dump({"poses": poses}))
    return path


def test_library_pose_needs_seven_joints(tmp_path):
    path = library(tmp_path, [{"name": "a", "joints": [0] * 6, "sees": [], "clearings": []}])
    with pytest.raises(ValueError, match="'a': expected 7 joint angles, got 6"):
        load_scan_poses(path)


def test_library_pose_without_keys_is_value_error(tmp_path):
    path = library(tmp_path, [{"name": "a", "joints": [0] * 7}, {"joints": [0] * 7}])
    with pytest.raises(
        ValueError, match="'a': no sees, clearings; pose 1: no name, sees, clearings"
    ):
        load_scan_poses(path)


def test_library_pose_names_are_unique(tmp_path):
    pose = {"name": "a", "joints": [0] * 7, "sees": [], "clearings": []}
    with pytest.raises(ValueError, match="'a' is repeated"):
        load_scan_poses(library(tmp_path, [pose, pose]))
