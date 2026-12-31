"""Scanner: вибір оглядових поз за запитом детектора, рух до пози відносно дошки, кадр з позою
фланця, кадри в debug."""

import numpy as np
import pytest
import yaml

from rootbot.common.errors import FatalError
from rootbot.common.types import BoardPoint, BoardRect, ClearingId, Pose
from rootbot.robot.arm import UnreachableError
from rootbot.robot.scan import Scanner, create_scanner
from rootbot.robot.scan_poses import ScanPose, ScanPoseLibrary
from rootbot.vision.board_mask import BoardMask
from rootbot.vision.observation import RecheckReason, RecheckRequest

TCP_IN_ARM = Pose.from_xyz_rpy(0, 0, 172, 0, 0, 0)  # схват на 172 мм від фланця


class FakeArm:
    """Пам'ятає, куди їздив фланець (система основи); x >= unreachable_x — IK без розв'язку."""

    def __init__(self, unreachable_x=float("inf")):
        self.moves = []  # пози фланця, у які рука приїхала
        self.speeds = []
        self.unreachable_x = unreachable_x
        self.flange = Pose.from_xyz_rpy(0, 0, 500, 180, 0, 0)  # де стоїть до першого руху

    def tcp_in_arm(self):
        return TCP_IN_ARM

    def move_pose(self, pose, speed_mm_s=None):
        flange = pose @ TCP_IN_ARM.inverse()
        if flange.translation[0] >= self.unreachable_x:
            raise UnreachableError("no IK")
        self.flange = flange
        self.moves.append(flange)
        self.speeds.append(speed_mm_s)

    def flange_pose(self):
        return self.flange


class FakeCamera:
    def __init__(self, arm=None):
        self.arm = arm
        self.shots = []  # поза фланця на момент кожного кадру

    def capture(self):
        self.shots.append(self.arm.flange if self.arm else None)
        return np.full((20, 30, 3), 128, dtype=np.uint8)


def pose(name, n, x0, x1, clearings):
    """Поза з фланцем на x = 100·n мм над дошкою, що бачить смугу дошки x0..x1 мм на всю висоту."""
    sees = [BoardPoint(x0, 0), BoardPoint(x1, 0), BoardPoint(x1, 100), BoardPoint(x0, 100)]
    arm_in_board = Pose.from_xyz_rpy(100 * n, 50, -600, 180, 0, 0)
    return ScanPose(name, arm_in_board, sees, frozenset(ClearingId(c) for c in clearings))


# дошка 100 x 100 мм: start бачить ліву частину, right — праву, edge — лише край
POSES = [
    pose("start", 0, 0, 60, {1, 2}),
    pose("right", 1, 40, 90, {2, 3}),
    pose("edge", 2, 80, 100, set()),
]


def strip(x0, x1):
    """Смуга дошки x0..x1 мм на всю висоту (маска непокритого)."""
    mask = BoardMask.whole((100, 100), 1).empty()
    mask.grid[:, x0:x1] = True
    return mask


def scanner(poses=POSES, arm=None, board_in_base=None, **kwargs):
    arm = arm or FakeArm()
    library = ScanPoseLibrary(poses, board_in_base)
    return Scanner(arm, FakeCamera(arm), library, **kwargs), arm


def names(arm, board_in_base=None):
    """Назви поз, у які їздила рука (за позою фланця відносно дошки)."""
    to_board = (board_in_base or Pose.identity()).inverse()
    return [POSES[round((to_board @ m).translation[0] / 100)].name for m in arm.moves]


def test_board_scan_is_one_frame_from_the_start_pose_with_the_flange_pose():
    s, arm = scanner()
    [frame] = s.scan()
    assert names(arm) == ["start"]
    assert s.camera.shots == [arm.moves[0]]  # кадр після руху, а не до
    assert frame.arm_in_base is arm.moves[0]  # поза фланця, а не TCP


def test_supply_is_one_frame_from_the_pose_that_sees_most_of_the_area():
    left = pose("left", 1, -80, 20, {1})
    s, arm = scanner([POSES[0], left, POSES[2]])
    area = BoardRect(-60, 0, 0, 100)  # поза дошкою
    assert len(s.scan(RecheckRequest([], [RecheckReason.SUPPLY], area=area))) == 1
    assert names(arm) == ["right"]  # names() бере назву з POSES: на місці right тут left


def test_not_visible_greedily_covers_the_uncovered_part():
    s, arm = scanner()
    frames = s.scan(RecheckRequest([ClearingId(3)], [RecheckReason.NOT_VISIBLE], strip(60, 100)))
    assert names(arm) == ["right", "edge"]  # right додає 30 мм, далі edge — решту 10 мм
    assert len(frames) == 2


def test_not_visible_stops_when_poses_add_nothing():
    s, arm = scanner()
    s.scan(RecheckRequest([ClearingId(3)], [RecheckReason.NOT_VISIBLE], strip(85, 100)))
    assert names(arm) == ["edge"]  # right додав би 5 мм, але edge уже покрив усе


def test_not_visible_skips_poses_used_in_this_scan():
    s, arm = scanner()
    s.scan()
    s.scan(RecheckRequest([], [RecheckReason.NOT_VISIBLE], strip(0, 100)))
    assert names(arm) == ["start", "right", "edge"]


def test_disagree_prefers_a_pose_not_used_in_this_scan():
    s, arm = scanner()
    s.scan()
    s.scan(RecheckRequest([ClearingId(2)], [RecheckReason.DISAGREE]))
    assert names(arm)[1:] == ["right"]


def test_clearings_need_several_poses_when_one_does_not_see_all():
    s, arm = scanner()
    frames = s.scan(RecheckRequest([ClearingId(1), ClearingId(3)], [RecheckReason.LOW_CONFIDENCE]))
    assert names(arm) == ["start", "right"]
    assert len(frames) == 2


def test_used_pose_is_not_taken_again_the_same_view_does_not_help():
    s, arm = scanner()
    s.scan()
    assert s.scan(RecheckRequest([ClearingId(1)], [RecheckReason.LOW_CONFIDENCE])) == []
    assert names(arm) == ["start"]


def test_other_reasons_start_a_new_scan():
    s, arm = scanner()
    s.scan()
    s.scan(RecheckRequest([ClearingId(2)], [RecheckReason.DISAGREE]))
    s.scan(
        RecheckRequest([ClearingId(2)], [RecheckReason.AFTER_BATTLES])
    )  # новий огляд: start знову новий
    s.scan(RecheckRequest([ClearingId(2)], [RecheckReason.DISAGREE]))
    assert names(arm) == ["start", "right", "start", "right"]


def test_no_pose_sees_the_clearing_no_move_no_frames():
    s, arm = scanner()
    assert s.scan(RecheckRequest([ClearingId(7)], [RecheckReason.DISAGREE])) == []
    assert arm.moves == []


def test_unreachable_pose_is_skipped_and_not_tried_again():
    s, arm = scanner(arm=FakeArm(unreachable_x=50))  # right і edge недосяжні
    frames = s.scan(RecheckRequest([ClearingId(3)], [RecheckReason.NOT_VISIBLE], strip(60, 100)))
    assert frames == [] and arm.moves == []
    assert s.scan(RecheckRequest([ClearingId(3)], [RecheckReason.DISAGREE])) == []


def test_without_pose_library_one_frame_from_where_the_arm_stands():
    s, arm = scanner(poses=[])
    [frame] = s.scan()
    assert frame.arm_in_base is arm.flange
    assert len(s.scan(RecheckRequest([ClearingId(5)], [RecheckReason.DISAGREE]))) == 1
    assert arm.moves == []


def test_poses_follow_the_moved_board():
    recorded = Pose.from_xyz_rpy(300, -50, 0, 180, 0, 0)  # де була дошка, коли писали бібліотеку
    moved = Pose.from_xyz_rpy(340, -20, 2, 180, 0, 15)  # дошку зсунули й повернули на 15°
    s, arm = scanner(board_in_base=recorded)
    s.scan()
    s.set_board_pose(moved)
    s.scan(RecheckRequest([ClearingId(3)], [RecheckReason.AFTER_BATTLES]))
    assert names(arm, recorded)[:1] == ["start"]
    assert names(arm, moved)[1:] == ["right"]
    right_in_board = moved.inverse() @ arm.moves[1]
    assert right_in_board.matrix == pytest.approx(POSES[1].arm_in_board.matrix)


def test_unknown_board_pose_keeps_the_last_one():
    moved = Pose.from_xyz_rpy(340, -20, 2, 180, 0, 15)
    s, _ = scanner(board_in_base=Pose.identity())
    s.set_board_pose(moved)
    s.set_board_pose(None)
    assert s.board_in_base is moved


def test_library_without_board_pose_does_not_follow_the_board():
    s, arm = scanner(board_in_base=None)
    s.set_board_pose(Pose.from_xyz_rpy(340, -20, 2, 180, 0, 15))
    s.scan()
    assert names(arm) == ["start"]  # пози лишились у системі основи


def test_speed_is_passed_to_the_arm():
    s, arm = scanner()
    s.shoot(POSES[1], speed_mm_s=20)
    assert arm.speeds == [20]


def test_frames_are_saved_in_debug(tmp_path):
    s, _ = scanner(frames_dir=tmp_path)
    s.scan()
    s.scan(RecheckRequest([ClearingId(1), ClearingId(3)], [RecheckReason.AFTER_BATTLES]))
    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == [
        "scan_001.yaml",
        "scan_001_frame_0.jpg",
        "scan_002.yaml",
        "scan_002_frame_0.jpg",
        "scan_002_frame_1.jpg",
    ]
    meta = yaml.safe_load((tmp_path / "scan_002.yaml").read_text())
    assert (meta["reasons"], meta["clearings"], meta["frames"]) == (["after battles"], [1, 3], 2)
    assert meta["poses"] == ["start", "right"]
    assert meta["arm_in_base"][1] == pytest.approx([100, 50, -600, 180, 0, 0], abs=1e-6)


def test_nothing_is_saved_without_frames_dir(tmp_path):
    scanner()[0].scan()
    assert list(tmp_path.iterdir()) == []


CAMERA = {"settle_s": 0.0}


def test_create_scanner_reads_the_pose_library(tmp_path):
    path = tmp_path / "scan_poses.yaml"
    library = {
        "board_in_base": [300, -220, 0, 180, 0, 0],
        "poses": [
            {
                "name": "start",
                "arm_in_board": [140, 215, -683.2, 0.2, 2.1, 89.7],
                "inliers": 947,
                "clearings": [3, 4],
                "sees": [[-157.8, 14.2], [715.7, 11.7], [753.0, 447.9], [-193.9, 450.6]],
            }
        ],
    }
    path.write_text(yaml.safe_dump(library))
    cfg = {"camera": {"scan_poses_file": str(path), **CAMERA}}
    s = create_scanner(cfg, FakeArm(), FakeCamera())
    [start] = s.poses
    assert start.name == "start"
    assert start.arm_in_board.translation[2] == pytest.approx(-683.2)
    assert start.clearings == {3, 4}
    assert start.sees[2] == BoardPoint(753.0, 447.9)
    assert s.follows_board
    assert s.board_in_base.translation == pytest.approx([300, -220, 0])


def test_create_scanner_without_library_file(tmp_path):
    cfg = {"camera": {"scan_poses_file": str(tmp_path / "missing.yaml"), **CAMERA}}
    assert create_scanner(cfg, FakeArm(), FakeCamera()).poses == []


def test_broken_pose_library_is_fatal(tmp_path):
    path = tmp_path / "scan_poses.yaml"
    path.write_text(
        yaml.safe_dump(
            {"poses": [{"name": "a", "arm_in_board": [0] * 5, "sees": [], "clearings": []}]}
        )
    )
    with pytest.raises(FatalError, match="arm_in_board"):
        create_scanner({"camera": {"scan_poses_file": str(path), **CAMERA}}, FakeArm(), None)
