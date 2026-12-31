"""scripts/move_warrior.py: перенесення туди й назад, успіх - лише за новим оглядом."""

import argparse
import importlib.util

from rootbot.app.collisions.board_map import create_board_map
from rootbot.app.move_planner import create_move_planner
from rootbot.common.types import ClearingId, PieceKind, Pose
from rootbot.config import ROOT, load_config
from rootbot.game.board import create_board
from rootbot.game.state import BOT
from rootbot.robot.manipulator import PickError
from rootbot.vision.observation import BoardObservation, PiecePosition

_spec = importlib.util.spec_from_file_location("move_warrior", ROOT / "scripts" / "move_warrior.py")
assert _spec is not None and _spec.loader is not None
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)
C5, C9 = ClearingId(5), ClearingId(9)


class FakeLab:
    """Orchestrator і маніпулятор разом: переносить точку; miss - номери невдалих захватів."""

    def __init__(self, miss=(), pose=True):
        cfg = load_config()
        cfg["robot"]["gripper"] = "mock"
        board = create_board(cfg)
        self.board_map = create_board_map(cfg)
        self.planner = create_move_planner(cfg, board, self.board_map)
        self.manipulator = self
        self.pieces = {C5: [board[C5].center], C9: []}
        self.miss, self.pose, self.moves = set(miss), pose, []

    def observe_board(self):
        observation = BoardObservation(
            positions={
                c: {BOT: [PiecePosition(PieceKind.WARRIOR, p) for p in points]}
                for c, points in self.pieces.items()
            },
            board_pose=Pose.identity() if self.pose else None,
        )
        self.board_map.update(observation)
        return observation

    def move(self, task, board_in_base):
        self.moves.append(task)
        if len(self.moves) in self.miss:
            raise PickError("nothing in the gripper")
        src = next(c for c, points in self.pieces.items() if task.source in points)
        self.pieces[src].remove(task.source)
        self.pieces[C9 if src == C5 else C5].append(task.target)


def run(lab, repeat, dry_run=False):
    a = argparse.Namespace(repeat=repeat, dry_run=dry_run, yes=True)
    script.move_back_and_forth(lab, C5, C9, a)


def test_there_and_back(capsys):
    lab = FakeLab()
    run(lab, 2)
    assert len(lab.pieces[C5]) == 1 and lab.pieces[C9] == []
    assert "2/2 done" in capsys.readouterr().out


def test_failed_grasp_is_counted_and_tried_again_from_the_same_clearing(capsys):
    lab = FakeLab(miss={1})
    run(lab, 2)
    assert lab.moves[0].source == lab.moves[1].source
    assert "FAILED" in capsys.readouterr().out and len(lab.pieces[C9]) == 1


def test_dry_run_and_unknown_board_pose_do_not_move_the_arm():
    for lab, dry_run in ((FakeLab(), True), (FakeLab(pose=False), False)):
        run(lab, 3, dry_run)
        assert lab.moves == []


def test_empty_clearing_stops():
    lab = FakeLab()
    lab.pieces[C5] = []
    run(lab, 1)
    assert lab.moves == []
