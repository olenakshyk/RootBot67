"""Перший автоматичний pick & place (#23): огляд камерою -> воїн бота з однієї галявини -> рука
переносить його на вільне місце іншої. Без гри й застосунку, але тими самими частинами, що в грі:
Orchestrator.observe_board, MovePlanner, Manipulator.

    python scripts/move_warrior.py --from 5 --to 9 --dry-run     # лише огляд і план, без захвату
    python scripts/move_warrior.py --from 5 --to 9               # один раз, рух чекає Enter
    python scripts/move_warrior.py --from 5 --to 9 --repeat 20   # туди й назад, 20 переносів

Після кожного перенесення - новий огляд: перенесення вдале, якщо камера бачить на цільовій
галявині на одного воїна більше. Спершу мають пройти scripts/calibrate_hand_eye.py і
check_board_pose.py. Швидкість - robot.debug_speed_mm_s. У кінці рука їде в home; після помилки чи
Ctrl+C лишається, де стала, гріппер не відкривається. Рука біля аварійної кнопки.
"""

import argparse
import logging
from contextlib import closing
from pathlib import Path

from rootbot.app.collisions.board_map import create_board_map
from rootbot.app.move_planner import ClearingNeedsScan, create_move_planner
from rootbot.app.operator_ui import create_operator_server
from rootbot.app.orchestrator import Orchestrator
from rootbot.common.types import ClearingId
from rootbot.config import load_config
from rootbot.game.actions import Move
from rootbot.game.board import create_board
from rootbot.game.state import BOT
from rootbot.robot.arm import create_arm
from rootbot.robot.gripper import create_gripper
from rootbot.robot.manipulator import PickError, create_manipulator
from rootbot.robot.scan import create_scanner
from rootbot.vision.camera import create_camera
from rootbot.vision.detector import create_detector
from rootbot.vision.observation import BoardObservation
from rootbot.vision.piece_detector_model import create_piece_detector_model


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, help="config file instead of config/default.yaml")
    ap.add_argument("--from", dest="src", type=int, required=True, help="clearing to take from")
    ap.add_argument("--to", dest="dst", type=int, required=True, help="clearing to put on")
    ap.add_argument("--repeat", type=int, default=1, help="this many moves, there and back")
    ap.add_argument("--dry-run", action="store_true", help="scan and plan, move no piece")
    ap.add_argument("--yes", action="store_true", help="do not ask before every move")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(a.config)
    cfg["robot"]["speed_mm_s"] = cfg["robot"]["debug_speed_mm_s"]
    with (
        closing(create_camera(cfg)) as camera,
        closing(create_arm(cfg)) as arm,
        create_gripper(cfg) as gripper,
    ):
        board = create_board(cfg)
        board_map = create_board_map(cfg)
        orchestrator = Orchestrator(
            arm=arm,
            scanner=create_scanner(cfg, arm, camera),
            detector=create_detector(cfg, board, create_piece_detector_model(cfg)),
            board=board,
            board_map=board_map,
            planner=create_move_planner(cfg, board, board_map),
            manipulator=create_manipulator(cfg, arm, gripper),
            server=create_operator_server(cfg),
            cfg=cfg,
        )
        try:
            move_back_and_forth(orchestrator, ClearingId(a.src), ClearingId(a.dst), a)
            arm.home()
        except BaseException:
            arm.stop()  # Ctrl+C під час руху: контролер інакше доїде вже надіслану команду
            print("\nstopped: the arm stays where it is (move it by hand or in xArm Studio)")
            raise


def move_back_and_forth(
    orchestrator: Orchestrator, src: ClearingId, dst: ClearingId, a: argparse.Namespace
) -> None:
    """a.repeat перенесень src -> dst -> src ...; напрямок міняється лише після вдалого."""
    done = 0
    observation = orchestrator.observe_board()
    for n in range(1, a.repeat + 1):
        before = warriors(observation, dst)
        print(f"\n[{n}/{a.repeat}] warriors: {counts(observation, src, dst)}")
        if not move_one(orchestrator, observation, src, dst, a):
            return
        observation = orchestrator.observe_board()
        moved = warriors(observation, dst) == before + 1
        done += moved
        print(f"{'OK' if moved else 'FAILED'}: {counts(observation, src, dst)}; {done}/{n} done")
        if moved:
            src, dst = dst, src


def move_one(
    orchestrator: Orchestrator,
    observation: BoardObservation,
    src: ClearingId,
    dst: ClearingId,
    a: argparse.Namespace,
) -> bool:
    """Одне перенесення. False - далі не йти (dry-run, відмова людини, нема кого нести)."""
    planner = orchestrator.planner
    planner.process(observation)
    try:
        (task,) = planner.move(Move(src, dst, 1))
    except ClearingNeedsScan as e:
        print(f"cannot plan: {e}")
        return False
    print(f"plan: {task.source} -> {task.target}")
    if observation.board_pose is None:
        print("board pose unknown: scripts/check_board_pose.py")
        return False
    if a.dry_run or (not a.yes and input("Enter = move, q = quit: ").strip() == "q"):
        return False
    try:
        orchestrator.manipulator.move(task, observation.board_pose)
    except PickError as e:
        print(f"not taken: {e}")
    planner.drop_goals()  # новий огляд покаже, де фігурки насправді
    return True


def warriors(observation: BoardObservation, clearing: ClearingId) -> int:
    return len(observation.positions.get(clearing, {}).get(BOT, []))


def counts(observation: BoardObservation, *clearings: ClearingId) -> str:
    return ", ".join(f"clearing {c}: {warriors(observation, c)}" for c in clearings)


if __name__ == "__main__":
    main()
