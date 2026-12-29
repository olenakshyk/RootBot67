"""
python -m rootbot.app.main

- docs/architecture.md -> app -> main.

Що робить:
1. читає конфігурацію (config/default.yaml + config/local.yaml);
2. створює компоненти: камера, рука, гріппер (одразу під'єднаний), Manipulator, Scanner, мапа,
   PieceDetectorModel (раз: ваги й прогрів), Detector, OperatorServer і його HTTP API (фоновий
   потік), BoardMap (порожня карта дошки), MovePlanner;
3. передає їх Orchestrator і запускає його; після кінця гри чекає «Play again» із застосунку
   й починає нову партію (нові Orchestrator, BoardMap і MovePlanner, решта компонентів ті самі);
4. помилки створення: TemporaryError -> повтор (startup.retries),
   FatalError -> зупинка з повідомленням;
5. завершення (docs/hardware-and-safety.md -> Безпечне завершення): кінець гри - рука
   вгору й у home; Ctrl+C чи помилка - рука зупиняється на місці (stop) і нікуди не їде,
   далі її відводить людина (freedrive / Studio). Гріппер від'єднується при будь-якому
   завершенні, а відкривається лише після home наприкінці гри (інакше фігурка впаде там,
   де рука стала). Далі рука й камера закриваються,
   HTTP API зупиняється.

Аргумент: --config <config>
Коди виходу: 0 — нормально, 1 — фатальна помилка, 130 — Ctrl+C.

Компоненти створюються тут і передаються в Orchestrator готовими, щоб Orchestrator
не залежав від того, справжня це рука чи мок, і щоб у тестах можна було підставити свої.
"""

import argparse
import logging
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TypeVar

from rootbot.app.collisions.board_map import create_board_map
from rootbot.app.move_planner import create_move_planner
from rootbot.app.operator_api import start_operator_api
from rootbot.app.operator_ui import OperatorServer, create_operator_server
from rootbot.app.orchestrator import Orchestrator, wait_for_new_game
from rootbot.common.errors import FatalError, TemporaryError
from rootbot.config import ROOT, load_config
from rootbot.game.board import create_board
from rootbot.robot.arm import create_arm
from rootbot.robot.gripper import Gripper, create_gripper
from rootbot.robot.manipulator import create_manipulator
from rootbot.robot.scan import create_scanner
from rootbot.vision.camera import create_camera
from rootbot.vision.detector import create_detector
from rootbot.vision.piece_detector_model import create_piece_detector_model

log = logging.getLogger("rootbot")
T = TypeVar("T")
GRIPPER_OPEN = 1.0


def setup_logging(cfg: dict) -> Path:
    """Лог у консоль і у файл logs/<date-time>.log"""

    log_dir = ROOT / cfg["logging"]["dir"]
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{datetime.now():%Y-%m-%d_%H-%M-%S}.log"
    logging.basicConfig(
        level=cfg["logging"]["level"].upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_file, encoding="utf-8")],
        force=True,
    )
    return log_file


def create_with_retry(name: str, create: Callable[[], T], cfg: dict) -> T:
    """Створити компонент: TemporaryError -> повтор startup.retries разів, FatalError -> одразу."""

    retries = cfg["startup"]["retries"]
    for attempt in range(retries + 1):
        try:
            component = create()
            log.info(f"{name}: 🟢")
            return component
        except TemporaryError as e:
            if attempt == retries:
                raise FatalError(f"{name}: 🔴\n{e}") from e
            log.warning(f"{name}: 🟡 ({attempt + 1}/{retries})\n{e}")
            time.sleep(cfg["startup"]["retry_delay_s"])
    raise AssertionError("unreachable")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RootBot: Mechanical Marquise bot on xArm 7")
    ap.add_argument("--config", type=Path, help="config file instead of config/default.yaml")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    log_file = setup_logging(cfg)
    log.info(f"start, log: {log_file}")

    arm = camera = gripper = server = api = None
    finished = False  # гра дійшла до кінця: лише тоді рука їде в home
    try:
        camera = create_with_retry("camera", lambda: create_camera(cfg), cfg)
        arm = create_with_retry("arm", lambda: create_arm(cfg), cfg)
        gripper = create_with_retry("gripper", lambda: create_connected_gripper(cfg), cfg)
        manipulator = create_with_retry(
            "Manipulator", lambda: create_manipulator(cfg, arm, gripper), cfg
        )
        # debug: кадри сканера — у теку поруч із логом (logs/<час>/), щоб розбирати помилки
        debug = cfg["logging"]["level"].lower() == "debug"
        frames_dir = log_file.with_suffix("") if debug else None
        scanner = create_with_retry(
            "Scanner", lambda: create_scanner(cfg, arm, camera, frames_dir), cfg
        )
        board = create_with_retry("board", lambda: create_board(cfg), cfg)
        model = create_with_retry(
            "PieceDetectorModel", lambda: create_piece_detector_model(cfg), cfg
        )
        detector = create_with_retry("Detector", lambda: create_detector(cfg, board, model), cfg)
        server = create_with_retry("OperatorServer", lambda: create_operator_server(cfg), cfg)
        api = create_with_retry("operator API", lambda: start_operator_api(server, cfg), cfg)
        orchestrator_cfg = cfg["orchestrator"]
        while True:
            board_map = create_with_retry("BoardMap", lambda: create_board_map(cfg), cfg)
            planner = create_with_retry(
                "MovePlanner", lambda m=board_map: create_move_planner(cfg, board, m), cfg
            )
            Orchestrator(
                arm=arm,
                scanner=scanner,
                detector=detector,
                board=board,
                board_map=board_map,
                planner=planner,
                manipulator=manipulator,
                server=server,
                cfg=cfg,
            ).run()
            wait_s = orchestrator_cfg["new_game_wait_s"]
            if not wait_for_new_game(server, orchestrator_cfg["tick_period_s"], wait_s):
                finished = True
                return 0
    except FatalError as e:
        log.error(f"===ERROR===\n{e}")
        return 1
    except KeyboardInterrupt:
        log.info("===KeyboardInterrupt(Ctrl+C)===")
        return 130
    finally:
        # Ctrl+C чи помилка: рука стає на місці, гріппер не чіпаємо (інакше фігурка впаде там,
        # де рука стала), лише від'єднуємо; відкриваємо його лише після home
        at_home = arm is not None and arm_or_report(arm.home if finished else arm.stop, server)
        if gripper is not None:
            release_or_report(gripper, server, open_first=finished and at_home)
        # руку — після гріппера: UFACTORY-гріппер керується через контролер руки
        if arm is not None:
            close_or_report("arm", arm.close, server)
        if camera is not None:
            close_or_report("camera", camera.close, server)
        if api is not None:
            api.stop()
        log.info("===END===")


def create_connected_gripper(cfg: dict) -> Gripper:
    """Гріппер за config (robot.gripper), уже під'єднаний."""
    gripper = create_gripper(cfg)
    gripper.connect()
    return gripper


def arm_or_report(action: Callable[[], None], server: OperatorServer | None) -> bool:
    """Остання дія руки (arm.home або arm.stop); збій руки лише в лозі й у статусі, код виходу
    не змінюється. True, якщо дія вдалась."""
    name = action.__name__
    try:
        action()
    except Exception as e:
        log.exception(f"arm {name} failed")
        if server is not None:
            server.set_status(error=f"arm {name} failed: {e}")
        return False
    return True


def close_or_report(what: str, close: Callable[[], None], server: OperatorServer | None) -> None:
    """Закрити руку чи камеру наприкінці; збій лише в лозі й у статусі, як у arm_or_report."""
    try:
        close()
    except Exception as e:
        log.exception(f"{what} close failed")
        if server is not None:
            server.set_status(error=f"{what} close failed: {e}")


def release_or_report(
    gripper: Gripper, server: OperatorServer | None, open_first: bool = True
) -> None:
    """Гріппер наприкінці від'єднується; відкривається перед цим лише при open_first (рука вже
    в home). Кожен збій лише в лозі й у статусі."""
    steps = (("gripper open", lambda: gripper.set_position(GRIPPER_OPEN)),) if open_first else ()
    steps += (("gripper disconnect", gripper.disconnect),)
    for what, step in steps:
        try:
            step()
        except Exception as e:
            log.exception(f"{what} failed")
            if server is not None:
                server.set_status(error=f"{what} failed: {e}")


if __name__ == "__main__":
    sys.exit(main())
