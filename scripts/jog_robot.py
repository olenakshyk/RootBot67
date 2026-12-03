"""Ручне керування рукою з клавіатури: кроки по X/Y/Z, поворот, гріппер, збереження точок.

    python scripts/jog_robot.py         # справжня рука й гріппер з config (robot.ip, gripper)
    python scripts/jog_robot.py --mock  # без заліза: MockArm і MockGripper

Клавіша діє одразу, без Enter (h - список клавіш). Натиснуті під час руху клавіші відкидаються,
тож затиснута клавіша не накопичує рухів. Ctrl+C: рука (і гріппер) зупиняються на місці.
Точки (p) пишуться в robot.jog_points_file. Логіка: src/rootbot/robot/jog.py.
"""

import argparse
import logging
import sys
import termios
import tty
from contextlib import contextmanager
from pathlib import Path

from rootbot.config import ROOT, load_config
from rootbot.robot.arm import MockArm, create_arm
from rootbot.robot.gripper import MockGripper, create_gripper
from rootbot.robot.jog import HELP, JogSession
from rootbot.robot.workspace import create_workspace


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, help="config file instead of config/default.yaml")
    ap.add_argument("--mock", action="store_true", help="no hardware: MockArm and MockGripper")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(a.config)
    r = cfg["robot"]
    arm = MockArm() if a.mock else create_arm(cfg)
    gripper = MockGripper() if a.mock else create_gripper(cfg)
    session = JogSession(
        arm,
        gripper,
        create_workspace(cfg),
        speed_mm_s=r["debug_speed_mm_s"],
        points_file=ROOT / r["jog_points_file"],
    )
    try:
        with gripper:
            print(HELP)
            print(session.status())
            run(session)
    except KeyboardInterrupt:
        arm.stop()
        print("\nCtrl+C: arm stopped")
    finally:
        if hasattr(arm, "close"):
            arm.close()


def run(session: JogSession) -> None:
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)  # клавіша без Enter; Ctrl+C лишається сигналом
        while True:
            key = sys.stdin.read(1).lower()
            if key == "x":
                return
            if key in ("g", "v", "p"):
                with normal_terminal(fd, saved):
                    out = ask(session, key)
            else:
                out = session.handle(key)
            if out:
                print(out)
            termios.tcflush(fd, termios.TCIFLUSH)  # відкинути клавіші, натиснуті під час руху
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def ask(session: JogSession, key: str) -> str | None:
    """Клавіші, що питають щось: значення гріппера, підтвердження, назва точки."""
    if key == "g":
        text = input("gripper 0.0 (closed) .. 1.0 (open): ").strip()
        try:
            return session.gripper_to(float(text))
        except ValueError:
            return f"not a number: {text!r}"
    if key == "v":
        target = session.tool_down_target()
        print(f"tool straight down: {[round(v, 1) for v in target]}")
        print("the wrist turns in place: check nothing is under or next to it")
        if input("move? y = yes: ").strip().lower() != "y":
            return "cancelled"
        return session.move_to(target)
    name = input("point name (e.g. corner_1, clearing_3): ").strip()
    return session.save_point(name) if name else "cancelled"


@contextmanager
def normal_terminal(fd: int, saved: list):
    """Звичайний ввід з Enter на час input(), потім знову по одній клавіші."""
    termios.tcsetattr(fd, termios.TCSADRAIN, saved)
    try:
        yield
    finally:
        tty.setcbreak(fd)


if __name__ == "__main__":
    main()
