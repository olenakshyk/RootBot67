"""Пульт руки на телефоні: сервер на ноутбуці, сторінка з кнопками на телефоні.

    python scripts/jog_phone.py          # справжня рука й гріппер з config
    python scripts/jog_phone.py --mock   # без заліза: MockArm і MockGripper

Телефон має бути в тій самій Wi-Fi, що й ноутбук. Скрипт друкує посилання з кодом доступу:
відкрити його на телефоні. Ctrl+C у терміналі: рука зупиняється, сервер закривається.
Ті самі кроки, межі зони й збережені точки, що й у scripts/jog_robot.py (robot/jog.py).
"""

import argparse
import logging
import socket
from pathlib import Path

import uvicorn

from rootbot.config import ROOT, load_config
from rootbot.robot.arm import MockArm, create_arm
from rootbot.robot.gripper import MockGripper, create_gripper, guard_low_closing
from rootbot.robot.jog import JogSession
from rootbot.robot.jog_web import create_app
from rootbot.robot.workspace import create_workspace

PORT = 8001  # 8000 - API застосунку оператора


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, help="config file instead of config/default.yaml")
    ap.add_argument("--mock", action="store_true", help="no hardware: MockArm and MockGripper")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--code", help="6-digit access code to reuse (the link stays the same)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(a.config)
    r = cfg["robot"]
    arm = MockArm() if a.mock else create_arm(cfg, clear_error=True)  # людина дивиться
    gripper = guard_low_closing(MockGripper() if a.mock else create_gripper(cfg), arm, cfg)
    session = JogSession(
        arm,
        gripper,
        create_workspace(cfg),
        speed_mm_s=r["debug_speed_mm_s"],
        points_file=ROOT / r["jog_points_file"],
    )
    app, token = create_app(session, token=a.code)
    try:
        with gripper:
            print(
                f"\n  On the phone (same Wi-Fi): http://{lan_ip()}:{a.port}/?k={token}\n",
                flush=True,
            )
            uvicorn.run(app, host="0.0.0.0", port=a.port, log_level="warning")
    finally:
        arm.stop()  # рука могла рухатися, коли сервер закрили
        if hasattr(arm, "close"):
            arm.close()


def lan_ip() -> str:
    """IP ноутбука в мережі з виходом назовні (Wi-Fi); пакети не надсилаються."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


if __name__ == "__main__":
    main()
