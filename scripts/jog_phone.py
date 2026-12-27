"""Пульт руки на телефоні: сервер на ноутбуці, сторінка з кнопками на телефоні.

    python scripts/jog_phone.py          # справжня рука й гріппер з config
    python scripts/jog_phone.py --mock   # без заліза: MockArm і MockGripper

Телефон має бути в тій самій Wi-Fi, що й ноутбук. Скрипт друкує посилання з кодом доступу:
відкрити його на телефоні. Ctrl+C у терміналі: рука зупиняється, сервер закривається.
Логіка й стан пульта: robot/jog.py, HTTP: app/jog_api.py. Сторінку можна відкрити й у браузері
ноутбука.
"""

import argparse
import logging
import socket
from pathlib import Path

import uvicorn

from rootbot.app.jog_api import create_app
from rootbot.config import ROOT, load_config
from rootbot.robot.arm import MockArm, create_arm
from rootbot.robot.gripper import MockGripper, create_gripper
from rootbot.robot.jog import JogSession


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, help="config file instead of config/default.yaml")
    ap.add_argument("--mock", action="store_true", help="no hardware: MockArm and MockGripper")
    ap.add_argument("--port", type=int, help="default: robot.jog.port")
    ap.add_argument("--code", help="6-digit access code to reuse (the link stays the same)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(a.config)
    r = cfg["robot"]
    jog = r["jog"]
    port = a.port or jog["port"]
    if a.mock:  # підлога з config, щоб і на моку її перевіряти
        arm = MockArm(lift_mm=r["lift_mm"], floor_z_mm=r["floor_z_mm"])
    else:
        arm = create_arm(cfg, clear_error=True)  # людина дивиться
    gripper = MockGripper() if a.mock else create_gripper(cfg)
    session = JogSession(
        arm,
        gripper,
        speed_mm_s=r["debug_speed_mm_s"],
        points_file=ROOT / jog["points_file"],
        steps=[(mm, deg) for mm, deg in jog["steps"]],
        safe_mm=r["heights_mm"]["safe"],
    )
    app, token = create_app(session, jog["max_wrong_codes"], token=a.code)
    try:
        with gripper:
            print(
                f"\n  On the phone (same Wi-Fi): http://{lan_ip()}:{port}/?k={token}\n",
                flush=True,
            )
            uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
    finally:
        arm.stop()  # рука могла рухатися, коли сервер закрили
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
