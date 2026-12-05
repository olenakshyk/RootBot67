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

from rootbot.common.types import Faction
from rootbot.config import ROOT, load_config
from rootbot.robot import transforms
from rootbot.robot.arm import MockArm, create_arm
from rootbot.robot.gripper import MockGripper, create_gripper, guard_low_closing
from rootbot.robot.jog import JogSession
from rootbot.robot.jog_web import create_app
from rootbot.robot.visual_pick import PickSettings, VisualPicker, fmt, load_plane, save_plane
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
    app, token = create_app(session, token=a.code, actions=pick_actions(cfg, arm, gripper))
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


def pick_actions(cfg: dict, arm, gripper) -> dict:
    """Дії захвату за камерою для кнопок Run; камера й модель стартують при першій дії."""
    from datetime import datetime

    import yaml

    from rootbot.vision.board_detector import create_board_detector
    from rootbot.vision.camera import create_camera
    from rootbot.vision.piece_detector_model import create_piece_detector_model

    plane_file = ROOT / cfg["robot"]["camera_plane_file"]
    board_file = ROOT / cfg["board"]["board_to_robot_file"]
    clearings = {
        c["id"]: c["center_mm"]
        for c in yaml.safe_load((ROOT / cfg["board"]["map_file"]).read_text())["clearings"]
    }
    holder: dict = {}

    def picker() -> VisualPicker:
        if "p" not in holder:
            board = transforms.load(board_file) if board_file.exists() else None
            holder["p"] = VisualPicker(
                arm,
                gripper,
                create_camera(cfg),
                create_piece_detector_model(cfg),
                create_board_detector(cfg),
                create_workspace(cfg),
                PickSettings.from_cfg(cfg),
                plane=load_plane(plane_file),
                board=board,
                debug_dir=ROOT / "data" / "pick_debug" / datetime.now().strftime("%Y%m%d_%H%M%S"),
            )
        return holder["p"]

    def calibrate_camera(p: dict) -> str:
        plane = picker().calibrate()
        save_plane(plane, plane_file)
        return f"camera calibrated, max error {plane.residual_mm:.1f} mm"

    def look(p: dict) -> str:
        pk = picker()
        xy = tuple(p["xy"]) if "xy" in p else tuple(arm.tcp_pose()[:2])
        seen = pk.see(xy)
        parts = [
            f"{s.box.faction.value if s.box.faction else ''} {s.box.kind.value} {fmt(s.xy)}"
            for s in seen
        ]
        return f"{len(seen)} seen: " + "; ".join(parts)

    def locate_board(p: dict) -> str:
        tf = picker().locate_board([tuple(xy) for xy in p["looks"]])
        transforms.save(tf, board_file, {"camera": f"{len(p['looks'])} looks"})
        return f"board located: scale {tf.scale:.3f}, max error {tf.max_residual_mm:.1f} mm"

    def move_warrior(p: dict) -> str:
        pk = picker()
        src = p["from"]
        dst = p["to"]
        src_xy = pk.clearing_xy(clearings[src]) if isinstance(src, int) else tuple(src)
        dst_xy = pk.clearing_xy(clearings[dst]) if isinstance(dst, int) else tuple(dst)
        return pk.move_piece(src_xy, dst_xy, Faction.MARQUISE_BOT)

    def grab_nearest(p: dict) -> str:
        """Найближчий кіт біля центру кадру: взяти й поставити на shift_mm убік (або назад)."""
        pk = picker()
        x, y = arm.tcp_pose()[:2]
        ox, oy = pk.center_offset()
        at = pk.locate((x + ox, y + oy), Faction.MARQUISE_BOT, max_dist_mm=p.get("radius_mm", 200))
        held = pk.pick(at)
        dx, dy = p.get("shift_mm", [0, 0])
        target = (at[0] + dx, at[1] + dy)
        pk.place(target)
        return f"grabbed a cat at {fmt(at)} (gripper {held:.2f}), put it at {fmt(target)}"

    return {
        "grab_nearest": grab_nearest,
        "calibrate_camera": calibrate_camera,
        "look": look,
        "locate_board": locate_board,
        "move_warrior": move_warrior,
    }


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
