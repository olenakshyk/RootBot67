"""Калібрування дошка -> робот за точками над кутами дошки (jog_phone.py / jog_robot.py).

    python scripts/calibrate_board_to_robot.py --tool-length 175 \\
        --point TL="final corner" --point TR="corner_logo_final" --point BL="next corner near robot"

Кути дошки (система дошки, docs/calibration.md): TL (0, 0) - лівий верхній, TR - з лого ROOT,
BL, BR - на боці доріжки рахунку. Розмір - board.size_mm. Потрібно 2+ кути, з 3+ є перевірка.
--tool-length: від фланця до кінчиків закритих пальців, мм (TCP offset у контролері 0).

Друкує масштаб (реальний розмір дошки / board.size_mm), залишки по кутах, висоту дошки й галявини
в координатах робота; записує board.board_to_robot_file. Логіка: src/rootbot/robot/transforms.py.
"""

import argparse
from pathlib import Path

import yaml

from rootbot.common.types import BoardPoint
from rootbot.config import ROOT, load_config
from rootbot.robot import transforms


def corners(size_mm: list[float]) -> dict[str, BoardPoint]:
    w, h = size_mm
    return {
        "TL": BoardPoint(0, 0),
        "TR": BoardPoint(w, 0),
        "BL": BoardPoint(0, h),
        "BR": BoardPoint(w, h),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, help="config file instead of config/default.yaml")
    ap.add_argument("--tool-length", type=float, required=True, help="flange -> fingertips, mm")
    ap.add_argument(
        "--point",
        action="append",
        required=True,
        metavar='CORNER="saved name"',
        help="board corner (TL, TR, BL, BR) = name of a saved point; 2 or more",
    )
    ap.add_argument("--dry-run", action="store_true", help="print only, do not write the file")
    a = ap.parse_args()

    cfg = load_config(a.config)
    saved = yaml.safe_load((ROOT / cfg["robot"]["jog_points_file"]).read_text(encoding="utf-8"))
    board_corners = corners(cfg["board"]["size_mm"])
    names, board, tips = {}, [], []
    for item in a.point:
        corner, _, name = item.partition("=")
        corner, name = corner.strip().upper(), name.strip().strip('"')
        if corner not in board_corners or name not in saved:
            raise SystemExit(f"bad --point {item!r}: corner TL/TR/BL/BR, saved: {list(saved)}")
        names[corner] = name
        board.append(board_corners[corner])
        tips.append(transforms.fingertip(saved[name]["tcp_pose"], a.tool_length))

    tf, residuals = transforms.fit(board, tips, a.tool_length)
    w, h = cfg["board"]["size_mm"]
    print(f"scale {tf.scale:.4f}: board is about {w * tf.scale:.0f} x {h * tf.scale:.0f} mm")
    print(f"rotation {tf.angle_rad * 57.2958:.2f} deg, board surface z {tf.board_z_mm:.1f} mm")
    for (corner, name), tip, res in zip(names.items(), tips, residuals, strict=True):
        print(f"  {corner} '{name}': tip z {tip[2]:.1f}, residual {res:.1f} mm")
    floor = cfg["robot"].get("floor_z_mm")
    if floor is not None:
        print(f"floor (flange, tool down) {floor} -> fingertips {floor - a.tool_length:.1f} mm")
    print("clearings (robot x, y, mm):")
    board_map = yaml.safe_load((ROOT / cfg["board"]["map_file"]).read_text(encoding="utf-8"))
    for c in board_map["clearings"]:
        x, y = tf.to_robot(BoardPoint(*c["center_mm"]))
        print(f"  {c['id']:>2}: {x:7.1f} {y:7.1f}  ({(x * x + y * y) ** 0.5:.0f} mm from base)")
    if not a.dry_run:
        out = ROOT / cfg["board"]["board_to_robot_file"]
        transforms.save(tf, out, names)
        print(f"written {out}")


if __name__ == "__main__":
    main()
