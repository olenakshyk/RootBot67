"""Бібліотека поз огляду: нові пози ближче до основи + перерахунок sees/clearings для всіх поз
під поточні калібрування камери, позу дошки й мапу 600 x 545 (частину кадру під гріпером не беремо).

Проблема (30.12): після переносу 7 -> 11 огляд не бачив котика на 11 — у старих позах галявину 11
закриває гріпер (низ кадру), а збережені sees/clearings рахувались для старої дошки 570 x 440,
тож сканер думав, що «start» бачить 11 цілком, і інших поз не брав.
Перерахунок показав: start бачить цілими лише 3-8; нові near_x260_* бачать 6, 8, 9, 10, 11, 12.
Сесія закінчилась на попередньому перегляді: файл з --write НЕ записано, на руці не перевірено.
"""

import sys

import cv2
import numpy as np
import yaml
from xarm.wrapper import XArmAPI

from rootbot.common.types import Pose
from rootbot.config import ROOT, load_config
from rootbot.game.board import create_board

USABLE_PX = [(0, 0), (1919, 0), (1919, 620), (0, 620)]  # низ кадру закриває гріпер
BOARD_IN_BASE = Pose.from_xyz_rpy(794.5, 337.3, -2.9, -179.7, -1.7, -89.7)  # з огляду 30.12
ORIENT = (179.8, -2.1, -89.7)
Z = 683.2
NEW = [(x, y) for x in (260.0, 280.0, 300.0, 340.0) for y in (-120.0, -60.0, 0.0, 60.0, 120.0)]

cfg = load_config()
board = create_board(cfg)
cam = yaml.safe_load((ROOT / cfg["camera"]["intrinsics_file"]).read_text())
K, D = np.array(cam["camera_matrix"]), np.array(cam["dist_coeffs"])
m = yaml.safe_load((ROOT / cfg["camera"]["mount_file"]).read_text())["camera_in_arm"]
X = Pose.from_xyz_rpy(*m["xyz_mm"], *m["rpy_deg"])
path = ROOT / cfg["camera"]["scan_poses_file"]
lib = yaml.safe_load(path.read_text())


def sees_and_clearings(arm_in_base: Pose):
    cam_in_board = BOARD_IN_BASE.inverse() @ arm_in_base @ X
    R, t = cam_in_board.rotation, cam_in_board.translation
    px = np.array(USABLE_PX, np.float64).reshape(-1, 1, 2)
    rays = cv2.undistortPoints(px, K, D).reshape(-1, 2)
    pts = []
    for u, v in rays:
        d = R @ np.array([u, v, 1.0])
        if d[2] * -t[2] <= 0:
            return None, []
        s = -t[2] / d[2]
        p = t + s * d
        pts.append((float(p[0]), float(p[1])))
    poly = np.array(pts, np.float32)
    inside = []
    for cid, cl in board.clearings.items():
        c, r = cl.center, cl.radius_mm if hasattr(cl, "radius_mm") else cl.radius
        if cv2.pointPolygonTest(poly, (float(c.x), float(c.y)), True) >= r:
            inside.append(int(cid))
    return [[round(x, 1), round(y, 1)] for x, y in pts], sorted(inside)


api = XArmAPI(cfg["robot"]["ip"])
try:
    poses = lib["poses"]
    names = {p["name"] for p in poses}
    for x, y in NEW:
        name = f"near_x{int(x)}_y{int(y):+d}"
        if name in names:
            continue
        code, _ = api.get_inverse_kinematics(
            [x, y, Z, *ORIENT], input_is_radian=False, return_is_radian=False
        )
        if code != 0:
            print(name, "no IK, skipped")
            continue
        poses.append({"name": name, "arm_in_board": [x, y, Z, *ORIENT], "inliers": 0, "coverage": 0.0})
    for p in poses:
        sees, cl = sees_and_clearings(Pose.from_xyz_rpy(*p["arm_in_board"]))
        if sees is None:
            print(p["name"], "camera does not see the board plane")
            continue
        p["sees"], p["clearings"] = sees, cl
        print(f"{p['name']:18} clearings {cl}")
    start = [p for p in poses if p["name"] == "start"]
    near = [p for p in poses if p["name"].startswith("near_")]
    rest = [p for p in poses if p not in start and p not in near]
    lib["poses"] = start + near + rest
    lib["source"] = "scan_lib.py (30.12): sees/clearings recomputed, near-base poses added"
finally:
    api.disconnect()
if "--write" in sys.argv:
    path.write_text(yaml.safe_dump(lib, sort_keys=False))
    print("written", path)
