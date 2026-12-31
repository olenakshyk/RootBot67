"""Фінальне кріплення камери (30.12): x, y і кути — зі знімків майже згори (18-49-52 + fast),
z — з усіх 101 знімка одного розташування борди (з нахилами), бо з поворотів лише кисті z не визначити.

Результат (square_mm 45.83, intrinsics з calibrate_camera.py):
  X = [-39.26, -94.85, -6.51] мм, rpy [-5.46, -0.17, 0.41]
  знімки згори: rms центру борди 1.5 мм, max 2.9; борда на z ≈ -1 мм; усі 101: rms 5.0 мм.
  URDF пінцера (arm_color_camera у link7): [-36.5, -95.0, -2.0] мм, нахил 4.6° — збіг до 3-5 мм / 1°.
Пишеться в config/calibration/camera_mount.yaml.
"""

from pathlib import Path

import numpy as np

from rootbot.common.types import Pose
from rootbot.config import ROOT, load_config
from rootbot.robot.hand_eye import load_samples, save_camera_mount, solve_camera_in_arm
from rootbot.vision.charuco import create_charuco_pose_estimator

cfg = load_config()
est = create_charuco_pose_estimator(cfg)
near_vertical = ["data/hand_eye/2026-12-30_18-49-52", "data/hand_eye/2026-12-30_fast"]
tilted = ["data/hand_eye/2026-12-30_tilts50", "data/hand_eye/2026-12-30_tilts50b"]
nv = [s for f in near_vertical for s in load_samples(Path(f), est.estimate)]
all_shots = nv + [s for f in tilted for s in load_samples(Path(f), est.estimate)]
half = 3 * cfg["calibration"]["charuco"]["square_mm"]


def stats(X, S):
    P = np.array([(s.arm_in_base @ X @ s.board_in_camera).apply(half, half, 0) for s in S])
    d = np.linalg.norm(P - P.mean(0), axis=1)
    return np.sqrt(np.mean(d**2)), d.max(), P.mean(0)


x_all = solve_camera_in_arm(all_shots, 3)
x_nv = solve_camera_in_arm(nv, 3)
m = x_nv.matrix.copy()
m[2, 3] = x_all.translation[2]
X = Pose(m)
for name, x in (("all", x_all), ("near-vertical, z from all", X)):
    r, mx, c = stats(x, nv)
    print(f"{name}: X {np.round(x.to_xyz_rpy(), 2)} near-vertical rms {r:.1f} max {mx:.1f} board {np.round(c, 1)}")
if input("write camera_mount.yaml? [y/N] ").strip().lower() == "y":
    save_camera_mount(ROOT / cfg["camera"]["mount_file"], X, "near-vertical x/y/rot, z from all 101")
