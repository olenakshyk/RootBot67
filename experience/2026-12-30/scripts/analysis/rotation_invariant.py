"""Інваріант без hand-eye: між будь-якими двома знімками рука й камера повертаються на однаковий кут
(і на однаковий зсув уздовж осі гвинта), хай яке кріплення камери X.

    python rotation_invariant.py data/hand_eye/<folder> [--self-intrinsics]

Результати 30.12 (до виправлення розміру клітинки, 18-20-20, 13 знімків, 78 пар):
  заводські intrinsics: кути rms 1.14°, max 3.13°, камера в середньому на 2% більше;
  самокалібровані (k1 0.118, k2 -0.242): rms 0.74°, max 1.65°;
  гвинтовий зсув rms 15 мм (це вже масштаб борди — див. scale_fit.py).
Для поворотів лише навколо J7 з інструментом донизу збіг 0.06° (camera_lag.py).
"""

import itertools
import sys
from pathlib import Path

import cv2
import numpy as np

from rootbot.config import load_config
from rootbot.robot.hand_eye import load_samples
from rootbot.vision.charuco import create_charuco_board, create_charuco_pose_estimator

folder = Path(sys.argv[1])
cfg = load_config()
est = create_charuco_pose_estimator(cfg)
if "--self-intrinsics" in sys.argv:
    board = create_charuco_board(cfg)
    det = cv2.aruco.CharucoDetector(board)
    obj, img = [], []
    for p in sorted(folder.glob("*.png")):
        cc, ci, _, _ = det.detectBoard(cv2.imread(str(p)))
        o, i = board.matchImagePoints(cc, ci)
        obj.append(o)
        img.append(i)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
    _, K, dist, _, _ = cv2.calibrateCamera(obj, img, (1920, 1080), est.camera_matrix.copy(), np.zeros(5), flags=flags)
    est.camera_matrix, est.dist_coeffs = K, dist
S = load_samples(folder, est.estimate)


def screw(T):
    r = cv2.Rodrigues(T.rotation)[0].ravel()
    ang = np.linalg.norm(r)
    return np.degrees(ang), float(r / ang @ T.translation)


rows = []
for i, j in itertools.combinations(range(len(S)), 2):
    A = S[i].arm_in_base.inverse() @ S[j].arm_in_base  # фланець i -> фланець j
    B = S[i].board_in_camera @ S[j].board_in_camera.inverse()  # камера i -> камера j
    (aa, ad), (ba, bd) = screw(A), screw(B)
    rows.append((i + 1, j + 1, aa, ba, aa - ba, ad - bd))
r = np.array(rows)
print(f"{len(S)} shots, {len(r)} pairs")
print(f"angle diff arm-camera: mean {r[:, 4].mean():.3f} rms {np.sqrt((r[:, 4] ** 2).mean()):.3f} max {np.abs(r[:, 4]).max():.3f} deg")
print(f"screw translation diff: rms {np.sqrt((r[:, 5] ** 2).mean()):.2f} max {np.abs(r[:, 5]).max():.2f} mm")
for k in range(1, len(S) + 1):
    m = (r[:, 0] == k) | (r[:, 1] == k)
    print(f"  shot {k:02d}: angle rms {np.sqrt((r[m, 4] ** 2).mean()):.3f} deg")
