"""Підбір масштабу борди ChArUco: множимо поступальну частину board_in_camera на s (те саме, що
змінити розмір клітинки) і дивимось, за якого s усі знімки одного розташування борди погоджуються.

Результат 30.12 (77 знімків: 18-49-52, fast, tilts50, tilts50b; конфіг тоді square_mm 41):
  клітинка 41.0: rms центру 8.7 мм, борда на z 29.5
  клітинка 45.9: rms 4.78 мм (мінімум), борда на z -0.6  <- стіл = основа руки
Лінійка: 6 клітинок = 275 мм -> 45.83 мм. Маркер 34.5 мм виявився правильним (0.75 від клітинки).
Головна причина розбіжності нахилених знімків (борда на 60-70 мм нижче) — саме масштаб: на знімках
згори він ховався в z камери, на нахилах вилазив.
"""

import sys
from pathlib import Path

import numpy as np

from rootbot.common.types import Pose
from rootbot.config import load_config
from rootbot.robot.hand_eye import HandEyeSample, load_samples, solve_camera_in_arm

FOLDERS = sys.argv[1:] or [
    "data/hand_eye/2026-12-30_18-49-52",
    "data/hand_eye/2026-12-30_fast",
    "data/hand_eye/2026-12-30_tilts50",
    "data/hand_eye/2026-12-30_tilts50b",
]
cfg = load_config()
cfg["calibration"]["charuco"]["square_mm"] = 41.0  # як було до переміру
from rootbot.vision.charuco import create_charuco_pose_estimator  # noqa: E402

est = create_charuco_pose_estimator(cfg)
S0 = [s for f in FOLDERS for s in load_samples(Path(f), est.estimate)]


def scaled(p: Pose, s: float) -> Pose:
    m = p.matrix.copy()
    m[:3, 3] *= s
    return Pose(m)


print(len(S0), "shots")
for s in np.arange(0.9, 1.31, 0.02):
    S = [HandEyeSample(x.arm_in_base, scaled(x.board_in_camera, s)) for x in S0]
    X = solve_camera_in_arm(S, 3)
    half = 3 * 41 * s
    pts = np.array([(x.arm_in_base @ X @ x.board_in_camera).apply(half, half, 0) for x in S])
    d = np.linalg.norm(pts - pts.mean(0), axis=1)
    print(
        f"square {41 * s:5.1f}: rms {np.sqrt(np.mean(d**2)):5.2f} max {d.max():5.1f} "
        f"X {np.round(X.translation, 1)} board z {pts.mean(0)[2]:6.1f}"
    )
