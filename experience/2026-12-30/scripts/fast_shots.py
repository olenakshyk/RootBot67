"""Швидкі знімки hand-eye майже згори: базова поза зі знімка 25 ручної серії (камера вниз),
кисть J7 у 7 положеннях, у кожному J5/J6 ±6° (і J4 ±4°). Один процес: камера й рука відкриті раз.

Результат 30.12: 22 знімки з 35 (data/hand_eye/2026-12-30_fast); промахи — борда виходила з кадру
(J7 = -29 усі 5). Разом із 18-49-52: x, y камери ±0.5 мм, z ±5 мм (з самих поворотів кисті z не визначити).
"""

import logging
import time
from pathlib import Path

import numpy as np
from xarm.wrapper import XArmAPI

from rootbot.common.types import Pose
from rootbot.config import load_config
from rootbot.robot.hand_eye import save_shot
from rootbot.vision.camera import create_camera
from rootbot.vision.charuco import create_charuco_pose_estimator

logging.disable(logging.CRITICAL)
cfg = load_config()
est = create_charuco_pose_estimator(cfg)
cam = create_camera(cfg)
a = XArmAPI("192.168.1.201")
F = Path("data/hand_eye/2026-12-30_fast")
F.mkdir(parents=True, exist_ok=True)
base = np.array([-44.5, 10.6, 53.4, 119.1, -13.4, 108.5, 121.0])


def go(j):
    c = a.set_servo_angle(angle=list(j), speed=15, mvacc=100, wait=True, timeout=60)
    if c != 0 or a.error_code:
        raise SystemExit(f"move code {c} error {a.error_code}")


n = 0
try:
    a.clean_error()
    a.motion_enable(True)
    a.set_mode(0)
    a.set_state(0)
    time.sleep(0.5)
    for j7 in (121, 151, 91, 61, 31, 1, -29):
        for d5, d6, d4 in ((0, 0, 0), (6, 6, 0), (-6, -6, 0), (6, -6, 4), (-6, 6, -4)):
            j = base.copy()
            j[6] = j7
            j[4] += d5
            j[5] += d6
            j[3] += d4
            go(j)
            time.sleep(0.6)
            img = cam.capture()
            if est.estimate(img) is None:
                print("miss", j7, d5, d6, d4)
                continue
            n += 1
            _, pos = a.get_position(is_radian=False)
            real = a.get_servo_angle(is_radian=False, is_real=True)[1][:7]
            save_shot(F, f"f{n:02d}", img, Pose.from_xyz_rpy(*pos), [float(v) for v in real])
            print("shot", n, j7, d5, d6, d4)
finally:
    cam.close()
    print("done", n, "err", a.get_err_warn_code())
    a.disconnect()
