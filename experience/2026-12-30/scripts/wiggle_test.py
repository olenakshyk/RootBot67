"""Тест прогину: рука тримає позу, камера безперервно міряє борду; людина хитає гріппер.

0-4 с: не торкатися (шум вимірювання), 4-20 с: легенько хитати гріппер у різні боки,
20-26 с: відпустити (чи повертається камера на місце). Друкує нахил камери відносно першого кадру.

Результат 30.12: шум 0.07° / 0.2 мм; під легким зусиллям до 1.02° / 3.5 мм при суглобах <= 0.045°;
після відпускання ~0.1° (пружно, без люфту). Енкодери прогину не бачать.
"""

import logging
import time

import cv2
import numpy as np
from xarm.wrapper import XArmAPI

from rootbot.config import load_config
from rootbot.vision.camera import create_camera
from rootbot.vision.charuco import create_charuco_pose_estimator

logging.disable(logging.CRITICAL)
QUIET, WIGGLE, END = 4.0, 20.0, 26.0

cfg = load_config()
est = create_charuco_pose_estimator(cfg)
cam = create_camera(cfg)
a = XArmAPI("192.168.1.201")
rows = []
try:
    if a.error_code:
        raise SystemExit(f"controller error {a.error_code}: clear it first")
    a.motion_enable(enable=True)
    a.set_mode(0)
    a.set_state(0)
    time.sleep(1.0)
    _, j0 = a.get_servo_angle(is_radian=False, is_real=True)
    first = None
    if est.estimate(cam.capture()) is None:
        raise SystemExit("board not in view: put the arm where the camera sees the whole board")
    input("Board in view. Stand by the gripper, Enter = start (first 4 s: don't touch) ")
    t0 = time.monotonic()
    phase = None
    while (t := time.monotonic() - t0) < END:
        p = est.estimate(cam.capture())
        now = "DON'T TOUCH" if t < QUIET else ("WIGGLE the gripper gently" if t < WIGGLE else "LET GO")
        if now != phase:
            print(f"\n=== {now} ===")
            phase = now
        if p is None:
            print(f"{t:5.1f} s  board not found")
            continue
        _, j = a.get_servo_angle(is_radian=False, is_real=True)
        dj = float(np.abs(np.array(j[:7]) - np.array(j0[:7])).max())
        if first is None:
            first = p
        rel = first.inverse() @ p
        deg = float(np.degrees(np.linalg.norm(cv2.Rodrigues(rel.rotation)[0])))
        mm = float(np.linalg.norm(rel.translation))
        rows.append((t, deg, mm, dj))
        print(f"{t:5.1f} s  camera tilt {deg:5.2f} deg  shift {mm:5.1f} mm  joints moved {dj:.3f} deg")
finally:
    cam.close()
    a.disconnect()

r = np.array(rows)
for name, lo, hi in (("don't touch", 0, QUIET), ("wiggle", QUIET, WIGGLE), ("let go", WIGGLE + 2, END)):
    m = (r[:, 0] >= lo) & (r[:, 0] < hi)
    if m.any():
        print(
            f"{name:12}: tilt max {r[m, 1].max():.2f} deg, shift max {r[m, 2].max():.1f} mm, "
            f"joints max {r[m, 3].max():.3f} deg ({m.sum()} frames)"
        )
