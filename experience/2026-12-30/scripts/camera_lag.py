"""Затримка камери: кисть (J7) +10° і назад, паралельно кадри і кут J7 з часом; лаг = зсув,
за якого поворот борди в кадрі найкраще збігається з поворотом J7.

Результат 30.12: 67 кадрів (8.1 fps), J7 10.00°, борда 9.99°, лаг 260 мс (rms 0.06°).
Тобто кадр не запізнюється більше за camera.settle_s 0.5 с, і камера жорстко сидить на кисті.
"""

import logging
import threading
import time

import cv2
import numpy as np
from xarm.wrapper import XArmAPI

from rootbot.config import load_config
from rootbot.vision.camera import create_camera
from rootbot.vision.charuco import create_charuco_pose_estimator

logging.disable(logging.CRITICAL)
STEP, SPEED = 10.0, 5  # deg, deg/s

cfg = load_config()
est = create_charuco_pose_estimator(cfg)
cam = create_camera(cfg)
a = XArmAPI("192.168.1.201")
frames, angles, stop = [], [], threading.Event()


def poll_j7():
    while not stop.is_set():
        code, ang = a.get_servo_angle(servo_id=7, is_radian=False)
        if code == 0:
            angles.append((time.monotonic(), float(ang)))
        time.sleep(0.01)


try:
    if a.error_code:
        raise SystemExit(f"controller error {a.error_code}")
    a.motion_enable(enable=True)
    a.set_mode(0)
    a.set_state(0)
    time.sleep(1.0)
    if est.estimate(cam.capture()) is None:
        raise SystemExit("board not in view: not moving")
    t = threading.Thread(target=poll_j7, daemon=True)
    t.start()
    t_end = None

    def motion():
        global t_end
        time.sleep(1.0)
        a.set_servo_angle(servo_id=7, angle=STEP, relative=True, speed=SPEED, mvacc=50, wait=True)
        time.sleep(1.0)
        a.set_servo_angle(servo_id=7, angle=-STEP, relative=True, speed=SPEED, mvacc=50, wait=True)
        t_end = time.monotonic()

    m = threading.Thread(target=motion)
    m.start()
    while m.is_alive() or (t_end and time.monotonic() < t_end + 2.0):
        img = cam.capture()
        frames.append((time.monotonic(), img))
    stop.set()
    t.join()
except BaseException:
    a.emergency_stop()
    raise
finally:
    cam.close()
    print("arm: state", a.state, "error", a.error_code, "J7", round(a.angles[6], 2))
    a.disconnect()

# поворот борди в кадрі відносно першого кадру (градуси) і кут J7 відносно початку
poses = [(ts, est.estimate(img)) for ts, img in frames]
poses = [(ts, p) for ts, p in poses if p is not None]
r0 = poses[0][1].rotation
cam_t = np.array([ts for ts, _ in poses])
cam_deg = np.array([np.degrees(np.linalg.norm(cv2.Rodrigues(r0.T @ p.rotation)[0])) for _, p in poses])
ang = np.array(angles)
j_t, j_deg = ang[:, 0], np.abs(ang[:, 1] - ang[0, 1])
print(f"frames {len(frames)}, with board {len(poses)}, fps {len(frames) / (cam_t[-1] - cam_t[0]):.1f}")
print(f"J7 samples {len(ang)}, J7 max {j_deg.max():.2f} deg, board max {cam_deg.max():.2f} deg")
best = None
for lag in np.arange(-0.5, 3.0, 0.01):
    err = np.sqrt(np.mean((cam_deg - np.interp(cam_t - lag, j_t, j_deg)) ** 2))
    if best is None or err < best[1]:
        best = (lag, err)
print(f"camera lag {best[0] * 1000:.0f} ms (rms {best[1]:.2f} deg)")
for lag in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0):
    err = np.sqrt(np.mean((cam_deg - np.interp(cam_t - lag, j_t, j_deg)) ** 2))
    print(f"  lag {lag:.2f} s: rms {err:.2f} deg")
