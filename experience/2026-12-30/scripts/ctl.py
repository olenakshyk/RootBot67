"""Ручне керування для hand-eye: python ctl.py <команда> [аргументи].

status                 помилка, стан, кути, поза TCP, нахил від вертикалі
ready                  скинути помилку, мотори, режим позиції
joints j1 .. j7        рух у кути (debug-швидкість), лише якщо жоден суглоб не змінюється > 60°
rel j dj               суглоб j на dj градусів
shot NAME              кадр (+ прев'ю look.jpg поруч зі скриптом): якщо борда видна — зберегти
ik x y z r p w         кути для пози (без руху) і наскільки вони далеко від поточних

Так 30.12 знято v01-v06 (data/hand_eye/2026-12-30_19-10_ctl): кисть J5/J6 ±6-24°, основа J1 —
щоб повернути борду в кадр. Висновок: без картинки керувати наосліп важко, тому shot пише прев'ю.
"""

import logging
import sys
import time
from pathlib import Path

import numpy as np
from xarm.wrapper import XArmAPI

logging.disable(logging.CRITICAL)
IP = "192.168.1.201"
FOLDER = "data/hand_eye/2026-12-30_19-10_ctl"
SPEED, ACC, MAX_STEP = 10, 100, 60

a = XArmAPI(IP)


def joints():
    return a.get_servo_angle(is_radian=False, is_real=True)[1][:7]


def status():
    from rootbot.common.types import Pose

    _, pos = a.get_position(is_radian=False)
    tilt = np.degrees(np.arccos(-Pose.from_xyz_rpy(*pos).rotation[2, 2]))
    print("err", a.get_err_warn_code()[1], "state", a.state, "mode", a.mode)
    print("joints", [round(v, 1) for v in joints()])
    print("tcp", [round(v, 1) for v in pos], f"tilt {tilt:.1f}")


def ready():
    a.clean_error()
    a.clean_warn()
    time.sleep(0.5)
    a.motion_enable(enable=True)
    a.set_mode(0)
    a.set_state(0)
    time.sleep(0.5)


def move(target):
    step = float(np.abs(np.array(target) - np.array(joints())).max())
    if step > MAX_STEP:
        sys.exit(f"refused: a joint would turn {step:.0f} deg")
    code = a.set_servo_angle(angle=list(target), speed=SPEED, mvacc=ACC, wait=True, timeout=60)
    print("move code", code)


def shot(name):
    import cv2

    from rootbot.common.types import Pose
    from rootbot.config import load_config
    from rootbot.robot.hand_eye import save_shot
    from rootbot.vision.camera import create_camera
    from rootbot.vision.charuco import create_charuco_pose_estimator

    cfg = load_config()
    est = create_charuco_pose_estimator(cfg)
    cam = create_camera(cfg)
    try:
        time.sleep(0.5)
        img = cam.capture()
    finally:
        cam.close()
    cv2.imwrite(str(Path(__file__).with_name("look.jpg")), cv2.resize(img, (640, 360)))
    if est.estimate(img) is None:
        print("board not found: not saved")
        return
    folder = Path(FOLDER)
    folder.mkdir(parents=True, exist_ok=True)
    _, pos = a.get_position(is_radian=False)  # TCP offset 0 -> фланець
    save_shot(folder, name, img, Pose.from_xyz_rpy(*pos), [float(v) for v in joints()])
    print("saved", folder / f"{name}.png")


try:
    cmd, args = sys.argv[1], [float(v) if v[0] in "-0123456789." else v for v in sys.argv[2:]]
    if cmd == "status":
        status()
    elif cmd == "ready":
        ready()
        status()
    elif cmd == "joints":
        move(args)
        status()
    elif cmd == "rel":
        t = list(joints())
        t[int(args[0]) - 1] += args[1]
        move(t)
        status()
    elif cmd == "shot":
        shot(args[0])
    elif cmd == "ik":
        c, j = a.get_inverse_kinematics(args, input_is_radian=False, return_is_radian=False)
        d = np.abs(np.array(j[:7]) - np.array(joints())).max()
        print("ik code", c, [round(v, 1) for v in j[:7]], f"max joint change {d:.0f}")
finally:
    a.disconnect()
