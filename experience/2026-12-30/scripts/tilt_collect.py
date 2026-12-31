"""Нахили навколо центру борди: власний IK (DLS від поточних кутів), знімок, якщо борда видна.

Чому свій IK: IK контролера для сусідніх поз перескакує в іншу конфігурацію (J1 на 60-100°),
а лінійні рухи біля J5 ≈ 0 дають C21. DLS від поточних кутів лишається в тій самій гілці.

Версія 1 (tilts50): 8/14/20° у 8 напрямках з базової пози -> 9 знімків.
Версія 2 (tilts50b, цей файл): на 100 мм нижче (найнижча точка руки ~10 см над столом, підказка Олени),
нахили 5-20° у 12 напрямках, кисть ±60°, точка повороту зсунута по борді; стоп після 45 знімків.
Кадри добрі (борда 17-25 кутів, частину закриває гріпер). Висновок з цих даних: масштаб борди хибний.
"""

import itertools
import logging
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
from xarm.wrapper import XArmAPI

from rootbot.common.types import Pose
from rootbot.config import load_config
from rootbot.robot.hand_eye import save_shot
from rootbot.vision.camera import create_camera
from rootbot.vision.charuco import create_charuco_pose_estimator

logging.disable(logging.CRITICAL)
C = np.array([536.6, 22.1, 61.7])  # центр ChArUco в основі (до виправлення масштабу борди)
BASE = np.array([-44.5, 10.6, 53.4, 119.1, -13.4, 108.5, 121.0])
F = Path("data/hand_eye/2026-12-30_tilts50b")
MAX_STEP = 45

a = XArmAPI("192.168.1.201")


def fk(q):
    c, p = a.get_forward_kinematics(list(q), input_is_radian=False, return_is_radian=False)
    return Pose.from_xyz_rpy(*p[:6])


def err(target: Pose, cur: Pose):
    dp = target.translation - cur.translation
    dr = cv2.Rodrigues(target.rotation @ cur.rotation.T)[0].ravel()
    return np.concatenate([dp, dr * 300.0])  # 1 рад ~ 300 мм


def ik(target: Pose, q0):
    q = np.array(q0, float)
    for _ in range(40):
        e = err(target, fk(q))
        if np.linalg.norm(e[:3]) < 0.05 and np.linalg.norm(e[3:]) / 300 < 1e-4:
            return q
        J = np.zeros((6, 7))
        for i in range(7):
            dq = q.copy()
            dq[i] += 0.05
            J[:, i] = -(err(target, fk(dq)) - e) / 0.05
        q = q + J.T @ np.linalg.solve(J @ J.T + 1.0 * np.eye(6), e)
    return None


def rot_about(axis, deg) -> Pose:
    m = np.eye(4)
    m[:3, :3] = cv2.Rodrigues(np.asarray(axis, float) / np.linalg.norm(axis) * math.radians(deg))[0]
    t1, t2 = np.eye(4), np.eye(4)
    t1[:3, 3], t2[:3, 3] = C, -C
    return Pose(t1 @ m @ t2)


def go(q):
    c = a.set_servo_angle(angle=list(q), speed=20, mvacc=150, wait=True, timeout=60)
    if c != 0 or a.error_code:
        raise SystemExit(f"move code {c}, error {a.error_code}")


cfg = load_config()
est = create_charuco_pose_estimator(cfg)
cam = create_camera(cfg)
F.mkdir(parents=True, exist_ok=True)
n = 0
try:
    a.clean_error()
    a.motion_enable(True)
    a.set_mode(0)
    a.set_state(0)
    time.sleep(0.5)
    go(BASE)
    low = np.eye(4)
    low[2, 3] = -100.0  # на 100 мм нижче: ближче до борди
    start = Pose(low) @ fk(BASE)
    q_low = ik(start, BASE)
    if q_low is None or np.abs(q_low - BASE).max() > MAX_STEP:
        raise SystemExit("no joint path 100 mm lower")
    go(q_low)
    BASE = q_low
    q = BASE.copy()
    print("start", np.round(start.translation, 1), "joints", np.round(BASE, 1).tolist())

    rng = random.Random(1)
    combos = list(
        itertools.product((5, 10, 15, 20), range(0, 360, 30), (-60, -30, 0, 30, 60), (-50, 0, 50))
    )
    rng.shuffle(combos)
    seeds = [BASE.copy()]
    tried = 0
    for theta, phi, psi, shift in combos:
        if n >= 45 or tried >= 140:
            break
        tried += 1
        C = np.array([536.6 + shift, 22.1 + shift * 0.6, 61.7])
        ax = (math.cos(math.radians(phi)), math.sin(math.radians(phi)), 0)
        target = rot_about((0, 0, 1), psi) @ rot_about(ax, theta) @ start
        best = None
        for s in [q] + seeds[-4:]:
            qt = ik(target, s)
            if qt is not None and (best is None or np.abs(qt - q).max() < np.abs(best - q).max()):
                best = qt
        if best is None:
            continue
        qt = best
        if np.abs(qt - q).max() > MAX_STEP:
            if np.abs(qt - BASE).max() > 55:
                continue
            go(BASE)
            q = BASE.copy()
        go(qt)
        q = qt
        seeds.append(qt)
        time.sleep(0.6)
        img = cam.capture()
        if est.estimate(img) is None:
            print("miss", theta, phi, psi, shift)
            continue
        n += 1
        _, pos = a.get_position(is_radian=False)
        real = a.get_servo_angle(is_radian=False, is_real=True)[1][:7]
        save_shot(F, f"g{n:02d}", img, Pose.from_xyz_rpy(*pos), [float(v) for v in real])
        print("shot", n, theta, phi, psi, shift, flush=True)
finally:
    cam.close()
    print("done", n, "err", a.get_err_warn_code())
    a.disconnect()
