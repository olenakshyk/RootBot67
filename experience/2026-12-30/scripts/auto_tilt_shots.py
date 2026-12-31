"""Знімки hand-eye з нахилами: рука сама нахиляє камеру навколо центру борди і знімає.

Історія (30.12), кожна версія впала по-своєму — див. 03-hand-eye.md:
  v1: лінійний move_pose до кожної пози -> 3 знімки (t01-t03), на 4-й позі C21 «Kinematic Error»;
  v2: IK контролера + move_joints -> create_arm(clear_error=True) не скинув C21 (звіт SDK одразу після
      підключення показує error_code 0, хоча get_err_warn_code() = [21, 0]) -> set_tcp_load code 1;
  v3: prepare_controller() скидає за get_err_warn_code -> code 9 (state 4, мотори вимкнені) виправлено,
      але повернення на старт через суглоби відхилено (IK контролера дав стрибок 50°);
  v4 (цей файл): старт по прямій -> знову C21. Причина: на старті J5 ≈ 0 (сингулярність кисті).
Після цього перейшли на ручне керування суглобами (ctl.py) і власний DLS IK (tilt_collect.py).
"""

import math
import sys
import time
from datetime import datetime

import cv2
import numpy as np
import yaml

from rootbot.common.types import Pose
from rootbot.config import ROOT, load_config
from rootbot.robot.arm import ArmError, create_arm
from rootbot.robot.hand_eye import load_samples, save_shot, solve_camera_in_arm
from rootbot.vision.camera import create_camera
from rootbot.vision.charuco import create_charuco_pose_estimator

MANUAL = ROOT / "data/hand_eye/2026-12-30_18-49-52"  # ручні знімки: звідси грубе X
WALL_MARGIN_MM = 10
MAX_JOINT_STEP_DEG = 45  # IK дав кути далі за це від поточних -> по прямій
CENTER = np.array([536.6, 22.8, 72.8])  # центр борди з першого запуску (масштаб борди ще хибний)
FIRST = ROOT / "data/hand_eye/2026-12-30_18-59-49_tilts"  # там t01 = нахил x+ 15 від старту
DONE = 3  # перші 3 пози вже зняті в FIRST


def rotation_about(center, axis, deg) -> Pose:
    m = np.eye(4)
    m[:3, :3] = cv2.Rodrigues(np.asarray(axis, float) / np.linalg.norm(axis) * math.radians(deg))[0]
    t1, t2 = np.eye(4), np.eye(4)
    t1[:3, 3], t2[:3, 3] = center, -np.asarray(center)
    return Pose(t1 @ m @ t2)


def targets(start: Pose, center) -> list[tuple[str, Pose]]:
    out = []
    for name, axis in (("x+", (1, 0, 0)), ("x-", (-1, 0, 0)), ("y+", (0, 1, 0)), ("y-", (0, -1, 0))):
        for deg in (15, 25):
            out.append((f"tilt {name} {deg}", rotation_about(center, axis, deg) @ start))
    for axis, yaw in (((1, 1, 0), 45), ((-1, 1, 0), -45), ((1, -1, 0), -45), ((-1, -1, 0), 45)):
        r = rotation_about(center, (0, 0, 1), yaw) @ rotation_about(center, axis, 20)
        out.append((f"tilt diag 20 + turn {yaw}", r @ start))
    return out


def in_walls(pose: Pose, walls: dict) -> bool:
    return all(
        walls[k][0] + WALL_MARGIN_MM <= v <= walls[k][1] - WALL_MARGIN_MM
        for k, v in zip("xyz", pose.translation, strict=True)
    )


cfg = load_config()
est = create_charuco_pose_estimator(cfg)
x_est = solve_camera_in_arm(load_samples(MANUAL, est.estimate), 0)
walls = cfg["robot"]["workspace_mm"]
speed = cfg["robot"]["debug_speed_mm_s"]
joint_speed = cfg["robot"]["debug_joint_speed_deg_s"]


def prepare_controller() -> None:
    """Помилку — за get_err_warn_code (звіт одразу після підключення бреше), мотори, режим 0."""
    from xarm.wrapper import XArmAPI

    api = XArmAPI(cfg["robot"]["ip"])
    try:
        _, (error, warn) = api.get_err_warn_code()
        if error or warn:
            print(f"controller error {error}, warning {warn}: clearing")
            api.clean_error()
            api.clean_warn()
            time.sleep(0.5)
        api.motion_enable(enable=True)
        api.set_mode(0)
        api.set_state(0)
        time.sleep(0.5)
        _, (error, _) = api.get_err_warn_code()
        if error or api.state not in (1, 2):
            sys.exit(f"arm not ready: error {error}, state {api.state}")
    finally:
        api.disconnect()


prepare_controller()
arm = create_arm(cfg)
camera = create_camera(cfg)


def recover() -> None:
    """Після C21: скинути помилку, мотори, режим позиції (рука стоїть, де зупинилась)."""
    api = arm.api
    api.clean_error()
    api.clean_warn()
    time.sleep(0.5)
    api.motion_enable(enable=True)
    api.set_mode(0)
    api.set_state(0)
    time.sleep(0.5)


def go(pose: Pose, name: str) -> bool:
    """Через кути, якщо суглоби повертаються не більше за MAX_JOINT_STEP_DEG, інакше по прямій.
    C21 на прямій -> скинути, повернутися на старт по прямій, False."""
    joints = arm.ik.solve(pose)
    if joints is None:
        print(f"{name}: skipped, no IK")
        return False
    step = float(np.abs(np.array(joints) - np.array(arm.joints())).max())
    if step <= MAX_JOINT_STEP_DEG:
        arm.move_joints(joints, joint_speed)
        return True
    try:
        arm.move_pose(pose, speed)
        return True
    except ArmError as e:
        print(f"{name}: linear move failed ({e}), back to start")
        recover()
        arm.move_pose(start, speed)
        return False


try:
    t01 = yaml.safe_load((FIRST / "t01.yaml").read_text())["arm_in_base"]
    start = rotation_about(CENTER, (1, 0, 0), -15) @ Pose.from_xyz_rpy(*t01["xyz_mm"], *t01["rpy_deg"])
    plan = [(n, p) for n, p in targets(start, CENTER)[DONE:] if in_walls(p, walls)]
    print(f"start {np.round(start.translation, 1)}; {len(plan)} poses left within the walls")
    input("Stand by the emergency stop, do not touch the arm. Enter = start ")
    arm.move_pose(start, speed)  # назад по прямій, якою рука сюди приїхала -> тут був C21
    folder = ROOT / "data" / "hand_eye" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_tilts"
    folder.mkdir(parents=True)
    taken = 0
    for name, pose in plan:
        if not go(pose, name):
            continue
        time.sleep(cfg["camera"]["settle_s"])
        image = camera.capture()
        if est.estimate(image) is None:
            print(f"{name}: board not found, skipped")
        else:
            taken += 1
            save_shot(folder, f"u{taken:02d}", image, arm.flange_pose(), arm.joints())
            print(f"{name}: saved u{taken:02d}")
        go(start, "back to start")
    print(f"{taken} shots in {folder}")
except (ArmError, KeyboardInterrupt) as e:
    arm.stop()
    print(f"stopped: {e!r}")
    raise
finally:
    camera.close()
    arm.close()
