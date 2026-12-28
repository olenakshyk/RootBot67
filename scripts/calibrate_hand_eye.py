"""Hand-eye калібрування: де камера закріплена на фланці руки (docs/calibration.md, крок 3).

Борда ChArUco (calibration.charuco) лежить нерухомо. Руку ведеш руками (freedrive), для кожного
знімка вона завмирає й тримає позу. Потрібно 15-20 поз, з нахилами в різні боки.
Знімки — у data/hand_eye/<час>/, результат — у camera.mount_file.

    python scripts/calibrate_hand_eye.py                               # зняти й порахувати
    python scripts/calibrate_hand_eye.py --from data/hand_eye/<час>    # перерахувати без руки

Перед запуском: TCP payload задано в xArm Studio (інакше у freedrive рука попливе), рука біля
аварійної кнопки, параметри камери записані (scripts/check_camera.py --save-intrinsics).
"""

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path

from rootbot.common.errors import FatalError
from rootbot.config import ROOT, load_config
from rootbot.robot.arm import XArm, create_arm
from rootbot.robot.hand_eye import (
    board_spread_mm,
    load_samples,
    save_camera_mount,
    save_shot,
    solve_camera_in_arm,
)
from rootbot.vision.camera import create_camera
from rootbot.vision.charuco import CharucoPoseEstimator, create_charuco_pose_estimator


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, help="config file instead of config/default.yaml")
    ap.add_argument("--from", dest="folder", type=Path, help="use saved shots, the arm is not used")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(a.config)
    intrinsics = ROOT / cfg["camera"]["intrinsics_file"]
    if not intrinsics.exists():
        raise SystemExit(f"no {intrinsics}: run scripts/check_camera.py --save-intrinsics first")
    try:
        estimator = create_charuco_pose_estimator(cfg)
    except FatalError as e:
        raise SystemExit(str(e)) from e
    folder = a.folder or shoot(cfg, estimator)
    calibrate(cfg, estimator, folder)


def shoot(cfg: dict, estimator: CharucoPoseEstimator) -> Path:
    """Знімки з рукою, яку ведуть руками; повертає теку з ними."""
    arm = create_arm(cfg)
    if not isinstance(arm, XArm):
        raise SystemExit("robot.mock: true, set it to false for the real arm")
    camera = None
    try:
        if arm.payload_kg() == 0:
            print("WARNING: TCP payload is 0 kg; set the gripper + camera weight in xArm Studio")
        camera = create_camera(cfg)
        folder = ROOT / "data" / "hand_eye" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}"
        folder.mkdir(parents=True)
        print(f"shots: {folder}")
        taken = 0
        while True:
            prompt = f"{taken} shots. Hold the arm, Enter = release it, q = calculate: "
            if input(prompt).strip().lower() == "q":
                return folder
            arm.freedrive(True)
            try:
                input("  aim the camera at the board, Enter = shoot ")
            finally:
                arm.freedrive(False)  # рука тримає позу: поза фланця й кадр з одного місця
            time.sleep(cfg["camera"]["settle_s"])
            arm_pose_in_base, joints = arm.flange_pose(), arm.joints()
            image = camera.capture()
            if estimator.estimate(image) is None:
                print("  not saved: move the arm and try again")
                continue
            taken += 1
            save_shot(folder, f"{taken:02d}", image, arm_pose_in_base, joints)
    finally:
        camera_close = getattr(camera, "close", None)
        if camera_close:
            camera_close()
        arm.close()


def calibrate(cfg: dict, estimator: CharucoPoseEstimator, folder: Path) -> None:
    """Кріплення камери зі знімків у теці; у camera.mount_file — лише якщо розкид борди малий."""
    limits, charuco = cfg["calibration"]["hand_eye"], cfg["calibration"]["charuco"]
    samples = load_samples(folder, estimator.estimate)
    if len(samples) < limits["min_samples"]:
        raise SystemExit(f"{len(samples)} good shots, need at least {limits['min_samples']}")
    try:
        camera_in_arm = solve_camera_in_arm(samples, limits["min_tilt_deg"])
    except ValueError as e:
        raise SystemExit(str(e)) from e
    columns, rows = charuco["squares"]
    board_size_mm = (columns * charuco["square_mm"], rows * charuco["square_mm"])
    spread = board_spread_mm(samples, camera_in_arm, board_size_mm)
    x, y, z, roll, pitch, yaw = camera_in_arm.to_xyz_rpy()
    print(f"camera in the flange frame, from {len(samples)} shots:")
    print(f"  x {x:.1f}, y {y:.1f}, z {z:.1f} mm")
    print(f"  roll {roll:.2f}, pitch {pitch:.2f}, yaw {yaw:.2f} deg")
    print(f"  board spread {spread:.2f} mm (max {limits['max_spread_mm']})")
    if spread > limits["max_spread_mm"]:
        raise SystemExit(f"not saved: the spread is too large; shots are in {folder}")
    path = ROOT / cfg["camera"]["mount_file"]
    save_camera_mount(path, camera_in_arm, str(folder))
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
