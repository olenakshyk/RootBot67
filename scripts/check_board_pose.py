"""Перевірка всього ланцюжка «камера -> дошка -> рука» перед першим захватом (docs/calibration.md ->
Перевірка всього ланцюжка).

Оглядає дошку з поз бібліотеки, рахує її позу в системі основи й показує, до яких галявин рука
дістає. Далі:

    python scripts/check_board_pose.py                  # лише огляд і досяжність
    python scripts/check_board_pose.py --touch board_1 board_2 board_3  # довжина інструмента
    python scripts/check_board_pose.py --hover          # рука стає над центрами галявин
    python scripts/check_board_pose.py --hover 5 9 --height 10

--touch: точки, збережені в jog_phone.py, коли закриті кінчики пальців торкались дошки
(інструмент вниз), 2-3 у різних кутах. Скрипт друкує robot.tool_length_mm для config/local.yaml і
розкид: великий розкид - похибка пози дошки, а не інструмента.
--hover: гріппер закрито, пальці - як указка; кожен рух чекає Enter. Ціль - промах до 5 мм.

Рухи ті самі, що в грі (ArmManipulator), на швидкості налагодження. У кінці рука їде в home; після
помилки чи Ctrl+C лишається, де стала. Рука біля аварійної кнопки.
"""

import argparse
import logging
from contextlib import closing
from pathlib import Path
from statistics import mean

import yaml

from rootbot.common.types import BoardPoint, ClearingId, Pose
from rootbot.config import ROOT, load_config
from rootbot.game.board import Board, create_board
from rootbot.robot.arm import BelowFloorError, UnreachableError, XArm, check_floor, create_arm
from rootbot.robot.gripper import create_gripper
from rootbot.robot.manipulator import ArmManipulator, create_manipulator
from rootbot.robot.scan import Scanner, create_scanner
from rootbot.vision.board_detector import BoardDetector, create_board_detector
from rootbot.vision.board_pose import (
    BoardPoseEstimator,
    create_board_pose_estimator,
    get_final_pose_estimation,
)
from rootbot.vision.camera import create_camera


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, help="config file instead of config/default.yaml")
    ap.add_argument(
        "--touch", nargs="+", metavar="POINT", help="saved points where the fingertips touched"
    )
    ap.add_argument("--hover", nargs="*", type=int, metavar="CLEARING", help="none = all")
    ap.add_argument("--height", type=float, help="fingertips above the board, mm (heights_mm.safe)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(a.config)
    points = load_touch_points(a.touch, cfg) if a.touch else {}
    cfg["robot"]["speed_mm_s"] = cfg["robot"]["debug_speed_mm_s"]
    board = create_board(cfg)
    with (
        closing(create_camera(cfg)) as camera,
        closing(create_arm(cfg)) as arm,
        create_gripper(cfg) as gripper,
    ):
        manipulator = create_manipulator(cfg, arm, gripper)
        if not isinstance(arm, XArm) or not isinstance(manipulator, ArmManipulator):
            raise SystemExit("robot.mock: true, set it to false for the real arm")
        detector, estimator = create_board_detector(cfg), create_board_pose_estimator(cfg)
        if estimator is None:
            raise SystemExit("no camera calibration files: docs/calibration.md, steps 1 and 3")
        scanner = create_scanner(cfg, arm, camera)
        if not scanner.poses:
            raise SystemExit("no scan pose library: run scripts/explore_scan_poses.py first")
        try:
            board_in_base = find_board(cfg, scanner, detector, estimator)
            describe(board_in_base, cfg)
            if points:
                print_tool_length(points, board_in_base)
            else:
                reached = [
                    c for c in board.clearings if reaches(arm, manipulator, board, c, board_in_base)
                ]
                print(f"reached: {sorted(map(int, reached))} of {len(board.clearings)}")
                if a.hover is not None:
                    skipped = sorted(set(a.hover) - set(map(int, reached)))
                    if skipped:
                        print(f"skipped, not reached or not on the map: {skipped}")
                    wanted = [c for c in reached if not a.hover or int(c) in a.hover]
                    gripper.set_position(0.0)
                    hover(manipulator, board, wanted, a.height, board_in_base)
            arm.home()
        except BaseException:
            arm.stop()  # Ctrl+C під час руху: контролер інакше доїде вже надіслану команду
            print("\nstopped: the arm stays where it is (move it by hand or in xArm Studio)")
            raise


def load_touch_points(names: list[str], cfg: dict) -> dict[str, list[float]]:
    """Пози TCP збережених точок names (robot.jog.points_file)."""
    path = ROOT / cfg["robot"]["jog"]["points_file"]
    saved = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    missing = [name for name in names if name not in saved]
    if missing:
        raise SystemExit(f"no points {missing} in {path}: saved are {list(saved)}")
    return {name: saved[name]["tcp_pose"] for name in names}


def find_board(
    cfg: dict, scanner: Scanner, detector: BoardDetector, estimator: BoardPoseEstimator
) -> Pose:
    """Поза дошки з усіх поз бібліотеки (розкид між кадрами - у лозі)."""
    poses = []
    for scan_pose in scanner.poses:
        try:
            shot = scanner.shoot(scan_pose)
        except UnreachableError as e:
            print(f"{scan_pose.name}: skipped, {e}")
            continue
        view = detector.find(shot.image)
        pose = estimator.estimate(view, shot.arm_in_base) if view is not None else None
        print(f"{scan_pose.name}: {'board found' if pose is not None else 'no board pose'}")
        if pose is not None:
            poses.append(pose)
    spread = cfg["vision"]["board_pose"]["max_spread_mm"]
    result = get_final_pose_estimation(poses, detector.board_size_mm, spread)
    if result is None:
        raise SystemExit("board pose unknown: the frames do not agree or do not show the board")
    return result


def describe(board_in_base: Pose, cfg: dict) -> None:
    w, h = cfg["board"]["size_mm"]
    print("board corners in the robot base, mm (the table is flat: z should be about the same):")
    for name, x, y in (
        ("top left", 0, 0),
        ("top right (logo)", w, 0),
        ("bottom right", w, h),
        ("bottom left", 0, h),
    ):
        print(f"  {name}: " + ", ".join(f"{v:.1f}" for v in board_in_base.apply(x, y, 0.0)))


def tool_length(touch_tcp: list[float], board_in_base: Pose) -> float:
    """Наскільки кінчики пальців нижче TCP: висота TCP під час дотику над площиною дошки."""
    x, y, z = touch_tcp[:3]
    origin, normal = board_in_base.translation, board_in_base.rotation[:, 2]
    board_z = origin[2] - (normal[0] * (x - origin[0]) + normal[1] * (y - origin[1])) / normal[2]
    return float(z - board_z)


def print_tool_length(points: dict[str, list[float]], board_in_base: Pose) -> None:
    """Середня довжина за всіма дотиками; розкид показує похибку пози дошки (hand-eye)."""
    lengths = {name: tool_length(tcp, board_in_base) for name, tcp in points.items()}
    for name, length in lengths.items():
        print(f"{name}: {length:.1f} mm")
    if len(lengths) > 1:
        spread = max(lengths.values()) - min(lengths.values())
        print(
            f"spread {spread:.1f} mm (more than 2 mm: check hand-eye, docs/calibration.md, step 3)"
        )
    else:
        print("one point: an error of the board pose is not visible, touch 2-3 corners")
    print(f"put into config/local.yaml -> robot:\n  tool_length_mm: {mean(lengths.values()):.1f}")


def reaches(
    arm: XArm, manipulator: ArmManipulator, board: Board, clearing: ClearingId, board_in_base: Pose
) -> bool:
    """Чи не нижче підлоги і чи є в контролера кути для висот, на яких рука буває в грі (безпечна,
    захват, відпускання), над центром галявини."""
    center = board[clearing].center
    for height in (manipulator.s.safe_mm, manipulator.s.grasp_mm, manipulator.s.release_mm):
        pose = manipulator.pose_at(center, height, board_in_base)
        try:
            check_floor(pose, arm.floor_z_mm, "check")
        except BelowFloorError as e:  # усі такі - найімовірніше, не задано tool_length_mm
            print(f"clearing {clearing}: NOT reached at {height:.0f} mm: {e}")
            return False
        if arm.ik.solve(Pose.from_xyz_rpy(*pose)) is None:
            at = ", ".join(f"{v:.0f}" for v in pose[:3])
            print(f"clearing {clearing}: NOT reached at {height:.0f} mm, TCP {at}: no IK")
            return False
    return True


def hover(
    manipulator: ArmManipulator,
    board: Board,
    clearings: list[ClearingId],
    height_mm: float | None,
    board_in_base: Pose,
) -> None:
    """По черзі над центрами галявин; з height_mm - ще й повільно вниз до цієї висоти."""
    for c in clearings:
        center: BoardPoint = board[c].center
        answer = input(f"clearing {c}: Enter = move, s = skip, q = quit: ").strip()
        if answer == "q":
            return
        if answer == "s":
            continue
        if height_mm is None:
            manipulator.go_above(center, board_in_base)
        else:
            manipulator.go_down(center, height_mm, board_in_base)
            input("  measure the miss, Enter = up ")
            manipulator.go_up(center, board_in_base)


if __name__ == "__main__":
    main()
