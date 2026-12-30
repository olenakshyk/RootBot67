"""Оглядові пози без навчання руками: рука сама пробує пози навколо поточної й лишає найкращі.

Постав руку в позу, з якої камера бачить дошку (перевірити: scripts/check_camera.py), і запусти.
Скрипт обчислює кандидатів навколо пози TCP (зсуви на ±shift, підйом, нахили; camera.explore) і
відкидає ті, що поза robot.workspace_mm або недосяжні (IK руки). До кожного — лінійний рух TCP на
debug-швидкості (так само їздить Scanner), кадр, поза фланця, пошук дошки й поза дошки.
Потім жадібно вибирає до `keep` поз, що разом покривають найбільше дошки, і пише їх у
camera.scan_poses_file відносно дошки (robot/scan_poses.py): поза дошки — зведена з усіх кадрів.
Без калібрування камери (camera.intrinsics_file, camera.mount_file) поза дошки невідома: тоді
пози пишуться в системі основи (`board_in_base: null`) і за посунутою дошкою не рухаються.
Кадри й підсумок — у data/explore_poses/<час>/.
Після помилки руки чи Ctrl+C рука лишається, де стала (#81): далі руками або в xArm Studio.

    python scripts/explore_scan_poses.py          # кожен рух чекає Enter (s — пропустити позу)
    python scripts/explore_scan_poses.py --yes    # без підтверджень (лише коли вже бачила, як їде)

Перед запуском: safety boundary і collision sensitivity в xArm Studio, TCP payload задано,
рука біля аварійної кнопки, на дошці та навколо вільно.
"""

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path

import cv2
import yaml

from rootbot.common.types import Pose
from rootbot.config import ROOT, load_config
from rootbot.game.board import create_board
from rootbot.robot.arm import XArm, create_arm, fmt_pose
from rootbot.robot.scan_poses import pose_to_list
from rootbot.vision.board_detector import create_board_detector
from rootbot.vision.board_mask import BoardMask
from rootbot.vision.board_pose import create_board_pose_estimator, get_final_pose_estimation
from rootbot.vision.camera import create_camera


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, help="config file instead of config/default.yaml")
    ap.add_argument("--yes", action="store_true", help="do not ask before every move")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(a.config)
    ex = cfg["camera"]["explore"]
    speed = cfg["robot"]["debug_speed_mm_s"]
    out = ROOT / "data" / "explore_poses" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}"
    out.mkdir(parents=True, exist_ok=True)
    board = create_board(cfg)
    detector = create_board_detector(cfg)
    whole = BoardMask.whole(detector.board_size_mm, cfg["vision"]["mask_mm_per_px"])
    estimator = create_board_pose_estimator(cfg)  # None — немає калібрування камери

    arm = create_arm(cfg)
    if not isinstance(arm, XArm):
        raise SystemExit("robot.mock: true, set it to false for the real arm")
    camera = create_camera(cfg)
    if arm.payload_kg() == 0:
        print("WARNING: TCP payload is 0 kg; set the gripper + camera weight in xArm Studio")
    start_tcp = arm.tcp_pose()
    print(f"start: TCP {fmt_pose(start_tcp)}, flange {fmt_pose(arm.flange_pose())}")
    workspace = cfg["robot"]["workspace_mm"]
    if not in_workspace(start_tcp, workspace):
        raise SystemExit(f"the start pose is outside robot.workspace_mm {workspace}")

    results: dict[str, dict] = {}
    masks: dict[str, BoardMask] = {}
    flanges: dict[str, Pose] = {}  # поза фланця в мить кадру, система основи
    board_poses: list[Pose] = []  # поза дошки з кожного кадру, де її вдалося порахувати
    try:
        candidates = candidate_poses(
            start_tcp, shift_mm=ex["shift_mm"], lift_mm=ex["lift_mm"], tilt_deg=ex["tilt_deg"]
        )
        for i, (name, tcp) in enumerate(candidates):
            print(f"\n[{i + 1}/{len(candidates)}] {name}: TCP {fmt_pose(tcp)}")
            if not in_workspace(tcp, workspace):
                print(f"  skip: outside robot.workspace_mm {workspace}")
                continue
            if arm.ik.solve(tcp) is None:
                print("  skip: unreachable (no IK)")
                continue
            if not a.yes and input("  Enter = move, s = skip: ") == "s":
                continue
            arm.move_pose(tcp, speed)
            time.sleep(cfg["camera"]["settle_s"])
            flange = arm.flange_pose()
            frame = camera.capture()
            cv2.imwrite(str(out / f"{i:02d}_{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            found = detector.find(frame)
            if found is None:
                print("  board NOT found")
                continue
            mask = whole.visible_on([found])
            seen = [
                int(c.id) for c in board.clearings.values() if found.sees(c.center, c.radius_mm)
            ]
            board_pose = estimator.estimate(found, flange) if estimator is not None else None
            if board_pose is not None:
                board_poses.append(board_pose)
            masks[name] = mask
            flanges[name] = flange
            results[name] = {
                "name": name,
                "arm_in_base": pose_to_list(flange),
                "board_in_base": None if board_pose is None else pose_to_list(board_pose),
                "inliers": found.inliers,
                "coverage": round(mask.area() / whole.area(), 3),
                "clearings": sorted(seen),
                "sees": [[round(p.x, 1), round(p.y, 1)] for p in found.visible()],
            }
            print(
                f"  board found: inliers {found.inliers}, visible {results[name]['coverage']:.0%}, "
                f"clearings {sorted(seen)}"
            )
        print("\nback to start")
        arm.move_pose(start_tcp, speed)
    except BaseException:
        arm.stop()  # Ctrl+C під час руху: контролер інакше доїде вже надіслану команду
        print("\nstopped: the arm stays where it is (move it by hand or in xArm Studio)")
        raise
    finally:
        camera.close()
        arm.close()

    if "start" not in masks:
        raise SystemExit("the board is not seen from the start pose: nothing to build on")
    chosen = select_poses(
        masks, {n: r["clearings"] for n, r in results.items()}, ex["keep"], first="start"
    )
    total = BoardMask.empty(whole)
    for name in chosen:
        total = total | masks[name]
    print(f"\nchosen {len(chosen)} poses, together {total.area() / whole.area():.0%} of the board:")
    for name in chosen:
        r = results[name]
        print(f"  {name}: visible {r['coverage']:.0%}, clearings {r['clearings']}")

    board_in_base = get_final_pose_estimation(
        board_poses, detector.board_size_mm, cfg["vision"]["board_pose"]["max_spread_mm"]
    )
    if board_in_base is None:
        print(
            "\nWARNING: board pose unknown (camera calibration?): poses are saved in the robot "
            "base frame and will not follow a moved board"
        )
    to_board = Pose.identity() if board_in_base is None else board_in_base.inverse()
    data = {
        "source": "scripts/explore_scan_poses.py",
        "time": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        "board_in_base": None if board_in_base is None else pose_to_list(board_in_base),
        "poses": [library_pose(results[n], to_board @ flanges[n]) for n in chosen],
    }
    (out / "all_poses.yaml").write_text(yaml.safe_dump(list(results.values()), sort_keys=False))
    path = ROOT / cfg["camera"]["scan_poses_file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    print(f"saved: {path}\nframes: {out}")


def candidate_poses(
    start: Pose, *, shift_mm: float, lift_mm: float, tilt_deg: float
) -> list[tuple[str, Pose]]:
    """Початкова поза TCP, її зсуви на ±shift по x і y, підйом на lift, нахили на ±tilt
    (roll, pitch контролера), система основи.

    Нижче початкової пози кандидати не опускаються: ближче до столу — ризик зачепити фігурки.
    """
    x, y, z, roll, pitch, yaw = start.to_xyz_rpy()
    poses = [("start", start)]
    for dx in (-shift_mm, 0.0, shift_mm):
        for dy in (-shift_mm, 0.0, shift_mm):
            if dx or dy:
                pose = Pose.from_xyz_rpy(x + dx, y + dy, z, roll, pitch, yaw)
                poses.append((f"shift_x{dx:+.0f}_y{dy:+.0f}", pose))
    poses.append((f"lift_z{lift_mm:+.0f}", Pose.from_xyz_rpy(x, y, z + lift_mm, roll, pitch, yaw)))
    for name, d_roll, d_pitch in (
        ("roll", tilt_deg, 0.0),
        ("roll", -tilt_deg, 0.0),
        ("pitch", 0.0, tilt_deg),
        ("pitch", 0.0, -tilt_deg),
    ):
        delta = d_roll or d_pitch
        pose = Pose.from_xyz_rpy(x, y, z, roll + d_roll, pitch + d_pitch, yaw)
        poses.append((f"tilt_{name}{delta:+.0f}", pose))
    return poses


def in_workspace(pose: Pose, workspace: dict[str, list[float]]) -> bool:
    """Чи кінець руки в межах robot.workspace_mm (x, y, z, система основи)."""
    limits = [workspace[k] for k in "xyz"]
    return all(lo <= v <= hi for v, (lo, hi) in zip(pose.translation, limits, strict=True))


def library_pose(result: dict, arm_in_board: Pose) -> dict:
    """Поза для camera.scan_poses_file: фланець відносно дошки + що з неї видно."""
    keep = ("inliers", "coverage", "clearings", "sees")
    return {"name": result["name"], "arm_in_board": pose_to_list(arm_in_board)} | {
        k: result[k] for k in keep
    }


def select_poses(
    masks: dict[str, BoardMask], clearings: dict[str, list[int]], keep: int, first: str
) -> list[str]:
    """Не більше keep поз: спершу `first`, далі жадібно ті, що додають найбільше видимої дошки.

    Коли нова площа вже не додається, решта місць — позам, що бачать цілком найбільше галявин:
    інший кут на ті самі галявини (для переглядів «disagree» / «low confidence»).
    """
    chosen = [first]
    covered = masks[first]
    rest = [name for name in masks if name != first]
    while rest and len(chosen) < keep:
        gain = {name: (masks[name] - covered).area() for name in rest}
        best = max(rest, key=lambda n: (gain[n], len(clearings[n])))
        if gain[best] == 0:
            best = max(rest, key=lambda n: len(clearings[n]))
            if not clearings[best]:
                break
        chosen.append(best)
        covered = covered | masks[best]
        rest.remove(best)
    return chosen


if __name__ == "__main__":
    main()
