"""Калібрування камери (intrinsics) за ChArUco-бордою (docs/calibration.md, крок 1).

Камера стоїть, борду водиш перед нею руками (або руку з камерою в freedrive): кадри під різними
нахилами й так, щоб кути борди побували по всьому кадру, особливо біля країв. 20-30 кадрів.
Знімки — у data/intrinsics/<час>/, результат — у camera.intrinsics_file (старий файл
зберігається поруч як <назва>.prev.yaml).

    python scripts/calibrate_camera.py                                # зняти й порахувати
    python scripts/calibrate_camera.py --from data/intrinsics/<час>   # перерахувати з кадрів
    python scripts/calibrate_camera.py --from data/hand_eye/<час>     # ті самі .png теж годяться
"""

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from rootbot.common.errors import FatalError
from rootbot.config import ROOT, load_config
from rootbot.vision.camera import create_camera
from rootbot.vision.charuco import create_charuco_board
from rootbot.vision.intrinsics import (
    CharucoView,
    calibrate_intrinsics,
    coverage,
    find_view,
    save_intrinsics,
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, help="config file instead of config/default.yaml")
    ap.add_argument("--from", dest="folder", type=Path, help="use saved frames, no camera")
    ap.add_argument("--out", type=Path, help="where to write (default: camera.intrinsics_file)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(a.config)
    try:
        board = create_charuco_board(cfg)
    except FatalError as e:
        raise SystemExit(str(e)) from e
    detector = cv2.aruco.CharucoDetector(board)
    folder = a.folder or shoot(cfg, board, detector)
    calibrate(cfg, board, detector, folder, a.out or ROOT / cfg["camera"]["intrinsics_file"])


def shoot(cfg: dict, board, detector) -> Path:
    """Кадри з камери на Enter; зберігає лише ті, де видно досить кутів. Повертає теку."""
    min_corners = cfg["calibration"]["charuco"]["min_corners"]
    grid = tuple(cfg["calibration"]["intrinsics"]["coverage_grid"])
    resolution = tuple(cfg["camera"]["resolution"])
    camera = create_camera(cfg)
    try:
        folder = ROOT / "data" / "intrinsics" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}"
        folder.mkdir(parents=True)
        print(f"frames: {folder}")
        views: list[CharucoView] = []
        while True:
            prompt = f"{len(views)} frames. Hold the board still, Enter = shoot, q = calculate: "
            if input(prompt).strip().lower() == "q":
                return folder
            time.sleep(cfg["camera"]["settle_s"])
            image = camera.capture()
            view = find_view(detector, board, image)
            found = 0 if view is None else len(view.image_points)
            if view is None or found < min_corners:
                print(f"  not saved: {found} corners, need {min_corners}")
                continue
            views.append(view)
            cv2.imwrite(str(folder / f"{len(views):02d}.png"), image)
            print(f"  saved, {found} corners. Corners per part of the frame:")
            print_coverage(coverage(views, resolution, grid))
    finally:
        camera.close()


def calibrate(cfg: dict, board, detector, folder: Path, out: Path) -> None:
    """Intrinsics з кадрів теки; у файл — лише якщо кадрів досить і похибка мала."""
    limits = cfg["calibration"]["intrinsics"]
    min_corners = cfg["calibration"]["charuco"]["min_corners"]
    paths = sorted(folder.glob("*.png"))
    if not paths:
        raise SystemExit(f"no .png frames in {folder}")
    views, names, resolution = [], [], None
    for path in paths:
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        if resolution is None:
            resolution = (width, height)
        if (width, height) != resolution:
            raise SystemExit(f"{path.name}: {width}x{height}, other frames are {resolution}")
        view = find_view(detector, board, image)
        if view is None or len(view.image_points) < min_corners:
            print(f"{path.name}: skipped, too few corners")
            continue
        views.append(view)
        names.append(path.stem)
    if len(views) < limits["min_views"]:
        raise SystemExit(f"{len(views)} good frames, need at least {limits['min_views']}")

    result = calibrate_intrinsics(views, resolution, guess=current_camera_matrix(out, resolution))
    k = result.camera_matrix
    print(f"intrinsics from {len(views)} frames, {resolution[0]}x{resolution[1]}:")
    print(f"  fx {k[0, 0]:.1f}, fy {k[1, 1]:.1f}, cx {k[0, 2]:.1f}, cy {k[1, 2]:.1f}")
    print(f"  dist (k1, k2, p1, p2, k3): {np.round(result.dist_coeffs, 5).tolist()}")
    print(f"  reprojection error {result.rms_px:.3f} px (max {limits['max_rms_px']})")
    worst = sorted(zip(result.view_errors_px, names, strict=True), reverse=True)[:3]
    print("  worst frames: " + ", ".join(f"{n} {e:.2f} px" for e, n in worst))
    print("  corners per part of the frame:")
    print_coverage(coverage(views, resolution, tuple(limits["coverage_grid"])))
    if result.rms_px > limits["max_rms_px"]:
        raise SystemExit(f"not saved: the error is too large; frames are in {folder}")
    if out.exists():
        backup = out.with_name(f"{out.stem}.prev{out.suffix}")
        backup.write_text(out.read_text())
        print(f"previous file kept as {backup}")
    save_intrinsics(out, result, resolution, str(folder), len(views))
    print(f"saved: {out}")


def current_camera_matrix(path: Path, resolution: tuple[int, int]):
    """Матриця з чинного файлу як початкове наближення, якщо він для того самого розміру кадру."""
    if not path.exists():
        return None
    data = yaml.safe_load(path.read_text())
    if tuple(data.get("resolution", ())) != resolution:
        return None
    return np.array(data["camera_matrix"], dtype=np.float64)


def print_coverage(counts) -> None:
    for row in counts:
        print("    " + " ".join(f"{c:4d}" for c in row))


if __name__ == "__main__":
    main()
