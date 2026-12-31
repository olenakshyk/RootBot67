"""Внутрішні параметри камери (intrinsics) за кадрами ChArUco-борди (docs/calibration.md, крок 1).

Кожен кадр дає пари «кут борди в мм — його піксель»; `cv2.calibrateCamera` шукає фокус, центр
кадру й дисторсію, за яких усі кути всіх кадрів проєктуються найточніше. Модель дисторсії — k1, k2
(радіальна) і p1, p2 (тангенціальна), k3 = 0: для нашої лінзи вистачає, а k3 на 15-30 кадрах
легко «підганяється» під шум.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import yaml

from rootbot.vision.camera import Frame

Points = npt.NDArray[np.float64]


@dataclass(frozen=True)
class CharucoView:
    """Кути борди з одного кадру: object_points (N×3, мм на борді) і image_points (N×2, px)."""

    object_points: Points
    image_points: Points


@dataclass(frozen=True)
class Intrinsics:
    """Результат калібрування: матриця камери, дисторсія, похибки репроєкції (px)."""

    camera_matrix: Points
    dist_coeffs: Points
    rms_px: float  # середньоквадратична по всіх кутах усіх кадрів
    view_errors_px: list[float]  # середньоквадратична для кожного кадру окремо


def find_view(
    detector: cv2.aruco.CharucoDetector, board: cv2.aruco.CharucoBoard, frame: Frame
) -> CharucoView | None:
    """Кути борди в кадрі або None, якщо борди не видно."""
    corners, ids, _, _ = detector.detectBoard(frame)
    if ids is None or len(ids) == 0:
        return None
    object_points, image_points = board.matchImagePoints(corners, ids)
    return CharucoView(
        object_points.reshape(-1, 3).astype(np.float64),
        image_points.reshape(-1, 2).astype(np.float64),
    )


def calibrate_intrinsics(
    views: list[CharucoView], resolution: tuple[int, int], guess: Points | None = None
) -> Intrinsics:
    """Intrinsics з кадрів. guess — початкова матриця камери (напр. заводська), необов'язково."""
    if len(views) < 3:
        raise ValueError(f"intrinsics: need at least 3 views, got {len(views)}")
    flags = cv2.CALIB_FIX_K3
    camera_matrix = None
    if guess is not None:
        flags |= cv2.CALIB_USE_INTRINSIC_GUESS
        camera_matrix = np.array(guess, dtype=np.float64)
    object_points = [v.object_points.astype(np.float32) for v in views]
    image_points = [v.image_points.astype(np.float32) for v in views]
    rms, camera_matrix, dist, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, resolution, camera_matrix, np.zeros(5), flags=flags
    )
    errors = []
    for obj, img, rvec, tvec in zip(object_points, image_points, rvecs, tvecs, strict=True):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, dist)
        errors.append(float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - img) ** 2, 1)))))
    return Intrinsics(camera_matrix, dist.ravel(), float(rms), errors)


def coverage(
    views: list[CharucoView], resolution: tuple[int, int], grid: tuple[int, int]
) -> npt.NDArray[np.int_]:
    """Скільки кутів борди потрапило в кожну клітинку сітки кадру (рядки × стовпці).

    Дисторсія найсильніша біля країв, тож порожні крайні клітинки — сигнал зняти ще кадри.
    """
    columns, rows = grid
    width, height = resolution
    counts = np.zeros((rows, columns), dtype=int)
    for view in views:
        for u, v in view.image_points:
            col = min(int(u / width * columns), columns - 1)
            row = min(int(v / height * rows), rows - 1)
            counts[row, col] += 1
    return counts


def save_intrinsics(
    path: Path, result: Intrinsics, resolution: tuple[int, int], source: str, views: int
) -> None:
    """camera.intrinsics_file у форматі config/calibration/example.yaml."""
    data = {
        "source": source,
        "date": date.today().isoformat(),
        "views": views,
        "rms_px": round(result.rms_px, 4),
        "resolution": list(resolution),
        "camera_matrix": [[round(float(v), 3) for v in row] for row in result.camera_matrix],
        "dist_coeffs": [round(float(v), 6) for v in result.dist_coeffs],
    }
    path.write_text(
        "# Camera intrinsics from scripts/calibrate_camera.py (ChArUco, docs/calibration.md)\n"
        + yaml.safe_dump(data, sort_keys=False)
    )
