"""Intrinsics: проєктуємо кути борди відомою камерою під різними позами й знаходимо цю камеру."""

import cv2
import numpy as np
import pytest
import yaml

from rootbot.vision.intrinsics import (
    CharucoView,
    calibrate_intrinsics,
    coverage,
    find_view,
    save_intrinsics,
)

FRAME = (1920, 1080)
K = np.array([[1365.0, 0, 958.0], [0, 1363.0, 546.0], [0, 0, 1]])
DIST = np.array([0.12, -0.24, 0.0, 0.0, 0.0])
SQUARES, SQUARE_MM = (6, 6), 41.0


def board() -> cv2.aruco.CharucoBoard:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.CharucoBoard(SQUARES, SQUARE_MM, 34.5, dictionary)


def views(n: int = 20, seed: int = 0, noise_px: float = 0.0) -> list[CharucoView]:
    """Кути борди з n поз: нахили до ±30°, борда в різних частинах кадру."""
    rng = np.random.default_rng(seed)
    corners = board().getChessboardCorners().astype(np.float64)
    center = corners.mean(axis=0)
    result = []
    while len(result) < n:
        rvec = np.radians(rng.uniform(-30, 30, 3))
        tvec = np.array([rng.uniform(-250, 250), rng.uniform(-150, 150), rng.uniform(450, 750)])
        tvec = tvec - cv2.Rodrigues(rvec)[0] @ center
        px, _ = cv2.projectPoints(corners, rvec, tvec, K, DIST)
        px = px.reshape(-1, 2) + rng.normal(0, noise_px, (len(corners), 2))
        inside = (px[:, 0] > 0) & (px[:, 0] < FRAME[0]) & (px[:, 1] > 0) & (px[:, 1] < FRAME[1])
        if inside.sum() >= 12:
            result.append(CharucoView(corners[inside], px[inside]))
    return result


def test_finds_known_camera():
    result = calibrate_intrinsics(views(noise_px=0.1), FRAME)
    assert result.camera_matrix[0, 0] == pytest.approx(K[0, 0], rel=0.01)
    assert result.camera_matrix[1, 1] == pytest.approx(K[1, 1], rel=0.01)
    assert result.camera_matrix[0, 2] == pytest.approx(K[0, 2], abs=5)
    assert result.camera_matrix[1, 2] == pytest.approx(K[1, 2], abs=5)
    assert result.dist_coeffs[0] == pytest.approx(DIST[0], abs=0.02)
    assert result.dist_coeffs[4] == 0  # k3 зафіксовано
    assert result.rms_px < 0.2
    assert len(result.view_errors_px) == 20


def test_guess_is_used_and_kept_close():
    result = calibrate_intrinsics(views(noise_px=0.1), FRAME, guess=K.copy())
    assert result.camera_matrix[0, 0] == pytest.approx(K[0, 0], rel=0.01)


def test_too_few_views():
    with pytest.raises(ValueError, match="at least 3"):
        calibrate_intrinsics(views(2), FRAME)


def test_coverage_counts_corners_per_cell():
    corners = np.array([[10, 10], [1910, 10], [960, 540], [1919, 1079]], dtype=np.float64)
    counts = coverage([CharucoView(np.zeros((4, 3)), corners)], FRAME, (3, 3))
    assert counts.tolist() == [[1, 0, 1], [0, 1, 0], [0, 0, 1]]


def test_find_view_on_drawn_board():
    b = board()
    image = cv2.cvtColor(b.generateImage((1200, 1200), marginSize=60), cv2.COLOR_GRAY2BGR)
    view = find_view(cv2.aruco.CharucoDetector(b), b, image)
    assert view is not None
    assert len(view.image_points) == 25  # 6×6 клітинок -> 5×5 внутрішніх кутів
    assert view.object_points.shape == (25, 3)
    assert find_view(cv2.aruco.CharucoDetector(b), b, np.zeros_like(image)) is None


def test_saved_file_has_estimator_format(tmp_path):
    result = calibrate_intrinsics(views(), FRAME)
    path = tmp_path / "camera.yaml"
    save_intrinsics(path, result, FRAME, "data/intrinsics/x", 20)
    data = yaml.safe_load(path.read_text())
    assert data["resolution"] == list(FRAME)
    assert np.array(data["camera_matrix"]).shape == (3, 3)
    assert len(data["dist_coeffs"]) == 5
    assert data["views"] == 20
