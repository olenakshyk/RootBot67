"""board_reference: вирівнювання фото дошки за 4 кутами й пошук кутів на синтетичних кадрах і на
справжньому малюнку дошки (еталон з git) посеред намальованих стола й підлоги."""

import cv2
import numpy as np

from rootbot.config import ROOT
from rootbot.vision.board_reference import (
    find_corners,
    is_landscape,
    order_corners,
    warp_to_board,
)

BOARD_MM = (570, 440)  # board.size_mm
PX_PER_MM = 2.0
# білі кола на чорній «дошці», центри в мм
SPOTS_MM = [(100, 100), (450, 80), (300, 350)]
# board.reference
FIND_PARAMS = dict(
    search_width=960,
    min_brightness=70,
    max_brightness=140,
    brightness_step=10,
    morph_kernel=15,
    min_area_share=0.1,
    max_aspect_error=0.2,
    min_fill=0.97,
)
CORNERS_PX = [(120, 80), (700, 110), (760, 540), (60, 500)]  # (0,0), (W,0), (W,H), (0,H)


def photo():
    """Фото під кутом: дошка 1 px/мм, спроєктована так, що її кути лягли в CORNERS_PX."""
    w, h = BOARD_MM
    board = np.zeros((h, w, 3), np.uint8)
    for x, y in SPOTS_MM:
        cv2.circle(board, (x, y), 20, (255, 255, 255), -1)
    to_photo = cv2.getPerspectiveTransform(
        np.float32([(0, 0), (w, 0), (w, h), (0, h)]), np.float32(CORNERS_PX)
    )
    return cv2.warpPerspective(board, to_photo, (800, 600))


def brightness(ref, x_mm, y_mm):
    return int(ref[round(y_mm * PX_PER_MM), round(x_mm * PX_PER_MM)].mean())


def test_warp_gives_top_down_view_at_scale():
    ref = warp_to_board(photo(), CORNERS_PX, BOARD_MM, PX_PER_MM)
    assert ref.shape[:2] == (BOARD_MM[1] * PX_PER_MM, BOARD_MM[0] * PX_PER_MM)
    for x, y in SPOTS_MM:
        assert brightness(ref, x, y) > 200  # коло там, де й на дошці
    assert brightness(ref, 200, 250) < 50  # фон


def test_corner_order_sets_orientation():
    """Почали клікати з протилежного кута -> еталон повернутий на 180°."""
    rotated = CORNERS_PX[2:] + CORNERS_PX[:2]
    ref = warp_to_board(photo(), rotated, BOARD_MM, PX_PER_MM)
    w, h = BOARD_MM
    for x, y in SPOTS_MM:
        assert brightness(ref, w - x, h - y) > 200
        assert brightness(ref, x, y) < 50


def photo_on_dark_table():
    """Світла «дошка» з темною рамкою під кутом на темному столі (800x600), кути — CORNERS_PX."""
    w, h = BOARD_MM
    board = np.full((h, w, 3), 200, np.uint8)
    cv2.rectangle(board, (20, 20), (w - 21, h - 21), (90, 90, 90), 4)
    to_photo = cv2.getPerspectiveTransform(
        np.float32([(0, 0), (w, 0), (w, h), (0, h)]), np.float32(CORNERS_PX)
    )
    table = np.full((600, 800, 3), 25, np.uint8)
    warped = cv2.warpPerspective(board, to_photo, (800, 600))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), to_photo, (800, 600)) > 0
    table[mask] = warped[mask]
    return table


def test_find_corners_on_dark_table():
    found = find_corners(photo_on_dark_table(), BOARD_MM, **FIND_PARAMS)
    assert found is not None
    assert np.abs(np.float32(found) - np.float32(CORNERS_PX)).max() < 10  # px фото 800 завширшки


def test_no_corners_on_empty_table():
    table = np.full((600, 800, 3), 25, np.uint8)
    assert find_corners(table, BOARD_MM, **FIND_PARAMS) is None


def reference_on_table(corners_px):
    """Еталон дошки (справжній малюнок) на темному столі, навколо стола світла підлога
    (900x1200), кути дошки (0,0), (W,0), (W,H), (0,H) — corners_px."""
    board = cv2.imread(str(ROOT / "data" / "reference" / "board_autumn.png"))
    h, w = board.shape[:2]
    scene = np.full((1200, 900, 3), 130, np.uint8)
    cv2.fillConvexPoly(
        scene, np.int32([(60, 90), (850, 60), (870, 1130), (40, 1150)]), (75, 75, 75)
    )
    to_photo = cv2.getPerspectiveTransform(
        np.float32([(0, 0), (w, 0), (w, h), (0, h)]), np.float32(corners_px)
    )
    warped = cv2.warpPerspective(board, to_photo, (900, 1200), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), to_photo, (900, 1200)) > 0
    scene[mask] = warped[mask]
    return scene


def test_find_corners_of_board_not_of_bright_floor():
    corners = [(120, 330), (780, 350), (800, 850), (100, 870)]
    found = find_corners(reference_on_table(corners), BOARD_MM, **FIND_PARAMS)
    assert found is not None
    assert np.abs(np.float32(found) - np.float32(corners)).max() < 10  # px фото 900 завширшки
    assert is_landscape(found)


def test_board_rotated_by_90_deg_is_portrait():
    corners = [(750, 200), (760, 1000), (150, 1020), (140, 180)]
    found = find_corners(reference_on_table(corners), BOARD_MM, **FIND_PARAMS)
    assert found is not None
    assert np.abs(np.float32(found) - np.float32(order_corners(corners))).max() < 10
    assert not is_landscape(found)


def test_no_corners_when_board_is_cut_by_photo_edge():
    corners = [(-100, 330), (560, 350), (580, 850), (-120, 870)]
    assert find_corners(reference_on_table(corners), BOARD_MM, **FIND_PARAMS) is None


def test_no_corners_when_aspect_differs_from_board():
    corners = [(120, 500), (780, 500), (780, 750), (120, 750)]  # 660x250 px
    assert find_corners(reference_on_table(corners), BOARD_MM, **FIND_PARAMS) is None


def test_order_corners():
    shuffled = [CORNERS_PX[i] for i in (2, 0, 3, 1)]
    assert order_corners(shuffled) == [(float(x), float(y)) for x, y in CORNERS_PX]
