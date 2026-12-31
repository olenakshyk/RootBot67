"""geometry: промінь камери -> площина на синтетичній камері з відомою позою над дошкою."""

import cv2
import numpy as np
import pytest

from rootbot.common.errors import FatalError
from rootbot.common.types import Faction, PieceKind
from rootbot.config import load_config
from rootbot.vision.geometry import parse_piece_heights, piece_base_point, ray_to_plane
from rootbot.vision.piece_detector_model import PieceBox

K = np.array([[1400.0, 0, 960], [0, 1400.0, 540], [0, 0, 1]])
DIST = np.array([0.05, -0.02, 0, 0, 0])  # невелика дисторсія: її теж треба знімати
# камера ~400 мм над дошкою, нахилена на 30° (дошка: z у стіл, висота h -> z = -h)
RVEC = np.array([np.radians(30), 0.0, 0.0])
R = cv2.Rodrigues(RVEC)[0]
T = np.array([-250.0, -100.0, 450.0])


def project(point):
    px, _ = cv2.projectPoints(np.array([point], dtype=np.float64), RVEC, T, K, DIST)
    return float(px[0, 0, 0]), float(px[0, 0, 1])


def test_ray_hits_plane_at_known_point():
    point = (300.0, 220.0, -11.0)
    got = ray_to_plane(project(point), K, DIST, R, T, z=-11.0)
    assert np.allclose(got, point, atol=1e-3)


def test_base_point_is_below_piece_centre():
    center, base = (300.0, 220.0, -11.0), (300.0, 220.0, 0.0)
    cx, cy = project(center)
    box = PieceBox(cx - 15, cy - 25, cx + 15, cy + 25, Faction.EYRIE, PieceKind.WARRIOR, 0.9)
    got = piece_base_point(box, 11.0, K, DIST, R, T)
    assert np.hypot(got[0] - project(base)[0], got[1] - project(base)[1]) < 0.01  # px
    bottom = box.base_px()
    assert np.hypot(got[0] - bottom[0], got[1] - bottom[1]) > 5  # низ рамки — не основа


def test_default_piece_heights():
    heights = parse_piece_heights(load_config()["vision"]["piece_heights_mm"])
    assert heights[PieceKind.WARRIOR] == 10.5
    assert heights[PieceKind.PAWN] == 12
    assert heights[PieceKind.DIE] == 8
    assert set(heights) == set(PieceKind)


def test_missing_or_unknown_piece_height_is_fatal():
    with pytest.raises(FatalError, match="no height"):
        parse_piece_heights({"warrior": 11})
    with pytest.raises(FatalError):
        parse_piece_heights({"no_such_kind": 1})
