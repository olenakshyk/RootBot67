"""Карта колізій: PieceOnMap, Map2D, пальці схвату (FingerGeometry, gripper_finger_projection,
create_finger_geometry), CollisionService (collisions), GraspPlanner (fits, grasp_yaw)."""

import math

import cv2
import numpy as np
import pytest

from rootbot.app.collisions.collision_service import Collision, CollisionService
from rootbot.app.collisions.grasp_planner import GraspPlanner
from rootbot.app.collisions.gripper_fingers import (
    FingerGeometry,
    create_finger_geometry,
    gripper_finger_projection,
)
from rootbot.app.collisions.map2d import Map2D
from rootbot.app.collisions.piece_on_map import PieceOnMap
from rootbot.common.errors import FatalError
from rootbot.common.types import BoardPoint, PieceKind

BOARD_MM = (570.0, 440.0)
FINGERS = FingerGeometry(tip_width_mm=18, tip_thickness_mm=22, max_opening_mm=70)
MARGIN = 3
SERVICE = CollisionService()
GRASP = GraspPlanner(SERVICE, FINGERS, MARGIN)
P = BoardPoint(200, 200)


def cat(point, rotation=None):
    return PieceOnMap(PieceKind.WARRIOR, point, rotation)


def map_with(*pieces):
    return Map2D(BOARD_MM, list(pieces))


def test_unknown_rotation_covers_the_piece_at_any_rotation():
    circle = cat(P).outline().astype(np.float32)
    for rotation in (0, 20, 45, 77):
        for corner in cat(P, rotation).outline():
            assert cv2.pointPolygonTest(circle, tuple(map(float, corner)), False) >= 0


def test_finger_projection_lies_on_both_sides_of_the_point():
    left, right = sorted(
        gripper_finger_projection(BoardPoint(100, 100), 0, 30, FINGERS), key=lambda p: p[:, 0].min()
    )
    assert (left[:, 0].min(), left[:, 0].max()) == pytest.approx((67, 85))
    assert (right[:, 0].min(), right[:, 0].max()) == pytest.approx((115, 133))
    assert (right[:, 1].min(), right[:, 1].max()) == pytest.approx((89, 111))


def test_finger_projection_turns_with_yaw():
    fingers = gripper_finger_projection(BoardPoint(100, 100), 90, 30, FINGERS)
    xs = np.vstack(fingers)[:, 0]
    ys = np.vstack(fingers)[:, 1]
    assert (xs.min(), xs.max()) == pytest.approx((89, 111))
    assert (ys.min(), ys.max()) == pytest.approx((67, 133))


def test_negative_opening_fails():
    with pytest.raises(ValueError):
        gripper_finger_projection(P, 0, -1, FINGERS)


def test_added_piece_is_hit_and_removed_piece_is_not():
    piece = cat(P)
    m = map_with(piece)
    probe = [cat(BoardPoint(205, 200)).outline()]
    assert SERVICE.collisions(m, probe, None) == [Collision(0, piece)]
    m.pieces.remove(piece)
    assert SERVICE.collisions(m, probe, None) == []


def test_ignoring_a_piece_that_is_not_on_the_map_fails():
    with pytest.raises(ValueError):
        SERVICE.collisions(map_with(), [cat(P).outline()], cat(P))


def test_ignored_piece_does_not_count_but_its_neighbour_does():
    piece, neighbour = cat(P), cat(BoardPoint(240, 200))
    m = map_with(piece, neighbour)
    assert SERVICE.collisions(m, [cat(BoardPoint(195, 200)).outline()], piece) == []
    assert SERVICE.collisions(m, [cat(BoardPoint(230, 200)).outline()], piece) == [
        Collision(0, neighbour)
    ]


def test_only_one_of_two_equal_pieces_is_ignored():
    """Дубль у тій самій точці — окрема фігурка: ігноруємо лише ту, яку беремо."""
    piece = cat(P)
    m = map_with(piece, cat(P))
    assert SERVICE.collisions(m, [piece.outline()], piece) == [Collision(0, piece)]


def test_each_shape_reports_whom_it_hits():
    left, right = cat(BoardPoint(160, 200)), cat(BoardPoint(240, 200))
    m = map_with(left, right)
    shapes = [
        cat(BoardPoint(235, 200)).outline(),
        cat(P).outline(),
        cat(BoardPoint(165, 200)).outline(),
    ]
    assert SERVICE.collisions(m, shapes, None) == [Collision(0, right), Collision(2, left)]


def test_pieces_off_the_board_edge_are_clipped():
    m = map_with(cat(BoardPoint(2, 2)))
    assert SERVICE.collisions(m, [cat(BoardPoint(5, 5)).outline()], None)
    assert SERVICE.collisions(m, [cat(BoardPoint(-100, -100)).outline()], None) == []


def test_piece_fits_only_where_it_overlaps_nobody():
    m = map_with(cat(P))
    assert not GRASP.fits(m, cat(BoardPoint(210, 200)))
    assert GRASP.fits(m, cat(BoardPoint(240, 200)))


def test_lonely_piece_is_taken_at_the_first_yaw():
    piece = cat(P)
    assert GRASP.grasp_yaw(map_with(piece), piece) == 0


def test_fingers_turn_away_from_a_neighbour():
    """Сусід праворуч: пальці вздовж X зачепили б його, тож кут інший."""
    piece = cat(P)
    m = map_with(piece, cat(BoardPoint(235, 200)))
    yaw = GRASP.grasp_yaw(m, piece)
    assert yaw is not None and yaw != 0
    fingers = gripper_finger_projection(P, yaw, 2 * piece.enclosing_radius_mm + 2 * MARGIN, FINGERS)
    assert SERVICE.collisions(m, fingers, piece) == []


def test_surrounded_piece_cannot_be_taken():
    piece = cat(P)
    ring = [
        cat(BoardPoint(P.x + 28 * math.cos(a), P.y + 28 * math.sin(a)))
        for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)
    ]
    assert GRASP.grasp_yaw(map_with(piece, *ring), piece) is None


def test_piece_wider_than_the_fingers_open_cannot_be_taken():
    narrow = FingerGeometry(tip_width_mm=18, tip_thickness_mm=22, max_opening_mm=10)
    piece = cat(P)
    assert GraspPlanner(SERVICE, narrow, MARGIN).grasp_yaw(map_with(piece), piece) is None


def test_known_rotation_grips_across_the_narrow_side():
    piece = PieceOnMap(PieceKind.WARRIOR, P, 30)
    piece_narrow = PieceOnMap.SIZES_MM[PieceKind.WARRIOR][1]
    assert piece_narrow <= PieceOnMap.SIZES_MM[PieceKind.WARRIOR][0]
    assert GRASP.grasp_yaw(map_with(piece), piece) == 120


def config(gripper, fingers):
    return {"robot": {"gripper": gripper, "gripper_fingers": fingers}}


def test_finger_geometry_of_the_selected_gripper():
    cfg = config(
        "mock", {"mock": {"tip_width_mm": 18, "tip_thickness_mm": 22, "max_opening_mm": 70}}
    )
    assert create_finger_geometry(cfg) == FINGERS


@pytest.mark.parametrize(
    "fingers",
    [
        {},
        {"mock": {"tip_width_mm": None, "tip_thickness_mm": 22, "max_opening_mm": 70}},
        {"ufactory": {"tip_width_mm": 18, "tip_thickness_mm": 22, "max_opening_mm": 70}},
    ],
)
def test_selected_gripper_without_fingers_fails_at_start(fingers):
    with pytest.raises(FatalError):
        create_finger_geometry(config("mock", fingers))
