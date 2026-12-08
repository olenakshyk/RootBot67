"""MovePlanner: яких котів брати й куди ставити (вільне місце — за картою колізій)."""

import math
from pathlib import Path

from rootbot.app.collisions.collision_service import CollisionService
from rootbot.app.collisions.grasp_planner import GraspPlanner
from rootbot.app.collisions.gripper_fingers import FingerGeometry
from rootbot.app.collisions.piece_on_map import PieceOnMap
from rootbot.app.move_planner import MovePlanner
from rootbot.common.types import BoardPoint, ClearingId, Faction, PieceKind
from rootbot.game.actions import Move, Recruit
from rootbot.game.board import load_board
from rootbot.game.state import BOT
from rootbot.robot.manipulator import SUPPLY
from rootbot.vision.observation import BoardObservation, PiecePosition

AUTUMN = Path(__file__).resolve().parents[2] / "config" / "maps" / "autumn.yaml"
C1, C2 = ClearingId(1), ClearingId(2)
FINGERS = FingerGeometry(tip_width_mm=18, tip_thickness_mm=22, max_opening_mm=70)
MARGIN = 3
GRASP = GraspPlanner(CollisionService(), FINGERS, MARGIN)


def warriors(*points):
    return [PiecePosition(PieceKind.WARRIOR, point) for point in points]


def planner(positions=None):
    p = MovePlanner(load_board(AUTUMN), [], (570.0, 440.0), FINGERS, MARGIN)
    p.process(BoardObservation(positions=positions or {}))
    return p


def overlap(a, b):
    return (
        math.dist((a.x, a.y), (b.x, b.y))
        < 2 * PieceOnMap(PieceKind.WARRIOR, a, None).enclosing_radius_mm
    )


def test_takes_known_bot_positions_first():
    cat = BoardPoint(100, 100)
    p = planner({C1: {BOT: warriors(cat)}})
    assert p.move(Move(C1, C2, 1))[0].source == cat


def test_bot_building_is_not_taken_as_a_cat():
    building, cat = BoardPoint(100, 100), BoardPoint(140, 100)
    p = planner({C1: {BOT: [PiecePosition(PieceKind.BUILDING, building), *warriors(cat)]}})
    assert p.move(Move(C1, C2, 1))[0].source == cat


def test_free_spot_avoids_other_pieces():
    p = planner()
    center = p.board[C2].center
    p.process(BoardObservation(positions={C2: {Faction.EYRIE: warriors(center)}}))
    spot = p.free_spot(C2)
    assert spot != center and GRASP.fits(p.map, PieceOnMap(PieceKind.WARRIOR, spot, None))


def test_free_spot_leaves_room_for_the_fingers():
    """Кіт у центрі між трьома сусідами вмістився б, але пальцям там місця немає: місце — інше,
    з вільного боку, і там пальці вже можна опустити."""
    c5 = ClearingId(5)
    p = planner()
    c = p.board[c5].center
    around = [BoardPoint(c.x + dx, c.y + dy) for dx, dy in ((30, 0), (-30, 0), (0, 30))]
    p.process(BoardObservation(positions={c5: {Faction.EYRIE: warriors(*around)}}))
    assert GRASP.fits(p.map, PieceOnMap(PieceKind.WARRIOR, c, None))
    spot = p.free_spot(c5)
    cat = PieceOnMap(PieceKind.WARRIOR, spot, None)
    assert spot != c
    assert GRASP.fits(p.map, cat) and GRASP.grasp_yaw(p.map, cat) is not None


def test_placed_pieces_take_space():
    p = planner()
    targets = [t.target for t in p.recruit(Recruit(C2, 3))]
    c = p.board[C2]
    for i, t in enumerate(targets):
        assert not any(overlap(t, other) for other in targets[:i] + targets[i + 1 :])
        assert math.dist((t.x, t.y), (c.center.x, c.center.y)) <= c.radius_mm


def test_taken_place_becomes_free():
    p = planner()
    center = p.board[C1].center
    p.recruit(Recruit(C1, 1))  # кіт у центр
    p.remove(C1, 1)  # забрали в запас
    assert p.free_spot(C1) == center


def test_recruit_comes_from_supply():
    assert planner().recruit(Recruit(C1, 1))[0].source == SUPPLY
