"""MovePlanner: яких котів брати й куди ставити (вільне місце — за картою дошки BoardMap).

BoardMap тут змінюють хелпери scan і done — так само, як Orchestrator."""

import math
from dataclasses import asdict
from pathlib import Path

import pytest

from rootbot.app.collisions.board_map import BoardMap
from rootbot.app.collisions.collision_service import CollisionService
from rootbot.app.collisions.grasp_planner import GraspPlanner
from rootbot.app.collisions.gripper_fingers import FingerGeometry
from rootbot.app.move_planner import (
    SUPPLY,
    ClearingNeedsScan,
    MovePlanner,
    create_move_planner,
    supply_zone_of,
)
from rootbot.common.errors import FatalError
from rootbot.common.types import BoardPoint, BoardRect, ClearingId, Faction, PieceKind
from rootbot.game.actions import Move, Recruit
from rootbot.game.board import load_board
from rootbot.game.state import BOT
from rootbot.robot.manipulator import PieceMoveTask
from rootbot.vision.observation import BoardObservation, PiecePosition

AUTUMN = Path(__file__).resolve().parents[2] / "config" / "maps" / "autumn.yaml"
C1, C2 = ClearingId(1), ClearingId(2)
SUPPLY_SURFACE = -3
BOARD_MM = (600.0, 545.0)
FINGERS = FingerGeometry(tip_width_mm=18, tip_thickness_mm=22, max_opening_mm=70)
MARGIN = 3
MATCH_MM = 15
SPOT_STEP_MM = 5
YAW_STEP_DEG = 10
SIZES_MM = {kind: (16.5, 16.5) for kind in PieceKind}
GRASP = GraspPlanner(CollisionService(), FINGERS, MARGIN, YAW_STEP_DEG)
PACK_STEP_MM = 20  # сітка фігурок, щільніша за кота: між ними кіт не вміщається
SUPPLY_SPACING_MM = 30


def warriors(*points):
    return [PiecePosition(PieceKind.WARRIOR, point) for point in points]


def observation(positions, keeps=None):
    """Огляд галявин з positions і keeps: positions — точки воїнів по фракціях, keeps — точки
    Keep (фігурка бота)."""
    keeps = keeps or {}
    seen = {}
    for c in set(positions) | set(keeps):
        here = {faction: warriors(*points) for faction, points in positions.get(c, {}).items()}
        keep = [PiecePosition(PieceKind.KEEP, q) for q in keeps.get(c, [])]
        if keep:
            here[BOT] = here.get(BOT, []) + keep
        seen[c] = here
    return BoardObservation(positions=seen)


ZONE = BoardRect(-140, 100, 0, 300)
CATS = [BoardPoint(-100 + 35 * i, 120) for i in range(3)]


def planner(positions=None, cats=CATS, zone=ZONE):
    p = MovePlanner(
        load_board(AUTUMN),
        board_map(),
        [],
        FINGERS,
        MARGIN,
        SPOT_STEP_MM,
        YAW_STEP_DEG,
        MATCH_MM,
        SUPPLY_SPACING_MM,
        SUPPLY_SURFACE,
    )
    if cats is not None:  # None — запасу ще не шукали
        p.supply_zone = zone
        p.process_supply(cats)
    scan(p, observation(positions or {}))
    return p


def board_map():
    return BoardMap(BOARD_MM, SIZES_MM, MATCH_MM)


def scan(p, obs):
    """Огляд, як його подає Orchestrator: BoardMap.update, потім MovePlanner.process."""
    p.board_map.update(obs)
    p.process(obs)


def done(p, task):
    """Рука виконала task, як в Orchestrator: MovePlanner.done, потім BoardMap.move."""
    p.board_map.move(task, *p.done(task))


def on_map(p):
    """Центри всіх фігурок карти дошки, яку читає планувальник."""
    return [piece.center for piece in p.board_map.map2d.pieces]


def lands_free(p, point):
    """Кіт у point не перекриває жодної фігурки карти, і пальці схвату до нього опускаються."""
    cat = p.board_map.piece_at(PieceKind.WARRIOR, point)
    map2d = p.board_map.map2d
    return (
        cat not in map2d.pieces
        and GRASP.fits(map2d, cat)
        and GRASP.grasp_yaw(map2d, cat) is not None
    )


def overlap(a, b):
    cat = board_map().piece_at(PieceKind.WARRIOR, a)
    return math.dist((a.x, a.y), (b.x, b.y)) < 2 * cat.enclosing_radius_mm


def test_takes_known_bot_positions_first():
    cat = BoardPoint(100, 100)
    p = planner({C1: {BOT: [cat]}, C2: {}})
    assert p.move(Move(C1, C2, 1))[0].source == cat


def test_bot_building_is_not_taken_as_a_cat():
    building, cat = BoardPoint(100, 100), BoardPoint(140, 100)
    p = planner({C2: {}})
    here = {BOT: [PiecePosition(PieceKind.BUILDING, building), *warriors(cat)]}
    scan(p, BoardObservation(positions={C1: here}))
    assert p.move(Move(C1, C2, 1))[0].source == cat


def test_full_scan_keeps_unseen_clearings():
    old_c1, old_c2, new_c2 = BoardPoint(50, 50), BoardPoint(310, 40), BoardPoint(320, 45)
    p = planner({C1: {BOT: [old_c1]}, C2: {BOT: [old_c2]}})
    scan(p, observation({C2: {BOT: [new_c2]}}))
    assert p.remove(C1, 1)[0].source == old_c1
    assert p.remove(C2, 1)[0].source == new_c2


def test_full_scan_keeps_planned_spots_of_unseen_clearings():
    p = planner({C1: {}})
    task = p.recruit(Recruit(C1, 1))[0]
    done(p, task)
    scan(p, observation({C2: {}}))
    assert p.remove(C1, 1)[0].source == task.target


def test_take_without_known_position_raises():
    p = planner({C1: {BOT: [BoardPoint(50, 50)]}, C2: {}})
    with pytest.raises(ClearingNeedsScan) as error:
        p.move(Move(C1, C2, 2))
    assert error.value.clearing == C1
    with pytest.raises(ClearingNeedsScan) as error:
        p.remove(C2, 1)
    assert error.value.clearing == C2


def test_put_on_unscanned_clearing_raises():
    p = planner({C1: {BOT: [BoardPoint(50, 50)]}})
    with pytest.raises(ClearingNeedsScan) as error:
        p.recruit(Recruit(C2, 1))
    assert error.value.clearing == C2
    with pytest.raises(ClearingNeedsScan):
        p.free_spot(C2)


def test_move_to_unscanned_clearing_changes_nothing():
    cat = BoardPoint(50, 50)
    p = planner({C1: {BOT: [cat]}}, cats=None)
    with pytest.raises(ClearingNeedsScan) as error:
        p.move(Move(C1, C2, 1))
    assert error.value.clearing == C2
    assert p.bot_positions == {C1: [cat]} and on_map(p) == [cat] and p.goals == []


def test_planning_keeps_picture_until_done():
    cat = BoardPoint(50, 50)
    p = planner({C1: {BOT: [cat]}, C2: {}}, cats=None)
    tasks = p.move(Move(C1, C2, 1))
    assert p.goals == tasks
    assert p.bot_positions == {C1: [cat], C2: []} and on_map(p) == [cat]
    assert p.done(tasks[0]) == (C1, C2)
    p.board_map.move(tasks[0], C1, C2)
    target = tasks[0].target
    assert p.goals == []
    assert p.bot_positions == {C1: [], C2: [target]} and on_map(p) == [target]


def test_pending_source_is_not_taken_again():
    cats = [BoardPoint(50, 50), BoardPoint(90, 50)]
    p = planner({C1: {BOT: cats}, C2: {}})
    first = p.move(Move(C1, C2, 1))[0]
    second = p.remove(C1, 1)[0]
    assert {first.source, second.source} == set(cats)
    with pytest.raises(ClearingNeedsScan):
        p.move(Move(C1, C2, 1))


def test_pending_targets_stay_taken_across_calls():
    p = planner({C2: {}})
    first = p.recruit(Recruit(C2, 1))[0].target
    second = p.recruit(Recruit(C2, 1))[0].target
    assert not overlap(second, first)


def test_drop_goals_forgets_pending_moves():
    p = planner({C1: {}})
    p.recruit(Recruit(C1, 1))
    p.drop_goals()
    assert p.goals == [] and p.free_spot(C1) == p.board[C1].center


def test_shifted_pending_source_is_matched():
    cat, shifted = BoardPoint(50, 50), BoardPoint(53, 48)
    p = planner({C1: {BOT: [cat]}, C2: {}})
    task = p.move(Move(C1, C2, 1))[0]
    scan(p, observation({C1: {BOT: [shifted]}}))
    with pytest.raises(ClearingNeedsScan):
        p.remove(C1, 1)
    done(p, task)
    assert p.bot_positions[C1] == [] and on_map(p) == [task.target]
    assert p.bot_positions[C2] == [task.target]


def test_score_goal_is_done():
    track = [[10.0 * i, 400.0] for i in range(31)]
    p = create_move_planner(config(track), load_board(AUTUMN), board_map())
    task = p.score(3, 5)[0]
    assert p.goals == [task]
    assert p.done(task) == (None, None)
    assert p.goals == []


def test_done_with_unknown_task_raises():
    p = planner({C1: {}})
    with pytest.raises(ValueError):
        p.done(PieceMoveTask(BoardPoint(-50, 50), p.board[C1].center))


def test_clearing_seen_empty_is_known():
    p = planner({C2: {}})
    assert len(p.recruit(Recruit(C2, 1))) == 1


def test_free_spot_avoids_other_pieces():
    p = planner()
    center = p.board[C2].center
    scan(p, observation({C2: {Faction.EYRIE: [center]}}))
    spot = p.free_spot(C2)
    assert spot != center and lands_free(p, spot)


def test_free_spot_leaves_room_for_the_fingers():
    """Кіт у центрі між трьома сусідами вмістився б, але пальцям там місця немає: місце — інше,
    з вільного боку, і там пальці вже можна опустити."""
    c5 = ClearingId(5)
    p = planner()
    c = p.board[c5].center
    around = [BoardPoint(c.x + dx, c.y + dy) for dx, dy in ((30, 0), (-30, 0), (0, 30))]
    scan(p, observation({c5: {Faction.EYRIE: around}}))
    assert GRASP.fits(p.board_map.map2d, p.board_map.piece_at(PieceKind.WARRIOR, c))
    spot = p.free_spot(c5)
    assert spot != c and lands_free(p, spot)


def test_free_spot_avoids_keep():
    p = planner()
    keep = p.board[C2].center
    scan(p, observation({C2: {}}, keeps={C2: [keep]}))
    targets = [t.target for t in p.recruit(Recruit(C2, 3))]
    assert all(lands_free(p, t) for t in targets)


def test_free_spot_avoids_enemy_and_keep():
    p = planner()
    c = p.board[C2].center
    keep, enemy = BoardPoint(c.x + 10, c.y), BoardPoint(c.x - 15, c.y + 10)
    scan(p, observation({C2: {Faction.EYRIE: [enemy]}}, keeps={C2: [keep]}))
    assert lands_free(p, p.free_spot(C2))


def clearance(point, others):
    return min(math.dist((point.x, point.y), (q.x, q.y)) for q in others)


def packed(center, reach):
    n = math.ceil(reach / PACK_STEP_MM)
    nodes = (
        BoardPoint(center.x + i * PACK_STEP_MM, center.y + j * PACK_STEP_MM)
        for i in range(-n, n + 1)
        for j in range(-n, n + 1)
    )
    return [q for q in nodes if math.dist((q.x, q.y), (center.x, center.y)) <= reach]


def test_packed_clearing_gives_spot_just_outside_it():
    p = planner()
    c = p.board[C2]
    scan(p, observation({C2: {Faction.EYRIE: packed(c.center, c.radius_mm)}}))
    spot = p.free_spot(C2)
    own = math.dist((spot.x, spot.y), (c.center.x, c.center.y))
    assert own > c.radius_mm and lands_free(p, spot)
    assert 0 <= spot.x <= BOARD_MM[0] and 0 <= spot.y <= BOARD_MM[1]
    for other in p.board.clearings.values():
        if other.id != C2:
            assert own < math.dist((spot.x, spot.y), (other.center.x, other.center.y))


def test_packed_surroundings_give_least_crowded_spot():
    """Фігурки щільно до 200 мм від центру: це вся частина дошки, найближча до галявини 2."""
    p = planner()
    c = p.board[C2]
    pieces = packed(c.center, 200)
    scan(p, observation({C2: {Faction.EYRIE: pieces}}))
    spot = p.free_spot(C2)
    assert spot != c.center and not lands_free(p, spot)
    assert clearance(c.center, pieces) < clearance(spot, pieces)
    assert math.dist((spot.x, spot.y), (c.center.x, c.center.y)) <= c.radius_mm


def test_placed_pieces_take_space():
    p = planner({C2: {}})
    targets = [t.target for t in p.recruit(Recruit(C2, 3))]
    c = p.board[C2]
    for i, t in enumerate(targets):
        assert not any(overlap(t, other) for other in targets[:i] + targets[i + 1 :])
        assert math.dist((t.x, t.y), (c.center.x, c.center.y)) <= c.radius_mm


def test_taken_place_becomes_free():
    p = planner({C1: {}})
    center = p.board[C1].center
    done(p, p.recruit(Recruit(C1, 1))[0])  # кіт у центр
    done(p, p.remove(C1, 1)[0])  # забрали в запас
    assert p.free_spot(C1) == center


# --- запас ---


def test_supply_zone_is_the_largest_group_with_margin_cut_at_the_board():
    group = [BoardPoint(-30, 200), BoardPoint(-80, 200), BoardPoint(-80, 250)]  # ланцюжком
    lone = [BoardPoint(-100, 20), BoardPoint(-140, 400)]
    zone = supply_zone_of([lone[0], *group, lone[1]], gap_mm=60, margin_mm=50)
    assert zone == BoardRect(-130, 150, 0, 300)  # праворуч -30 + 50 обрізано краєм дошки
    assert not any(zone.contains(cat) for cat in lone)


def test_no_cats_no_supply_zone():
    assert supply_zone_of([], gap_mm=60, margin_mm=50) is None


def test_recruit_takes_the_cat_with_the_most_space_and_it_leaves_the_supply():
    crowded = [BoardPoint(-100, 120), BoardPoint(-80, 120), BoardPoint(-60, 120)]
    free = BoardPoint(-60, 250)
    p = planner({C1: {}}, cats=[*crowded, free])
    task = p.recruit(Recruit(C1, 1))[0]
    assert (task.source, task.target) == (free, p.board[C1].center)
    done(p, task)
    assert p.bot_positions[SUPPLY] == crowded and p.supply_zone == ZONE


def test_losses_go_to_free_spots_of_the_supply():
    cats = [BoardPoint(50, 50 + 40 * i) for i in range(3)]
    p = planner({C1: {BOT: cats}})
    tasks = p.remove(C1, 3)
    spots = [task.target for task in tasks]
    for i, spot in enumerate(spots):
        assert ZONE.contains(spot) and far_enough(spot, CATS + spots[:i])
    for task in tasks:
        done(p, task)
    assert p.bot_positions[SUPPLY] == CATS + spots


def test_supply_ends_are_on_the_supply_surface_board_ends_on_the_board():
    p = planner({C1: {BOT: [BoardPoint(50, 50), BoardPoint(50, 120)]}, C2: {}})
    recruit = p.recruit(Recruit(C1, 1))[0]
    assert (recruit.source_surface_mm, recruit.target_surface_mm) == (SUPPLY_SURFACE, 0)
    loss = p.remove(C1, 1)[0]
    assert (loss.source_surface_mm, loss.target_surface_mm) == (0, SUPPLY_SURFACE)
    move = p.move(Move(C1, C2, 1))[0]
    assert (move.source_surface_mm, move.target_surface_mm) == (0, 0)


def test_supply_without_enough_cats_or_space_asks_for_a_scan_and_plans_nothing():
    p = planner({C1: {BOT: [BoardPoint(50, 50)]}}, cats=[BoardPoint(-20, 20)], zone=ZONE)
    with pytest.raises(ClearingNeedsScan, match="supply: 1 known bot piece positions, 2 needed"):
        p.recruit(Recruit(C1, 2))
    p.supply_zone = BoardRect(-40, 0, 0, 40)  # кіт посередині: більше ніхто не стане
    with pytest.raises(ClearingNeedsScan, match="supply: 0 free spots") as error:
        p.remove(C1, 1)
    assert error.value.clearing == SUPPLY and p.goals == []


def far_enough(point, others):
    """point не ближче за SUPPLY_SPACING_MM до жодної з others."""
    return all(point.distance_to(q) >= SUPPLY_SPACING_MM for q in others)


def config(score_track):
    board = {"size_mm": list(BOARD_MM), "score_track_mm": score_track}
    robot = {
        "gripper": "mock",
        "gripper_fingers": {"mock": asdict(FINGERS)},
        "grasp_margin_mm": MARGIN,
        "plan_margin_mm": MARGIN,
        "plan_spot_step_mm": SPOT_STEP_MM,
        "grasp_yaw_step_deg": YAW_STEP_DEG,
    }
    return {
        "board": board,
        "game": {"win_points": 30},
        "robot": robot,
        "supply": {"spacing_mm": SUPPLY_SPACING_MM, "surface_mm": SUPPLY_SURFACE},
        "vision": {"merge_mm": MATCH_MM},
    }


@pytest.mark.parametrize("score_track", [[], None])
def test_no_score_track_leaves_token_in_place(score_track):
    p = create_move_planner(config(score_track), load_board(AUTUMN), board_map())
    assert p.score(3, 5) == []


def test_full_score_track_moves_token():
    track = [[10.0 * i, 400.0] for i in range(31)]
    p = create_move_planner(config(track), load_board(AUTUMN), board_map())
    task = p.score(3, 5)[0]
    assert (task.source, task.target) == (BoardPoint(30, 400), BoardPoint(50, 400))


def test_short_score_track_is_fatal():
    track = [[10.0 * i, 400.0] for i in range(20)]
    with pytest.raises(FatalError):
        create_move_planner(config(track), load_board(AUTUMN), board_map())
