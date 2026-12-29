"""BoardMap: фігурки з огляду по галявинах і перенесення кота після вдалого руху руки."""

import pytest

from rootbot.app.collisions.board_map import BoardMap, create_board_map
from rootbot.app.collisions.piece_on_map import PieceOnMap
from rootbot.common.errors import FatalError
from rootbot.common.types import BoardPoint, ClearingId, Faction, PieceKind
from rootbot.game.state import BOT
from rootbot.robot.manipulator import PieceMoveTask
from rootbot.vision.observation import BoardObservation, PiecePosition

C1, C2 = ClearingId(1), ClearingId(2)
SUPPLY_SPOT = BoardPoint(-50, 200)  # місце в запасі на столі, поза дошкою
BOARD_MM = (570.0, 440.0)
MATCH_MM = 15
SIZES_MM = {kind: (16.0, 16.0) for kind in PieceKind} | {PieceKind.KEEP: (17.0, 18.0)}


def cat(point):
    return PieceOnMap(PieceKind.WARRIOR, point, None, SIZES_MM[PieceKind.WARRIOR])


def observation(positions):
    """Огляд галявин з positions: точки воїнів по фракціях."""
    return BoardObservation(
        positions={
            c: {
                faction: [PiecePosition(PieceKind.WARRIOR, q) for q in points]
                for faction, points in here.items()
            }
            for c, here in positions.items()
        }
    )


def board_map(positions=None):
    m = BoardMap(BOARD_MM, SIZES_MM, MATCH_MM)
    m.update(observation(positions or {}))
    return m


def centers(m):
    return [piece.center for piece in m.map2d.pieces]


def test_update_puts_every_seen_piece_on_the_map():
    keep, bot, enemy = BoardPoint(50, 50), BoardPoint(80, 50), BoardPoint(300, 40)
    m = BoardMap(BOARD_MM, SIZES_MM, MATCH_MM)
    here = {BOT: [PiecePosition(PieceKind.KEEP, keep), PiecePosition(PieceKind.WARRIOR, bot)]}
    m.update(
        BoardObservation(
            positions={C1: here, C2: {Faction.EYRIE: [PiecePosition(PieceKind.WARRIOR, enemy)]}}
        )
    )
    assert m.pieces_on(C1) == [
        PieceOnMap(PieceKind.KEEP, keep, None, SIZES_MM[PieceKind.KEEP]),
        cat(bot),
    ]
    assert m.pieces_on(C2) == [cat(enemy)]
    assert m.map2d.board_size_mm == BOARD_MM and centers(m) == [keep, bot, enemy]


def test_update_replaces_only_seen_clearings():
    old_c1, old_c2, new_c2 = BoardPoint(50, 50), BoardPoint(310, 40), BoardPoint(320, 45)
    m = board_map({C1: {BOT: [old_c1]}, C2: {BOT: [old_c2]}})
    m.update(observation({C2: {Faction.EYRIE: [new_c2]}}))
    assert m.pieces_on(C1) == [cat(old_c1)] and m.pieces_on(C2) == [cat(new_c2)]
    assert sorted(centers(m), key=lambda q: q.x) == [old_c1, new_c2]


def test_update_of_named_clearings_marks_them_scanned():
    m = board_map()
    assert not m.scanned(C2)
    m.update(observation({}), [C2])
    assert m.scanned(C2) and m.pieces_on(C2) == []


def test_move_carries_the_cat_between_clearings():
    source, target = BoardPoint(50, 50), BoardPoint(310, 40)
    m = board_map({C1: {BOT: [source]}, C2: {}})
    m.move(PieceMoveTask(source, target), C1, C2)
    assert m.pieces_on(C1) == [] and m.pieces_on(C2) == [cat(target)]
    assert centers(m) == [target]


def test_move_matches_a_shifted_cat():
    seen, picked = BoardPoint(50, 50), BoardPoint(53, 48)
    m = board_map({C1: {BOT: [seen]}})
    m.move(PieceMoveTask(picked, SUPPLY_SPOT), C1, None)
    assert m.pieces_on(C1) == [] and centers(m) == []


def test_move_takes_the_nearest_cat():
    near, far = BoardPoint(52, 50), BoardPoint(62, 50)
    m = board_map({C1: {BOT: [far, near]}})
    m.move(PieceMoveTask(BoardPoint(50, 50), SUPPLY_SPOT), C1, None)
    assert m.pieces_on(C1) == [cat(far)]


def test_move_keeps_pieces_farther_than_match_mm():
    far = BoardPoint(50 + MATCH_MM + 1, 50)
    m = board_map({C1: {BOT: [far]}})
    m.move(PieceMoveTask(BoardPoint(50, 50), SUPPLY_SPOT), C1, None)
    assert m.pieces_on(C1) == [cat(far)]


def test_move_from_supply_adds_a_cat():
    target = BoardPoint(310, 40)
    m = board_map({C2: {}})
    m.move(PieceMoveTask(SUPPLY_SPOT, target), None, C2)
    assert m.pieces_on(C2) == [cat(target)]


def test_score_track_move_leaves_the_map():
    cell = BoardPoint(30, 400)
    m = board_map({C1: {BOT: [cell]}})
    m.move(PieceMoveTask(cell, BoardPoint(50, 400)), None, None)
    assert centers(m) == [cell]


def test_pieces_on_gives_a_copy():
    m = board_map({C1: {BOT: [BoardPoint(50, 50)]}})
    m.pieces_on(C1).clear()
    assert len(m.pieces_on(C1)) == 1


def config(piece_sizes):
    return {
        "board": {"size_mm": [570, 440], "piece_sizes_mm": piece_sizes},
        "vision": {"merge_mm": MATCH_MM},
    }


def test_board_map_from_config():
    m = create_board_map(config({kind.value: list(size) for kind, size in SIZES_MM.items()}))
    assert m.map2d.board_size_mm == BOARD_MM and m.match_mm == MATCH_MM
    assert m.piece_sizes_mm == SIZES_MM
    assert m.map2d.pieces == [] and not m.scanned(C1)


def test_piece_kind_without_a_size_fails_at_start():
    with pytest.raises(FatalError, match="keep"):
        create_board_map(
            config({kind.value: [16, 16] for kind in PieceKind if kind.value != "keep"})
        )
