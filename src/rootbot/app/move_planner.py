"""MovePlanner — дії бота -> конкретні переміщення фігурок (PieceMoveTask).

Зовнішній опис: docs/architecture.md -> app -> MovePlanner;
вимоги: docs/requirements/orchestrator.md.

Приклад: Move(3 -> 7, 2 воїни) -> яких саме двох котів узяти на галявині 3 і на які вільні місця
галявини 7 поставити.

Детектор каже, яка фігурка де стоїть (BoardObservation.positions: вид і точка). Ці фігурки
планувальник кладе на карту колізій (Map2D, docs/decisions/0009-collision-map.md), а чи вміщається
кіт і чи пролізуть пальці, каже GraspPlanner. Вільне місце — точка в колі галявини (центр і радіус
з мапи), найближча до центру, де кіт нікого не перекриває і де пальці схвату можна опустити,
нікого не зачепивши. Кут пальців для самого руху знаходить Manipulator. Котами бота вважаються
лише його воїни.
Планувальник пам'ятає заплановане: узяте місце звільняється, поставлене — займається, тож
наступні дії того самого ходу бачать актуальну дошку.

Якщо позиції котів не відомі, береться центр галявини: Manipulator уточнює місце кадром зблизька.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator

from rootbot.app.collisions.collision_service import CollisionService
from rootbot.app.collisions.grasp_planner import GraspPlanner
from rootbot.app.collisions.gripper_fingers import FingerGeometry, create_finger_geometry
from rootbot.app.collisions.map2d import Map2D
from rootbot.app.collisions.piece_on_map import PieceOnMap
from rootbot.common.types import BoardPoint, ClearingId, PieceKind
from rootbot.game.actions import Move, Recruit
from rootbot.game.board import Board
from rootbot.game.state import BOT
from rootbot.robot.manipulator import SUPPLY, PieceMoveTask
from rootbot.vision.observation import BoardObservation

log = logging.getLogger(__name__)

SPOT_STEP_MM = 5  # крок між кандидатами на вільне місце


class MovePlanner:
    def __init__(
        self,
        board: Board,
        score_track: list[BoardPoint],
        board_size_mm: tuple[float, float],
        fingers: FingerGeometry,
        grasp_margin_mm: float,
    ) -> None:
        self.board = board
        self.score_track = score_track  # клітинки доріжки рахунку 0..30, мм дошки
        self.board_size_mm = board_size_mm
        # кінчики пальців обраного схвату й зазор між пальцем і фігуркою
        self.grasp = GraspPlanner(CollisionService(), fingers, grasp_margin_mm)
        self.bot_positions: dict[ClearingId, list[BoardPoint]] = {}  # де коти бота
        self.map = Map2D(board_size_mm, [])  # де будь-які фігурки
        self._on_map: dict[ClearingId, list[PieceOnMap]] = {}  # фігурки карти по галявинах

    def process(
        self, observation: BoardObservation, clearings: list[ClearingId] | None = None
    ) -> None:
        """Хто де стоїть з огляду: усієї дошки або лише вказаних галявин."""
        if clearings is None:
            self.bot_positions, self.map, self._on_map = {}, Map2D(self.board_size_mm, []), {}
            clearings = list(observation.positions)
        for c in clearings:
            for piece in self._on_map.pop(c, []):
                self.map.pieces.remove(piece)
            here = observation.positions.get(c, {})
            # коти бота — лише воїни: будівлю чи жетон не беремо за кота
            self.bot_positions[c] = [
                pos.point for pos in here.get(BOT, []) if pos.kind == PieceKind.WARRIOR
            ]
            for positions in here.values():
                for pos in positions:
                    self._add(c, PieceOnMap(pos.kind, pos.point, None))  # поворот зір поки не дає

    def move(self, move: Move) -> list[PieceMoveTask]:
        return [PieceMoveTask(self._take(move.src), self._put(move.dst)) for _ in range(move.count)]

    def recruit(self, recruit: Recruit) -> list[PieceMoveTask]:
        return [PieceMoveTask(SUPPLY, self._put(recruit.clearing)) for _ in range(recruit.count)]

    def remove(self, clearing: ClearingId, count: int) -> list[PieceMoveTask]:
        """Втрати бота: воїни з галявини назад у запас."""
        return [PieceMoveTask(self._take(clearing), SUPPLY) for _ in range(count)]

    def score(self, old: int, new: int) -> list[PieceMoveTask]:
        """Жетон рахунку бота з клітинки old на new (понад 30 — на 30)."""
        if not self.score_track:
            log.warning("board.score_track_mm is not set: the score token is not moved")
            return []
        last = len(self.score_track) - 1
        old, new = min(old, last), min(new, last)
        if old == new:
            return []
        return [PieceMoveTask(self.score_track[old], self.score_track[new])]

    def free_spot(self, clearing: ClearingId) -> BoardPoint:
        """Найближче до центру місце галявини, де кіт нікого не перекриває і пальці схвату
        можна опустити, нікого не зачепивши."""
        c = self.board[clearing]
        for point in _candidates(c.center, c.radius_mm, SPOT_STEP_MM):
            cat = PieceOnMap(PieceKind.WARRIOR, point, None)
            if self.grasp.fits(self.map, cat) and self.grasp.grasp_yaw(self.map, cat) is not None:
                return point
        log.warning(f"clearing {clearing}: no free spot, placing at the center")
        return c.center

    def _take(self, clearing: ClearingId) -> BoardPoint:
        positions = self.bot_positions.get(clearing)
        point = positions.pop(0) if positions else self.board[clearing].center
        here = self._on_map.get(clearing, [])
        piece = next((p for p in here if p.center == point), None)
        if piece is not None:
            here.remove(piece)
            self.map.pieces.remove(piece)
        return point

    def _put(self, clearing: ClearingId) -> BoardPoint:
        point = self.free_spot(clearing)
        self.bot_positions.setdefault(clearing, []).append(point)
        self._add(clearing, PieceOnMap(PieceKind.WARRIOR, point, None))
        return point

    def _add(self, clearing: ClearingId, piece: PieceOnMap) -> None:
        self._on_map.setdefault(clearing, []).append(piece)
        self.map.pieces.append(piece)


def _candidates(center: BoardPoint, max_r: float, step: float) -> Iterator[BoardPoint]:
    """Кандидати на вільне місце: центр, потім кільця через `step` мм до `max_r`,
    на кожному кільці точки через ~`step` мм. Перший вільний = найближчий до центру."""
    yield center
    r = step
    while r <= max_r:
        n = max(int(2 * math.pi * r / step), 1)
        for i in range(n):
            angle = 2 * math.pi * i / n
            yield BoardPoint(center.x + r * math.cos(angle), center.y + r * math.sin(angle))
        r += step


def create_move_planner(cfg: dict, board: Board) -> MovePlanner:
    track = [BoardPoint(float(x), float(y)) for x, y in cfg["board"].get("score_track_mm", [])]
    width, height = cfg["board"]["size_mm"]
    return MovePlanner(
        board,
        track,
        (float(width), float(height)),
        create_finger_geometry(cfg),
        cfg["robot"]["grasp_margin_mm"],
    )
