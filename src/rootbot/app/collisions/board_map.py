"""BoardMap — що де стоїть на дошці зараз: фігурки по галявинах і карта колізій з них.

Рішення: docs/decisions/0009-collision-map.md.

Власник і єдиний, хто її змінює, — Orchestrator, на дві події:
1. огляд -> update(observation): фігурки галявин, які бачив огляд, замість відомих досі;
2. вдале переміщення руки -> move(task, ...): кота прибрано з джерела й поставлено в ціль.
Після невдалого переміщення карта лишається як була, і повтор кроку йде за старою картою;
повторний огляд його галявин (-> update) заплановано: #111.

MovePlanner її читає: map2d — для GraspPlanner, scanned і pieces_on — що відомо про галявину.

Огляд оновлює лише галявини, які бачив; решта галявин зберігає відомі місця. Поворот фігурок зір
поки не дає: rotation_deg None.
"""

from __future__ import annotations

import logging

from rootbot.app.collisions.map2d import Map2D
from rootbot.app.collisions.piece_on_map import PieceOnMap, create_piece_sizes
from rootbot.common.types import BoardPoint, ClearingId, PieceKind
from rootbot.robot.manipulator import PieceMoveTask
from rootbot.vision.observation import BoardObservation

log = logging.getLogger(__name__)


class BoardMap:
    def __init__(
        self,
        board_size_mm: tuple[float, float],
        piece_sizes_mm: dict[PieceKind, tuple[float, float]],
        match_mm: float,
    ) -> None:
        self._map2d = Map2D(board_size_mm, [])  # де будь-які фігурки, з Keep
        self._on_map: dict[ClearingId, list[PieceOnMap]] = {}  # фігурки карти по галявинах
        self.piece_sizes_mm = piece_sizes_mm  # основа кожного виду (board.piece_sizes_mm)
        # та сама фігурка в різних оглядах: точки ближче за це (vision.merge_mm)
        self.match_mm = match_mm

    @property
    def map2d(self) -> Map2D:
        """Карта колізій: розмір дошки й усі відомі фігурки."""
        return self._map2d

    def update(
        self, observation: BoardObservation, clearings: list[ClearingId] | None = None
    ) -> None:
        """Фігурки галявин, які бачив огляд: усіх з observation.positions або лише вказаних
        clearings — замість відомих досі. Інші галявини зберігають відомі місця."""
        if clearings is None:
            clearings = list(observation.positions)
        for c in clearings:
            for piece in self._on_map.pop(c, []):
                self._map2d.pieces.remove(piece)
            self._on_map[c] = []
            for positions in observation.positions.get(c, {}).values():
                for pos in positions:
                    self._add(c, self.piece_at(pos.kind, pos.point))

    def move(
        self, task: PieceMoveTask, source: ClearingId | None, target: ClearingId | None
    ) -> None:
        """Рука виконала task: на галявині source прибрано кота, найближчого до task.source в
        межах match_mm (огляд міг трохи зсунути ту саму фігурку), на галявині target з'являється
        кіт у task.target. None — кінець поза галявинами: запас або доріжка рахунку."""
        if source is not None and isinstance(task.source, BoardPoint):
            self._release(source, task.source)
        if target is not None and isinstance(task.target, BoardPoint):
            self._add(target, self.piece_at(PieceKind.WARRIOR, task.target))

    def piece_at(self, kind: PieceKind, point: BoardPoint) -> PieceOnMap:
        """Фігурка виду kind з центром у point, з розмірами її виду; поворот невідомий (зір його
        поки не дає). Карту не змінює."""
        return PieceOnMap(kind, point, None, self.piece_sizes_mm[kind])

    def scanned(self, clearing: ClearingId) -> bool:
        """Галявину покрив хоч один огляд (побачена порожньою теж)."""
        return clearing in self._on_map

    def pieces_on(self, clearing: ClearingId) -> list[PieceOnMap]:
        """Відомі фігурки галявини clearing (копія списку)."""
        return list(self._on_map.get(clearing, []))

    def _release(self, clearing: ClearingId, point: BoardPoint) -> None:
        """Прибирає з галявини кота, найближчого до point у межах match_mm."""
        here = self._on_map.get(clearing, [])
        near = [
            piece
            for piece in here
            if piece.kind == PieceKind.WARRIOR and piece.center.distance_to(point) <= self.match_mm
        ]
        cat = min(near, key=lambda piece: piece.center.distance_to(point), default=None)
        if cat is None:
            log.debug(f"clearing {clearing}: no piece near the moved one to release")
            return
        here.remove(cat)
        self._map2d.pieces.remove(cat)

    def _add(self, clearing: ClearingId, piece: PieceOnMap) -> None:
        self._on_map.setdefault(clearing, []).append(piece)
        self._map2d.pieces.append(piece)


def create_board_map(cfg: dict) -> BoardMap:
    """Порожня BoardMap з config: розмір дошки (board.size_mm), розміри фігурок
    (board.piece_sizes_mm) і vision.merge_mm."""
    width, height = cfg["board"]["size_mm"]
    return BoardMap(
        (float(width), float(height)), create_piece_sizes(cfg), cfg["vision"]["merge_mm"]
    )
