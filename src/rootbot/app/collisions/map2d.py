"""Map2D — що стоїть на дошці (docs/decisions/0009-collision-map.md)."""

from __future__ import annotations

from dataclasses import dataclass

from rootbot.app.collisions.piece_on_map import PieceOnMap


@dataclass
class Map2D:
    """Що стоїть на дошці: розмір дошки й фігурки на ній.

    Лише дані, без логіки: растр і всі перевірки — у CollisionService. Хто викликає, сам додає
    й прибирає фігурки в списку `pieces`.
    """

    board_size_mm: tuple[float, float]  # (ширина вздовж X, висота вздовж Y)
    pieces: list[PieceOnMap]
