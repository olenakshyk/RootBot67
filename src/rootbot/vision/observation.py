"""BoardObservation — що vision повертає в app.

Зовнішній опис: docs/architecture.md -> vision -> observation.

`pieces` містить лише галявини, які було видно на кадрах (у тому числі порожні): при частковому
огляді Orchestrator оновлює тільки їх.

RecheckRequest — що детектору варто переглянути, щоб покращити спостереження;
як саме, вирішує Scanner.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rootbot.common.types import BoardPoint, ClearingId, Faction, PieceCounts, PieceKind, Pose
from rootbot.vision.board_mask import BoardMask


@dataclass(frozen=True)
class PiecePosition:
    """Де стоїть одна фігурка: її вид і точка основи в мм дошки."""

    kind: PieceKind
    point: BoardPoint


@dataclass
class BoardObservation:
    pieces: dict[ClearingId, dict[Faction, PieceCounts]] = field(default_factory=dict)
    keep_clearing: ClearingId | None = None  # де Keep (None, якщо не знайдено)
    # де стоїть кожна фігурка на галявині, Фортеця теж (з цього MovePlanner будує карту колізій)
    positions: dict[ClearingId, dict[Faction, list[PiecePosition]]] = field(default_factory=dict)
    # ПО з доріжки рахунку; кого немає — не прочитано
    scores: dict[Faction, int] = field(default_factory=dict)
    confidence: float = 0.0  # 0..1
    # де дошка в системі основи робота за цим оглядом; None — оцінити не вдалося
    # (docs/vision.md -> V1)
    board_pose: Pose | None = None


@dataclass(frozen=True)
class RecheckRequest:
    """Що переглянути ще раз і чому (Scanner обирає позу за причиною: інший кут, ближче, …)."""

    clearings: list[ClearingId]
    reason: str  # наприклад "not visible", "disagree", "low confidence", "after battles"
    uncovered: BoardMask | None = None  # для "not visible": яку частину дошки ще не видно
