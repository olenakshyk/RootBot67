"""BoardObservation — що vision повертає в app.

Зовнішній опис: docs/architecture.md -> vision -> observation.

`pieces` і `positions` містять лише галявини, які було видно на кадрах (у тому числі
порожні): при частковому огляді Orchestrator оновлює тільки їх.

RecheckRequest — що детектору варто переглянути, щоб покращити спостереження;
як саме, вирішує Scanner.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from rootbot.common.types import (
    BoardPoint,
    BoardRect,
    ClearingId,
    Faction,
    PieceCounts,
    PieceKind,
    Pose,
)
from rootbot.vision.board_mask import BoardMask


@dataclass(frozen=True)
class PiecePosition:
    """Де стоїть одна фігурка: її вид і точка основи в мм дошки."""

    kind: PieceKind
    point: BoardPoint


@dataclass
class BoardObservation:
    pieces: dict[ClearingId, dict[Faction, PieceCounts]] = field(default_factory=dict)
    # галявина, де розпізнано Keep; None — Keep не знайдено або його галявину видно цілком без нього
    keep_clearing: ClearingId | None = None
    # де стоїть кожна фігурка на галявині, Фортеця теж (з цього Orchestrator будує BoardMap)
    positions: dict[ClearingId, dict[Faction, list[PiecePosition]]] = field(default_factory=dict)
    # ПО з доріжки рахунку; кого немає — не прочитано
    scores: dict[Faction, int] = field(default_factory=dict)
    confidence: float = 0.0  # 0..1
    # де дошка в системі основи робота за цим оглядом; None — оцінити не вдалося
    # (docs/vision.md -> V1)
    board_pose: Pose | None = None


class RecheckReason(Enum):
    """Чому галявини треба переглянути ще раз."""

    NOT_VISIBLE = "not visible"  # кадри ще не покривають ціль огляду
    DISAGREE = "disagree"  # кадри дають різну кількість фігурок на галявині
    LOW_CONFIDENCE = "low confidence"  # рамки з впевненістю нижче sure_confidence
    AFTER_BATTLES = "after battles"  # після битв: фігурки на галявинах змінились
    NEEDS_SCAN = "needs scan"  # планувальнику бракує даних про галявину
    SUPPLY = "supply"  # коти бота в запасі, поза дошкою (RecheckRequest.area)


@dataclass(frozen=True)
class RecheckRequest:
    """Що переглянути ще раз і чому (Scanner обирає позу за причинами: інший кут, ближче, …).

    `reasons` — усі причини запиту; як їх ураховувати, вирішує модуль, що обробляє запит."""

    clearings: list[ClearingId]
    reasons: list[RecheckReason]
    uncovered: BoardMask | None = None  # для NOT_VISIBLE: яку частину дошки ще не видно
    area: BoardRect | None = None  # для SUPPLY: де дивитися, мм дошки
