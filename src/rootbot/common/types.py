# Спільні типи: масті, фракції, вид фігурки, ID галявин, кількість фігурок, карта наказу,
# точка на дошці (мм).
# Це контракт між модулями (docs/architecture.md#common--спільні-типи): змінюємо лише через PR,
# який переглядають власники всіх модулів, що їх використовують.
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import NewType

ClearingId = NewType("ClearingId", int)  # номер галявини на мапі, 1..12


class Suit(Enum):
    FOX = "fox"
    RABBIT = "rabbit"
    MOUSE = "mouse"
    BIRD = "bird"  # лише в картах, галявин такої масті немає
    ANY = "any"  # «?» у вартості крафту: символ будь-якої масті; масті карти такої немає


class Faction(Enum):
    MARQUISE_BOT = "marquise_bot"  # бот (Механічна Маркіза) грає фігурками Маркізи де Кіт
    EYRIE = "eyrie"
    ALLIANCE = "alliance"
    VAGABOND = "vagabond"
    RIVERFOLK = "riverfolk"
    LIZARDS = "lizards"


class BonusReason(Enum):
    """За що бот отримує ПО між ходами за сигналом оператора (камера цього не бачить)."""

    CARD_GIVEN = "card_given"  # Poor Manual Dexterity: гравець мав би дати боту карту
    BRUTAL_TACTICS = "brutal_tactics"  # гравець в атаці на бота скинув Brutal Tactics
    STAND_AND_DELIVER = "stand_and_deliver"  # гравець зіграв проти бота Stand and Deliver!


class PieceKind(Enum):
    """Вид фігурки, який розпізнає зір."""

    WARRIOR = "warrior"
    BUILDING = "building"
    TOKEN = "token"
    PAWN = "pawn"  # фігурка Бродяги
    KEEP = "keep"  # Фортеця котів (жетон)
    SCORE = "score"  # маркер на доріжці рахунку
    DIE = "die"


@dataclass
class PieceCounts:
    """Фігурки однієї фракції на одній галявині."""

    warriors: int = 0  # панування = warriors + buildings,
    buildings: int = 0  # «найбільше ворожих фігурок» = усе разом
    tokens: int = 0
    pawn: int = 0  # Бродяга (Vagabond)


CARD_SUITS = (Suit.FOX, Suit.RABBIT, Suit.MOUSE, Suit.BIRD)  # масть карти
CRAFT_SUITS = (Suit.FOX, Suit.RABBIT, Suit.MOUSE, Suit.ANY)  # символи вартості крафту
CLEARING_CRAFT_SUITS = (Suit.FOX, Suit.RABBIT, Suit.MOUSE)  # символи вартості крафту без «?»
MAX_CRAFT_COST = 4  # найбільша вартість крафту в колоді: 4 × «?»


def craft_cost_in_deck(cost: tuple[Suit, ...]) -> bool:
    """Чи є в колоді карта з такою вартістю крафту (порядок символів неважливий).

    Буває: немає вартості; 1–3 символи однієї масті галявин; по одному символу кожної масті
    галявин; 4 × «?».
    """
    if not cost or cost == (Suit.ANY,) * MAX_CRAFT_COST:
        return True
    if len(cost) == len(CLEARING_CRAFT_SUITS) and set(cost) == set(CLEARING_CRAFT_SUITS):
        return True
    return len(cost) < MAX_CRAFT_COST and len(set(cost)) == 1 and cost[0] in CLEARING_CRAFT_SUITS


@dataclass(frozen=True)
class OrderCard:
    suit: Suit
    craft_cost: tuple[Suit, ...]  # порожній кортеж означає «немає вартості крафту»

    def __post_init__(self) -> None:
        if self.suit not in CARD_SUITS:
            raise ValueError(f"card suit must be one of {[s.value for s in CARD_SUITS]}")
        if any(s not in CRAFT_SUITS for s in self.craft_cost):
            raise ValueError(f"craft cost symbols must be in {[s.value for s in CRAFT_SUITS]}")
        if not craft_cost_in_deck(self.craft_cost):
            cost = ", ".join(s.value for s in self.craft_cost)
            raise ValueError(f"no card in the deck has craft cost {cost}: check the circles")


@dataclass(frozen=True)
class BoardPoint:
    """Точка в системі координат дошки, мм (docs/calibration.md#системи-координат)."""

    x: float
    y: float

    def distance_to(self, other: BoardPoint) -> float:
        """Відстань до іншої точки, мм."""
        return math.dist((self.x, self.y), (other.x, other.y))
