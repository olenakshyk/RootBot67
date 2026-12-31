# Спільні типи: масті, фракції, вид фігурки, ID галявин, кількість фігурок, карта наказу,
# точка й прямокутник на дошці (мм), поза в просторі (поворот + зсув).
# Це контракт між модулями (docs/architecture.md#common--спільні-типи): змінюємо лише через PR,
# який переглядають власники всіх модулів, що їх використовують.
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import NewType

import numpy as np
import numpy.typing as npt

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


@dataclass(frozen=True)
class BoardRect:
    """Прямокутник у системі координат дошки, мм; може лежати й поза дошкою (зона запасу)."""

    x0: float
    y0: float
    x1: float
    y1: float

    def contains(self, point: BoardPoint) -> bool:
        return self.x0 <= point.x <= self.x1 and self.y0 <= point.y <= self.y1

    def corners(self) -> list[BoardPoint]:
        xy = ((self.x0, self.y0), (self.x1, self.y0), (self.x1, self.y1), (self.x0, self.y1))
        return [BoardPoint(x, y) for x, y in xy]


@dataclass(frozen=True, eq=False)
class Pose:
    """Поза в просторі: поворот + зсув (тверде перетворення), матриця 4×4, мм.

    Поза B у системі A перетворює точку, задану в системі B, у систему A. Імена — `<що>_in_<де>`
    (docs/contributing.md -> Код): `arm_in_base` — фланець руки в системі основи робота; тоді
    `arm_in_base @ camera_in_arm` = `camera_in_base`, камера в системі основи.
    """

    matrix: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        """Власна копія матриці лише для читання: поза не змінюється ні через переданий масив,
        ні через .matrix / .rotation / .translation."""
        matrix = np.array(self.matrix, dtype=np.float64)
        if matrix.shape != (4, 4):
            raise ValueError(f"Pose: expected a 4x4 matrix, got {matrix.shape}")
        matrix.flags.writeable = False
        object.__setattr__(self, "matrix", matrix)

    @staticmethod
    def identity() -> Pose:
        return Pose(np.eye(4))

    @staticmethod
    def from_xyz_rpy(x: float, y: float, z: float, roll: float, pitch: float, yaw: float) -> Pose:
        """З x, y, z (мм) і roll, pitch, yaw (градуси), як віддає контролер xArm:
        поворот = Rz(yaw) · Ry(pitch) · Rx(roll)."""
        r, p, w = (math.radians(a) for a in (roll, pitch, yaw))
        rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
        ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
        rz = np.array([[math.cos(w), -math.sin(w), 0], [math.sin(w), math.cos(w), 0], [0, 0, 1]])
        m = np.eye(4)
        m[:3, :3] = rz @ ry @ rx
        m[:3, 3] = (x, y, z)
        return Pose(m)

    def to_xyz_rpy(self) -> tuple[float, float, float, float, float, float]:
        """Назад у x, y, z (мм), roll, pitch, yaw (градуси). При pitch = ±90° roll і yaw
        не розрізнити (gimbal lock): тоді roll = 0."""
        m = self.matrix
        pitch = math.asin(max(-1.0, min(1.0, -m[2, 0])))
        if abs(m[2, 0]) < 1 - 1e-9:
            roll = math.atan2(m[2, 1], m[2, 2])
            yaw = math.atan2(m[1, 0], m[0, 0])
        else:
            roll, yaw = 0.0, math.atan2(-m[0, 1], m[1, 1])
        x, y, z = (float(v) for v in m[:3, 3])
        return x, y, z, math.degrees(roll), math.degrees(pitch), math.degrees(yaw)

    @property
    def rotation(self) -> npt.NDArray[np.float64]:
        """3×3."""
        return self.matrix[:3, :3]

    @property
    def translation(self) -> npt.NDArray[np.float64]:
        """x, y, z, мм."""
        return self.matrix[:3, 3]

    def __matmul__(self, other: Pose) -> Pose:
        """Послідовність поз: `a @ b` — поза b, задана в системі a."""
        return Pose(self.matrix @ other.matrix)

    def inverse(self) -> Pose:
        """Обернена поза: якщо self — B у системі A, то результат — A у системі B."""
        m = np.eye(4)
        m[:3, :3] = self.rotation.T
        m[:3, 3] = -self.rotation.T @ self.translation
        return Pose(m)

    def apply(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        """Точку з системи B (мм) перевести в систему A."""
        p = self.rotation @ np.array([x, y, z]) + self.translation
        return float(p[0]), float(p[1]), float(p[2])
