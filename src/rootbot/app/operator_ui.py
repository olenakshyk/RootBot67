"""OperatorServer — зв'язок із застосунком оператора (ADR 0006): сигнали туди, статус бота назад.

Зовнішній опис: docs/architecture.md -> app -> OperatorServer;
вимоги: docs/requirements/operator-server.md.

Як влаштовано: FastAPI (uvicorn, app/operator_api.py) працює у фоновому потоці, Orchestrator —
у головному.
Сигнали: методи-обробники кладуть їх у queue.Queue (потокобезпечна),
Orchestrator бере next_signal().
Статус для застосунку: BotStatus під threading.Lock; Orchestrator оновлює set_status(),
застосунок читає current_state().

Сигнали, які згодом замінить робот, позначені AUT-n: docs/autonomy.md.

Тут немає нічого про HTTP: обробники в operator_api.py лише викликають методи нижче,
тож у тестах Orchestrator сигнали можна подавати напряму.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field, replace
from typing import Any

from rootbot.common.types import ClearingId, Faction, OrderCard


@dataclass(frozen=True)
class YourTurn:
    """«Хід бота»: почати хід або продовжити після допомоги людини (тимчасово: AUT-4, AUT-7)."""


@dataclass(frozen=True)
class EndGame:
    """Кінець партії (оператор вирішив або хтось переміг; тимчасово: AUT-6)."""


@dataclass(frozen=True)
class NewGame:
    """«Play again» після кінця гри: люди розставили дошку заново, бот починає нову партію."""


@dataclass(frozen=True)
class CardGiven:
    """Гравець мав би дати боту карту (Poor Manual Dexterity): бот отримує ПО (тимчасово: AUT-5)."""


@dataclass(frozen=True)
class BrutalTactics:
    """Гравець напав на бота й скинув Brutal Tactics (+1 влучання): бот отримує ПО. Бій іде в хід
    людей, камера карти не бачить."""


@dataclass(frozen=True)
class StandAndDeliver:
    """Гравець зіграв проти бота Stand and Deliver!: бере верхню карту колоди (руки в бота немає),
    а бот отримує ПО. Камера карти не бачить."""


@dataclass(frozen=True)
class KeepRemoved:
    """Keep знищено під час ходу людини (тимчасово: AUT-13).

    Камера не відрізняє «Keep знято» від «Keep не побачила», тому без сигналу бот пам'ятає старий.
    """


@dataclass(frozen=True)
class OrderCardRevealed:
    """Відкрита карта наказу. Тимчасово її вводить людина (AUT-1)."""

    card: OrderCard


@dataclass(frozen=True)
class DiceRolled:
    """Результат кидка двох кубиків бою (0..3). Тимчасово кидає людина (AUT-2, AUT-3)."""

    rolls: tuple[int, int]
    vagabond_swords: int | None = None  # непошкоджені мечі, якщо захищається Бродяга
    armorers: bool = False  # захисник скинув Armorers: влучання від кубика по ньому скасовано
    sappers: bool = False  # захисник скинув Sappers: +1 влучання по боту


Signal = (
    YourTurn
    | EndGame
    | NewGame
    | CardGiven
    | BrutalTactics
    | StandAndDeliver
    | KeepRemoved
    | OrderCardRevealed
    | DiceRolled
)


@dataclass(frozen=True)
class BattleInfo:
    """Бій, для якого бот чекає кубики: застосунок питає мечі Бродяги, лише якщо захищається він."""

    clearing: ClearingId
    defender: Faction


@dataclass(frozen=True)
class Notice:
    """Повідомлення бота людям, яке застосунок показує seconds секунд, поки бот чекає.

    kind: "birdsong" — бот оглянув дошку на Світанку й нарахував собі points ПО
    за галявини clearings.
    """

    kind: str
    points: int
    clearings: tuple[ClearingId, ...]
    seconds: float


@dataclass(frozen=True)
class BotStatus:
    """Що застосунок показує оператору."""

    step: str = "starting"  # що бот робить зараз
    # чого чекає від людини: "your_turn", "order_card", "dice", "new_game" (після кінця гри)
    waiting_for: str | None = None
    scores: dict[Faction, int] = field(default_factory=dict)
    message: str = ""  # що зробити людям (зняти фігурки, добрати карти)
    error: str | None = None  # остання помилка, якщо потрібна допомога
    battle: BattleInfo | None = None  # поточний бій, поки waiting_for == "dice"
    keep_destroyed: bool = False  # Keep не відбудовують: застосунок ховає кнопку «Keep знищено»
    winner: Faction | None = None  # хто набрав win_points (None, якщо гру завершив оператор)
    notice: Notice | None = None  # повідомлення бота (наприклад, ПО на Світанку), поки бот чекає
    # поки waiting_for == "order_card": скільки карт Розкладу ще не відкрито в цьому ході
    # (менше за schedule_size — День почався заново, бо попередня карта була без вартості крафту)
    cards_left: int | None = None


class OperatorServer:
    def __init__(self) -> None:
        self._signals: queue.Queue[Signal] = queue.Queue()
        self._status = BotStatus()
        self._lock = threading.Lock()

    # --- застосунок -> бот (обробники HTTP) ---

    def your_turn(self) -> None:
        self._signals.put(YourTurn())

    def end_game(self) -> None:
        self._signals.put(EndGame())

    def new_game(self) -> None:
        self._signals.put(NewGame())

    def card_given(self) -> None:
        self._signals.put(CardGiven())

    def brutal_tactics(self) -> None:
        self._signals.put(BrutalTactics())

    def stand_and_deliver(self) -> None:
        self._signals.put(StandAndDeliver())

    def keep_removed(self) -> None:
        self._signals.put(KeepRemoved())

    def order_card(self, card: OrderCard) -> None:
        self._signals.put(OrderCardRevealed(card))

    def dice_rolled(
        self,
        rolls: tuple[int, int],
        vagabond_swords: int | None = None,
        *,
        armorers: bool = False,
        sappers: bool = False,
    ) -> None:
        self._signals.put(DiceRolled(rolls, vagabond_swords, armorers, sappers))

    def current_state(self) -> BotStatus:
        with self._lock:
            return self._status

    # --- Orchestrator ---

    def next_signal(self) -> Signal | None:
        """Наступний сигнал або None, якщо черга порожня (не чекає)."""
        try:
            return self._signals.get_nowait()
        except queue.Empty:
            return None

    def set_status(self, **changes: Any) -> None:
        with self._lock:
            self._status = replace(self._status, **changes)

    def reset_status(self) -> None:
        """Нова партія: стан з нуля (рахунок, Keep, переможець)."""
        with self._lock:
            self._status = BotStatus()


def create_operator_server(cfg: dict) -> OperatorServer:
    return OperatorServer()
