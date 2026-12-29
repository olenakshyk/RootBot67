"""OperatorServer — зв'язок із застосунком оператора (ADR 0006): сигнали туди, статус бота назад.

Зовнішній опис: docs/architecture.md -> app -> OperatorServer;
вимоги: docs/requirements/operator-server.md.

Як влаштовано: FastAPI (uvicorn, app/operator_api.py) працює у фоновому потоці, Orchestrator —
у головному.
Сигнали: методи-обробники кладуть їх у queue.Queue (потокобезпечна),
Orchestrator бере next_signal().
Чого бот чекає від людини — WaitingFor у BotStatus.waiting_for (None — нічого, бот зайнятий).
Сервер приймає лише сигнал, якого бот чекає зараз (ACCEPTED_SIGNALS за waiting_for),
і EndGame — будь-коли; інший сигнал відхиляє з SignalRejected.
Прийнявши відповідь на очікування (ANSWERS), сервер одразу ставить waiting_for = None,
тож повторне натискання тієї самої кнопки відхиляється.
Перевірка, черга й скидання waiting_for — одна дія під threading.Lock.
Статус для застосунку: BotStatus під threading.Lock; Orchestrator оновлює set_status()
(лише передані поля), застосунок читає current_state().

Що бот робить, застосунок бере з окремих полів (phase, day_again, game_over, stuck_on, battle,
...); step — лише підпис для людини, застосунок його не розбирає.

Сигнали, які згодом замінить робот, позначені AUT-n: docs/autonomy.md.

Тут немає нічого про HTTP: обробники в operator_api.py лише викликають методи нижче,
тож у тестах Orchestrator сигнали можна подавати напряму.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

from rootbot.common.types import BonusReason, ClearingId, Faction, OrderCard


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
class SupplyReady:
    """Підготовка до гри: люди розмістили воїнів запасу, рука може подивитися, де вони."""


@dataclass(frozen=True)
class BonusScore:
    """ПО бота між ходами, яких камера не бачить: гравець мав би дати боту карту (Poor Manual
    Dexterity, тимчасово: AUT-5), скинув проти бота Brutal Tactics чи зіграв Stand and Deliver!.
    Скільки ПО за кожну причину — game.bonus_points."""

    reason: BonusReason


@dataclass(frozen=True)
class OrderCardRevealed:
    """Відкрита карта наказу. Тимчасово її вводить людина (AUT-1)."""

    card: OrderCard


@dataclass(frozen=True)
class DiceRolled:
    """Кидок двох кубиків бою, кожен 0..die_max (AUT-2, AUT-3).

    game.dice: software — кидок бота з BattleInfo.rolls, який застосунок показав і підтвердив;
    manual — кидок, який людина ввела в застосунку.
    """

    rolls: tuple[int, int]
    vagabond_swords: int | None = None  # непошкоджені мечі, якщо захищається Бродяга
    armorers: bool = False  # захисник скинув Armorers: влучання від кубика по ньому скасовано
    sappers: bool = False  # захисник скинув Sappers: +1 влучання по боту


Signal = YourTurn | EndGame | NewGame | SupplyReady | BonusScore | OrderCardRevealed | DiceRolled


class WaitingFor(Enum):
    """Чого бот чекає від людини; значення йдуть застосунку як є."""

    SUPPLY = "supply"  # підготовка: розмістити воїнів запасу
    YOUR_TURN = "your_turn"
    ORDER_CARD = "order_card"
    DICE = "dice"
    NEW_GAME = "new_game"  # після кінця гри: «Play again»


class Phase(Enum):
    """Фаза ходу бота; значення йдуть застосунку як є."""

    BIRDSONG = "birdsong"
    DAYLIGHT = "daylight"
    EVENING = "evening"


ACCEPTED_SIGNALS: dict[WaitingFor | None, tuple[type[Signal], ...]] = {
    WaitingFor.SUPPLY: (SupplyReady,),
    WaitingFor.YOUR_TURN: (YourTurn, BonusScore),
    WaitingFor.ORDER_CARD: (OrderCardRevealed,),
    WaitingFor.DICE: (DiceRolled,),
    WaitingFor.NEW_GAME: (NewGame,),
}
"""Які сигнали сервер приймає за кожного значення waiting_for; EndGame — за будь-якого."""

ANSWERS: tuple[type[Signal], ...] = (
    SupplyReady,
    YourTurn,
    OrderCardRevealed,
    DiceRolled,
    NewGame,
)
"""Сигнали, що відповідають на waiting_for: прийнявши такий, сервер ставить waiting_for = None."""


class SignalRejected(ValueError):
    """Сигнал прийшов, коли бот чекає іншого; обробник HTTP повертає застосунку помилку."""


class InvalidSignal(SignalRejected):
    """Сигнал некоректний сам по собі (напр. кидок поза 0..die_max), байдуже, чого бот чекає."""


@dataclass(frozen=True)
class BattleInfo:
    """Бій, для якого бот чекає кубики: застосунок питає мечі Бродяги, лише якщо захищається він.

    rolls — кидок бота (game.dice: software), який застосунок лише показує; None — кидок вводить
    людина (manual).
    """

    clearing: ClearingId
    defender: Faction
    rolls: tuple[int, int] | None = None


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


_KEEP: Any = object()
"""Значення за замовчуванням у set_status: поле не передали, воно лишається як є."""


@dataclass(frozen=True)
class BotStatus:
    """Що застосунок показує оператору."""

    step: str = "starting"  # що бот робить зараз, підпис для людини
    waiting_for: WaitingFor | None = None  # чого чекає від людини; None — нічого, бот зайнятий
    scores: dict[Faction, int] = field(default_factory=dict)
    message: str = ""  # що зробити людям (зняти фігурки, добрати карти)
    error: str | None = None  # остання помилка, якщо потрібна допомога
    phase: Phase | None = None  # фаза ходу бота; None — не його хід
    day_again: bool = False  # День заново: попередня карта наказу була без вартості крафту
    stuck_on: str | None = None  # крок (вузол дерева), який людина має доробити руками
    game_over: bool = False
    battle: BattleInfo | None = None  # поточний бій, поки waiting_for == DICE
    winner: Faction | None = None  # хто набрав win_points (None, якщо гру завершив оператор)
    notice: Notice | None = None  # повідомлення бота (наприклад, ПО на Світанку), поки бот чекає
    # поки waiting_for == ORDER_CARD: скільки карт Розкладу ще не відкрито в цьому ході
    cards_left: int | None = None
    supply_count: int | None = None  # скільки воїнів бота в запасі; None — ще не дивилися
    total_warriors: int | None = None  # скільки їх у бота всього


class OperatorServer:
    def __init__(self, die_max: int) -> None:
        self._die_max = die_max
        self._signals: queue.Queue[Signal] = queue.Queue()
        self._status = BotStatus()
        self._lock = threading.Lock()

    @property
    def die_max(self) -> int:
        return self._die_max

    # --- застосунок -> бот (обробники HTTP) ---

    def your_turn(self) -> None:
        self._accept(YourTurn())

    def end_game(self) -> None:
        self._accept(EndGame())

    def new_game(self) -> None:
        self._accept(NewGame())

    def supply_ready(self) -> None:
        self._accept(SupplyReady())

    def bonus_score(self, reason: BonusReason) -> None:
        self._accept(BonusScore(reason))

    def order_card(self, card: OrderCard) -> None:
        """Приймає карту наказу. Масті перевіряє сам OrderCard: некоректну карту не створити."""
        self._accept(OrderCardRevealed(card))

    def dice_rolled(
        self,
        rolls: Sequence[int],
        vagabond_swords: int | None = None,
        *,
        armorers: bool = False,
        sappers: bool = False,
    ) -> None:
        """Приймає кидок: два цілі 0..die_max, мечі Бродяги — None або ціле >= 0, карти захисника
        armorers / sappers. Якщо кидав бот (BattleInfo.rolls), кидок має бути саме його:
        перезавантаживши сторінку, не перекинеш.

        Список із JSON стає кортежем. Некоректний кидок піднімає InvalidSignal з описом, що не так.
        """
        self._check_dice(rolls, vagabond_swords)
        self._accept(DiceRolled((rolls[0], rolls[1]), vagabond_swords, armorers, sappers))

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

    def set_status(
        self,
        *,
        step: str = _KEEP,
        waiting_for: WaitingFor | None = _KEEP,
        scores: dict[Faction, int] = _KEEP,
        message: str = _KEEP,
        error: str | None = _KEEP,
        phase: Phase | None = _KEEP,
        day_again: bool = _KEEP,
        stuck_on: str | None = _KEEP,
        game_over: bool = _KEEP,
        battle: BattleInfo | None = _KEEP,
        winner: Faction | None = _KEEP,
        notice: Notice | None = _KEEP,
        cards_left: int | None = _KEEP,
        supply_count: int | None = _KEEP,
        total_warriors: int | None = _KEEP,
    ) -> None:
        """Замінює в стані передані поля; scores зберігає власною копією.

        waiting_for, що не WaitingFor і не None, піднімає TypeError.
        """
        if waiting_for is not _KEEP and waiting_for is not None:
            if not isinstance(waiting_for, WaitingFor):
                raise TypeError(f"waiting_for must be WaitingFor or None, got {waiting_for!r}")
        passed = {
            "step": step,
            "waiting_for": waiting_for,
            "scores": scores,
            "message": message,
            "error": error,
            "phase": phase,
            "day_again": day_again,
            "stuck_on": stuck_on,
            "game_over": game_over,
            "battle": battle,
            "winner": winner,
            "notice": notice,
            "cards_left": cards_left,
            "supply_count": supply_count,
            "total_warriors": total_warriors,
        }
        changes = {name: value for name, value in passed.items() if value is not _KEEP}
        if "scores" in changes:
            changes["scores"] = dict(scores)
        with self._lock:
            self._status = replace(self._status, **changes)

    def reset_status(self) -> None:
        """Нова партія: стан з нуля (рахунок, переможець, повідомлення)."""
        with self._lock:
            self._status = BotStatus()

    def _check_dice(self, rolls: Sequence[int], vagabond_swords: int | None) -> None:
        valid_die = range(self._die_max + 1)
        if len(rolls) != 2 or not all(type(r) is int and r in valid_die for r in rolls):
            raise InvalidSignal(
                f"DiceRolled rejected: need 2 integers 0..{self._die_max}, got {rolls!r}"
            )
        if vagabond_swords is not None and not (
            type(vagabond_swords) is int and vagabond_swords >= 0
        ):
            raise InvalidSignal(
                f"DiceRolled rejected: vagabond_swords must be >= 0, got {vagabond_swords!r}"
            )
        battle = self.current_state().battle
        if battle is not None and battle.rolls is not None and tuple(rolls) != battle.rolls:
            raise InvalidSignal(
                f"DiceRolled rejected: the bot rolled {list(battle.rolls)}, got {list(rolls)}"
            )

    def _accept(self, signal: Signal) -> None:
        """Кладе сигнал у чергу, якщо бот його зараз чекає (ANSWERS ще й скидають waiting_for).

        Інакше піднімає SignalRejected з назвою сигналу й поточним waiting_for.
        """
        with self._lock:
            waiting_for = self._status.waiting_for
            if not isinstance(signal, (EndGame, *ACCEPTED_SIGNALS.get(waiting_for, ()))):
                name = type(signal).__name__
                raise SignalRejected(f"{name} rejected: waiting_for is {waiting_for}")
            if isinstance(signal, ANSWERS):
                self._status = replace(self._status, waiting_for=None)
            self._signals.put(signal)


def create_operator_server(cfg: dict) -> OperatorServer:
    return OperatorServer(die_max=cfg["game"]["die_max"])
