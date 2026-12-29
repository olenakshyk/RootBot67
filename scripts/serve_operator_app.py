"""Застосунок оператора без руки й камери: HTTP API + сторінка + несправжній бот.

Для роботи над інтерфейсом (#26). Замість Orchestrator симулятор відповідає на сигнали
тими самими кроками й текстами, що й справжній. Спершу підготовка (розмістити запас), далі
всі екрани по колу:
«Хід бота» -> огляд дошки -> карта наказу -> кубики (кидає бот) -> люди знімають втрати -> рух,
набір -> Вечір -> знову «Хід бота».
Карта без вартості крафту: після набору бот просить наступну карту (День заново), а коли Розклад
скінчився, іде до Вечора.
З --fail запас спершу не знайдено, потім до нього не дістати, а набір один раз «ламається» й чекає
допомоги (AUT-7), з --vagabond захищається Бродяга (застосунок питає його мечі), з --manual-dice
кубики вводять люди (game.dice: manual).
Бот виграє, щойно набере game.win_points; --score N дає йому N ПО на старті, щоб швидко дійти
до кінця гри. «Play again» починає нову партію.

    python scripts/serve_operator_app.py
    python scripts/serve_operator_app.py --port 8001 --delay 1 --fail --vagabond --score 27
    python scripts/serve_operator_app.py --manual-dice

Відкрити http://localhost:8000/ (з телефона в тій самій Wi-Fi: http://<IP ноутбука>:8000/).
Хост і порт — з config/default.yaml -> operator_server (local.yaml поверх).
"""

import argparse
import random
import time

from rootbot.app.operator_api import start_operator_api
from rootbot.app.operator_ui import (
    BattleInfo,
    BonusScore,
    DiceRolled,
    EndGame,
    NewGame,
    Notice,
    OperatorServer,
    OrderCardRevealed,
    Phase,
    SupplyReady,
    WaitingFor,
    YourTurn,
)
from rootbot.common.types import ClearingId, Faction
from rootbot.config import load_config

POLL_S = 0.05
BATTLE_CLEARING = ClearingId(3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, help="instead of operator_server.port")
    ap.add_argument("--delay", type=float, default=2, help="how long each fake step takes, s")
    ap.add_argument("--fail", action="store_true", help="fake failures: supply, recruiting")
    ap.add_argument("--vagabond", action="store_true", help="the Vagabond defends in the battle")
    ap.add_argument("--manual-dice", action="store_true", help="the operator enters the roll")
    ap.add_argument("--score", type=int, default=0, help="bot's VP at the start of each game")
    args = ap.parse_args()

    cfg = load_config()
    if args.port is not None:
        cfg["operator_server"]["port"] = args.port

    die_max = cfg["game"]["die_max"]
    server = OperatorServer(die_max=die_max)
    win_points = cfg["game"]["win_points"]
    scores: dict[Faction, int] = {}

    def new_scores() -> None:
        scores.clear()
        scores.update({Faction.MARQUISE_BOT: args.score, Faction.EYRIE: 0})
        scores.update({Faction.ALLIANCE: 0, Faction.VAGABOND: 0})

    new_scores()
    defender = Faction.VAGABOND if args.vagabond else Faction.EYRIE

    def status(**changes: object) -> None:
        server.set_status(
            scores=dict(scores),
            total_warriors=cfg["game"]["recruit"]["total_warriors"],
            **changes,
        )

    def step(name: str, **changes: object) -> None:
        """Крок, під час якого бот «рухає руку» й нічого не чекає."""
        status(step=name, waiting_for=None, **changes)
        time.sleep(args.delay)

    def idle() -> None:
        status(step="idle", waiting_for=WaitingFor.YOUR_TURN, phase=None)

    def prepare(error: str | None = None) -> None:
        edge_cm = cfg["supply"]["table_edge_mm"] / 10
        status(
            step="preparation: place the supply",
            waiting_for=WaitingFor.SUPPLY,
            message="Put the spare warriors in one group left of the arm,"
            f" at least {edge_cm:g} cm from the table edge.",
            error=error,
        )

    schedule_size = cfg["game"]["evening"]["schedule_size"]
    turn = {"cards_used": 0, "card": None, "losses": False}  # що вже було в цьому ході

    def recruit_then_next() -> None:
        """Набір; карта без вартості крафту — День заново з наступною картою або Вечір."""
        step("daylight: recruit")
        if not turn["card"].craft_cost and turn["cards_used"] < schedule_size:
            status(
                step="daylight: no craft cost, reveal the next order card",
                waiting_for=WaitingFor.ORDER_CARD,
                day_again=True,
                cards_left=schedule_size - turn["cards_used"],
            )
            return
        message = f"draw {turn['cards_used']} order cards into the Schedule"
        step("evening", phase=Phase.EVENING, message=message)
        scores[Faction.MARQUISE_BOT] += 1
        idle()

    def move_then_recruit() -> bool:
        """Рух і набір; з --fail набір один раз «ламається». False — чекаємо допомоги."""
        nonlocal failed
        step("daylight: move")
        if args.fail and not failed:
            failed = True
            status(
                step="needs help: Recruits",
                waiting_for=WaitingFor.YOUR_TURN,
                stuck_on="Recruits",
                error="Recruits: arm: grasp failed (fake)",
            )
            return False
        recruit_then_next()
        return True

    def game_over(winner: Faction | None) -> None:
        status(
            step="game over",
            waiting_for=WaitingFor.NEW_GAME,
            game_over=True,
            winner=winner,
            phase=None,
            day_again=False,
            stuck_on=None,
            notice=None,
            battle=None,
            cards_left=None,
            message="",
            error=None,
        )

    api = start_operator_api(server, cfg)
    print(f"http://localhost:{api.port}/  (Ctrl+C to stop)")
    time.sleep(args.delay)  # «starting»: бот підключає камеру й руку
    prepare()

    supply_errors = [
        "No bot warriors found left of the board.",
        "The arm can't reach the far side of the supply. Move the warriors closer to the arm.",
    ]
    failed, supply_looks = False, 0
    try:
        while True:
            signal = server.next_signal()  # сервер сам відкидає сигнали не в час (409)
            if signal is None:
                time.sleep(POLL_S)
                continue
            print(signal)
            now = server.current_state()

            if isinstance(signal, NewGame):
                new_scores()
                failed, supply_looks = False, 0
                server.reset_status()
                time.sleep(args.delay)  # «starting»
                prepare()
            elif isinstance(signal, SupplyReady):
                step("preparation: looking for the supply", error=None)
                supply_looks += 1
                if args.fail and supply_looks <= len(supply_errors):
                    prepare(supply_errors[supply_looks - 1])
                else:
                    status(message="", supply_count=14)
                    idle()
            elif isinstance(signal, EndGame):
                game_over(None)
            elif isinstance(signal, BonusScore):
                scores[Faction.MARQUISE_BOT] += cfg["game"]["bonus_points"][signal.reason.value]
                status()
            elif isinstance(signal, YourTurn) and now.stuck_on:
                status(waiting_for=None, error=None, stuck_on=None)  # людина допомогла
                recruit_then_next()
            elif isinstance(signal, YourTurn) and turn["losses"]:
                turn["losses"] = False  # люди зняли втрати після бою
                step("daylight: scanning the battle clearings", message="")
                move_then_recruit()
            elif isinstance(signal, YourTurn):
                step("birdsong: scanning the board", phase=Phase.BIRDSONG, message="", error=None)
                scores[Faction.MARQUISE_BOT] += 4  # Світанок: галявини 1 і 5
                notice_s = cfg["orchestrator"]["notice_s"]
                notice = Notice("birdsong", 4, (ClearingId(1), ClearingId(5)), notice_s)
                status(step="birdsong: scored", notice=notice)
                time.sleep(notice_s)
                turn.update(cards_used=0, card=None, losses=False)
                status(
                    step="daylight: reveal the left order card",
                    waiting_for=WaitingFor.ORDER_CARD,
                    phase=Phase.DAYLIGHT,
                    notice=None,
                    cards_left=schedule_size,
                )
            elif isinstance(signal, OrderCardRevealed):
                turn["card"] = signal.card
                turn["cards_used"] += 1
                step("daylight", day_again=False, cards_left=None)
                where = f"battle in clearing {BATTLE_CLEARING} vs {defender.value}"
                rolls = (random.randint(0, die_max), random.randint(0, die_max))
                if args.manual_dice:
                    rolls = None  # кидок вводять люди
                status(
                    step=f"{where}: roll the dice",
                    waiting_for=WaitingFor.DICE,
                    battle=BattleInfo(BATTLE_CLEARING, defender, rolls),
                )
            elif isinstance(signal, DiceRolled):
                hits = max(signal.rolls)
                if signal.armorers:
                    hits = 0  # як у resolve_battle: Armorers скасовує влучання від кубика
                if signal.armorers or signal.sappers:
                    print(f"  armorers: {signal.armorers}, sappers: {signal.sappers}")
                if signal.vagabond_swords is not None:
                    print(f"  vagabond swords: {signal.vagabond_swords}")
                step("daylight: battle", battle=None)
                turn["losses"] = True
                status(
                    step="daylight: remove your pieces, then press Bot turn",
                    waiting_for=WaitingFor.YOUR_TURN,
                    message=f"{defender.value}: remove {hits} in clearing {BATTLE_CLEARING}",
                )

            # перемога одразу, як у Orchestrator.score_action
            if scores[Faction.MARQUISE_BOT] >= win_points and not server.current_state().game_over:
                game_over(Faction.MARQUISE_BOT)
    except KeyboardInterrupt:
        pass
    finally:
        api.stop()


if __name__ == "__main__":
    main()
