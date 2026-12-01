"""Orchestrator — веде партію: єдиний, хто знає про vision, game і robot.

Партія — Behaviour Tree (py_trees): build_tree() збирає дерево, run() тикає його до кінця гри.
Схема дерева — docs/decisions/0007-behaviour-tree.md (вручну: змінюєш build_tree() — онови її);
вимоги — docs/requirements/orchestrator.md.

Кроки не повторюють уже зроблене: дії плануються раз (TurnContext.done), задача руки знімається
з черги TurnContext.tasks лише після успішного переміщення.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import py_trees
from py_trees.common import Status

from rootbot.app.move_planner import MovePlanner
from rootbot.app.operator_ui import (
    BattleInfo,
    BrutalTactics,
    CardGiven,
    DiceRolled,
    EndGame,
    KeepRemoved,
    NewGame,
    Notice,
    OperatorServer,
    OrderCardRevealed,
    StandAndDeliver,
    YourTurn,
)
from rootbot.common.errors import FatalError
from rootbot.common.types import Faction, OrderCard
from rootbot.game import marquise_bot as bot
from rootbot.game.actions import Battle, Score
from rootbot.game.board import Board
from rootbot.game.state import BOT, GameState
from rootbot.robot.arm import Arm
from rootbot.robot.manipulator import Manipulator, PieceMoveTask
from rootbot.robot.scan import Scanner
from rootbot.vision.board_mask import BoardMask
from rootbot.vision.detector import Detector
from rootbot.vision.observation import BoardObservation, RecheckRequest

log = logging.getLogger(__name__)


@dataclass
class TurnContext:
    """Спільні дані дерева: стан партії, що прийшло від людей і що вже зроблено в цьому ході."""

    state: GameState  # один на всю партію, щоходу оновлюється з камери (GameState.update)
    # сигнали
    turn_requested: bool = False
    resume: bool = False  # «Хід бота» під час ходу: людина допомогла, продовжити
    game_over: bool = False
    winner: Faction | None = None  # хто набрав win_points
    birdsong: Score | None = None  # ПО на Світанку цього ходу: про них бот розповідає людям
    notice_until: float | None = None  # time.monotonic(), до якого показується повідомлення
    bonus_scores: list[Score] = field(default_factory=list)  # ПО між ходами, ще не враховані
    order_cards: list[OrderCard] = field(default_factory=list)
    dice: list[DiceRolled] = field(default_factory=list)
    # хід
    in_turn: bool = False
    card: OrderCard | None = None
    cards_used: int = 0  # скільки карт Розкладу відкрито в цьому ході
    done: set[str] = field(default_factory=set)  # кроки, дії яких уже сплановано
    tasks: list[PieceMoveTask] = field(default_factory=list)  # ще не виконані переміщення
    battles: list[Battle] = field(default_factory=list)
    battle_index: int = 0
    restart_day: bool = False  # карта без вартості крафту (recruits -> None): День ще раз
    error: str | None = None


class Orchestrator:
    def __init__(
        self,
        *,
        arm: Arm,
        scanner: Scanner,
        detector: Detector,
        board: Board,
        planner: MovePlanner,
        manipulator: Manipulator,
        server: OperatorServer,
        cfg: dict,
    ) -> None:
        self.arm = arm
        self.scanner = scanner
        self.detector = detector
        self.board = board
        self.game: dict = cfg["game"]  # параметри бота: game.birdsong, game.move, ...
        self.planner = planner
        self.manipulator = manipulator
        self.server = server
        self.tick_period_s: float = cfg["orchestrator"]["tick_period_s"]
        self.step_retries: int = cfg["orchestrator"]["step_retries"]
        self.notice_s: float = cfg["orchestrator"]["notice_s"]
        self.max_rechecks: int = cfg["camera"]["max_rechecks"]
        self.win_points: int = cfg["game"]["win_points"]
        self.schedule_size: int = cfg["game"]["evening"]["schedule_size"]
        self.ctx = TurnContext(state=GameState(board))
        self.tree = py_trees.trees.BehaviourTree(self.build_tree())

    def run(self) -> None:
        """Партія: тикати дерево, поки не кінець гри. Ctrl+C іде нагору в main."""
        log.debug(f"behaviour tree:\n{py_trees.display.unicode_tree(self.tree.root)}")
        log.info("Orchestrator: started, waiting for signals")
        self.server.reset_status()  # нова партія: рахунок, Keep, переможець з нуля
        tip = None
        while not self.ctx.game_over:
            self.tree.tick()
            # debug: дерево зі статусами, але лише коли змінився активний вузол (не щотику)
            if log.isEnabledFor(logging.DEBUG) and self.tree.tip() is not tip:
                tip = self.tree.tip()
                shown = py_trees.display.unicode_tree(self.tree.root, show_status=True)
                log.debug(f"tree:\n{shown}")
            time.sleep(self.tick_period_s)
        self.tree.root.stop(Status.INVALID)
        if self.ctx.in_turn:  # гру завершили посеред ходу (EndGame): рука з дошки
            self.arm.home()
        self.status(
            step="game over",
            waiting_for="new_game",
            winner=self.ctx.winner,
            notice=None,
            message="",
            error=None,
            battle=None,
        )
        log.info(f"Orchestrator: game over, winner {self.ctx.winner}, scores {self._scores()}")

    def build_tree(self) -> py_trees.behaviour.Behaviour:
        def retry(step: Step) -> RetryOrAskHuman:
            return RetryOrAskHuman(self, step)

        day = py_trees.composites.Sequence(
            "day",
            memory=True,
            children=[
                WaitOrderCard(self),
                retry(Battles(self)),
                retry(Rescan(self)),
                retry(Moves(self)),
                retry(Recruits(self)),
            ],
        )
        steps = py_trees.composites.Sequence(
            "steps",
            memory=True,
            children=[
                StartTurn(self),
                retry(ScanBoard(self)),
                NobodyWon(self),
                retry(Birdsong(self)),
                AnnounceBirdsong(self),
                RepeatDay(self, day),
                Evening(self),
                FinishTurn(self),
            ],
        )
        turn = py_trees.composites.Selector("turn", memory=False, children=[steps, AbortTurn(self)])
        bot_turn = py_trees.composites.Sequence(
            "bot turn",
            memory=False,
            children=[Check("TurnRequested?", lambda: self.ctx.turn_requested), turn],
        )
        bonus_score = py_trees.composites.Sequence(
            "bonus score",
            memory=False,
            children=[
                Check("ScorePending?", lambda: bool(self.ctx.bonus_scores)),
                ScoreBetweenTurns(self),
            ],
        )
        what_now = py_trees.composites.Selector(
            "what now", memory=False, children=[bot_turn, bonus_score, Idle(self)]
        )
        return py_trees.composites.Sequence(
            "root", memory=False, children=[ReadSignals(self), what_now]
        )

    # --- спільне для кроків ---

    def status(self, **changes: object) -> None:
        self.server.set_status(scores=self._scores(), **changes)

    def observe_board(
        self, target: BoardMask | None = None, request: RecheckRequest | None = None
    ) -> BoardObservation:
        """Огляд `target` (за замовчуванням уся дошка), спільний ліміт camera.max_rechecks:
        1. знімати, поки детектор не скаже, що бачить усю ціль (add_frames -> None);
        2. розпізнати (detect);
        3. уточнювати, поки детектору є що переглянути (refine).
        Повертає найкраще, що є."""
        missing = self.detector.add_frames(self.scanner.scan(request), target=target)
        rechecks = 0
        while missing and rechecks < self.max_rechecks:
            rechecks += 1
            missing = self.detector.add_frames(self.scanner.scan(missing))
        obs, recheck = self.detector.detect()
        while recheck and rechecks < self.max_rechecks:
            rechecks += 1
            obs, recheck = self.detector.refine(obs, self.scanner.scan(recheck))
        if recheck:
            log.warning(f"still unsure after {rechecks} rechecks: {recheck}")
        return obs

    def wait_for(self, what: str, step: str, **changes: object) -> None:
        """Статус «чекаю людину»: що саме потрібно (what) і на якому кроці. Лише якщо змінилося."""
        now = self.server.current_state()
        if now.waiting_for != what or now.step != step:
            self.status(step=step, waiting_for=what, **changes)

    def add_score(self, points: int, reason: str) -> None:
        scores = self.ctx.state.scores
        old = scores.get(BOT, 0)
        scores[BOT] = old + points
        log.info(f"score +{points} ({reason}): {old} -> {scores[BOT]}")
        self.ctx.tasks += self.planner.score(old, scores[BOT])  # маркер рахунку рука ще пересуне
        if scores[BOT] >= self.win_points and not self.ctx.game_over:
            # перемога одразу, а не на початку наступного ходу: решта кроків уже не виконується
            log.info(f"bot reached {self.win_points} VP")
            self.ctx.game_over, self.ctx.winner = True, BOT

    def run_tasks(self) -> None:
        """Виконати заплановані переміщення; задача знімається з черги лише після успіху."""
        while self.ctx.tasks:
            self.manipulator.move(self.ctx.tasks[0])
            self.ctx.tasks.pop(0)

    def card(self) -> OrderCard:
        if self.ctx.card is None:
            raise RuntimeError("no order card")
        return self.ctx.card

    def _scores(self) -> dict[Faction, int]:
        return dict(self.ctx.state.scores)


# --- вузли дерева ---


class Step(py_trees.behaviour.Behaviour):
    """Крок ходу: step() повертає статус; виняток (крім FatalError) — FAILURE, помилка в лозі."""

    def __init__(self, o: Orchestrator, name: str | None = None) -> None:
        super().__init__(name or type(self).__name__)
        self.o = o

    stops_on_game_over = True  # після кінця гри крок не виконується (AbortTurn — так)

    def update(self) -> Status:
        if self.o.ctx.game_over and self.stops_on_game_over:
            return Status.FAILURE
        try:
            return self.step()
        except FatalError:
            raise
        except Exception as e:
            log.exception(f"{self.name}: failed")
            self.o.ctx.error = f"{self.name}: {e}"
            return Status.FAILURE

    def step(self) -> Status:
        raise NotImplementedError


class Check(py_trees.behaviour.Behaviour):
    """Умова: SUCCESS, якщо predicate() істинний, інакше FAILURE."""

    def __init__(self, name: str, predicate: Callable[[], bool]) -> None:
        super().__init__(name)
        self.predicate = predicate

    def update(self) -> Status:
        return Status.SUCCESS if self.predicate() else Status.FAILURE


class ReadSignals(Step):
    def step(self) -> Status:
        ctx = self.o.ctx
        while (signal := self.o.server.next_signal()) is not None:
            log.info(f"signal: {signal}")
            match signal:
                case YourTurn():
                    if ctx.in_turn:
                        ctx.resume = True
                    else:
                        ctx.turn_requested = True
                case EndGame():
                    ctx.game_over = True
                case NewGame():
                    log.info("new game: ignored, this game is not over")
                case CardGiven():
                    points = self.o.game["traits"]["card_given_points"]
                    ctx.bonus_scores.append(bot.card_given(points=points))
                case BrutalTactics():
                    points = self.o.game["cards"]["brutal_tactics_points"]
                    ctx.bonus_scores.append(bot.brutal_tactics(points=points))
                case StandAndDeliver():
                    points = self.o.game["cards"]["stand_and_deliver_points"]
                    ctx.bonus_scores.append(bot.stand_and_deliver(points=points))
                case KeepRemoved():  # тимчасово: AUT-13
                    ctx.state.keep_clearing = None
                    self.o.status(keep_destroyed=True)
                case OrderCardRevealed(card=card):
                    ctx.order_cards.append(card)
                case DiceRolled():
                    ctx.dice.append(signal)
        return Status.SUCCESS


class Idle(Step):
    def step(self) -> Status:
        self.o.wait_for("your_turn", "idle")
        return Status.RUNNING


class ScoreBetweenTurns(Step):
    """ПО між ходами («Карту дано», Brutal Tactics, Stand and Deliver!): +ПО, рука пересуває
    маркер рахунку. Кожне ПО рахується раз (done), а знімається з черги лише після переміщень."""

    def step(self) -> Status:
        ctx = self.o.ctx
        if "bonus_score" not in ctx.done:
            score = ctx.bonus_scores[0]
            self.o.add_score(score.points, score.reason)
            ctx.done.add("bonus_score")
        self.o.run_tasks()
        ctx.done.discard("bonus_score")
        ctx.bonus_scores.pop(0)
        return Status.SUCCESS


class StartTurn(Step):
    def step(self) -> Status:
        ctx = self.o.ctx
        ctx.in_turn, ctx.resume, ctx.error = True, False, None
        ctx.cards_used, ctx.card = 0, None
        ctx.birdsong, ctx.notice_until = None, None
        ctx.done.clear()
        log.info("=== bot turn ===")
        self.o.status(step="birdsong: scanning the board", waiting_for=None, message="", error=None)
        return Status.SUCCESS


class ScanBoard(Step):
    def step(self) -> Status:
        obs = self.o.observe_board()
        self.o.ctx.state.update(
            pieces=obs.pieces, keep_clearing=obs.keep_clearing, scores=obs.scores
        )
        self.o.planner.process(obs)
        return Status.SUCCESS


class NobodyWon(Step):
    def step(self) -> Status:
        scores = self.o.ctx.state.scores
        winners = [f for f, s in scores.items() if s >= self.o.win_points]
        if not winners:
            return Status.SUCCESS
        log.info(f"{', '.join(f.value for f in winners)} reached {self.o.win_points} VP")
        self.o.ctx.game_over = True
        self.o.ctx.winner = max(winners, key=lambda f: scores[f])
        return Status.FAILURE


class Birdsong(Step):
    def step(self) -> Status:
        if "birdsong" not in self.o.ctx.done:
            score = bot.birdsong(self.o.ctx.state, **self.o.game["birdsong"])
            self.o.add_score(score.points, score.reason)
            self.o.ctx.birdsong = score
            self.o.ctx.done.add("birdsong")
        self.o.run_tasks()
        return Status.SUCCESS


class AnnounceBirdsong(Step):
    """Пауза після Світанку: застосунок показує, скільки ПО бот собі нарахував, і лише тоді День."""

    def step(self) -> Status:
        ctx = self.o.ctx
        if ctx.notice_until is None:
            score = ctx.birdsong or Score(0, "")
            notice = Notice("birdsong", score.points, score.clearings, self.o.notice_s)
            self.o.status(step="birdsong: scored", waiting_for=None, notice=notice)
            ctx.notice_until = time.monotonic() + self.o.notice_s
        if time.monotonic() < ctx.notice_until:
            return Status.RUNNING
        ctx.notice_until = None
        self.o.status(notice=None)
        return Status.SUCCESS


class WaitOrderCard(Step):
    def step(self) -> Status:
        ctx = self.o.ctx
        if not ctx.order_cards:
            left = self.o.schedule_size - ctx.cards_used
            if ctx.cards_used == 0:
                self.o.wait_for(
                    "order_card", "daylight: reveal the left order card", cards_left=left
                )
            else:  # RepeatDay: попередня карта без вартості крафту
                step = "daylight: no craft cost, reveal the next order card"
                self.o.wait_for("order_card", step, cards_left=left)
            return Status.RUNNING
        ctx.card = ctx.order_cards.pop(0)
        ctx.cards_used += 1
        ctx.done -= {"battles", "moves", "recruits"}
        ctx.restart_day = False
        log.info(
            f"order card: {ctx.card.suit.value}, craft {[s.value for s in ctx.card.craft_cost]}"
        )
        self.o.status(step="daylight", waiting_for=None, cards_left=None)
        return Status.SUCCESS


class Battles(Step):
    def step(self) -> Status:
        ctx, o = self.o.ctx, self.o
        state = o.ctx.state
        if "battles" not in ctx.done:
            ctx.battles, ctx.battle_index = bot.battles(state, o.card()), 0
            ctx.done.add("battles")
        o.run_tasks()
        while ctx.battle_index < len(ctx.battles):
            battle = ctx.battles[ctx.battle_index]
            if not ctx.dice:
                where = f"battle in clearing {battle.clearing} vs {battle.defender.value}"
                o.wait_for(
                    "dice",
                    f"{where}: roll the dice",
                    battle=BattleInfo(battle.clearing, battle.defender),
                )
                return Status.RUNNING
            dice = ctx.dice.pop(0)
            result = bot.resolve_battle(
                state,
                battle,
                dice.rolls,
                vagabond_swords=dice.vagabond_swords,
                armorers=dice.armorers,
                sappers=dice.sappers,
            )
            log.info(f"battle in clearing {battle.clearing}: {result}")
            state.add_warriors(battle.clearing, -result.bot_warriors_lost)
            score = bot.battle_score(result, **o.game["battle"])
            if score.points:
                o.add_score(score.points, score.reason)
            hits = result.defender_hits
            message = f"{battle.defender.value}: remove {hits} in clearing {battle.clearing}"
            if result.defender_buildings_lost:
                message += f" ({result.defender_buildings_lost} of them buildings or tokens)"
            if result.keep_lost:
                state.keep_clearing = None
                message += "; remove the Keep"  # тимчасово: AUT-8
                o.status(keep_destroyed=True)
            o.status(step="daylight: battle", waiting_for=None, message=message, battle=None)
            ctx.tasks += o.planner.remove(battle.clearing, result.bot_warriors_lost)
            ctx.battle_index += 1
            o.run_tasks()
        return Status.SUCCESS


class Rescan(Step):
    """Після боїв: оглянути лише галявини боїв, бо втрати людей прибирають люди."""

    def step(self) -> Status:
        clearings = sorted({b.clearing for b in self.o.ctx.battles})
        if not clearings:
            return Status.SUCCESS
        obs = self.o.observe_board(
            target=self.o.detector.clearings_mask(clearings),
            request=RecheckRequest(clearings, "after battles"),
        )
        self.o.ctx.state.update(
            pieces=obs.pieces, keep_clearing=None, scores=obs.scores, clearings=clearings
        )
        self.o.planner.process(obs, clearings)
        return Status.SUCCESS


class Moves(Step):
    def step(self) -> Status:
        o = self.o
        if "moves" not in o.ctx.done:
            state = o.ctx.state
            for move in bot.moves(state, o.card(), **o.game["move"]):
                log.info(f"{move}")
                o.ctx.tasks += o.planner.move(move)
                state.add_warriors(move.src, -move.count)
                state.add_warriors(move.dst, move.count)
            o.ctx.done.add("moves")
        o.status(step="daylight: move", waiting_for=None)
        o.run_tasks()
        return Status.SUCCESS


class Recruits(Step):
    def step(self) -> Status:
        o = self.o
        if "recruits" not in o.ctx.done:
            state = o.ctx.state
            recruits = bot.recruits(state, o.card(), **o.game["recruit"])
            o.ctx.restart_day = recruits is None  # карта без вартості крафту
            for recruit in recruits or []:
                log.info(f"{recruit}")
                o.ctx.tasks += o.planner.recruit(recruit)
                state.add_warriors(recruit.clearing, recruit.count)
            o.ctx.done.add("recruits")
        o.status(step="daylight: recruit", waiting_for=None)
        o.run_tasks()
        return Status.SUCCESS


class Evening(Step):
    def step(self) -> Status:
        in_schedule = max(self.o.schedule_size - self.o.ctx.cards_used, 0)
        draw = bot.evening(in_schedule, **self.o.game["evening"])
        log.info(f"evening: draw {draw} order cards")  # добирають люди: AUT-9
        self.o.status(step="evening", message=f"draw {draw} order cards into the Schedule")
        return Status.SUCCESS


class FinishTurn(Step):
    def step(self) -> Status:
        self.o.arm.home()
        self.o.ctx.in_turn = self.o.ctx.turn_requested = False
        log.info(f"=== bot turn done, score {self.o.ctx.state.scores.get(BOT, 0)} ===")
        self.o.status(step="idle", waiting_for="your_turn")
        return Status.SUCCESS


class AbortTurn(Step):
    """Хід не вдався без повтору (кінець гри): рука в home, хід завершено."""

    stops_on_game_over = False

    def step(self) -> Status:
        self.o.arm.home()
        self.o.ctx.in_turn = self.o.ctx.turn_requested = False
        if not self.o.ctx.game_over:
            log.error(f"bot turn aborted: {self.o.ctx.error}")
            self.o.status(step="turn aborted", waiting_for="your_turn", error=self.o.ctx.error)
        return Status.SUCCESS


class RepeatDay(py_trees.decorators.Decorator):
    """День ще раз з наступною картою, якщо карта без вартості крафту і в Розкладі ще є карти."""

    def __init__(self, o: Orchestrator, child: py_trees.behaviour.Behaviour) -> None:
        super().__init__(name="repeat day, if card has no craft cost", child=child)
        self.o = o

    def update(self) -> Status:
        if self.decorated.status != Status.SUCCESS:
            return self.decorated.status
        if self.o.ctx.restart_day and self.o.ctx.cards_used < self.o.schedule_size:
            log.info("order card without craft cost: daylight again with the next card")
            self.decorated.stop(Status.INVALID)
            return Status.RUNNING
        return Status.SUCCESS


class RetryOrAskHuman(py_trees.decorators.Decorator):
    """Невдалий крок: ще step_retries спроб, потім рука в home і чекати «Хід бота» від людини."""

    def __init__(self, o: Orchestrator, child: Step) -> None:
        super().__init__(name=f"retry ×{o.step_retries}, then ask human", child=child)
        self.o = o
        self.failures = 0
        self.waiting = False

    def tick(self) -> Iterator[py_trees.behaviour.Behaviour]:
        if self.waiting:
            if not self.o.ctx.resume:
                self.status = Status.RUNNING
                yield self
                return
            log.info(f"{self.decorated.name}: resumed by the operator")
            self.o.ctx.resume, self.waiting, self.failures = False, False, 0
            self.o.status(waiting_for=None, error=None)
        yield from super().tick()

    def update(self) -> Status:
        if self.decorated.status != Status.FAILURE:
            return self.decorated.status
        self.failures += 1
        if self.failures <= self.o.step_retries:
            log.warning(f"{self.decorated.name}: 🟡 retry {self.failures}/{self.o.step_retries}")
            return Status.RUNNING
        log.error(f"{self.decorated.name}: 🔴 needs help, waiting for «bot turn» to continue")
        self.o.arm.home()
        self.o.ctx.resume, self.waiting = False, True
        self.o.wait_for("your_turn", f"needs help: {self.decorated.name}", error=self.o.ctx.error)
        return Status.RUNNING

    def terminate(self, new_status: Status) -> None:
        if new_status != Status.RUNNING:
            self.failures, self.waiting = 0, False


def wait_for_new_game(server: OperatorServer, poll_s: float, timeout_s: float | None) -> bool:
    """Після кінця гри: чекати «Play again» (NewGame). Інші сигнали відкидаються.

    True — почати нову партію; False — минув timeout_s (None: чекати вічно, вийти можна Ctrl+C).
    """
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    while deadline is None or time.monotonic() < deadline:
        signal = server.next_signal()
        if isinstance(signal, NewGame):
            log.info("=== new game ===")
            return True
        if signal is None:
            time.sleep(poll_s)
        else:
            log.info(f"game over, ignored: {signal}")
    return False
