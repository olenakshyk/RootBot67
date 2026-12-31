"""Orchestrator з фейковими модулями: перевіряємо порядок дій і реакцію на сигнали."""

import random
from dataclasses import replace
from pathlib import Path

import pytest

from rootbot.app.collisions.board_map import create_board_map
from rootbot.app.collisions.gripper_fingers import FingerGeometry
from rootbot.app.move_planner import SUPPLY, MovePlanner
from rootbot.app.operator_ui import (
    BattleInfo,
    InvalidSignal,
    Notice,
    OperatorServer,
    Phase,
    SignalRejected,
    WaitingFor,
)
from rootbot.app.orchestrator import AbortTurn, ArmAction, Orchestrator, wait_for_new_game
from rootbot.common.errors import FatalError, TemporaryError
from rootbot.common.types import (
    BoardPoint,
    BoardRect,
    BonusReason,
    ClearingId,
    Faction,
    OrderCard,
    PieceCounts,
    PieceKind,
    Pose,
    Suit,
)
from rootbot.config import load_config
from rootbot.game.actions import Move
from rootbot.game.board import load_board
from rootbot.game.state import BOT
from rootbot.robot.manipulator import PieceMoveTask
from rootbot.vision.observation import (
    BoardObservation,
    PiecePosition,
    RecheckReason,
    RecheckRequest,
)

CARD_GIVEN = BonusReason.CARD_GIVEN

AUTUMN = Path(__file__).resolve().parents[2] / "config" / "maps" / "autumn.yaml"
C = ClearingId
EYRIE = Faction.EYRIE
FINGERS = FingerGeometry(tip_width_mm=18, tip_thickness_mm=22, max_opening_mm=70)


class Fakes:
    def __init__(self, observations: list[BoardObservation]) -> None:
        self.calls: list[str] = []
        self.observations = observations
        self.missing: list = []  # що add_frames по черзі каже «ще не видно»; порожньо — видно все
        self.moves_to_fail = 0
        self.move_board_poses: list = []  # поза дошки, з якою кликали кожен move
        self.helpless = False  # Scanner не має чим допомогти: на перегляди кадрів немає
        self.homes_to_fail = 0
        self.lifts_to_fail = 0
        self.controller_error = False  # як у XArm: відхиляє рухи, доки не resume()
        self.board_poses: list = []  # що Orchestrator передав Scanner.set_board_pose
        self.supply: list = []  # що find_supply віддає по черзі: коти або помилка
        self.reach: list = []  # що can_reach каже по черзі (чи помилка); порожньо — дістає
        self.reach_asked: list = []

    # Arm (home тут без lift: що home спершу піднімає руку - справа самої руки, test_arm.py)
    def home(self) -> None:
        if self.homes_to_fail:
            self.homes_to_fail -= 1
            raise RuntimeError("arm stuck")
        self.calls.append("home")

    def lift(self) -> None:
        if self.controller_error:
            raise RuntimeError("controller error 31")
        if self.lifts_to_fail:
            self.lifts_to_fail -= 1
            raise RuntimeError("arm stuck")
        self.calls.append("lift")

    def stop(self) -> None:
        self.calls.append("stop")

    def resume(self) -> None:
        self.calls.append("resume")
        self.controller_error = False

    # Scanner
    def scan(self, request=None):
        if request is not None and request.reasons == [RecheckReason.SUPPLY]:
            self.calls.append("scan supply")
            return ["frame"]
        self.calls.append("scan" if request is None else f"scan {request.clearings}")
        return [] if self.helpless and request is not None else ["frame"]

    def set_board_pose(self, board_in_base) -> None:
        self.board_poses.append(board_in_base)

    # Detector
    def _next(self):
        result = self.observations.pop(0) if len(self.observations) > 1 else self.observations[0]
        return result if isinstance(result, tuple) else (result, None)

    def add_frames(self, frames, target=None):
        self.calls.append("add")
        return self.missing.pop(0) if self.missing else None

    def detect(self):
        self.calls.append("detect")
        return self._next()

    def clearings_mask(self, clearings):
        return clearings

    def refine(self, observation, frames):
        self.calls.append("refine")
        return self._next()

    def find_supply(self, frame, area, known=()):
        seen = self.supply.pop(0) if len(self.supply) > 1 else self.supply[0]
        if isinstance(seen, Exception):
            raise seen
        return [cat for cat in seen if area.contains(cat)], "board pose"

    # Manipulator
    def move(self, task, board_in_base) -> None:
        self.move_board_poses.append(board_in_base)
        if self.controller_error:
            raise RuntimeError("controller error 31")
        if self.moves_to_fail:
            self.moves_to_fail -= 1
            raise RuntimeError("gripper missed")
        self.calls.append(f"move {task.source} -> {task.target}")

    def can_reach(self, area, surface_mm, board_in_base) -> bool:
        self.reach_asked.append((area, surface_mm, board_in_base))
        answer = self.reach.pop(0) if self.reach else True
        if isinstance(answer, Exception):
            raise answer
        return answer


BOARD = load_board(AUTUMN)
BOT_SPACING_MM = 40


def bot_positions(pieces):
    return {
        c: {
            BOT: [
                PiecePosition(
                    PieceKind.WARRIOR,
                    BoardPoint(BOARD[c].center.x + BOT_SPACING_MM * i, BOARD[c].center.y),
                )
                for i in range(counts[BOT].warriors)
            ]
        }
        for c, counts in pieces.items()
        if BOT in counts
    }


def bot_points(observation, c):
    """Точки котів бота на галявині c з огляду."""
    return [pos.point for pos in observation.positions[C(c)][BOT]]


def obs(pieces, scores=None) -> BoardObservation:
    """Огляд усієї дошки: детектор пише кожну видиму галявину, також порожню."""
    return BoardObservation(
        pieces={c: {} for c in BOARD.clearings} | pieces,
        positions=bot_positions(pieces),
        scores=scores or {},
        confidence=1.0,
    )


def make(observations, mock=True, **game):
    """mock — запас уявний (robot.mock), підготовку вже пройдено; False — партія з підготовки."""
    cfg = load_config()
    cfg["robot"]["mock"] = mock
    cfg["orchestrator"]["tick_period_s"] = 0
    cfg["orchestrator"]["bonus_score_delay_s"] = 0
    cfg["orchestrator"]["notice_s"] = 0
    cfg["game"]["dice"] = "manual"  # кидок у тестах задає тест; кидок бота — dice="software"
    cfg["game"].update(game)
    board = load_board(AUTUMN)
    fakes = Fakes(observations)
    server = OperatorServer(die_max=cfg["game"]["die_max"])
    board_map = create_board_map(cfg)
    o = Orchestrator(
        arm=fakes,
        scanner=fakes,
        detector=fakes,
        board=board,
        board_map=board_map,
        planner=MovePlanner(
            board,
            board_map,
            [],
            FINGERS,
            cfg["robot"]["plan_margin_mm"],
            cfg["robot"]["plan_spot_step_mm"],
            cfg["robot"]["grasp_yaw_step_deg"],
            cfg["vision"]["merge_mm"],
            cfg["supply"]["spacing_mm"],
            cfg["supply"]["surface_mm"],
        ),
        manipulator=fakes,
        server=server,
        cfg=cfg,
    )
    if mock:
        o.find_supply()
    return o, fakes, server


def tick_until(o, condition, limit=50):
    for _ in range(limit):
        o.tree.tick()
        if condition():
            return
    raise AssertionError(f"condition not reached, status: {o.server.current_state()}")


def waiting(server, what):
    return lambda: server.current_state().waiting_for == what


def removing(server):
    return lambda: server.current_state().step.startswith("daylight: remove")


BEFORE_BATTLE = obs(
    {
        C(1): {BOT: PieceCounts(warriors=5), EYRIE: PieceCounts(warriors=1)},
        C(2): {EYRIE: PieceCounts(warriors=2)},
    }
)
AFTER_BATTLE = obs({C(1): {BOT: PieceCounts(warriors=5)}, C(2): {EYRIE: PieceCounts(warriors=2)}})
FOX_1 = OrderCard(Suit.FOX, (Suit.FOX,))


def center(o, c):
    return o.board[C(c)].center


def test_full_turn_order():
    o, fakes, server = make([BEFORE_BATTLE, AFTER_BATTLE])
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    assert o.ctx.state.scores[BOT] == 2  # Світанок: панує на 1 з 5 воїнами

    assert server.current_state().phase == Phase.DAYLIGHT
    server.order_card(FOX_1)
    tick_until(o, waiting(server, WaitingFor.DICE))
    assert server.current_state().battle == BattleInfo(C(1), EYRIE)  # застосунку: з ким бій
    server.dice_rolled((3, 0))  # бот 3 влучання, Династія 0
    tick_until(o, removing(server))
    assert server.current_state().battle is None
    server.your_turn()
    tick_until(o, lambda: not o.ctx.in_turn)
    assert server.current_state().phase is None  # хід скінчився

    c1, c2 = center(o, 1), center(o, 2)
    p0, p1 = bot_points(AFTER_BATTLE, 1)[:2]
    moves = [c for c in fakes.calls if c.startswith("move")]
    assert fakes.calls[:7] == [
        "scan",
        "add",
        "detect",
        "home",
        "scan [1]",
        "add",
        "detect",
    ]  # + огляд після бою
    assert moves[0] == f"move {p0} -> {c2}"  # рух: 5 - 3 воїни до ворогів; перший — у центр
    assert moves[1].startswith(f"move {p1} -> ")
    assert moves[1] != f"move {p1} -> {c2}"  # другий — поруч
    source, target = moves[2].removeprefix("move ").split(" -> ")
    assert source.startswith("BoardPoint(x=-") and target == str(c1)  # набір: 1 із запасу
    assert fakes.calls[-1] == "home"
    state = o.ctx.state
    assert state.counts(C(1), BOT).warriors == 4 and state.counts(C(2), BOT).warriors == 2
    assert not o.ctx.in_turn


def test_arm_moves_get_the_board_pose_of_the_last_scan():
    pose = Pose.from_xyz_rpy(400, 0, 20, 180, 0, 90)
    o, fakes, _ = make([replace(obs({}), board_pose=pose), obs({})])
    task = PieceMoveTask(BoardPoint(10, 20), BoardPoint(30, 40))
    o.planner.done = lambda task: (None, None)  # цілі MovePlanner тут не потрібні
    o.observe_board()
    o.ctx.arm_actions = [ArmAction([task], lambda: None)]
    o.run_arm_actions()
    o.observe_board()  # цей огляд позу не оцінив: стару не беремо, дошку могли зсунути
    o.ctx.arm_actions = [ArmAction([task], lambda: None)]
    o.run_arm_actions()
    assert fakes.move_board_poses == [pose, None]


def test_bot_rolls_the_dice():
    o, fakes, server = make([BEFORE_BATTLE, AFTER_BATTLE], dice="software")
    o.rng = random.Random(1)
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    server.order_card(FOX_1)
    tick_until(o, waiting(server, WaitingFor.DICE))
    rolls = server.current_state().battle.rolls
    assert rolls is not None and all(0 <= r <= o.die_max for r in rolls)
    for _ in range(3):  # кидок не змінюється, поки бот чекає (перезавантаження сторінки)
        o.tree.tick()
    assert server.current_state().battle.rolls == rolls
    other = ((rolls[0] + 1) % (o.die_max + 1), rolls[1])
    with pytest.raises(InvalidSignal, match="the bot rolled"):
        server.dice_rolled(other)
    server.dice_rolled(rolls)
    tick_until(o, removing(server))
    assert o.ctx.rolled is None


def test_birdsong_notice_pauses_before_daylight():
    o, fakes, server = make([BEFORE_BATTLE])
    o.notice_s = 60  # застосунок показує повідомлення, бот чекає
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, lambda: server.current_state().notice is not None)
    now = server.current_state()
    assert now.notice == Notice("birdsong", 2, (C(1),), 60)
    assert now.phase == Phase.BIRDSONG
    for _ in range(5):
        o.tree.tick()
    assert server.current_state().waiting_for is None  # ще не просить карту наказу
    o.ctx.notice_until = 0  # час минув
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    assert server.current_state().notice is None


def test_day_restarts_on_card_without_craft_cost():
    o, fakes, server = make([BEFORE_BATTLE, AFTER_BATTLE])
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    now = server.current_state()
    assert (now.cards_left, now.day_again) == (5, False)
    server.order_card(OrderCard(Suit.MOUSE, ()))  # без вартості крафту, боїв на мишачих немає
    tick_until(
        o,
        lambda: (
            o.ctx.cards_used == 1 and server.current_state().waiting_for == WaitingFor.ORDER_CARD
        ),
    )
    now = server.current_state()  # застосунок пояснює, чому знову просить карту
    assert (now.cards_left, now.day_again) == (4, True)
    server.order_card(OrderCard(Suit.RABBIT, (Suit.RABBIT,)))
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    assert o.ctx.cards_used == 2
    assert not server.current_state().day_again


def test_evening_when_schedule_runs_out():
    o, fakes, server = make([BEFORE_BATTLE, AFTER_BATTLE])
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    for _ in range(5):  # увесь Розклад без вартості крафту
        tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
        server.order_card(OrderCard(Suit.MOUSE, ()))
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    assert o.ctx.cards_used == 5  # шостої карти бот не просив: одразу Вечір
    assert server.current_state().message == "draw 5 order cards into the Schedule"


def test_failed_step_retries_then_waits_for_human():
    alone = obs({C(1): {BOT: PieceCounts(warriors=5)}})
    o, fakes, server = make([alone])
    retries = o.step_retries
    fakes.moves_to_fail = retries + 1  # усі спроби + ще одна
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    server.order_card(FOX_1)
    tick_until(o, lambda: server.current_state().step.startswith("needs help"))
    assert server.current_state().error is not None
    assert server.current_state().stuck_on == "Moves"
    for _ in range(3):
        o.tree.tick()  # без людини не продовжує
    assert server.current_state().step.startswith("needs help")

    fakes.moves_to_fail = 0
    server.your_turn()  # людина допомогла
    tick_until(o, lambda: server.current_state().stuck_on is None)
    tick_until(o, lambda: not o.ctx.in_turn)
    from_c1 = tuple(f"move {p} -> " for p in bot_points(alone, 1))
    moved = [c for c in fakes.calls if c.startswith(from_c1)]
    assert len(moved) == 2  # жодне переміщення не повторилось двічі


def tick_with_tap_after_signals(o, tap):
    """Один тик, у якому людина натискає вже після ReadSignals: крок цього тику відповіді ще не
    бачить."""
    read_signals = o.tree.root.children[0]
    read = read_signals.step

    def step():
        status = read()
        tap()
        return status

    read_signals.step = step
    try:
        o.tree.tick()
    finally:
        del read_signals.step


def test_duplicate_bot_turn_in_idle_is_rejected():
    o, fakes, server = make([BEFORE_BATTLE])
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    tick_with_tap_after_signals(o, server.your_turn)
    with pytest.raises(SignalRejected):
        server.your_turn()
    o.tree.tick()
    assert o.ctx.in_turn


def test_duplicate_order_card_is_rejected():
    o, fakes, server = make([BEFORE_BATTLE, AFTER_BATTLE])
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    tick_with_tap_after_signals(o, lambda: server.order_card(FOX_1))
    with pytest.raises(SignalRejected):
        server.order_card(FOX_1)
    o.tree.tick()
    assert o.ctx.card == FOX_1 and o.ctx.order_cards == []
    assert waiting(server, WaitingFor.DICE)()


def test_duplicate_dice_are_rejected():
    o, fakes, server = start_battle([BEFORE_BATTLE, AFTER_BATTLE])
    tick_with_tap_after_signals(o, lambda: server.dice_rolled((3, 0)))
    with pytest.raises(SignalRejected):
        server.dice_rolled((3, 0))
    o.tree.tick()
    assert o.ctx.dice == []
    assert removing(server)()


def start_battle(observations):
    o, fakes, server = make(observations)
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    server.order_card(FOX_1)
    tick_until(o, waiting(server, WaitingFor.DICE))
    return o, fakes, server


def test_battle_losses_wait_for_bot_turn_before_rescan():
    o, fakes, server = start_battle([BEFORE_BATTLE, AFTER_BATTLE])
    server.dice_rolled((3, 0))
    tick_until(o, removing(server))
    for _ in range(3):
        o.tree.tick()

    status = server.current_state()
    assert status.waiting_for == WaitingFor.YOUR_TURN
    assert status.message == f"{EYRIE.value}: remove 1 in clearing 1"
    assert fakes.calls[-1] == "home"
    assert "scan [1]" not in fakes.calls

    server.your_turn()
    tick_until(o, lambda: not o.ctx.in_turn)
    assert fakes.calls[fakes.calls.index("home") + 1] == "scan [1]"


def test_bot_turn_pressed_before_the_wait_does_not_skip_it():
    o, fakes, server = start_battle([BEFORE_BATTLE, AFTER_BATTLE])
    o.ctx.resume = True
    server.dice_rolled((3, 0))
    tick_until(o, removing(server))
    for _ in range(3):
        o.tree.tick()

    assert removing(server)()
    assert "scan [1]" not in fakes.calls


def test_no_battles_no_wait_for_removals():
    alone = obs({C(1): {BOT: PieceCounts(warriors=5)}})
    o, fakes, server = make([alone])
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    server.order_card(FOX_1)
    tick_until(o, lambda: not o.ctx.in_turn)
    assert fakes.calls.count("home") == 1


def test_move_onto_unscanned_clearing_scans_it_and_continues():
    o, fakes, server = make([BEFORE_BATTLE, AFTER_BATTLE])
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    assert C(2) not in o.planner.bot_positions and not o.board_map.scanned(C(2))
    server.order_card(FOX_1)
    tick_until(o, waiting(server, WaitingFor.DICE))
    server.dice_rolled((3, 0))
    tick_until(o, removing(server))
    server.your_turn()
    tick_until(o, lambda: not o.ctx.in_turn)

    c2 = center(o, 2)
    scan = fakes.calls.index("scan [2]")
    first_move = next(i for i, c in enumerate(fakes.calls) if c.startswith("move"))
    assert scan < first_move
    assert fakes.calls[first_move].endswith(f" -> {c2}")
    assert server.current_state().error is None
    assert not o.ctx.in_turn


def test_clearing_still_unknown_after_scan_waits_for_human():
    no_positions = replace(obs({C(1): {BOT: PieceCounts(warriors=5)}}), positions={})
    o, fakes, server = make([no_positions])
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    server.order_card(FOX_1)
    tick_until(o, lambda: server.current_state().step.startswith("needs help"))

    state = server.current_state()
    assert state.waiting_for == WaitingFor.YOUR_TURN
    assert "clearing 1 needs a scan" in state.error
    assert "scan [1]" in fakes.calls
    assert not any(c.startswith("move") for c in fakes.calls)


def test_failed_arm_move_changes_nothing_until_retry_succeeds():
    alone = obs({C(1): {BOT: PieceCounts(warriors=5)}})
    o, fakes, server = make([alone])
    state = o.ctx.state
    state.update(pieces=alone.pieces, keep_clearing=None, scores={})
    o.board_map.update(alone, [C(1), C(2)])
    o.planner.process(alone, [C(1), C(2)])
    o.ctx.arm_actions = [o.move_action(Move(C(1), C(2), 2))]
    tasks = list(o.ctx.arm_actions[0].tasks)
    before = {c: list(points) for c, points in o.planner.bot_positions.items()}
    map_before = list(o.board_map.map2d.pieces)
    fakes.moves_to_fail = 1
    with pytest.raises(RuntimeError):
        o.run_arm_actions()
    assert o.planner.bot_positions == before
    assert o.board_map.map2d.pieces == map_before
    assert o.planner.goals == tasks
    assert state.counts(C(1), BOT).warriors == 5 and state.counts(C(2), BOT).warriors == 0

    o.run_arm_actions()
    o.run_arm_actions()
    assert o.planner.goals == [] and o.ctx.arm_actions == []
    assert o.planner.bot_positions[C(1)] == bot_points(alone, 1)[2:]
    assert o.planner.bot_positions[C(2)] == [task.target for task in tasks]
    assert o.board_map.pieces_on(C(2)) == [
        o.board_map.piece_at(PieceKind.WARRIOR, task.target) for task in tasks
    ]
    assert len(o.board_map.pieces_on(C(1))) == 3
    assert state.counts(C(1), BOT).warriors == 3 and state.counts(C(2), BOT).warriors == 2


def test_game_end_drops_unfinished_arm_actions():
    alone = obs({C(1): {BOT: PieceCounts(warriors=5)}})
    o, fakes, server = make([alone])
    fakes.moves_to_fail = 100
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    server.order_card(FOX_1)
    tick_until(o, lambda: server.current_state().step.startswith("needs help"))
    assert o.ctx.arm_actions

    server.end_game()
    o.run()
    assert o.ctx.arm_actions == [] and o.planner.goals == []
    assert o.ctx.state.counts(C(1), BOT).warriors == 5


TRACK = [BoardPoint(0, i) for i in range(31)]


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_card_given_moves_the_token_after_the_delay_then_scores(monkeypatch):
    clock = Clock()
    monkeypatch.setattr("rootbot.app.orchestrator.time", clock)
    o, fakes, server = make([BEFORE_BATTLE])
    o.planner.score_track, o.bonus_score_delay_s = TRACK, 4
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.bonus_score(CARD_GIVEN)
    for _ in range(3):
        o.tree.tick()
    assert fakes.calls == []
    assert o.ctx.state.scores.get(BOT, 0) == 0
    assert server.current_state().message == "the arm moves the score token in 4 s"

    clock.now = 4.0
    o.tree.tick()
    assert fakes.calls == [f"move {TRACK[0]} -> {TRACK[1]}"]
    assert o.ctx.state.scores[BOT] == 1
    assert o.ctx.bonus_scores == []


def test_failed_token_move_waits_for_human_and_scores_once():
    o, fakes, server = make([BEFORE_BATTLE])
    o.planner.score_track = TRACK
    fakes.moves_to_fail = o.step_retries + 1
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.bonus_score(CARD_GIVEN)
    tick_until(o, lambda: server.current_state().step.startswith("needs help"))
    assert server.current_state().error is not None
    assert o.ctx.state.scores.get(BOT, 0) == 0

    server.your_turn()
    tick_until(o, lambda: not o.ctx.arm_actions)
    for _ in range(5):
        o.tree.tick()
    assert o.ctx.state.scores[BOT] == 1
    assert fakes.calls.count(f"move {TRACK[0]} -> {TRACK[1]}") == 1
    assert not o.ctx.turn_requested and not o.ctx.in_turn


def test_card_given_without_score_track_scores_at_once():
    o, fakes, server = make([BEFORE_BATTLE])
    o.bonus_score_delay_s = 4
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.bonus_score(CARD_GIVEN)
    o.tree.tick()
    assert o.ctx.state.scores[BOT] == 1
    assert not any(c.startswith("move") for c in fakes.calls)


def test_failed_home_at_turn_end_waits_for_human_without_new_turn():
    alone = obs({C(1): {BOT: PieceCounts(warriors=5)}})
    o, fakes, server = make([alone])
    fakes.homes_to_fail = 100
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    server.order_card(FOX_1)
    tick_until(o, lambda: server.current_state().step == "needs help: FinishTurn")
    score = o.ctx.state.scores[BOT]
    for _ in range(5):
        o.tree.tick()

    status = server.current_state()
    assert status.waiting_for == WaitingFor.YOUR_TURN
    assert status.error == "FinishTurn: arm stuck"
    assert fakes.calls[-1] == "lift"  # чекаємо людину: лише вгору, у home більше не пробує
    assert o.ctx.in_turn and fakes.calls.count("scan") == 1
    assert o.ctx.state.scores[BOT] == score

    fakes.homes_to_fail = 0
    server.your_turn()
    tick_until(o, lambda: not o.ctx.in_turn)
    for _ in range(5):
        o.tree.tick()
    assert fakes.calls.count("scan") == 1
    assert o.ctx.state.scores[BOT] == score


def test_failed_step_only_lifts_the_arm_and_waits_for_human():
    alone = obs({C(1): {BOT: PieceCounts(warriors=5)}})
    o, fakes, server = make([alone])
    fakes.moves_to_fail = 100
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    server.order_card(FOX_1)
    tick_until(o, lambda: server.current_state().step.startswith("needs help"))
    for _ in range(5):
        o.tree.tick()

    assert fakes.calls[-1] == "lift" and fakes.calls.count("lift") == 1
    assert "home" not in fakes.calls and "stop" not in fakes.calls

    fakes.moves_to_fail = 0
    server.your_turn()
    tick_until(o, lambda: not o.ctx.in_turn)
    assert fakes.calls[-1] == "home"  # кінець ходу: у home лише тепер


def test_controller_error_is_cleared_only_after_the_operator_signal():
    alone = obs({C(1): {BOT: PieceCounts(warriors=5)}})
    o, fakes, server = make([alone])
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    fakes.controller_error = True
    server.order_card(FOX_1)
    tick_until(o, lambda: server.current_state().step.startswith("needs help"))
    for _ in range(5):
        o.tree.tick()
    # ні повтори, ні очікування помилку не стирають, тож рука й не піднялась
    assert "resume" not in fakes.calls and "lift" not in fakes.calls

    server.your_turn()
    tick_until(o, lambda: not o.ctx.in_turn)
    assert fakes.calls.count("resume") == 1
    after = fakes.calls[fakes.calls.index("resume") :]
    assert after[1] == "lift"  # спершу вгору, щоб повтор кроку не зачепив дошку


def test_failed_lift_when_asking_human_is_reported():
    alone = obs({C(1): {BOT: PieceCounts(warriors=5)}})
    o, fakes, server = make([alone])
    fakes.moves_to_fail = 100
    fakes.lifts_to_fail = 1
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    server.order_card(FOX_1)
    tick_until(o, lambda: server.current_state().step.startswith("needs help"))

    status = server.current_state()
    assert status.waiting_for == WaitingFor.YOUR_TURN
    assert "arm lift failed: arm stuck" in status.error
    assert "home" not in fakes.calls


def test_aborted_turn_without_game_over_only_lifts_the_arm():
    o, fakes, server = make([BEFORE_BATTLE])
    o.ctx.in_turn, o.ctx.error = True, "no order card"
    AbortTurn(o).step()

    assert fakes.calls == ["lift"]
    assert not o.ctx.in_turn
    assert server.current_state().step == "turn aborted"


def test_failed_home_in_abort_turn_is_reported():
    o, fakes, server = make([obs({}, scores={EYRIE: 30})])
    fakes.homes_to_fail = 1
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, lambda: o.ctx.game_over)
    o.run()
    assert not o.ctx.in_turn
    assert "arm home failed: arm stuck" in server.current_state().error


def test_birdsong_reaching_win_points_ends_the_game_at_once():
    o, fakes, server = make([BEFORE_BATTLE])
    o.planner.score_track = TRACK
    o.ctx.state.scores[BOT] = 28
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, lambda: o.ctx.game_over)

    assert fakes.calls == ["scan", "add", "detect", f"move {TRACK[28]} -> {TRACK[30]}", "home"]
    assert o.ctx.state.scores[BOT] == 30
    assert not o.ctx.in_turn and o.ctx.arm_actions == [] and o.planner.goals == []
    assert server.current_state().message == "bot reached 30 VP: game over"
    assert o.ctx.winner == BOT
    o.run()  # кінець гри: бот чекає «Play again»
    now = server.current_state()
    assert (now.waiting_for, now.game_over, now.winner) == (WaitingFor.NEW_GAME, True, BOT)


def test_card_given_reaching_win_points_ends_the_game():
    o, fakes, server = make([BEFORE_BATTLE])
    o.planner.score_track = TRACK
    o.ctx.state.scores[BOT] = 29
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.bonus_score(CARD_GIVEN)
    tick_until(o, lambda: o.ctx.game_over)
    o.run()

    assert fakes.calls == [f"move {TRACK[29]} -> {TRACK[30]}"]
    assert o.ctx.state.scores[BOT] == 30
    status = server.current_state()
    assert status.step == "game over"
    assert status.message == "bot reached 30 VP: game over"


def test_every_bonus_reason_needs_points():
    cfg_points = {"card_given": 1, "brutal_tactics": 1}  # без stand_and_deliver
    with pytest.raises(FatalError, match="stand_and_deliver"):
        make([BEFORE_BATTLE], bonus_points=cfg_points)


@pytest.mark.parametrize(
    ("dice", "error"),
    [("automated", "is planned"), ("magic", "unknown value 'magic'")],
)
def test_unsupported_dice_stop_at_construction(dice, error):
    with pytest.raises(FatalError, match=error):
        make([BEFORE_BATTLE], dice=dice)


def test_card_given_scores_when_idle():
    o, fakes, server = make([BEFORE_BATTLE])
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.bonus_score(CARD_GIVEN)
    tick_until(o, lambda: not o.ctx.bonus_scores)
    assert o.ctx.state.scores[BOT] == 1


def test_card_scores_between_turns_add_up():
    o, fakes, server = make([BEFORE_BATTLE])
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))  # хід людей: ПО можна давати
    server.bonus_score(BonusReason.BRUTAL_TACTICS)
    server.bonus_score(BonusReason.STAND_AND_DELIVER)
    server.bonus_score(CARD_GIVEN)
    tick_until(o, lambda: not o.ctx.bonus_scores)
    assert o.ctx.state.scores[BOT] == 3


def record_messages(server):
    """Усі повідомлення людям (message), які Orchestrator ставив у статус."""
    messages = []
    set_status = server.set_status

    def spy(**changes):
        if "message" in changes:
            messages.append(changes["message"])
        set_status(**changes)

    server.set_status = spy
    return messages


def battle(observations, rolls, **cards):
    """Хід із боєм на галявині 1 (карта лиса) з кидком rolls і картами захисника cards."""
    o, fakes, server = make(observations)
    messages = record_messages(server)
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    server.order_card(FOX_1)
    tick_until(o, waiting(server, WaitingFor.DICE))
    server.dice_rolled(rolls, **cards)
    tick_until(o, removing(server))  # бій скінчився: люди знімають втрати
    return o, fakes, messages


def test_battle_scores_for_enemy_buildings():
    with_building = obs(
        {
            C(1): {BOT: PieceCounts(warriors=5), EYRIE: PieceCounts(warriors=1, buildings=1)},
            C(2): {EYRIE: PieceCounts(warriors=2)},
        }
    )
    o, fakes, messages = battle([with_building, AFTER_BATTLE], (3, 0))
    assert o.ctx.state.scores[BOT] == 3  # Світанок 2 + будівля 1
    assert f"{EYRIE.value}: remove 2 in clearing 1 (1 of them buildings or tokens)" in messages


def test_defender_cards_change_the_battle():
    o, fakes, messages = battle([BEFORE_BATTLE, AFTER_BATTLE], (3, 1), armorers=True, sappers=True)
    assert f"{EYRIE.value}: remove 0 in clearing 1" in messages
    to_supply = [c for c in fakes.calls if "-> BoardPoint(x=-" in c]  # запас — ліворуч від дошки
    assert len(to_supply) == 2  # 1 з кубика + 1 Sappers


def test_win_points_end_the_game():
    o, fakes, server = make([obs({}, scores={EYRIE: 30})])
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, lambda: o.ctx.game_over)
    assert fakes.calls[-1] == "home"
    assert o.ctx.winner == EYRIE


def test_end_game_signal_stops_run():
    o, fakes, server = make([BEFORE_BATTLE])
    server.set_status(message="remove 2 warriors")  # з минулої партії
    server.end_game()
    o.run()
    now = server.current_state()
    assert (now.step, now.waiting_for, now.winner) == ("game over", WaitingFor.NEW_GAME, None)
    assert now.game_over and not now.message  # нова партія почалась із чистого стану


def test_end_game_mid_turn_sends_the_arm_home():
    o, fakes, server = make([BEFORE_BATTLE])
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    server.end_game()
    o.run()
    assert fakes.calls[-1] == "home"
    assert not o.ctx.in_turn


def test_wait_for_new_game():
    server = OperatorServer(die_max=3)
    server.set_status(waiting_for=WaitingFor.NEW_GAME)
    server.end_game()  # після кінця гри інші сигнали відкидаються
    server.new_game()
    assert wait_for_new_game(server, poll_s=0, timeout_s=1)
    assert server.next_signal() is None
    assert not wait_for_new_game(server, poll_s=0, timeout_s=0)


@pytest.mark.parametrize("track", [[BoardPoint(0, i) for i in range(31)]])
def test_score_token_is_moved(track):
    o, fakes, server = make([BEFORE_BATTLE])
    o.planner.score_track = track
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.bonus_score(CARD_GIVEN)
    tick_until(o, lambda: not o.ctx.bonus_scores)
    assert fakes.calls == [f"move {track[0]} -> {track[1]}"]


def test_scans_until_covered_then_detects():
    o, fakes, server = make([BEFORE_BATTLE])
    fakes.missing = [RecheckRequest([C(5)], [RecheckReason.NOT_VISIBLE])]
    assert o.observe_board() is BEFORE_BATTLE
    assert fakes.calls == ["scan", "add", "scan [5]", "add", "detect"]


def test_detector_refines_until_sure():
    unsure = RecheckRequest([C(5)], [RecheckReason.DISAGREE])
    o, fakes, server = make([(BEFORE_BATTLE, unsure), (AFTER_BATTLE, unsure), (AFTER_BATTLE, None)])
    assert o.observe_board() is AFTER_BATTLE
    assert fakes.calls == ["scan", "add", "detect", "scan [5]", "refine", "scan [5]", "refine"]


def test_scanner_follows_the_board_pose_of_each_detect_and_refine():
    unsure = RecheckRequest([C(5)], [RecheckReason.DISAGREE])
    moved = Pose.from_xyz_rpy(400, -220, 0, 180, 0, 0)
    found, lost = replace(BEFORE_BATTLE, board_pose=moved), replace(AFTER_BATTLE, board_pose=None)
    o, fakes, server = make([(found, unsure), (lost, None)])
    o.observe_board()
    assert fakes.board_poses == [moved, None]  # None Scanner пропускає сам (лишає попередню)


def test_no_frames_no_repeated_request():
    o, fakes, server = make([(BEFORE_BATTLE, RecheckRequest([C(5)], [RecheckReason.DISAGREE]))])
    fakes.missing = [RecheckRequest([C(5)], [RecheckReason.NOT_VISIBLE])] * 2
    fakes.helpless = True
    assert o.observe_board() is BEFORE_BATTLE
    assert fakes.calls == ["scan", "add", "scan [5]", "detect", "scan [5]"]


def test_rechecks_share_one_limit():
    o, fakes, server = make(
        [(BEFORE_BATTLE, RecheckRequest([C(5)], [RecheckReason.DISAGREE]))]
    )  # завжди ще
    fakes.missing = [RecheckRequest([C(5)], [RecheckReason.NOT_VISIBLE])] * 2
    assert o.observe_board() is BEFORE_BATTLE
    assert fakes.calls.count("add") - 1 + fakes.calls.count("refine") == o.max_rechecks


def test_board_not_found_scans_the_whole_board_again():
    o, fakes, server = make([BoardObservation(), BEFORE_BATTLE])
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    assert fakes.calls[:6] == ["scan", "add", "detect", "scan", "add", "detect"]
    assert o.ctx.state.counts(C(1), BOT).warriors == 5


def test_board_never_found_waits_for_human():
    o, fakes, server = make([BoardObservation()])
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, lambda: server.current_state().step.startswith("needs help"))

    state = server.current_state()
    assert state.waiting_for == WaitingFor.YOUR_TURN
    assert "board not found on any frame" in state.error


def test_partial_scan_without_requested_clearings_scans_them_again():
    o, fakes, server = make([BoardObservation(pieces={C(1): {}}), BEFORE_BATTLE])
    request = RecheckRequest([C(5)], [RecheckReason.NEEDS_SCAN])
    assert o.observe_board(target=[C(5)], request=request) is BEFORE_BATTLE
    assert fakes.calls == ["scan [5]", "add", "detect", "scan [5]", "add", "detect"]


# --- запас ---

CATS = [BoardPoint(-60 - 35 * i, 200) for i in range(3)]
RECRUIT_ONLY = obs({C(1): {BOT: PieceCounts(warriors=1)}, C(2): {EYRIE: PieceCounts(warriors=2)}})


def prepared(supply):
    """Партія зі справжнім (не уявним) запасом після підготовки; supply — див. Fakes.supply."""
    o, fakes, server = make([RECRUIT_ONLY], mock=False)
    fakes.supply = supply
    tick_until(o, waiting(server, WaitingFor.SUPPLY))
    server.supply_ready()
    return o, fakes, server


def recruit_one(o, server, condition):
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    server.your_turn()
    tick_until(o, waiting(server, WaitingFor.ORDER_CARD))
    server.order_card(FOX_1)
    tick_until(o, condition)


def test_preparation_finds_the_supply_before_the_first_turn():
    o, fakes, server = make([RECRUIT_ONLY], mock=False)
    fakes.supply = [CATS]
    tick_until(o, waiting(server, WaitingFor.SUPPLY))
    assert "at least 10 cm from the table edge" in server.current_state().message
    with pytest.raises(SignalRejected):
        server.your_turn()
    assert fakes.calls == []  # рука чекає підтвердження

    server.supply_ready()
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    assert fakes.calls == ["scan supply", "home"]
    assert o.planner.supply_zone == BoardRect(-180, 150, -10, 250)
    surface = o.supply["surface_mm"]
    assert fakes.reach_asked == [(o.planner.supply_zone, surface, "board pose")]
    assert o.planner.bot_positions[SUPPLY] == CATS
    state = server.current_state()
    assert state.message == "" and (state.supply_count, state.total_warriors) == (3, 25)


@pytest.mark.parametrize(
    ("seen", "error"),
    [
        ([], "No bot warriors found left of the board."),
        (TemporaryError("Can't see the board."), "Can't see the board."),
    ],
)
def test_supply_not_found_asks_again_until_it_is(seen, error):
    o, fakes, server = prepared([seen, CATS])
    tick_until(o, waiting(server, WaitingFor.SUPPLY))
    assert server.current_state().error == error
    assert "table edge" in server.current_state().message
    assert o.planner.supply_zone is None and fakes.calls == ["scan supply", "lift"]

    server.supply_ready()
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    assert server.current_state().error is None
    assert o.planner.bot_positions[SUPPLY] == CATS


@pytest.mark.parametrize(
    ("answer", "error"),
    [
        (False, "The arm can't reach the far side of the supply. "),
        (RuntimeError("arm: timeout"), "arm: timeout"),  # збій руки показуємо як є
    ],
)
def test_unreachable_supply_is_not_kept_and_people_are_asked_again(answer, error):
    o, fakes, server = make([RECRUIT_ONLY], mock=False)
    fakes.supply, fakes.reach = [CATS], [answer]
    tick_until(o, waiting(server, WaitingFor.SUPPLY))
    server.supply_ready()
    tick_until(o, waiting(server, WaitingFor.SUPPLY))
    state = server.current_state()
    assert state.error.startswith(error) and state.supply_count is None
    assert o.planner.supply_zone is None and fakes.calls == ["scan supply", "lift"]

    server.supply_ready()
    tick_until(o, waiting(server, WaitingFor.YOUR_TURN))
    assert server.current_state().supply_count == len(CATS)


def test_supply_is_looked_at_every_turn_and_its_zone_stays():
    moved = [BoardPoint(-100, 210)]
    o, fakes, server = prepared([CATS, moved])
    recruit_one(o, server, lambda: not o.ctx.in_turn and o.ctx.cards_used == 1)
    assert fakes.calls.count("scan supply") == 2
    assert any(c.startswith(f"move {moved[0]} -> ") for c in fakes.calls)
    assert o.planner.bot_positions[SUPPLY] == []
    assert server.current_state().supply_count == 0
    assert o.planner.supply_zone == BoardRect(-180, 150, -10, 250)


def test_failed_look_at_the_supply_keeps_the_known_cats():
    o, fakes, server = prepared([CATS, TemporaryError("Can't see the board.")])
    recruit_one(o, server, lambda: not o.ctx.in_turn and o.ctx.cards_used == 1)
    assert len(o.planner.bot_positions[SUPPLY]) == len(CATS) - 1
    assert server.current_state().error is None


def test_empty_supply_waits_for_human_then_takes_the_returned_cat():
    o, fakes, server = prepared([CATS, []])
    recruit_one(o, server, lambda: server.current_state().stuck_on == "Recruits")
    assert "supply: 0 known bot piece positions, 1 needed" in server.current_state().error

    fakes.supply = [CATS[:1]]  # люди поставили кота назад
    server.your_turn()
    tick_until(o, lambda: not o.ctx.in_turn)
    assert any(c.startswith(f"move {CATS[0]} -> ") for c in fakes.calls)


def test_mock_supply_has_every_warrior_and_room_for_the_ones_on_the_map():
    o, _, _ = make([RECRUIT_ONLY])
    assert len(o.planner.bot_positions[SUPPLY]) == 25
    assert len(o.planner.supply_spots(11)) == 11
