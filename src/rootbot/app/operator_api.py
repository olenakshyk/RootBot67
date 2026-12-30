"""HTTP API застосунку оператора поверх OperatorServer (ADR 0006).

Шляхи й формат: docs/requirements/operator-server.md -> HTTP API.

Обробники лише викликають методи OperatorServer: сигнали йдуть у його чергу, стан читається
з current_state(). Самі обробники нічого не знають про game, vision, robot (NFR-S3).
Той самий сервер роздає й сам застосунок (static/, Preact + htm без збірки) за адресою «/».
Довідники для застосунку (масті, вартості крафту, фракції) — GET /meta, щоб сторінка не
повторювала їх у JS. Схема API зафіксована в docs/api/openapi.json (оновлення:
scripts/export_openapi.py; тест порівнює знімок із поточною схемою).

start_operator_api() запускає uvicorn у фоновому потоці (daemon), Orchestrator лишається
в головному. Хост, порт і дозволені джерела (CORS) — у config/default.yaml -> operator_server.
"""

from __future__ import annotations

import logging
import threading
import time
from http import HTTPStatus
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool

from rootbot.app.operator_ui import (
    InvalidSignal,
    OperatorServer,
    Phase,
    SignalRejected,
    WaitingFor,
)
from rootbot.common.errors import TemporaryError
from rootbot.common.types import (
    CARD_SUITS,
    CRAFT_SUITS,
    MAX_CRAFT_COST,
    BonusReason,
    Faction,
    OrderCard,
    Suit,
)

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"  # застосунок оператора


class OrderCardIn(BaseModel):
    suit: Suit
    craft_cost: list[Suit] = Field(default_factory=list)


class DiceIn(BaseModel):
    rolls: tuple[int, int]
    vagabond_swords: int | None = Field(default=None, ge=0)
    armorers: StrictBool = False  # захисник скинув Armorers
    sappers: StrictBool = False  # захисник скинув Sappers


class BonusIn(BaseModel):
    reason: BonusReason  # за що ПО; скільки — game.bonus_points


class BattleOut(BaseModel):
    clearing: int
    defender: Faction
    rolls: tuple[int, int] | None  # кидок бота (game.dice: software); None — кидок вводить людина


class NoticeOut(BaseModel):
    kind: Literal["birdsong"]
    points: int
    clearings: list[int]
    seconds: float  # скільки показувати, перш ніж бот піде далі


class SupplyMoveOut(BaseModel):
    clearing: int
    count: int
    to_supply: bool  # true — з галявини в запас, false — із запасу на галявину


class StateOut(BaseModel):
    step: str  # підпис для людини; застосунок його не розбирає
    waiting_for: WaitingFor | None
    scores: dict[str, int]  # фракція (Faction.value) -> ПО
    message: str
    error: str | None
    phase: Phase | None  # фаза ходу бота; None — не його хід
    day_again: bool  # День заново: попередня карта була без вартості крафту
    stuck_on: str | None  # крок, який людина має доробити руками (вузол дерева)
    game_over: bool
    battle: BattleOut | None  # бій, для якого чекаємо кубики
    winner: Faction | None  # хто набрав win_points
    notice: NoticeOut | None  # повідомлення бота людям
    cards_left: int | None  # карт Розкладу ще не відкрито (поки чекаємо карту наказу)
    supply_move: SupplyMoveOut | None  # яких котів бота перенести людині замість руки


class MetaOut(BaseModel):
    """Довідники для застосунку: у JS лишаються лише назви, кольори й значки."""

    suits: list[Suit]  # масті карти наказу
    craft_symbols: list[Suit]  # символи вартості крафту
    max_craft_cost: int  # найбільше символів у вартості крафту
    factions: list[Faction]
    bonus_reasons: list[BonusReason]  # за що оператор може дати боту ПО між ходами
    die_max: int  # кубик бою: 0..die_max


def create_app(server: OperatorServer, cors_origins: list[str] | None = None) -> FastAPI:
    app = FastAPI(title="RootBot operator API", version="1")
    if cors_origins:
        # застосунок у браузері може бути відкритий з іншої адреси, ніж цей сервер
        app.add_middleware(
            CORSMiddleware, allow_origins=cors_origins, allow_methods=["*"], allow_headers=["*"]
        )

    accepted = HTTPStatus.ACCEPTED  # сигнал у черзі; що з ним зробив бот — у /state

    @app.exception_handler(SignalRejected)
    def rejected(request: Request, e: SignalRejected) -> JSONResponse:
        # бот зараз чекає іншого сигналу (FR-S5) або вже прийняв цей (подвійний тап, FR-S6)
        return JSONResponse({"detail": str(e)}, status_code=HTTPStatus.CONFLICT)

    @app.exception_handler(InvalidSignal)
    def invalid(request: Request, e: InvalidSignal) -> JSONResponse:
        # сигнал хибний сам по собі (напр. кидок поза 0..game.die_max): як хибне тіло
        return JSONResponse({"detail": str(e)}, status_code=HTTPStatus.UNPROCESSABLE_ENTITY)

    @app.post("/signals/your-turn", status_code=accepted)
    def your_turn() -> None:
        server.your_turn()

    @app.post("/signals/end-game", status_code=accepted)
    def end_game() -> None:
        server.end_game()

    @app.post("/signals/new-game", status_code=accepted)
    def new_game() -> None:
        server.new_game()

    @app.post("/signals/bonus-score", status_code=accepted)
    def bonus_score(bonus: BonusIn) -> None:
        server.bonus_score(bonus.reason)

    @app.post("/signals/order-card", status_code=accepted)
    def order_card(card: OrderCardIn) -> None:
        try:
            # масті й те, що така вартість крафту є в колоді, перевіряє сам OrderCard
            order = OrderCard(card.suit, tuple(card.craft_cost))
        except ValueError as e:
            raise HTTPException(HTTPStatus.UNPROCESSABLE_ENTITY, str(e)) from e
        server.order_card(order)

    @app.post("/signals/dice", status_code=accepted)
    def dice(roll: DiceIn) -> None:
        server.dice_rolled(
            roll.rolls, roll.vagabond_swords, armorers=roll.armorers, sappers=roll.sappers
        )

    @app.get("/state")
    def state() -> StateOut:
        now = server.current_state()
        return StateOut(
            step=now.step,
            waiting_for=now.waiting_for,
            scores={faction.value: points for faction, points in now.scores.items()},
            message=now.message,
            error=now.error,
            phase=now.phase,
            day_again=now.day_again,
            stuck_on=now.stuck_on,
            game_over=now.game_over,
            battle=BattleOut(
                clearing=now.battle.clearing,
                defender=now.battle.defender,
                rolls=now.battle.rolls,
            )
            if now.battle
            else None,
            winner=now.winner,
            notice=NoticeOut(
                kind=now.notice.kind,
                points=now.notice.points,
                clearings=list(now.notice.clearings),
                seconds=now.notice.seconds,
            )
            if now.notice
            else None,
            cards_left=now.cards_left,
            supply_move=SupplyMoveOut(
                clearing=now.supply_move.clearing,
                count=now.supply_move.count,
                to_supply=now.supply_move.to_supply,
            )
            if now.supply_move
            else None,
        )

    @app.get("/meta")
    def meta() -> MetaOut:
        return MetaOut(
            suits=list(CARD_SUITS),
            craft_symbols=list(CRAFT_SUITS),
            max_craft_cost=MAX_CRAFT_COST,
            factions=list(Faction),
            bonus_reasons=list(BonusReason),
            die_max=server.die_max,
        )

    # останнім: шляхи API вище мають перевагу над файлами
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="app")
    return app


class OperatorApi:
    """uvicorn у фоновому потоці. stop() — щоб програма завершилась чисто."""

    def __init__(self, server: uvicorn.Server, thread: threading.Thread) -> None:
        self._server = server
        self._thread = thread

    @property
    def port(self) -> int:
        """Справжній порт (важливо, якщо в конфігу port: 0 — будь-який вільний)."""
        return self._server.servers[0].sockets[0].getsockname()[1]

    def stop(self, timeout_s: float = 5) -> None:
        self._server.should_exit = True
        self._thread.join(timeout_s)


def start_operator_api(server: OperatorServer, cfg: dict) -> OperatorApi:
    """Запустити HTTP API й дочекатися, поки він слухає порт.

    Порт зайнятий чи сервер не встиг стартувати -> TemporaryError (main повторить спробу).
    """

    api_cfg = cfg["operator_server"]
    app = create_app(server, api_cfg["cors_origins"])
    # log_config=None: логи uvicorn ідуть у наш логер (main.setup_logging);
    # без access-логу, бо застосунок постійно опитує /state
    config = uvicorn.Config(
        app, host=api_cfg["host"], port=api_cfg["port"], log_config=None, access_log=False
    )
    uv_server = uvicorn.Server(config)

    def run() -> None:
        try:
            uv_server.run()
        except SystemExit:  # uvicorn так завершується, якщо не зміг стартувати (порт зайнятий)
            pass

    thread = threading.Thread(target=run, name="operator-api", daemon=True)
    thread.start()

    deadline = time.monotonic() + api_cfg["start_timeout_s"]
    while not uv_server.started:
        if not thread.is_alive():  # uvicorn завершився сам: найчастіше порт зайнятий
            raise TemporaryError(
                f"operator API did not start on {api_cfg['host']}:{api_cfg['port']} (port in use?)"
            )
        if time.monotonic() > deadline:
            uv_server.should_exit = True
            raise TemporaryError(f"operator API did not start in {api_cfg['start_timeout_s']} s")
        time.sleep(0.01)

    api = OperatorApi(uv_server, thread)
    log.info(f"operator API: http://{api_cfg['host']}:{api.port}")
    return api
