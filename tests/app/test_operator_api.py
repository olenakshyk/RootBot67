import importlib.util
import json
import socket
import urllib.request

import pytest
from fastapi.testclient import TestClient

from rootbot.app.operator_api import create_app, start_operator_api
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
from rootbot.common.errors import TemporaryError
from rootbot.common.types import BonusReason, ClearingId, Faction, OrderCard, Suit
from rootbot.config import ROOT

CARD_GIVEN = BonusReason.CARD_GIVEN

EMPTY_STATE = {
    "step": "starting",
    "waiting_for": None,
    "scores": {},
    "message": "",
    "error": None,
    "phase": None,
    "day_again": False,
    "stuck_on": None,
    "game_over": False,
    "battle": None,
    "winner": None,
    "notice": None,
    "cards_left": None,
    "supply_count": None,
    "total_warriors": None,
}


@pytest.fixture
def server():
    return OperatorServer(die_max=3)


def waiting(server, what):
    server.set_status(waiting_for=what)
    return server


@pytest.fixture
def client(server):
    return TestClient(create_app(server))


def signals(server):
    out = []
    while (signal := server.next_signal()) is not None:
        out.append(signal)
    return out


def test_simple_signals_in_order(client, server):
    waiting(server, WaitingFor.YOUR_TURN)
    assert client.post("/signals/bonus-score", json={"reason": "card_given"}).status_code == 202
    for path in ("your-turn", "end-game"):
        assert client.post(f"/signals/{path}").status_code == 202
    assert signals(server) == [BonusScore(CARD_GIVEN), YourTurn(), EndGame()]


def test_bonus_scores(client, server):
    waiting(server, WaitingFor.YOUR_TURN)
    for reason in BonusReason:
        r = client.post("/signals/bonus-score", json={"reason": reason.value})
        assert r.status_code == 202
    assert signals(server) == [BonusScore(reason) for reason in BonusReason]


@pytest.mark.parametrize("body", [{"reason": "dominance"}, {}, None])
def test_bad_bonus_score(client, server, body):
    waiting(server, WaitingFor.YOUR_TURN)
    assert client.post("/signals/bonus-score", json=body).status_code == 422
    assert signals(server) == []


def test_new_game_only_after_game_over(client, server):
    assert client.post("/signals/new-game").status_code == 409
    waiting(server, WaitingFor.NEW_GAME)
    assert client.post("/signals/new-game").status_code == 202
    assert client.post("/signals/new-game").status_code == 409  # подвійний тап
    assert signals(server) == [NewGame()]


def test_supply_ready_only_while_waiting_for_the_supply(client, server):
    assert client.post("/signals/supply-ready").status_code == 409
    waiting(server, WaitingFor.SUPPLY)
    assert client.get("/state").json()["waiting_for"] == "supply"
    assert client.post("/signals/supply-ready").status_code == 202
    assert client.post("/signals/supply-ready").status_code == 409  # подвійний тап
    assert signals(server) == [SupplyReady()]


def test_signal_not_awaited_is_409(client, server):
    r = client.post("/signals/your-turn")
    assert r.status_code == 409
    assert "YourTurn rejected" in r.json()["detail"]
    waiting(server, WaitingFor.ORDER_CARD)
    assert client.post("/signals/dice", json={"rolls": [1, 2]}).status_code == 409
    assert signals(server) == []


def test_order_card(client, server):
    waiting(server, WaitingFor.ORDER_CARD)
    r = client.post("/signals/order-card", json={"suit": "fox", "craft_cost": ["mouse", "mouse"]})
    assert r.status_code == 202
    assert signals(server) == [OrderCardRevealed(OrderCard(Suit.FOX, (Suit.MOUSE, Suit.MOUSE)))]


def test_order_card_four_any(client, server):
    waiting(server, WaitingFor.ORDER_CARD)
    r = client.post("/signals/order-card", json={"suit": "bird", "craft_cost": ["any"] * 4})
    assert r.status_code == 202
    assert signals(server) == [OrderCardRevealed(OrderCard(Suit.BIRD, (Suit.ANY,) * 4))]


def test_order_card_without_craft_cost(client, server):
    waiting(server, WaitingFor.ORDER_CARD)
    assert client.post("/signals/order-card", json={"suit": "bird"}).status_code == 202
    assert signals(server) == [OrderCardRevealed(OrderCard(Suit.BIRD, ()))]


@pytest.mark.parametrize(
    "body",
    [
        {"suit": "any"},  # «?» буває лише у вартості крафту
        {"suit": "cat"},
        {"suit": "fox", "craft_cost": ["bird"]},
        {},
    ],
)
def test_bad_order_card(client, server, body):
    waiting(server, WaitingFor.ORDER_CARD)
    assert client.post("/signals/order-card", json=body).status_code == 422
    assert signals(server) == []


@pytest.mark.parametrize(
    "cost", [["mouse", "any"], ["any"], ["fox", "fox", "mouse"], ["rabbit"] * 4, ["any"] * 3]
)
def test_order_card_cost_not_in_deck(client, server, cost):
    waiting(server, WaitingFor.ORDER_CARD)
    r = client.post("/signals/order-card", json={"suit": "fox", "craft_cost": cost})
    assert r.status_code == 422
    assert "no card in the deck" in r.json()["detail"]
    assert signals(server) == []


def test_dice(client, server):
    waiting(server, WaitingFor.DICE)
    assert client.post("/signals/dice", json={"rolls": [3, 0]}).status_code == 202
    waiting(server, WaitingFor.DICE)
    r = client.post("/signals/dice", json={"rolls": [1, 2], "vagabond_swords": 2})
    assert r.status_code == 202
    assert signals(server) == [DiceRolled((3, 0)), DiceRolled((1, 2), 2)]


def test_dice_with_defender_cards(client, server):
    waiting(server, WaitingFor.DICE)
    r = client.post("/signals/dice", json={"rolls": [3, 1], "armorers": True, "sappers": True})
    assert r.status_code == 202
    assert signals(server) == [DiceRolled((3, 1), None, armorers=True, sappers=True)]


@pytest.mark.parametrize(
    "body",
    [
        {"rolls": [4, 0]},
        {"rolls": [-1, 0]},
        {"rolls": [1]},
        {"rolls": [1, 2, 3]},
        {"rolls": [1, 2], "vagabond_swords": -1},
        {"rolls": [1, 2], "armorers": 1},
        {"rolls": [1, 2], "sappers": "yes"},
    ],
)
def test_bad_dice(client, server, body):
    waiting(server, WaitingFor.DICE)
    assert client.post("/signals/dice", json=body).status_code == 422
    assert signals(server) == []


def test_dice_must_be_the_bots_roll(client, server):
    server.set_status(
        waiting_for=WaitingFor.DICE, battle=BattleInfo(ClearingId(3), Faction.EYRIE, (2, 1))
    )
    r = client.post("/signals/dice", json={"rolls": [3, 3]})  # перекинути не можна
    assert r.status_code == 422
    assert "the bot rolled [2, 1]" in r.json()["detail"]
    assert client.post("/signals/dice", json={"rolls": [2, 1]}).status_code == 202
    assert signals(server) == [DiceRolled((2, 1))]


def test_state(client, server):
    assert client.get("/state").json() == EMPTY_STATE
    server.set_status(
        step="idle",
        waiting_for=WaitingFor.YOUR_TURN,
        scores={Faction.MARQUISE_BOT: 7, Faction.EYRIE: 3},
        message="remove 2 warriors",
    )
    assert client.get("/state").json() == EMPTY_STATE | {
        "step": "idle",
        "waiting_for": "your_turn",
        "scores": {"marquise_bot": 7, "eyrie": 3},
        "message": "remove 2 warriors",
    }


def test_state_turn_fields(client, server):
    server.set_status(phase=Phase.DAYLIGHT, day_again=True, cards_left=4, stuck_on="Moves")
    state = client.get("/state").json()
    assert (state["phase"], state["day_again"], state["cards_left"]) == ("daylight", True, 4)
    assert state["stuck_on"] == "Moves"


def test_state_notice(client, server):
    notice = Notice("birdsong", 4, (ClearingId(1), ClearingId(5)), 4.0)
    server.set_status(step="birdsong: scored", notice=notice)
    assert client.get("/state").json()["notice"] == {
        "kind": "birdsong",
        "points": 4,
        "clearings": [1, 5],
        "seconds": 4.0,
    }


def test_state_game_over(client, server):
    server.set_status(waiting_for=WaitingFor.NEW_GAME, game_over=True, winner=Faction.MARQUISE_BOT)
    state = client.get("/state").json()
    assert (state["waiting_for"], state["game_over"], state["winner"]) == (
        "new_game",
        True,
        "marquise_bot",
    )


def test_state_battle(client, server):
    server.set_status(
        waiting_for=WaitingFor.DICE, battle=BattleInfo(ClearingId(3), Faction.VAGABOND, (0, 3))
    )
    state = client.get("/state").json()
    assert state["battle"] == {"clearing": 3, "defender": "vagabond", "rolls": [0, 3]}


def test_meta(client):
    assert client.get("/meta").json() == {
        "suits": ["fox", "rabbit", "mouse", "bird"],
        "craft_symbols": ["fox", "rabbit", "mouse", "any"],
        "max_craft_cost": 4,
        "factions": [f.value for f in Faction],
        "bonus_reasons": ["card_given", "brutal_tactics", "stand_and_deliver"],
        "die_max": 3,
    }


def test_openapi_snapshot():
    """Схема API збігається зі знімком; змінив API — запусти scripts/export_openapi.py."""
    path = ROOT / "scripts" / "export_openapi.py"
    spec = importlib.util.spec_from_file_location("export_openapi", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.OPENAPI_FILE.read_text() == script.openapi_text(), (
        "API changed: run scripts/export_openapi.py"
    )


def test_openapi_has_exact_values():
    schemas = create_app(OperatorServer(die_max=3)).openapi()["components"]["schemas"]
    assert schemas["WaitingFor"]["enum"] == [
        "supply",
        "your_turn",
        "order_card",
        "dice",
        "new_game",
    ]
    assert schemas["Faction"]["enum"] == [f.value for f in Faction]


def test_serves_operator_app(client):
    r = client.get("/")
    assert r.status_code == 200
    assert 'src="app.js"' in r.text
    modules = ("app", "api", "ui", "screens", "order-card", "dice", "forest", "sky")
    vendor = ("preact.js", "preact-hooks.js", "htm.js", "fonts/grenze-gotisch-800.woff2")
    paths = [f"/{m}.js" for m in modules] + ["/style.css"] + [f"/vendor/{v}" for v in vendor]
    for path in paths:
        assert client.get(path).status_code == 200, path


def test_api_paths_win_over_static(client):
    assert client.get("/state").json()["step"] == "starting"


def test_cors(server):
    client = TestClient(create_app(server, ["*"]))
    r = client.get("/state", headers={"Origin": "http://phone.local"})
    assert r.headers["access-control-allow-origin"] == "*"


def _cfg(port=0):
    return {
        "operator_server": {
            "host": "127.0.0.1",
            "port": port,
            "cors_origins": [],
            "start_timeout_s": 5,
        }
    }


def test_background_thread(server):
    waiting(server, WaitingFor.YOUR_TURN)
    api = start_operator_api(server, _cfg())
    try:
        base = f"http://127.0.0.1:{api.port}"
        request = urllib.request.Request(f"{base}/signals/your-turn", method="POST")
        with urllib.request.urlopen(request, timeout=5) as r:
            assert r.status == 202
        assert signals(server) == [YourTurn()]
        with urllib.request.urlopen(f"{base}/state", timeout=5) as r:
            assert json.load(r)["step"] == "starting"
    finally:
        api.stop()
    assert not api._thread.is_alive()


def test_port_in_use(server):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        with pytest.raises(TemporaryError, match="port in use"):
            start_operator_api(server, _cfg(busy.getsockname()[1]))
