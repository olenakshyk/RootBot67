"""CardReader (#37, крок 3) на синтетичних кадрах: еталони - випадкові «малюнки» з кольоровим
заголовком, кадр - один з них, повернутий і нахилений, на сірому «столі». Файли поза git не
потрібні. Плюс перевірка справжньої таблиці config/cards.yaml."""

import cv2
import numpy as np
import pytest

from rootbot.common.types import Suit
from rootbot.config import ROOT
from rootbot.vision.card_reader import CardInfo, CardReader, load_cards

W, H = 252, 352  # 63 x 88 мм при 4 px/мм
HEADERS = {"fox_card": (60, 80, 200), "rabbit_card": (80, 200, 230), "bird_card": (170, 160, 60)}
PARAMS = dict(
    ratio_test=0.75,
    ransac_reproj_px=4.0,
    min_inliers=20,
    margin=2.0,
    color_tol=25,
    max_frame_px=1600,
)


def fake_card(seed, header_bgr):
    rng = np.random.default_rng(seed)
    card = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3), dtype=np.uint8), (5, 5), 0)
    for _ in range(60):
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        cv2.circle(card, (x, y), int(rng.integers(4, 25)), color, -1)
    card[: int(H * 0.1)] = header_bgr
    return card


@pytest.fixture(scope="module")
def references():
    return {cid: fake_card(i, bgr) for i, (cid, bgr) in enumerate(HEADERS.items())}


@pytest.fixture(scope="module")
def reader(references):
    cards = {
        cid: CardInfo(cid, cid, load_cards(ROOT / "config" / "cards.yaml")["anvil"].card, 1)
        for cid in references
    }
    return CardReader(references, cards, **PARAMS)


def on_table(card, corners, size=(1280, 720)):
    """Карта на сірому кадрі з кутами corners (TL, TR, BR, BL)."""
    frame = np.full((size[1], size[0], 3), 150, np.uint8)
    src = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    m = cv2.getPerspectiveTransform(src, np.asarray(corners, np.float32))
    warped = cv2.warpPerspective(card, m, size)
    inside = cv2.warpPerspective(np.full((H, W), 255, np.uint8), m, size) > 0
    frame[inside] = warped[inside]
    return frame


TILTED = [[500, 150], [760, 190], [720, 560], [470, 520]]  # повернута й нахилена


def test_reads_tilted_card(reader, references):
    r = reader.read(on_table(references["rabbit_card"], TILTED))
    assert r is not None and r.info.id == "rabbit_card" and r.confident, r
    assert np.abs(r.corners_px - np.array(TILTED)).max() < 5


def test_upside_down_and_partly_covered(reader, references):
    frame = on_table(references["bird_card"], TILTED[2:] + TILTED[:2])  # перевернута на 180°
    # Тримач закриває низ карти (тут він угорі кадру). Якщо закрити заголовок, перевірка
    # кольору чесно скаже «не впевнений» - тримач не має закривати заголовок.
    cv2.rectangle(frame, (440, 120), (800, 260), (40, 40, 40), -1)
    r = reader.read(frame)
    assert r is not None and r.info.id == "bird_card" and r.confident, r


def test_no_card(reader):
    assert reader.read(np.full((720, 1280, 3), 150, np.uint8)) is None


def test_wrong_header_colour_is_not_confident(reader, references):
    card = references["fox_card"].copy()
    card[: int(H * 0.1)] = HEADERS["bird_card"]  # малюнок лисиці, заголовок пташиний
    r = reader.read(on_table(card, TILTED))
    assert r is not None and r.info.id == "fox_card"
    assert not r.confident and "header colour" in r.reason


def test_cards_table():
    """config/cards.yaml: 53 карти (птахів 14, інших мастей по 13), вартість - лише ті форми,
    які вміє game.marquise_bot.recruits: 4 x any, по одній fox/rabbit/mouse, 1-3 однієї масті
    або нічого."""
    cards = load_cards(ROOT / "config" / "cards.yaml")
    per_suit = {s: sum(c.count for c in cards.values() if c.card.suit == s) for s in Suit}
    assert per_suit == {Suit.FOX: 13, Suit.RABBIT: 13, Suit.MOUSE: 13, Suit.BIRD: 14, Suit.ANY: 0}
    clearing_suits = {Suit.FOX, Suit.RABBIT, Suit.MOUSE}
    for c in cards.values():
        cost = c.card.craft_cost
        assert (
            not cost
            or cost == (Suit.ANY,) * 4
            or (len(cost) == 3 and set(cost) == clearing_suits)
            or (len(cost) <= 3 and len(set(cost)) == 1 and cost[0] in clearing_suits)
        ), (c.id, cost)
