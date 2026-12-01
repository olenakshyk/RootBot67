"""card_reference (#37, крок 2) на синтетичних фото: «стіл» - сірий з прожилками, «карти» -
кольоровий заголовок, малюнок і світло-блакитне поле з текстом унизу (його маска «недобирає»).
Файли поза git не потрібні."""

import cv2
import numpy as np
import pytest

from rootbot.vision.card_reference import find_cards, order_corners, sort_into_rows, warp_card

CARD_W, CARD_H = 252, 352  # 63 x 88 мм при 4 px/мм
ASPECT = 88 / 63


def table(h=1500, w=2000, seed=0):
    """Світлий сірий «стіл» з горизонтальними прожилками (як дерево на фото)."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 165, np.uint8)
    for _ in range(300):
        y = int(rng.integers(0, h))
        shade = int(rng.integers(130, 195))
        cv2.line(img, (0, y), (w, y + int(rng.integers(-20, 20))), (shade - 3, shade, shade + 2), 2)
    return img


def draw_card(img, center, angle_deg, header_bgr, rng):
    """Карта, повернута на angle_deg; повертає справжні кути TL, TR, BR, BL."""
    card = np.zeros((CARD_H, CARD_W, 3), np.uint8)
    card[:] = rng.integers(40, 220, 3)  # малюнок
    for _ in range(20):
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, CARD_W)), int(rng.integers(40, CARD_H - 90))
        cv2.circle(card, (x, y), int(rng.integers(5, 30)), color, -1)
    card[:40] = header_bgr  # заголовок на всю ширину
    card[CARD_H - 80 :] = (215, 200, 190)  # світло-блакитне поле з текстом (BGR)
    src = np.array([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]], np.float32)
    m = cv2.getRotationMatrix2D((0, 0), -angle_deg, 1.0)
    dst = src @ m[:, :2].T + np.asarray(center, np.float32) - [CARD_W / 2, CARD_H / 2] @ m[:, :2].T
    h = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    warped = cv2.warpPerspective(card, h, (img.shape[1], img.shape[0]))
    inside = cv2.warpPerspective(np.full(card.shape[:2], 255, np.uint8), h, img.shape[1::-1])
    img[inside > 0] = warped[inside > 0]
    return dst


@pytest.fixture(scope="module")
def photo():
    """2 ряди по 3 карти, трохи повернуті; справжні кути по рядах."""
    rng = np.random.default_rng(1)
    img = table()
    headers = [(60, 80, 200), (80, 200, 230), (60, 170, 240), (170, 160, 60)]
    truth = []
    for r, cy in enumerate((380, 1000)):
        row = []
        for c, cx in enumerate((450, 1000, 1550)):
            angle = (-4, 2, 5, -2, 0, 3)[r * 3 + c]
            row.append(draw_card(img, (cx, cy), angle, headers[(r + c) % 4], rng))
        truth.append(row)
    return img, truth


def test_finds_every_card_by_rows(photo):
    img, truth = photo
    rows = sort_into_rows(find_cards(img, scale=0.5, aspect=ASPECT))
    assert [len(r) for r in rows] == [3, 3]
    for found_row, true_row in zip(rows, truth, strict=True):
        for found, true in zip(found_row, true_row, strict=True):
            # кути з точністю ~3 % ширини карти (кути карти після масштабу маски)
            assert np.abs(found - true).max() < 0.03 * CARD_W, (found, true)


def test_warp_card_size_and_orientation(photo):
    img, truth = photo
    card = warp_card(img, truth[0][0], (63, 88), 4.0)
    assert card.shape == (352, 252, 3)
    header = card[5:30, 20:-20].reshape(-1, 3).mean(0)
    assert np.allclose(header, (60, 80, 200), atol=25)  # заголовок вгорі


def test_order_corners_any_order():
    q = np.array([[10, 0], [0, 14], [10, 14], [0, 0]], np.float32)
    assert order_corners(q).tolist() == [[0, 0], [10, 0], [10, 14], [0, 14]]


def test_skips_card_cut_by_photo_edge():
    rng = np.random.default_rng(2)
    img = table(seed=2)
    draw_card(img, (1000, 700), 0, (60, 80, 200), rng)
    draw_card(img, (60, 700), 0, (80, 200, 230), rng)  # наполовину за лівим краєм
    assert len(find_cards(img, scale=0.5, aspect=ASPECT)) == 1
