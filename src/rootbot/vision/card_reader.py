"""Карта наказу з кадру (#37, docs/vision.md -> V5): яка це карта -> масть і вартість крафту.

Не читаємо дрібні значки, а впізнаємо саму карту: колода відома, масть і вартість крафту кожної
карти записані в config/cards.yaml. Еталони карт (data/reference/cards/<id>.png) робить
scripts/make_card_references.py.

Як шукаємо (як BoardDetector, але еталонів багато):
1. SIFT-точки всіх еталонів в одному індексі (раз, при створенні), кожна знає свою карту.
2. Точки кадру -> два найближчі дескриптори індексу, тест Лоу (ratio_test).
3. Пари групуємо за картою; для кожної карти RANSAC-гомографія кадр -> еталон, рахуємо inliers.
4. Найкраща карта - з найбільшою кількістю inliers. Впевнені, лише якщо:
   - inliers >= min_inliers;
   - у найкращої щонайменше в margin разів більше inliers, ніж у другої;
   - колір заголовка карти на кадрі (вирівняної за гомографією) близький до еталона
     (масть додатково за кольором).
   Інакше «не впевнений» (confident = False): оператор підтверджує або вводить карту вручну.
Карту на кадрі можна повертати, масштабувати, нахиляти, частково закривати (тримач).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import yaml

from rootbot.common.errors import FatalError
from rootbot.common.types import OrderCard, Suit
from rootbot.config import ROOT
from rootbot.vision.camera import Frame

Image = npt.NDArray[np.uint8]

HEADER_FRAC = 0.1  # заголовок - верхні 10 % висоти карти
HEADER_X = (0.25, 0.75)  # середина заголовка: без значка масті зліва й вартості справа


@dataclass(frozen=True)
class CardInfo:
    id: str
    name: str
    card: OrderCard
    count: int


@dataclass(frozen=True)
class CardReading:
    """Що CardReader побачив на кадрі."""

    info: CardInfo  # найкраща карта
    inliers: int
    runner_up: tuple[str, int] | None  # друга найкраща карта та її inliers
    corners_px: npt.NDArray[np.float32]  # кути карти на кадрі, TL, TR, BR, BL
    header_color_diff: float  # відстань кольору заголовка від еталона (a, b у Lab)
    confident: bool
    reason: str  # чому не впевнені ("" якщо впевнені)


def load_cards(path: str | Path) -> dict[str, CardInfo]:
    """Таблиця карт config/cards.yaml -> {id: CardInfo}."""
    data = yaml.safe_load(Path(path).read_text())
    cards = {}
    for c in data["cards"]:
        card = OrderCard(Suit(c["suit"]), tuple(Suit(s) for s in c["craft_cost"]))
        cards[c["id"]] = CardInfo(c["id"], c["name"], card, int(c["count"]))
    return cards


class CardReader:
    def __init__(
        self,
        references: dict[str, Image],
        cards: dict[str, CardInfo],
        *,
        ratio_test: float,
        ransac_reproj_px: float,
        min_inliers: int,
        margin: float,
        color_tol: float,
        max_frame_px: int,
    ) -> None:
        missing = sorted(set(cards) - set(references))
        if missing:
            raise FatalError(f"card references missing for {missing}")
        self.cards = cards
        self.ratio_test = ratio_test
        self.ransac_reproj_px = ransac_reproj_px
        self.min_inliers = min_inliers
        self.margin = margin
        self.color_tol = color_tol
        self.max_frame_px = max_frame_px

        self._sift: Any = cv2.SIFT_create()  # type: ignore[attr-defined]
        self._ids = list(cards)
        self._sizes: list[tuple[int, int]] = []  # (w, h) еталона
        self._headers: list[npt.NDArray[np.float32]] = []  # колір заголовка еталона (a, b)
        points, descriptors, labels = [], [], []
        for k, card_id in enumerate(self._ids):
            ref = references[card_id]
            pts, desc = self._features(ref)
            if desc is None or len(pts) < min_inliers:
                raise FatalError(f"card reference {card_id}: too few keypoints")
            points += pts
            descriptors.append(desc)
            labels += [k] * len(pts)
            self._sizes.append((ref.shape[1], ref.shape[0]))
            self._headers.append(header_color(ref))
        self._points = np.array(points, np.float32)
        self._labels = np.array(labels)
        # FLANN (kd-дерева): швидкий пошук найближчих серед ~40 тис. дескрипторів усіх карт
        self._matcher: Any = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64})
        self._matcher.add([np.concatenate(descriptors).astype(np.float32)])
        self._matcher.train()

    def read(self, frame: Frame) -> CardReading | None:
        """Карта на кадрі; None - жодна карта не набрала min_inliers (карти на кадрі немає)."""
        scale = min(1.0, self.max_frame_px / max(frame.shape[:2]))
        small = frame if scale == 1.0 else cv2.resize(frame, None, fx=scale, fy=scale)
        points, descriptors = self._features(small)
        if descriptors is None or len(points) < self.min_inliers:
            return None
        pairs = self._matcher.knnMatch(descriptors.astype(np.float32), k=2)
        by_card: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for m in pairs:
            if len(m) == 2 and m[0].distance < self.ratio_test * m[1].distance:
                by_card[int(self._labels[m[0].trainIdx])].append((m[0].queryIdx, m[0].trainIdx))

        results = []  # (inliers, card index, гомографія кадр -> еталон)
        for k, matches in by_card.items():
            if len(matches) < self.min_inliers:
                continue
            src = np.array([points[q] for q, _ in matches], np.float32) / scale
            dst = self._points[[t for _, t in matches]]
            h, mask = cv2.findHomography(src, dst, cv2.RANSAC, self.ransac_reproj_px)
            if h is None or abs(np.linalg.det(h)) < 1e-9:
                continue
            results.append((int(mask.sum()), k, h))
        if not results:
            return None
        results.sort(key=lambda r: r[0], reverse=True)
        inliers, k, to_ref = results[0]
        if inliers < self.min_inliers:
            return None
        runner_up = (self._ids[results[1][1]], results[1][0]) if len(results) > 1 else None

        w, h = self._sizes[k]
        ref_corners = np.array([[[0, 0], [w, 0], [w, h], [0, h]]], np.float32)
        corners = cv2.perspectiveTransform(ref_corners, np.linalg.inv(to_ref))[0]
        straight = cv2.warpPerspective(frame, to_ref, (w, h))
        color_diff = float(np.linalg.norm(header_color(straight) - self._headers[k]))

        reason = ""
        if not _convex(corners):
            reason = "card outline is not convex (bad homography)"
        elif runner_up and inliers < self.margin * runner_up[1]:
            reason = f"too close to {runner_up[0]} ({inliers} vs {runner_up[1]} inliers)"
        elif color_diff > self.color_tol:
            reason = f"header colour differs from reference by {color_diff:.0f}"
        return CardReading(
            info=self.cards[self._ids[k]],
            inliers=inliers,
            runner_up=runner_up,
            corners_px=corners.astype(np.float32),
            header_color_diff=color_diff,
            confident=not reason,
            reason=reason,
        )

    def _features(self, image: Image) -> tuple[list[tuple[float, float]], Any]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        keypoints, descriptors = self._sift.detectAndCompute(gray, None)
        return [kp.pt for kp in keypoints], descriptors


def header_color(card: Image) -> npt.NDArray[np.float32]:
    """Середній колір (a, b у Lab) середини заголовка вирівняної карти; яскравість L не беремо,
    бо вона найбільше залежить від світла."""
    h, w = card.shape[:2]
    band = card[: max(int(h * HEADER_FRAC), 1), int(w * HEADER_X[0]) : int(w * HEADER_X[1])]
    lab = cv2.cvtColor(band, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    return lab[:, 1:].mean(0)


def _convex(corners: npt.NDArray) -> bool:
    return bool(cv2.isContourConvex(corners.reshape(-1, 1, 2).astype(np.float32)))


def create_card_reader(cfg: dict) -> CardReader:
    """Таблиця карт з cards.table, еталони з cards.reference_dir, параметри з cards.reader."""
    c = cfg["cards"]
    cards = load_cards(ROOT / c["table"])
    ref_dir = ROOT / c["reference_dir"]
    references = {}
    for card_id in cards:
        img = cv2.imread(str(ref_dir / f"{card_id}.png"))
        if img is None:
            raise FatalError(
                f"cards.reference_dir: no {ref_dir / (card_id + '.png')}; "
                "make references with scripts/make_card_references.py"
            )
        references[card_id] = np.asarray(img, dtype=np.uint8)
    return CardReader(references, cards, **c["reader"])
