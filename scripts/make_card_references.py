"""Еталони карт наказу (#37, крок 2): фото колоди -> вирівняне зображення кожної карти.

1. На кожному фото знаходимо 4 кути кожної карти (rootbot.vision.card_reference.find_cards).
2. Розкладаємо карти по рядах і зіставляємо з layout.yaml (яка карта де лежить).
3. Вирізаємо й вирівнюємо кожну карту до розміру size_mm з px_per_mm.
4. Зберігаємо: <out>/<id>.png - еталон (перша копія карти), <out>/copies/<id>_<n>.png -
   інші копії (для перевірки CardReader), <out>/references.yaml - звідки й за якими кутами,
   <out>/contact_sheet.jpg - усі карти на одному аркуші, щоб перевірити очима.

    python scripts/make_card_references.py
    python scripts/make_card_references.py --photos data/raw_data/cards --out data/reference/cards

Перевіряє, що кожна карта з config/cards.yaml є на фото хоча б раз і не більше count разів.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from rootbot.config import ROOT
from rootbot.vision.card_reference import find_cards, sort_into_rows, warp_card


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--photos", type=Path, default=ROOT / "data" / "raw_data" / "cards")
    ap.add_argument("--layout", type=Path, help="default: <photos>/layout.yaml")
    ap.add_argument("--cards", type=Path, default=ROOT / "config" / "cards.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "reference" / "cards")
    ap.add_argument(
        "--size-mm",
        type=float,
        nargs=2,
        default=(63.0, 88.0),
        metavar=("W", "H"),
        help="card size in mm (measure with a ruler)",
    )
    ap.add_argument("--px-per-mm", type=float, default=6.0)
    a = ap.parse_args()

    cards = {c["id"]: c for c in yaml.safe_load(open(a.cards))["cards"]}
    layout = yaml.safe_load(open(a.layout or a.photos / "layout.yaml"))
    aspect = a.size_mm[1] / a.size_mm[0]

    # 1-2. Кути карт на кожному фото, по рядах, і які це карти
    found: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = defaultdict(list)
    for photo, rows in layout.items():
        img = cv2.imread(str(a.photos / photo))
        if img is None:
            raise SystemExit(f"cannot read {a.photos / photo}")
        detected = sort_into_rows(find_cards(img, aspect=aspect))
        want = [len(r) for r in rows]
        got = [len(r) for r in detected]
        if want != got:
            raise SystemExit(f"{photo}: cards per row in layout {want}, found {got}")
        for ids, quads in zip(rows, detected, strict=True):
            for card_id, quad in zip(ids, quads, strict=True):
                if card_id not in cards:
                    raise SystemExit(f"{photo}: unknown card id {card_id!r}")
                found[card_id].append((photo, quad, img))
        print(f"{photo}: {sum(got)} cards in {len(got)} rows")

    # Кожна карта є на фото (потрібен еталон), але не більше копій, ніж у таблиці
    wrong = {
        i: (len(found.get(i, [])), c["count"])
        for i, c in cards.items()
        if not 1 <= len(found.get(i, [])) <= c["count"]
    }
    if wrong:
        raise SystemExit(
            f"photo count not in 1..count of {a.cards.name} (id: found, table): {wrong}"
        )
    for i, c in cards.items():
        if len(found[i]) < c["count"]:
            print(f"note: {i}: {len(found[i])} of {c['count']} copies on the photos")

    # 3-4. Вирізати, вирівняти, зберегти
    (a.out / "copies").mkdir(parents=True, exist_ok=True)
    meta = {}
    sheet = []
    for card_id in cards:
        for n, (photo, quad, img) in enumerate(found[card_id], start=1):
            card = warp_card(img, quad, a.size_mm, a.px_per_mm)
            name = f"{card_id}.png" if n == 1 else f"copies/{card_id}_{n}.png"
            cv2.imwrite(str(a.out / name), card)
            sheet.append(_label(card, card_id if n == 1 else f"{card_id} #{n}"))
            if n == 1:
                meta[card_id] = dict(
                    image=name,
                    source=photo,
                    corners_px=[[round(float(v), 1) for v in p] for p in quad],
                )
    info = dict(size_mm=list(a.size_mm), px_per_mm=a.px_per_mm, cards=meta)
    with open(a.out / "references.yaml", "w") as f:
        yaml.safe_dump(info, f, allow_unicode=True, sort_keys=False)
    cv2.imwrite(str(a.out / "contact_sheet.jpg"), _grid(sheet, cols=10))
    print(f"saved {len(meta)} references + {len(sheet) - len(meta)} copies to {a.out}")


def _label(card: np.ndarray, text: str) -> np.ndarray:
    """Карта з підписом у білій смузі під нею (не поверх карти)."""
    out = cv2.copyMakeBorder(card, 0, 28, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(out, text, (4, out.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return out


def _grid(images: list[np.ndarray], cols: int) -> np.ndarray:
    h, w = images[0].shape[:2]
    rows = -(-len(images) // cols)
    sheet = np.full((rows * (h + 6), cols * (w + 6), 3), 255, np.uint8)
    for k, im in enumerate(images):
        y, x = (k // cols) * (h + 6), (k % cols) * (w + 6)
        sheet[y : y + h, x : x + w] = im
    return sheet


if __name__ == "__main__":
    main()
