"""Перевірка CardReader наживо (#37): камера ноутбука (або будь-яка USB-камера) -> карта на екрані.

Покажіть карту в камеру: зелена рамка - впевнене розпізнавання, помаранчева - «не впевнений»
(причина внизу), немає рамки - карту не знайдено.

    python scripts/check_card_reader.py              # камера 0 (вбудована)
    python scripts/check_card_reader.py --camera 2   # інша камера (/dev/video2)

Клавіші: q - вийти, s - зберегти кадр у data/work/card_frames/ (для перевірки й тестів).
"""

import argparse
import time

import cv2
import numpy as np

from rootbot.config import ROOT, load_config
from rootbot.vision.card_reader import CardReading, create_card_reader

GREEN, ORANGE, WHITE, BLACK = (0, 200, 0), (0, 140, 255), (255, 255, 255), (0, 0, 0)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--camera", type=int, default=0, help="camera index (/dev/videoN)")
    ap.add_argument("--resolution", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"))
    a = ap.parse_args()

    print("loading card references ...")
    reader = create_card_reader(load_config())
    cap = cv2.VideoCapture(a.camera, cv2.CAP_V4L2)
    # Вебкамери часто дають HD лише в MJPG; без цього - 640x480
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.resolution[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.resolution[1])
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {a.camera}")
    out_dir = ROOT / "data" / "work" / "card_frames"
    print("q - quit, s - save frame")

    while True:
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("camera gives no frames")
        t = time.time()
        reading = reader.read(frame)
        ms = (time.time() - t) * 1000
        view = draw(frame.copy(), reading, ms)
        cv2.imshow("card reader (q - quit, s - save)", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            out_dir.mkdir(parents=True, exist_ok=True)
            name = out_dir / f"card_{time.strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(str(name), frame)
            print(f"saved {name}: {describe(reading)}")
    cap.release()
    cv2.destroyAllWindows()


def describe(r: CardReading | None) -> str:
    if r is None:
        return "no card"
    cost = " ".join(s.value for s in r.info.card.craft_cost) or "none"
    sure = "OK" if r.confident else f"NOT SURE: {r.reason}"
    return f"{r.info.name} ({r.info.card.suit.value}), craft: {cost} - {r.inliers} inliers - {sure}"


def draw(view: np.ndarray, r: CardReading | None, ms: float) -> np.ndarray:
    if r is not None:
        color = GREEN if r.confident else ORANGE
        cv2.polylines(view, [r.corners_px.astype(np.int32)], True, color, 3)
    lines = [describe(r), f"{ms:.0f} ms"]
    if r is not None and r.runner_up:
        lines.append(f"2nd: {r.runner_up[0]} ({r.runner_up[1]} inliers)")
    for i, text in enumerate(lines):
        y = 30 + 30 * i
        cv2.putText(view, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, BLACK, 4)
        cv2.putText(view, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    return view


if __name__ == "__main__":
    main()
