"""Collect real crops of each LABELLED class from human labels (frame jsons with 'image', bgg_root/<photo>.json).

Usage: python ml/synthetic/real_crops.py <out.jpg> [per_class=8]
Writes a grid: one row per class, `per_class` crops (largest boxes first, spread over sources).
"""
import glob, json, os, random, sys
import cv2, numpy as np
from ml.classes import NAMES, LABELLED

D = os.path.join(os.path.dirname(__file__), '..', '..', 'data') + '/'


def frames():
    for f in sorted(glob.glob(D + 'labels/human/**/*.json', recursive=True)):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if not isinstance(d, dict) or 'boxes' not in d:
            continue
        img = D + d['image'] if 'image' in d else D + 'sources/bgg_root/images/' + os.path.basename(f)[:-5] + '.jpg'
        yield f, img, d['boxes']


def collect(per_class=8, seed=0, min_side=28):
    rnd = random.Random(seed)
    by = {c: [] for c in LABELLED}
    for f, img, boxes in frames():
        for b in boxes:
            c = int(b[4])
            if c in by and min(b[2] - b[0], b[3] - b[1]) >= min_side:
                by[c].append((img, b[:4]))
    out = {}
    for c, L in by.items():
        rnd.shuffle(L)
        L.sort(key=lambda t: -min(t[1][2] - t[1][0], t[1][3] - t[1][1]) if rnd.random() < 0.5 else 0)
        out[c] = L[:per_class]
    return out


def crop(img, b, size=96, pad=0.15):
    im = cv2.imread(img)
    if im is None:
        return np.full((size, size, 3), 127, np.uint8)
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    s = max(w, h) * (1 + 2 * pad)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x1, y1, x2, y2 = [int(round(v)) for v in (cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2)]
    H, W = im.shape[:2]
    c = cv2.copyMakeBorder(im, max(0, -y1), max(0, y2 - H), max(0, -x1), max(0, x2 - W), cv2.BORDER_CONSTANT, value=(127,) * 3)
    c = c[max(0, y1) - min(0, y1) + 0:, :][:y2 - y1, max(0, x1) - min(0, x1):][:, :x2 - x1] if False else \
        c[y1 + max(0, -y1):y2 + max(0, -y1), x1 + max(0, -x1):x2 + max(0, -x1)]
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)


if __name__ == '__main__':
    out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8
    rows = []
    for c, L in collect(n).items():
        tiles = [crop(i, b) for i, b in L] + [np.full((96, 96, 3), 255, np.uint8)] * (n - len(L))
        lab = np.full((96, 170, 3), 255, np.uint8)
        cv2.putText(lab, NAMES[c], (3, 50), 0, 0.45, (0, 0, 0), 1)
        rows.append(np.hstack([lab] + tiles))
    cv2.imwrite(out, np.vstack(rows))
