"""Crop sheets for checking machine labels (by people or agents) -> data/work/review_v2/

    python -m ml.dataset.review_sheets reference            # true examples of every labelled class (labels/human)
    python -m ml.dataset.review_sheets sample <source> [--origin legacy+model|model|all] [--n 60] [--seed 0]

Each sheet: numbered tiles (crop with context, the box drawn), title = machine class. Next to every sheet a
<sheet>.json lists the tiles: {"i", "image", "box", "cls", "conf", "origin"}.
"""
import argparse
import glob
import json
import os
import random

import cv2
import numpy as np

from ml.classes import LABELLED, NAMES
from ml.paths import LABELS_AUTO, LABELS_HUMAN, SOURCES, WORK

OUT = WORK / 'review_v2'
TILE = 200


def tile(img, box, title, sub=''):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    s = max(w, h) * 1.8 + 24
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    X1, Y1, X2, Y2 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2)), int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
    c = img[Y1:Y2, X1:X2].copy()
    k = TILE / max(c.shape[:2])
    c = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    cv2.rectangle(c, (int((x1 - X1) * k), int((y1 - Y1) * k)), (int((x2 - X1) * k), int((y2 - Y1) * k)), (0, 255, 255), 1)
    t = np.zeros((TILE + 34, TILE, 3), np.uint8)
    t[:c.shape[0], :c.shape[1]] = c
    cv2.putText(t, title, (3, TILE + 14), 0, 0.42, (255, 255, 255), 1)
    cv2.putText(t, sub, (3, TILE + 29), 0, 0.38, (180, 180, 180), 1)
    return t


def write_sheets(name, items, per=24, cols=6):
    OUT.mkdir(parents=True, exist_ok=True)
    cache, paths = {}, []
    for k in range(0, len(items), per):
        part = items[k:k + per]; tiles = []
        for i, it in enumerate(part):
            if it['image'] not in cache:
                cache.clear(); cache[it['image']] = cv2.imread(str(SOURCES.parent / it['image']))
            t = tile(cache[it['image']], it['box'], f"{k + i}: {it['cls']}", f"{it.get('origin', '')} {it.get('conf', '')}")
            tiles.append(t)
        while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack([np.pad(t, ((2, 2), (2, 2), (0, 0)), constant_values=60) for t in tiles[r:r + cols]]) for r in range(0, len(tiles), cols)]
        p = OUT / f'{name}_{k // per:02d}.jpg'
        cv2.imwrite(str(p), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
        json.dump([dict(it, i=k + i) for i, it in enumerate(part)], open(str(p)[:-4] + '.json', 'w'), indent=0)
        paths.append(str(p))
    return paths


def reference(n_per=6, seed=0):
    rng = random.Random(seed); by = {c: [] for c in LABELLED}
    for p in sorted(glob.glob(str(LABELS_HUMAN / 'bgg_root' / '*.json'))):
        d = json.load(open(p))
        if not d.get('done'): continue
        img = os.path.relpath(SOURCES / 'bgg_root' / 'images' / (os.path.basename(p)[:-5] + '.jpg'), SOURCES.parent)
        for b in d['boxes']:
            by[int(b[4])].append(dict(image=img, box=b[:4], cls=NAMES[int(b[4])], origin='human'))
    items = []
    for c in LABELLED:
        items += rng.sample(by[c], min(n_per, len(by[c])))
    return write_sheets('reference', items, per=36, cols=6)


def sample(source, origin, n, seed):
    rng = random.Random(seed); items = []
    for p in sorted(glob.glob(str(LABELS_AUTO / source / 'frames' / '*.json'))):
        d = json.load(open(p))
        for b in d['boxes']:
            if origin != 'all' and b[6] != origin: continue
            items.append(dict(image=d['image'], box=b[:4], cls=NAMES[int(b[4])], conf=b[5], origin=b[6]))
    rng.shuffle(items)
    return write_sheets(f'{source}_{origin}', sorted(items[:n], key=lambda x: x['image']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what'); ap.add_argument('source', nargs='?'); ap.add_argument('--origin', default='all')
    ap.add_argument('--n', type=int, default=60); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    paths = reference() if a.what == 'reference' else sample(a.source, a.origin, a.n, a.seed)
    print('\n'.join(paths))


if __name__ == '__main__':
    main()
