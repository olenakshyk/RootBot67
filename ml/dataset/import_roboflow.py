"""Import the Roboflow Universe dataset "ROOT" (shadowjak-workspace/root-7psom, v4, CC BY 4.0) into our label format.

    python -m ml.dataset.import_roboflow [--weights runs/v5_all_s0/weights/last.pt]

Input: data/sources/roboflow/shadowjak_root_v4/ (YOLOv11 export: train/ = 520 photos x 3 augmented copies, valid/ = 130).
Output: data/labels/external/roboflow_shadowjak/frames/<stem>.json, one per photo (for train one augmented copy per photo,
the first by name), format of data/labels: boxes [x1, y1, x2, y2, class (ml/classes.py), conf, origin] in pixels.

- Their classes -> ours: Cat/Bird/Alliance Warrior -> marquise/eyrie/alliance_warrior, Bird Building -> eyrie_building,
  Alliance Building -> alliance_building, Alliance Token -> alliance_token (origin 'roboflow_human').
  Cat Building, Cat Token (not labelled by us) and Clearing are dropped. Polygons -> their bounding box.
- Classes they never labelled (vagabond, the 4 score markers, die) are added by our model (conf >= 0.5, origin
  'model:<weights>'), unless the box overlaps one of their boxes (IoU >= 0.3) — then it is probably a piece they named.
"""
import argparse
import glob
import json
import os
import re

import cv2
import numpy as np

from ml.classes import ID
from ml.paths import DATA, SOURCES

SRC = SOURCES / 'roboflow' / 'shadowjak_root_v4'
OUT = DATA / 'labels' / 'external' / 'roboflow_shadowjak' / 'frames'
THEIRS = ['Alliance Building', 'Alliance Token', 'Alliance Warrior', 'Bird Building', 'Bird Warrior', 'Cat Building', 'Cat Token', 'Cat Warrior', 'Clearing']
MAP = {'Alliance Building': 'alliance_building', 'Alliance Token': 'alliance_token', 'Alliance Warrior': 'alliance_warrior',
       'Bird Building': 'eyrie_building', 'Bird Warrior': 'eyrie_warrior', 'Cat Warrior': 'marquise_warrior'}
ADD = [ID[n] for n in ('vagabond', 'marquise_score', 'eyrie_score', 'alliance_score', 'vagabond_score', 'die')]


def photos():
    seen = {}
    for part in ('train', 'valid'):
        for p in sorted(glob.glob(str(SRC / part / 'images' / '*.jpg'))):
            base = re.sub(r'_jpg\.rf\..*', '', os.path.basename(p))
            seen.setdefault(base, (part, p))
    return seen


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--weights', default='runs/v5_all_s0/weights/last.pt'); a = ap.parse_args()
    from ml.dataset.detector import Detector
    det = Detector([a.weights], tiles=True); OUT.mkdir(parents=True, exist_ok=True); tag = 'model:' + os.path.basename(os.path.dirname(os.path.dirname(a.weights)))
    n = {'photos': 0, 'theirs': 0, 'added': 0}
    for base, (part, p) in photos().items():
        im = cv2.imread(p); H, W = im.shape[:2]; boxes = []
        for line in open(p.replace('/images/', '/labels/')[:-4] + '.txt'):
            v = line.split()
            if not v or THEIRS[int(v[0])] not in MAP: continue
            xy = list(map(float, v[1:]))
            if len(xy) == 4:
                cx, cy, w, h = xy; x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            else:
                xs, ys = xy[0::2], xy[1::2]; x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            boxes.append([round(x1 * W, 1), round(y1 * H, 1), round(x2 * W, 1), round(y2 * H, 1), ID[MAP[THEIRS[int(v[0])]]], 1.0, 'roboflow_human'])
        q = det(im); n['theirs'] += len(boxes)
        for x1, y1, x2, y2, conf, c in q:
            if conf < 0.5 or int(c) not in ADD: continue
            b = [float(x1), float(y1), float(x2), float(y2)]
            if any(iou(b, o[:4]) >= 0.3 for o in boxes): continue
            boxes.append([*(round(v, 1) for v in b), int(c), round(float(conf), 3), tag]); n['added'] += 1
        json.dump(dict(image=os.path.relpath(p, DATA), W=W, H=H, boxes=boxes, roboflow_split=part,
                       source='roboflow shadowjak-workspace/root-7psom v4 (CC BY 4.0) + ' + tag + ' for vagabond / score markers / die'),
                  open(OUT / f'{base}.json', 'w'))
        n['photos'] += 1
    print(n)


if __name__ == '__main__':
    main()
