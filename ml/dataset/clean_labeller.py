"""Labelling model that never saw a val/test frame of data/splits.json v5 (for a clean test in the dataset).

    python -m ml.dataset.clean_labeller train <init> <name> [--epochs 10]   # fine-tune on the person's TRAIN frames
    python -m ml.dataset.clean_labeller val <weights> [<weights> ...]       # P / R on the person's VAL frames

Training: the person's train frames x3 + 80 machine train frames of video_A (against forgetting), as the online
trainer (ml/dataset/online_trainer.py) but without val/test frames. Runs -> runs/labeller/<name>.
Score: as on the labelling page (full frame + 2x2 tiles, conf >= 0.5, centre within half the person's box, same class).
"""
import argparse
import json
import os
import random

import cv2
import numpy as np
import yaml

from ml.classes import LABELLED, subset_ids
from ml.dataset.build_v6 import raw
from ml.paths import RUNS, SOURCES, SPLITS, WORK


def load(src, stem):
    """-> frame dict (img, W, H, boxes [(cls, x1, y1, x2, y2)], human) or None"""
    r = raw(src, stem)
    if r is None:
        return None
    d, _, human = r
    return dict(img=str(SOURCES.parent / d['image']), W=d['W'], H=d['H'], boxes=[(int(b[4]), *b[:4]) for b in d['boxes']], human=human)


def frames(part):
    V = json.load(open(SPLITS))['v5']; out = []
    for src, sp in V.items():
        for s in sp[part]:
            f = load(src, s)
            if f and (f['human'] or part != 'train'): out.append((src, s, f))
    return out


def train(init, name, epochs):
    from ultralytics import YOLO
    from ml.yolo.augment import patch_strong
    D = WORK / 'labeller' / name; (D / 'images').mkdir(parents=True, exist_ok=True); (D / 'labels').mkdir(parents=True, exist_ok=True)
    remap, names = subset_ids('all'); lst = []
    V = json.load(open(SPLITS))['v5']
    replay = [('video_A', s, load('video_A', s)) for s in random.Random(0).sample(V['video_A']['train'], 80)]
    for k, (src, s, f) in enumerate(frames('train') + replay):
        rep = 3 if f['human'] else 1; dst = D / 'images' / f'{k}_{src}_{s}.jpg'
        if not dst.exists(): os.symlink(os.path.realpath(f['img']), dst)
        W, H = f['W'], f['H']
        L = [f'{remap[c]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}' for c, x1, y1, x2, y2 in f['boxes'] if c in remap and x2 > x1 and y2 > y1]
        (D / 'labels' / f'{k}_{src}_{s}.txt').write_text('\n'.join(L) + '\n'); lst += [str(dst)] * rep
    (D / 'train.txt').write_text('\n'.join(lst) + '\n')
    yaml.safe_dump({'path': str(D), 'train': str(D / 'train.txt'), 'val': str(D / 'train.txt'), 'names': names}, open(D / 'data.yaml', 'w'))
    patch_strong()
    YOLO(init).train(data=str(D / 'data.yaml'), epochs=epochs, imgsz=1280, batch=6, project=str(RUNS / 'labeller'), name=name, exist_ok=True,
                     workers=4, val=False, plots=False, verbose=False, hsv_h=0.02, hsv_s=0.6, hsv_v=0.6, degrees=10, perspective=0.0005,
                     scale=0.5, translate=0.1, mosaic=1.0, close_mosaic=2, lr0=0.002, warmup_epochs=0)


def val(weights):
    from ml.dataset.detector import centre_match
    from ml.dataset.detector import Detector
    F = frames('val')
    for w in weights:
        det = Detector([w], tiles=True); acc = {}
        for src, s, f in F:
            im = cv2.imread(f['img']); k = min(1.0, 2048 / max(im.shape[:2])); small = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im
            p = det(small); p[:, :4] /= k; p = p[(p[:, 4] >= 0.5) & np.isin(p[:, 5].astype(int), LABELLED)]
            q = np.c_[p[:, :4], p[:, 5]]; g = np.array([[*b[1:5], b[0]] for b in f['boxes']], float).reshape(-1, 5)
            ok, _, _ = centre_match(q, g)
            for key in (src, 'ALL'):
                a = acc.setdefault(key, [0, 0, 0]); a[0] += len(ok); a[1] += len(q); a[2] += len(g)
        print(w, '  '.join(f'{k}: P {a[0] / max(a[1], 1):.3f} R {a[0] / max(a[2], 1):.3f}' for k, a in sorted(acc.items())), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what'); ap.add_argument('args', nargs='+'); ap.add_argument('--epochs', type=int, default=10)
    a = ap.parse_args()
    train(a.args[0], a.args[1], a.epochs) if a.what == 'train' else val(a.args)
