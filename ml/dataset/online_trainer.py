"""Online learning for the labelling page: the model retrains on the person's finished frames and re-pre-labels the
frames still to review, so every next frame opens with better boxes.

    source ml/env.sh; python -m ml.dataset.online_trainer [--init W] [--min-new 2] [--max-wait 600]

Loop: when >= min-new new finished frames (done = true) appeared since the last round, or max-wait seconds passed
with at least one: fine-tune the current model for a few epochs on all human frames (x3) + a replay sample of
machine-labelled video frames (against forgetting), then re-predict every frame of data/labels/human/review_sets.json
that has no finished human file and rewrite its data/labels/auto/<source>/frames/<stem>.json (>= 0.5 box,
no ignore regions, colour gates). Status -> data/work/online/status.json (the page shows it). Models -> runs/online/v<N>.
"""
import argparse
import glob
import json
import os
import random
import time

import cv2
import numpy as np
import yaml

from ml.classes import LABELLED, subset_ids
from ml.paths import LABELS_AUTO, LABELS_HUMAN, RUNS, SOURCES, WORK

O = WORK / 'online'
STATUS = O / 'status.json'


def status(**kw):
    O.mkdir(parents=True, exist_ok=True)
    s = json.load(open(STATUS)) if STATUS.exists() else {}
    s.update(kw, time=time.strftime('%H:%M:%S')); json.dump(s, open(STATUS, 'w'))


def human_frames():
    """[(path of the json, image path, W, H, boxes)] of every finished human frame"""
    out = []
    for p in glob.glob(str(LABELS_HUMAN / '*' / 'frames' / '*.json')):
        d = json.load(open(p))
        if d.get('done') and d.get('image'):
            out.append((p, str(SOURCES.parent / d['image']), d['W'], d['H'], d['boxes']))
    for p in glob.glob(str(LABELS_HUMAN / 'bgg_root' / '*.json')):
        d = json.load(open(p))
        if d.get('done'):
            img = SOURCES / 'bgg_root' / 'images' / (os.path.basename(p)[:-5] + '.jpg')
            H, W = cv2.imread(str(img)).shape[:2]
            out.append((p, str(img), W, H, d['boxes']))
    return out


def build(frames, rnd):
    D = O / f'data_v{rnd}'; (D / 'images').mkdir(parents=True, exist_ok=True); (D / 'labels').mkdir(parents=True, exist_ok=True)
    remap, names = subset_ids('all'); lst = []

    def put(img, W, H, boxes, ignore, name, rep):
        dst = D / 'images' / name
        if ignore:
            im = cv2.imread(img)
            for x1, y1, x2, y2 in ignore: im[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)] = 114
            cv2.imwrite(str(dst), im)
        elif not dst.exists():
            os.symlink(os.path.realpath(img), dst)
        L = [f'{remap[int(b[4])]} {(b[0] + b[2]) / 2 / W:.6f} {(b[1] + b[3]) / 2 / H:.6f} {(b[2] - b[0]) / W:.6f} {(b[3] - b[1]) / H:.6f}'
             for b in boxes if int(b[4]) in remap and b[2] > b[0] and b[3] > b[1]]
        (D / 'labels' / (name.rsplit('.', 1)[0] + '.txt')).write_text('\n'.join(L) + '\n'); lst.extend([str(dst)] * rep)

    for k, (p, img, W, H, boxes) in enumerate(frames):
        put(img, W, H, boxes, [], f'h{k}_' + os.path.basename(img), 3)
    rng = random.Random(rnd)
    for p in rng.sample(sorted(glob.glob(str(LABELS_AUTO / 'video_A' / 'frames' / '*.json'))), 80):
        d = json.load(open(p)); put(str(SOURCES.parent / d['image']), d['W'], d['H'], d['boxes'], d['ignore'], 'r_' + os.path.basename(p)[:-5] + '.jpg', 1)
    (D / 'train.txt').write_text('\n'.join(lst) + '\n')
    yaml.safe_dump({'path': str(D), 'train': str(D / 'train.txt'), 'val': str(D / 'train.txt'), 'names': names}, open(D / 'data.yaml', 'w'))
    return D / 'data.yaml', len(lst)


def train(init, data, rnd, epochs):
    from ultralytics import YOLO
    from ml.yolo.augment import patch_strong
    patch_strong()
    YOLO(init).train(data=str(data), epochs=epochs, imgsz=1280, batch=6, project=str(RUNS / 'online'), name=f'v{rnd}', exist_ok=True,
                     workers=4, val=False, plots=False, verbose=False, hsv_h=0.02, hsv_s=0.6, hsv_v=0.6, degrees=10, perspective=0.0005,
                     scale=0.5, translate=0.1, mosaic=1.0, close_mosaic=1, lr0=0.002, warmup_epochs=0)
    return str(RUNS / 'online' / f'v{rnd}' / 'weights' / 'last.pt')


def pending():
    """(source, stem) of review-set frames without a finished human file"""
    sets = json.load(open(LABELS_HUMAN / 'review_sets.json'))['sets']; out = []
    for name, stems in sets.items():
        src = name[:-6] if name.endswith('_check') else name[:-5] if name.endswith('_look') else name
        for s in stems:
            h = LABELS_HUMAN / src / 'frames' / f'{s}.json'
            if h.exists() and json.load(open(h)).get('done'): continue
            if (src, s) not in out: out.append((src, s))
    return out


def relabel(weights, items, rnd, tag=None):
    """tag: name of the model in the label files (default 'online model v<rnd>')"""
    from ml.dataset.detector import Detector, colour_gate
    det = Detector([weights], tta=False, tiles=True)
    for k, (src, stem) in enumerate(items):
        p = LABELS_AUTO / src / 'frames' / f'{stem}.json'
        if not p.exists(): continue
        d = json.load(open(p)); img = str(SOURCES.parent / d['image']); im = cv2.imread(img)
        s = min(1.0, 2048 / max(im.shape[:2])); small = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
        q = det(small); q[:, :4] /= s; q = q[np.isin(q[:, 5].astype(int), LABELLED)]
        tag = tag or f'online model v{rnd}'
        n = dict(W=d['W'], H=d['H'], image=d['image'], online=rnd, source=tag,
                 boxes=[[*map(lambda v: round(float(v), 1), b[:4]), int(b[5]), round(float(b[4]), 3), tag.replace('online model ', 'online_').replace(' ', '_')] for b in q if b[4] >= 0.5],
                 ignore=[])  # no ignore regions (the user: they are rubbish)
        n = colour_gate(n, im); n.update(fix_done=True, gate_done=True)
        tmp = str(p) + '.tmp'; json.dump(n, open(tmp, 'w')); os.replace(tmp, p)
        if k % 10 == 0: status(state=f'перерозмічаю {k + 1}/{len(items)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', default=str(RUNS / 'scanft_all' / 'weights' / 'last.pt'))
    ap.add_argument('--start-round', type=int, default=0)
    ap.add_argument('--now', action='store_true', help='run one round right away (after a restart)')
    ap.add_argument('--min-new', type=int, default=2); ap.add_argument('--max-wait', type=int, default=600); ap.add_argument('--epochs', type=int, default=4)
    a = ap.parse_args()
    O.mkdir(parents=True, exist_ok=True)
    cur = a.init; rnd = a.start_round; seen = {p for p, *_ in human_frames()}; t_last = time.time()
    status(state='чекаю на нові готові кадри', version=rnd, human=len(seen), model=os.path.relpath(cur))
    while True:
        if (O / 'STOP').exists():
            status(state='зупинено'); return
        fr = human_frames(); new = [f for f in fr if f[0] not in seen]
        if a.now: new, a.now = fr, False
        if len(new) >= a.min_new or (new and time.time() - t_last > a.max_wait):
            rnd += 1; seen |= {f[0] for f in new}
            status(state=f'вчуся (v{rnd})', human=len(fr))
            data, n = build(fr, rnd)
            cur = train(cur, data, rnd, a.epochs)
            items = pending()
            # the source the person works on now (newest finished frame) goes first, so the next frames update soonest
            newest = max(fr, key=lambda f: os.path.getmtime(f[0]))[0]
            src_now = newest.split(os.sep)[-3] if os.sep + 'frames' + os.sep in newest else 'bgg_pool'
            items.sort(key=lambda it: it[0] != src_now)
            status(state=f'перерозмічаю 0/{len(items)} (спершу {src_now})')
            relabel(cur, items, rnd)
            t_last = time.time()
            status(state='чекаю на нові готові кадри', version=rnd, human=len(fr), model=os.path.relpath(cur))
        time.sleep(15)


if __name__ == '__main__':
    main()
