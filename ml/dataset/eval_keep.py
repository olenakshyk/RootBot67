"""Score models on v9_keep: the 12 old classes, and the Marquise Keep separately.

    python -m ml.dataset.eval_keep <dataset> <label>=<weights> [<label>=<weights> ...]

Old classes: mAP50, mAP50-95, AP50 per class on `test` and `val` (ultralytics val, imgsz 1280, as in ml.yolo.train_v2),
only classes 0-11. Keep, for models that have the class: AP50 the same way, and TP / FP / FN of plain predict (as the
bot runs it) at conf 0.4 and 0.7, one box to one box at IoU >= 0.5. Frames answered `unsure` are skipped for the Keep.
-> data/work/eval_keep/<dataset>.json with every Keep prediction >= 0.05, for looking at misses and false alarms.
"""
import json
import os
import sys

import numpy as np
import yaml

from ml.classes import ID
from ml.dataset.detector import iou
from ml.paths import DATASETS, RUNS, WORK

KEEP_NAME = 'marquise_keep_token'
CONFS = (0.4, 0.7)
IMGSZ = 1280


def frames(D):
    """-> [dict(source, frame, part, keep, img, truth)], truth = Keep boxes in pixels"""
    out = []
    for s in json.load(open(D / 'manifest.json'))['sources']:
        for f in json.load(open(D / s / 'manifest.json'))['frames']:
            if f['part'] == 'train': continue
            boxes = json.load(open(D / s / 'labels' / f"{f['frame']}.json"))['boxes']
            out.append(dict(source=s, frame=f['frame'], part=f['part'], keep=f['keep'], img=str(D / s / 'yolo' / 'images' / f['part'] / f"{f['frame']}.jpg"),
                            truth=[b[:4] for b in boxes if int(b[4]) == ID[KEEP_NAME]]))
    return out


def ap(model, F, names, classes, tag):
    tmp = WORK / 'eval_keep' / tag; tmp.mkdir(parents=True, exist_ok=True)
    (tmp / 'list.txt').write_text('\n'.join(f['img'] for f in F) + '\n')
    yaml.safe_dump(dict(path=str(tmp), train='list.txt', val='list.txt', names=names), open(tmp / 'data.yaml', 'w'))
    r = model.val(data=str(tmp / 'data.yaml'), imgsz=IMGSZ, classes=classes, batch=4, conf=0.001, iou=0.6, plots=False, verbose=False,
                  project=str(RUNS), name=f'_val_tmp_{os.getpid()}', exist_ok=True).box
    return dict(frames=len(F), mAP50=round(float(r.map50), 3), mAP50_95=round(float(r.map), 3),
                per_class_AP50={names[int(c)]: round(float(r.ap50[i]), 3) for i, c in enumerate(r.ap_class_index)})


def match(pred, truth):
    """greedy by confidence -> number of predictions that hit a truth box of their own"""
    free, hits = list(range(len(truth))), 0
    for p in sorted(pred, key=lambda b: -b[4]):
        if not free: break
        io = iou([p[:4]], [truth[j] for j in free])[0]; j = int(np.argmax(io))
        if io[j] >= 0.5: free.pop(j); hits += 1
    return hits


def counts(F, preds):
    out = {}
    for c in CONFS:
        P = [[b for b in preds[f['frame']] if b[4] >= c] for f in F]; tp = sum(match(p, f['truth']) for p, f in zip(P, F))
        out[str(c)] = dict(tp=tp, fp=sum(map(len, P)) - tp, truth=sum(len(f['truth']) for f in F), frames_with_fp=sum(len(p) > match(p, f['truth']) for p, f in zip(P, F)))
    return out


def main():
    from ultralytics import YOLO
    ds, models = sys.argv[1], dict(a.split('=', 1) for a in sys.argv[2:])
    D = DATASETS / ds; F = frames(D); res = {}
    names = {c['id']: c['name'] for c in yaml.safe_load(open(D / 'classes.yaml'))['classes']}
    keep_id = next(i for i, n in names.items() if n == KEEP_NAME); old = [i for i in names if i != keep_id]
    part = lambda p: [f for f in F if f['part'] == p]
    sure = lambda p: [f for f in part(p) if f['keep'] != 'unsure']
    keep_sets = dict(test_keep_bgg=sure('test_keep_bgg'), old_test_with_keep=[f for f in part('test') if f['keep'] == 'box'],
                     old_test_none=[f for f in part('test') if f['keep'] == 'none'], test_keep_bgg_none=[f for f in part('test_keep_bgg') if f['keep'] == 'none'], val=sure('val'))
    for label, w in models.items():
        r = res[label] = dict(weights=w, old={p: ap(YOLO(w), part(p), names, old, p) for p in ('test', 'val')})
        m = YOLO(w)
        if KEEP_NAME not in m.names.values(): continue
        preds = {}
        for f in F:
            b = m.predict(f['img'], imgsz=IMGSZ, conf=0.05, classes=[keep_id], verbose=False)[0].boxes
            preds[f['frame']] = [[round(float(v), 3) for v in row[:5]] for row in b.data.cpu().numpy()]
        r['keep'] = {k: dict(counts(S, preds), frames=len(S), AP50=ap(YOLO(w), S, names, [keep_id], k)['mAP50'] if any(f['truth'] for f in S) else None) for k, S in keep_sets.items()}
        r['keep_predictions'] = {f['frame']: dict(part=f['part'], keep=f['keep'], img=f['img'], truth=f['truth'], pred=preds[f['frame']]) for f in F}
    out = WORK / 'eval_keep' / f'{ds}.json'; json.dump(res, open(out, 'w'), indent=1)
    for label, r in res.items(): print(label, json.dumps({k: v for k, v in r.items() if k != 'keep_predictions'}, indent=1))
    print(out)


if __name__ == '__main__':
    main()
