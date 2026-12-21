"""Score one model on a dataset (data/datasets/STANDARD.md) and add a row to its meta/metrics.md:

    python -m ml.dataset.eval_dataset <dataset> <weights> --label <name> [--subset all|warriors|other] [--part test|val|human]
                                      [--trained-on <text>]

Per source and together: P / R as on the labelling page (full frame + 2x2 tiles, conf >= 0.5, centre within half the
person's box, same class) on the classes of --subset (--part human: every frame the person labelled, any part — for models that never saw them); plus ultralytics mAP50 / mAP50-95 on all chosen frames.
-> <dataset>/meta/metrics.json (a row per label+subset+part, replaced if it exists) and metrics.md regenerated.
"""
import argparse
import json
import os

import cv2
import numpy as np
import yaml

from ml.classes import SUBSETS
from ml.dataset.dataset_docs import write_docs
from ml.dataset.detector import centre_match
from ml.dataset.detector import Detector
from ml.paths import DATASETS, RUNS, WORK


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dataset'); ap.add_argument('weights'); ap.add_argument('--label', required=True)
    ap.add_argument('--subset', default='all'); ap.add_argument('--part', default='test'); ap.add_argument('--trained-on', default='?')
    a = ap.parse_args()
    D = DATASETS / a.dataset; M = json.load(open(D / 'manifest.json')); C = yaml.safe_load(open(D / 'classes.yaml'))
    keep = set(SUBSETS[a.subset]); det = Detector([a.weights], tiles=True); acc = {}; paths = []
    for s in M['sources']:
        for f in json.load(open(D / s / 'manifest.json'))['frames']:
            if (f['labelled_by'] != 'human') if a.part == 'human' else (f['part'] != a.part): continue
            L = json.load(open(D / s / 'labels' / f"{f['frame']}.json")); img = str(D / s / 'images' / f"{f['frame']}.jpg"); paths.append(str(D / s / 'yolo' / 'images' / f['part'] / f"{f['frame']}.jpg"))
            im = cv2.imread(img); k = min(1.0, 2048 / max(im.shape[:2])); small = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im
            p = det(small); p[:, :4] /= k; p = p[(p[:, 4] >= 0.5) & np.isin(p[:, 5].astype(int), list(keep))]
            q = np.c_[p[:, :4], p[:, 5]]; g = np.array([b[:5] for b in L['boxes'] if int(b[4]) in keep], float).reshape(-1, 5)
            ok, _, _ = centre_match(q, g)
            for key in (s, 'ALL'):
                r = acc.setdefault(key, [0, 0, 0]); r[0] += len(ok); r[1] += len(q); r[2] += len(g)
    from ultralytics import YOLO
    tmp = WORK / 'combos' / '_eval'; tmp.mkdir(parents=True, exist_ok=True); (tmp / 'list.txt').write_text('\n'.join(paths) + '\n')
    yaml.safe_dump(dict(path=str(tmp), train='list.txt', val='list.txt', names={c['id']: c['name'] for c in C['classes']}), open(tmp / 'data.yaml', 'w'))
    v = YOLO(a.weights).val(data=str(tmp / 'data.yaml'), imgsz=1280, batch=4, conf=0.001, iou=0.6, plots=False, verbose=False,
                            classes=C['subsets'][a.subset], project=str(RUNS), name=f'_val_tmp_{os.getpid()}', exist_ok=True)
    row = dict(label=a.label, subset=a.subset, part=a.part, weights=a.weights, trained_on=a.trained_on,
               sources={k: dict(P=round(r[0] / max(r[1], 1), 3), R=round(r[0] / max(r[2], 1), 3), true=r[2], pred=r[1]) for k, r in acc.items()},
               mAP50=round(float(v.box.map50), 3), mAP50_95=round(float(v.box.map), 3))
    mp = D / 'meta' / 'metrics.json'; R = json.load(open(mp)) if mp.exists() else []
    R = [r for r in R if (r['label'], r['subset'], r['part']) != (a.label, a.subset, a.part)] + [row]
    json.dump(R, open(mp, 'w'), indent=1); write_docs(D)
    print(json.dumps(row))


if __name__ == '__main__':
    main()
