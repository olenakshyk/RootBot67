"""Per source x class P / R of several models on one part of a dataset (data/datasets/STANDARD.md).

    python -m ml.dataset.eval_per_class <dataset> <part test|val|human> <label>=<weights> [<label>=<weights> ...]

Same matching as ml.dataset.eval_dataset (labelling-page mode: full frame + 2x2 tiles, conf >= 0.5, centre within half
the person's box, same class). -> data/work/eval_per_class/<dataset>_<part>.json and a printed table.
"""
import json
import sys

import cv2
import numpy as np

from ml.classes import LABELLED, NAMES
from ml.dataset.detector import centre_match
from ml.dataset.detector import Detector
from ml.paths import DATASETS, WORK


def main():
    ds, part, models = sys.argv[1], sys.argv[2], dict(a.split('=', 1) for a in sys.argv[3:])
    D = DATASETS / ds; M = json.load(open(D / 'manifest.json')); res = {}
    frames = []
    for s in M['sources']:
        for f in json.load(open(D / s / 'manifest.json'))['frames']:
            if (f['labelled_by'] == 'human') if part == 'human' else f['part'] == part:
                frames.append((s, D / s / 'images' / f"{f['frame']}.jpg", json.load(open(D / s / 'labels' / f"{f['frame']}.json"))['boxes']))
    for name, w in models.items():
        det = Detector([w], tiles=True); acc = {}
        for s, img, boxes in frames:
            im = cv2.imread(str(img)); k = min(1.0, 2048 / max(im.shape[:2])); small = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im
            p = det(small); p[:, :4] /= k; p = p[(p[:, 4] >= 0.5) & np.isin(p[:, 5].astype(int), LABELLED)]
            q = np.c_[p[:, :4], p[:, 5]]; g = np.array([b[:5] for b in boxes], float).reshape(-1, 5)
            for c in LABELLED:
                qq, gg = q[q[:, 4] == c], g[g[:, 4] == c]
                if not len(qq) and not len(gg): continue
                ok, _, _ = centre_match(qq, gg)
                for key in (f'{s}|{NAMES[c]}', f'ALL|{NAMES[c]}'):
                    a = acc.setdefault(key, [0, 0, 0]); a[0] += len(ok); a[1] += len(qq); a[2] += len(gg)
        res[name] = {k: dict(found=v[0], pred=v[1], true=v[2]) for k, v in acc.items()}
    out = WORK / 'eval_per_class'; out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f'{ds}_{part}.json', 'w'), indent=1)
    print(out / f'{ds}_{part}.json')


if __name__ == '__main__':
    main()
