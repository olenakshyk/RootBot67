"""Re-run one online labelling model over the machine frames of the training sources (no finished human file).

    python -m ml.dataset.relabel_online runs/online/v25/weights/last.pt 25 [--video-a 150]

Training sources (data/splits.json): bgg_pool (train_pool), phone photos, scanner frames of scan_s1 (renders s1_* are
not used), video_A thinned to --video-a frames (human frames always kept, the rest evenly spaced; the list goes to
data/labels/auto/video_A/subsample.json for the dataset builders). video_neg has no pieces and is left empty.
Same rules as the online trainer (ml/dataset/online_trainer.py relabel): boxes >= 0.5, no ignore, colour gates.
"""
import argparse
import glob
import json
import os

from ml.dataset.online_trainer import relabel
from ml.paths import LABELS_AUTO, LABELS_HUMAN, SPLITS


def human_done(src, stem):
    p = LABELS_HUMAN / src / 'frames' / f'{stem}.json'
    return p.exists() and json.load(open(p)).get('done')


def stems(src):
    return sorted(os.path.basename(p)[:-5] for p in glob.glob(str(LABELS_AUTO / src / 'frames' / '*.json')))


def video_a_subsample(n):
    all_ = stems('video_A'); hum = [s for s in all_ if human_done('video_A', s)]; rest = [s for s in all_ if s not in hum]
    k = max(0, n - len(hum)); pick = [rest[round(i * (len(rest) - 1) / max(1, k - 1))] for i in range(k)] if k else []
    keep = sorted(set(hum) | set(pick))
    json.dump(dict(n=len(keep), human=len(hum), stems=keep), open(LABELS_AUTO / 'video_A' / 'subsample.json', 'w'), indent=0)
    return keep


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('weights'); ap.add_argument('rnd', type=int); ap.add_argument('--video-a', type=int, default=150)
    a = ap.parse_args()
    pool = {f[:-4] for f in json.load(open(SPLITS))['sources']['bgg_root']['train_pool']}
    items = [('bgg_pool', s) for s in stems('bgg_pool') if s in pool]
    items += [('phone_2026-11-06', s) for s in stems('phone_2026-11-06')]
    items += [('scan_s1', s) for s in stems('scan_s1') if s.startswith('real_')]
    items += [('video_A', s) for s in video_a_subsample(a.video_a)]
    items = [(src, s) for src, s in items if not human_done(src, s)]
    print(len(items), 'frames', flush=True)
    relabel(a.weights, items, a.rnd)
    print('done', flush=True)


if __name__ == '__main__':
    main()
