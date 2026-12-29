"""Build a dataset by ml/dataset/STANDARD.md from the labels and data/splits.json (key v5):

    python -m ml.dataset.build_v6 [--name v6_2026-11-09] [--labeller runs/labeller/clean_v6/weights/last.pt] [--human-weight 3]

data/datasets/<name>/
    meta/{README.md, description.md, metrics.md, STANDARD.md}
    classes.yaml        dataset class number -> name -> id in ml/classes.py, subsets warriors / other / all
    manifest.json       build, sources, counts per source and part, boxes per class, what is not included
    <source>/
        manifest.json   split rule + every frame: part (or why dropped), copied from, sha1, labelled by, boxes per class
        images/         copies of the frames
        labels/         frozen copies of the label files (boxes in pixels, class = id in ml/classes.py)
        yolo/           images/{train,val,test}/ (relative links to ../../../images), labels/{...}/ (.txt, dataset
                        class numbers), train.txt / val.txt / test.txt (./images/...), data.yaml
Sources and parts come from splits.json v5; video_A train frames are thinned to labels/auto/video_A/subsample.json.
The dataset is never changed after the build; a new build is a new version.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import yaml

from ml.classes import NAMES, SUBSETS, subset_ids
from ml.paths import DATASETS, LABELS_AUTO, LABELS_HUMAN, SOURCES, SPLITS

ROOT = SOURCES.parent.parent
FOLDER = {'bgg': 'bgg', 'video_A': 'video_A', 'video_B': 'video_B', 'scan_s1': 'scan_s1', 'scan_s2': 'scan_s2',
          'video_neg': 'video_neg', 'phone_2026-11-06': 'phone'}
WHAT = {'bgg': 'фото BoardGameGeek (~180 різних столів)', 'video_A': 'кадри телефонного відео 268094, розстановка A',
        'video_B': 'кадри телефонного відео 268095, розстановка B', 'scan_s1': 'кадри камери сканера, скан 1',
        'scan_s2': 'кадри камери сканера, скан 2', 'video_neg': 'кадри відео 268096 без фігурок (негативи)',
        'phone': 'фото телефоном 2026-11-06'}
NOT_INCLUDED = {'scan_s1 renders (s1_*)': '500 рендерів 3D-сцени зі старими сумнівними мітками',
                'bgg_unpleasant': '307 відкинутих фото BGG, лише машинна розмітка; рішення не ухвалено',
                'video_A (решта)': 'проріджено до ~150 кадрів: сусідні кадри майже однакові'}


def raw(src, stem):
    """-> (label dict as stored, path of the label file, human?) or None"""
    if src == 'bgg':
        p = LABELS_HUMAN / 'bgg_root' / f'{stem}.json'
        if p.exists() and json.load(open(p)).get('done'):
            d = json.load(open(p)); img = SOURCES / 'bgg_root' / 'images' / f'{stem}.jpg'; H, W = cv2.imread(str(img)).shape[:2]
            return dict(d, image=str(img.relative_to(SOURCES.parent)), W=W, H=H), p, True
        src = 'bgg_pool'
    for base, human in ((LABELS_HUMAN, True), (LABELS_AUTO, False)):
        p = base / src / 'frames' / f'{stem}.json'
        if p.exists():
            d = json.load(open(p))
            if human and not d.get('done'): continue
            return d, p, human
    return None


def sha1(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def git_commit():
    try:
        c = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', '--short', 'HEAD'], text=True).strip()
        dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', 'ml'], text=True).strip()
        return c + (' (+ незакомічені зміни в ml/)' if dirty else '')
    except Exception:
        return 'unknown'


def build_source(out, src, sp, sub, remap, names):
    name = FOLDER[src]; S = out / name
    for d in ('images', 'labels'): (S / d).mkdir(parents=True, exist_ok=True)
    frames, totals = [], {}
    for part in ('train', 'val', 'test'):
        stems = sp[part]
        if src == 'video_A' and part == 'train': stems = [s for s in stems if s in sub]
        lines = []
        for stem in stems:
            r = raw(src, stem)
            if r is None: continue
            d, lp, human = r
            img = SOURCES.parent / d['image']
            shutil.copy2(img, S / 'images' / f'{stem}.jpg')
            boxes = [b for b in d['boxes'] if int(b[4]) in remap and b[2] > b[0] and b[3] > b[1]]
            by = 'human' if human else d.get('source', 'machine')
            frozen = dict(frame=stem, W=d['W'], H=d['H'], boxes=[list(b) for b in boxes], labelled_by=by,
                          copied_from=d['image'], label_file=str(lp.relative_to(SOURCES.parent)))
            json.dump(frozen, open(S / 'labels' / f'{stem}.json', 'w'), indent=0)
            for k in ('images', 'labels'): (S / 'yolo' / k / part).mkdir(parents=True, exist_ok=True)
            link = S / 'yolo' / 'images' / part / f'{stem}.jpg'
            if not link.exists(): os.symlink(f'../../../images/{stem}.jpg', link)
            W, H = d['W'], d['H']; L = []; cnt = Counter()
            for x1, y1, x2, y2, c, *_ in boxes:
                x1, x2, y1, y2 = max(0, x1), min(W, x2), max(0, y1), min(H, y2)
                if x2 <= x1 or y2 <= y1: continue
                L.append(f'{remap[int(c)]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}'); cnt[NAMES[int(c)]] += 1
            (S / 'yolo' / 'labels' / part / f'{stem}.txt').write_text('\n'.join(L) + ('\n' if L else ''))
            lines.append(f'./images/{part}/{stem}.jpg')
            frames.append(dict(frame=stem, part=part, copied_from=d['image'], sha1=sha1(img), labelled_by=by, boxes=dict(cnt)))
        if lines:
            (S / 'yolo' / f'{part}.txt').write_text('\n'.join(lines) + '\n')
            fr = [f for f in frames if f['part'] == part]
            bc = Counter(); [bc.update(f['boxes']) for f in fr]
            totals[part] = dict(frames=len(fr), human=sum(f['labelled_by'] == 'human' for f in fr), boxes=sum(bc.values()), per_class=dict(bc))
    dropped = dict(sp.get('dropped', {}))
    if src == 'video_A':
        dropped.update({s: 'thinned (subsample.json)' for s in sp['train'] if s not in sub})
    rule = {k: sp[k] for k in ('blocks', 'buffer', 'val_users') if k in sp}
    if src == 'bgg': rule['test_rule'] = 'the 16 test photos of splits v4; all photos of their users and of the val users are out of training'
    json.dump(dict(source=name, what=WHAT[name], split_rule=rule, totals=totals, frames=frames, dropped=dropped),
              open(S / 'manifest.json', 'w'), indent=1, ensure_ascii=False)
    y = dict(names=dict(enumerate(names)), subsets={k: [remap[c] for c in v] for k, v in SUBSETS.items()}, train='train.txt',
             val='val.txt' if 'val' in totals else 'train.txt')
    if 'test' in totals: y['test'] = 'test.txt'
    yaml.safe_dump(y, open(S / 'yolo' / 'data.yaml', 'w'), allow_unicode=True, sort_keys=False)
    return name, totals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default=f"v6_{datetime.date.today().isoformat()}")
    ap.add_argument('--labeller', default='runs/labeller/clean_v6/weights/last.pt', help='model that made the machine labels (recorded only)')
    ap.add_argument('--human-weight', type=int, default=3)
    a = ap.parse_args()
    out = DATASETS / a.name
    if out.exists(): raise SystemExit(f'{out} exists; datasets are immutable, pick a new name')
    Sp = json.load(open(SPLITS)); V = Sp['v5']; remap, names = subset_ids('all')
    sub = set(json.load(open(LABELS_AUTO / 'video_A' / 'subsample.json'))['stems'])
    sources = {}
    for src in FOLDER:
        name, totals = build_source(out, src, V[src], sub, remap, names); sources[name] = totals; print(name, {k: (v['frames'], v['human'], v['boxes']) for k, v in totals.items()}, flush=True)
    yaml.safe_dump(dict(classes=[dict(id=k, name=names[k], scheme_id=c) for c, k in remap.items()],
                        subsets={k: [remap[c] for c in v] for k, v in SUBSETS.items()},
                        scheme='ml/classes.py (17 classes; 12 labelled = these)'), open(out / 'classes.yaml', 'w'), allow_unicode=True, sort_keys=False)
    per_part = {}
    for t in sources.values():
        for part, v in t.items():
            c = per_part.setdefault(part, Counter()); c.update(v['per_class'])
    man = dict(name=a.name, built=datetime.datetime.now().isoformat(timespec='minutes'), standard='meta/STANDARD.md', git=git_commit(),
               command=f'python -m ml.dataset.build_v6 --name {a.name} --labeller {a.labeller} --human-weight {a.human_weight}',
               splits=f"data/splits.json version {Sp['version']}, key v5 (ml/dataset/make_splits.py)", machine_labels_by=a.labeller,
               human_weight=a.human_weight, sources={k: dict(folder=k + '/', what=WHAT[k], parts=v) for k, v in sources.items()},
               totals={p: dict(frames=sum(t[p]['frames'] for t in sources.values() if p in t), human=sum(t[p]['human'] for t in sources.values() if p in t),
                               boxes=sum(c.values()), per_class=dict(c)) for p, c in per_part.items()},
               not_included=NOT_INCLUDED)
    json.dump(man, open(out / 'manifest.json', 'w'), indent=1, ensure_ascii=False)
    (out / 'meta').mkdir()
    shutil.copy2(Path(__file__).with_name('STANDARD.md'), out / 'meta' / 'STANDARD.md')
    from ml.dataset.dataset_docs import write_docs
    write_docs(out)
    print('done', out)


if __name__ == '__main__':
    main()
