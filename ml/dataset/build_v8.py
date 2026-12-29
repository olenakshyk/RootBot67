"""Build v8_roboflow_<date> by ml/dataset/STANDARD.md from data/labels/external/roboflow_shadowjak (import_roboflow.py):

    python -m ml.dataset.build_v8 [--name v8_roboflow_2026-11-09]

One source folder roboflow_shadowjak/ (images copied, labels frozen, yolo/). All 650 photos are TRAIN: the labels are
another person's (not checked by us) plus our model's boxes for the classes they never labelled, so by the standard
none of it is val/test; evaluate on v6's test.
"""
import argparse
import datetime
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import yaml

from ml.classes import NAMES, SUBSETS, subset_ids
from ml.dataset.build_v6 import git_commit, sha1
from ml.dataset.dataset_docs import write_docs
from ml.paths import DATA, DATASETS

LBL = DATA / 'labels' / 'external' / 'roboflow_shadowjak' / 'frames'
SRC = 'roboflow_shadowjak'
WHAT = 'фото Roboflow Universe «ROOT» (shadowjak-workspace/root-7psom v4, CC BY 4.0): один стіл, телефон 1920×1080'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--name', default=f'v8_roboflow_{datetime.date.today().isoformat()}'); a = ap.parse_args()
    out = DATASETS / a.name
    if out.exists(): raise SystemExit(f'{out} exists; datasets are immutable')
    remap, names = subset_ids('all'); S = out / SRC
    for d in ('images', 'labels', 'yolo/images/train', 'yolo/labels/train'): (S / d).mkdir(parents=True, exist_ok=True)
    frames, lines, origins = [], [], Counter()
    for p in sorted(LBL.glob('*.json')):
        d = json.load(open(p)); stem = p.stem; img = DATA / d['image']
        shutil.copy2(img, S / 'images' / f'{stem}.jpg')
        boxes = [b for b in d['boxes'] if int(b[4]) in remap and b[2] > b[0] and b[3] > b[1]]
        by = sorted({b[6] for b in boxes}); origins.update(b[6] for b in boxes)
        json.dump(dict(frame=stem, W=d['W'], H=d['H'], boxes=boxes, labelled_by=' + '.join(by) or 'none', copied_from=d['image'],
                       label_file=str(p.relative_to(DATA)), roboflow_split=d.get('roboflow_split')), open(S / 'labels' / f'{stem}.json', 'w'), indent=0)
        os.symlink(f'../../../images/{stem}.jpg', S / 'yolo' / 'images' / 'train' / f'{stem}.jpg')
        W, H = d['W'], d['H']; L = []; cnt = Counter()
        for x1, y1, x2, y2, c, *_ in boxes:
            x1, x2, y1, y2 = max(0, x1), min(W, x2), max(0, y1), min(H, y2)
            L.append(f'{remap[int(c)]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}'); cnt[NAMES[int(c)]] += 1
        (S / 'yolo' / 'labels' / 'train' / f'{stem}.txt').write_text('\n'.join(L) + ('\n' if L else ''))
        lines.append(f'./images/train/{stem}.jpg')
        frames.append(dict(frame=stem, part='train', copied_from=d['image'], sha1=sha1(img), labelled_by='other person (roboflow) + model' if len(by) > 1 else (by[0] if by else 'none'), boxes=dict(cnt)))
    (S / 'yolo' / 'train.txt').write_text('\n'.join(lines) + '\n')
    sub = {k: [remap[c] for c in v] for k, v in SUBSETS.items()}
    yaml.safe_dump(dict(names=dict(enumerate(names)), subsets=sub, train='train.txt', val='train.txt'), open(S / 'yolo' / 'data.yaml', 'w'), allow_unicode=True, sort_keys=False)
    bc = Counter(); [bc.update(f['boxes']) for f in frames]
    totals = {'train': dict(frames=len(frames), human=0, boxes=sum(bc.values()), per_class=dict(bc))}
    json.dump(dict(source=SRC, what=WHAT, split_rule={'rule': 'all train (labels not checked by us)'}, origins=dict(origins), totals=totals, frames=frames, dropped={}),
              open(S / 'manifest.json', 'w'), indent=1, ensure_ascii=False)
    yaml.safe_dump(dict(classes=[dict(id=k, name=names[k], scheme_id=c) for c, k in remap.items()], subsets=sub,
                        scheme='ml/classes.py (17 classes; 12 labelled = these)'), open(out / 'classes.yaml', 'w'), allow_unicode=True, sort_keys=False)
    json.dump(dict(name=a.name, built=datetime.datetime.now().isoformat(timespec='minutes'), standard='meta/STANDARD.md', git=git_commit(),
                   command=f'python -m ml.dataset.import_roboflow && python -m ml.dataset.build_v8 --name {a.name}',
                   splits='усе train: розмітка іншої людини, нами не перевірена; оцінка — на тесті v6',
                   machine_labels_by='roboflow (людина shadowjak) для 6 класів + runs/v5_all_s0 для Бродяги, маркерів очок, кубика',
                   human_weight=1, sources={SRC: dict(folder=SRC + '/', what=WHAT, parts=totals)}, totals=totals,
                   not_included={'Cat Building, Cat Token, Clearing': 'класи, яких ми не розмічаємо',
                                 'аугментовані копії Roboflow': 'з трьох поворотів/віддзеркалень кожного фото взято одне'}),
              open(out / 'manifest.json', 'w'), indent=1, ensure_ascii=False)
    (out / 'meta').mkdir(); shutil.copy2(Path(__file__).with_name('STANDARD.md'), out / 'meta' / 'STANDARD.md'); write_docs(out)
    print(out, totals['train']['frames'], totals['train']['boxes'])


if __name__ == '__main__':
    main()
