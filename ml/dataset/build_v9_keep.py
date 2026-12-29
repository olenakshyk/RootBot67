"""Build v9_keep: the frozen v6 dataset + the Marquise Keep labels, 13 classes (ml/dataset/STANDARD.md):

    python -m ml.dataset.build_v9_keep [--name v9_keep_2026-12-29] [--base v6_2026-11-09] [--keep keep_2026-12-29]

Images, the 12 old classes, frozen labels and parts come from the base dataset. The Keep comes from
data/labels/<keep>/<source>/<frame>.json (answer: box | none | unsure) and gets dataset class 12, so 0-11 stay the same.
  * An unsure frame is left out of train; in val / test it stays for the 12 old classes, with `keep: unsure` in the
    source manifest, and must be skipped when the Keep is scored.
  * New part `test_keep_bgg`: BGG photos of authors (= tables) that are moved out of training entirely. The authors are
    drawn at random (seed 0) from those with a Keep box in train and no human-labelled photo, until HOLDOUT_FRAMES
    photos with a Keep are held out. The 12 old classes there are machine labels: score only the Keep on it.
"""
import argparse
import datetime
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

from ml.classes import ID, NAMES, WARRIORS, WITH_KEEP
from ml.dataset.build_v6 import git_commit
from ml.dataset.dataset_docs import write_docs
from ml.paths import DATASETS, DATA, SOURCES

KEEP = ID['marquise_keep_token']
KEEP_PART = 'test_keep_bgg'
HOLDOUT_FRAMES = 18
REMAP = {c: k for k, c in enumerate(WITH_KEEP)}  # id in ml/classes.py -> dataset class
SUBSETS_V9 = {'warriors': [REMAP[c] for c in WARRIORS], 'other': [REMAP[c] for c in WITH_KEEP if c not in WARRIORS],
              'all': list(REMAP.values())}
SPLIT_TEXT = '''Поділ `train` / `val` / `test` — той самий, що у v6 (блоки й автори — у `<джерело>/manifest.json`), з двома змінами:

- кадри, де Фортецю не вдалося впізнати (`unsure`), прибрано з train; у val / test вони лишилися для 12 старих класів
  (`keep: unsure` у маніфесті джерела), а для Фортеці їх не рахуємо;
- нова частина **`test_keep_bgg`**: {n} фото BGG, з них {box} з Фортецею, від {users} авторів (= столів), жодне фото яких
  не лишилося в train чи val. 12 старих класів тут розмічені моделлю, тож частина придатна **лише для Фортеці**.

Фортецю на всіх кадрах розмітили на око агенти, не людина. «Людських» кадрів у таблиці стосується решта 12 класів.'''


def authors():
    return {f"bgg_{e['imageid']}": e['user']['username'] for e in json.load(open(SOURCES / 'bgg_root' / 'index.json'))}


def holdout(frames, answer, user):
    """-> users whose photos all leave training"""
    busy = {user[f['frame']] for f in frames if f['part'] != 'train' or f['labelled_by'] == 'human'}
    cand = sorted({user[f['frame']] for f in frames if answer[f['frame']] == 'box'} - busy); random.Random(0).shuffle(cand)
    held, n = set(), 0
    for u in cand:
        if n >= HOLDOUT_FRAMES: break
        held.add(u); n += sum(user[f['frame']] == u and answer[f['frame']] == 'box' for f in frames)
    return held


def yolo_lines(boxes, W, H):
    out = []
    for x1, y1, x2, y2, c, *_ in boxes:
        x1, x2, y1, y2 = max(0, x1), min(W, x2), max(0, y1), min(H, y2)
        if x2 > x1 and y2 > y1:
            out.append((int(c), f'{REMAP[int(c)]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}'))
    return out


def build_source(base, out, name, keep_dir):
    B, S = base / name, out / name; M = json.load(open(B / 'manifest.json'))
    keep = {f['frame']: json.load(open(keep_dir / name / f"{f['frame']}.json")) for f in M['frames']}
    answer = {k: v['answer'] for k, v in keep.items()}
    user = authors() if name == 'bgg' else {}
    held = holdout(M['frames'], answer, user) if name == 'bgg' else set()
    for d in ('images', 'labels'): (S / d).mkdir(parents=True)
    frames, dropped = [], dict(M['dropped'])
    for f in M['frames']:
        stem, part = f['frame'], f['part']; a = answer[stem]; out_of_train = user.get(stem) in held
        if part == 'train' and a == 'unsure':
            dropped[stem] = 'keep unsure' + (f' (author held out for {KEEP_PART})' if out_of_train else ''); continue
        if out_of_train: part = KEEP_PART
        L = json.load(open(B / 'labels' / f'{stem}.json'))
        L['boxes'] += [[*b, KEEP, 1.0, keep_dir.name] for b in keep[stem]['boxes']]; L['keep'] = a
        shutil.copy2(B / 'images' / f'{stem}.jpg', S / 'images' / f'{stem}.jpg')
        json.dump(L, open(S / 'labels' / f'{stem}.json', 'w'), indent=0)
        for k in ('images', 'labels'): (S / 'yolo' / k / part).mkdir(parents=True, exist_ok=True)
        os.symlink(f'../../../images/{stem}.jpg', S / 'yolo' / 'images' / part / f'{stem}.jpg')
        lines = yolo_lines(L['boxes'], L['W'], L['H'])
        (S / 'yolo' / 'labels' / part / f'{stem}.txt').write_text(''.join(t + '\n' for _, t in lines))
        frames.append(dict(f, part=part, keep=a, boxes=dict(Counter(NAMES[c] for c, _ in lines))))
    totals = {}
    for part in ('train', 'val', 'test', KEEP_PART):
        fr = [f for f in frames if f['part'] == part]
        if not fr: continue
        (S / 'yolo' / f'{part}.txt').write_text(''.join(f"./images/{part}/{f['frame']}.jpg\n" for f in fr))
        bc = sum((Counter(f['boxes']) for f in fr), Counter())
        totals[part] = dict(frames=len(fr), human=sum(f['labelled_by'] == 'human' for f in fr), boxes=sum(bc.values()),
                            per_class=dict(bc), keep_answers=dict(Counter(f['keep'] for f in fr)))
    rule = dict(M['split_rule'], keep='unsure frames are not in train')
    if held: rule[f'{KEEP_PART}_users'] = sorted(held)
    json.dump(dict(source=name, what=M['what'], split_rule=rule, totals=totals, frames=frames, dropped=dropped),
              open(S / 'manifest.json', 'w'), indent=1, ensure_ascii=False)
    y = dict(names=dict(enumerate(NAMES[c] for c in WITH_KEEP)), subsets=SUBSETS_V9, train='train.txt', val='val.txt' if 'val' in totals else 'train.txt')
    if 'test' in totals: y['test'] = 'test.txt'
    yaml.safe_dump(y, open(S / 'yolo' / 'data.yaml', 'w'), allow_unicode=True, sort_keys=False)
    unsure = {f['frame']: dict(part=f['part'], used=f['part'] != 'train', note=keep[f['frame']].get('note', '')) for f in M['frames'] if answer[f['frame']] == 'unsure'}
    return M['what'], totals, unsure, held


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='v9_keep_2026-12-29'); ap.add_argument('--base', default='v6_2026-11-09'); ap.add_argument('--keep', default='keep_2026-12-29')
    a = ap.parse_args()
    base, out, keep_dir = DATASETS / a.base, DATASETS / a.name, DATA / 'labels' / a.keep
    if out.exists(): raise SystemExit(f'{out} exists; datasets are immutable, pick a new name')
    BM = json.load(open(base / 'manifest.json')); sources, unsure, held = {}, {}, set()
    for name in BM['sources']:
        what, totals, unsure[name], h = build_source(base, out, name, keep_dir); held |= h
        sources[name] = dict(folder=name + '/', what=what, parts=totals)
        print(name, {k: (v['frames'], v['human'], v['keep_answers']) for k, v in totals.items()}, 'unsure', len(unsure[name]), flush=True)
    yaml.safe_dump(dict(classes=[dict(id=k, name=NAMES[c], scheme_id=c) for c, k in REMAP.items()], subsets=SUBSETS_V9,
                        scheme='ml/classes.py (17 classes; WITH_KEEP = these 13)'), open(out / 'classes.yaml', 'w'), allow_unicode=True, sort_keys=False)
    totals = {}
    for part in ('train', 'val', 'test', KEEP_PART):
        P = [s['parts'][part] for s in sources.values() if part in s['parts']]
        add = lambda key: dict(sum((Counter(p[key]) for p in P), Counter()))
        totals[part] = dict(frames=sum(p['frames'] for p in P), human=sum(p['human'] for p in P), boxes=sum(p['boxes'] for p in P),
                            per_class=add('per_class'), keep_answers=add('keep_answers'))
    k = totals[KEEP_PART]
    json.dump(dict(name=a.name, built=datetime.datetime.now().isoformat(timespec='minutes'), standard='meta/STANDARD.md', git=git_commit(),
                   command=f'python -m ml.dataset.build_v9_keep --name {a.name} --base {a.base} --keep {a.keep}', base=a.base,
                   splits=f'як у {a.base} + `{KEEP_PART}`', machine_labels_by=BM['machine_labels_by'],
                   keep_labels=f'data/labels/{a.keep}: by eye by AI agents on every frame, not by a person',
                   human_weight=BM['human_weight'], sources=sources, totals=totals, keep_unsure=unsure,
                   split_text=SPLIT_TEXT.format(n=k['frames'], box=k['keep_answers']['box'], users=len(held)),
                   not_included=dict(BM['not_included'], **{'keep unsure': f"{sum(not v['used'] for u in unsure.values() for v in u.values())} кадрів train, де Фортецю не впізнати (`keep_unsure` у manifest.json)"})),
              open(out / 'manifest.json', 'w'), indent=1, ensure_ascii=False)
    (out / 'meta').mkdir(); shutil.copy2(Path(__file__).with_name('STANDARD.md'), out / 'meta' / 'STANDARD.md'); write_docs(out)
    print('done', out, {p: v['frames'] for p, v in totals.items()})


if __name__ == '__main__':
    main()
