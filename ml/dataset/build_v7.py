"""Build dataset v7 (synthetic frames from the Tabletop Simulator assets) by ml/dataset/STANDARD.md:

    python -m ml.dataset.build_v7 [--name v7_simulation_2026-11-09] [--stream data/work/synthetic_simulation/v7_stream]

Run it only after the stream generator has stopped (ml/synthetic/stream.py; STOP file or 10 000 frames).

data/datasets/<name>/            (default v7_simulation_<date>: version + content + build date)
    meta/{README.md, description.md, metrics.md, STANDARD.md}
    classes.yaml        dataset class number -> name -> id in ml/classes.py, subsets warriors / other / all (same as v6)
    manifest.json       build, the one source, counts, boxes per class, scene / view / light / faction / decor counts
    synthetic_simulation/
        manifest.json   every frame: part (train), copied from, sha1, labelled_by, boxes per class, description, scene
        images/         copies of the frames
        labels/         frozen label files (boxes in pixels, class = id in ml/classes.py; ignore + ignore_info kept,
                        NOT greyed out in the images: they are mostly hidden pieces)
        yolo/           images/train/ (relative links to ../../../images), labels/train/*.txt, train.txt, data.yaml
All frames are TRAIN: by the standard val/test are human-labelled real frames only; evaluate on v6's test
(python -m ml.dataset.eval_dataset v6_2026-11-09 ...). The dataset is never changed after the build.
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
from ml.dataset.dataset_docs import metrics
from ml.paths import DATASETS

ROOT = DATASETS.parent.parent
DATA = DATASETS.parent
SRC = 'synthetic_simulation'
WHAT = 'синтетичні кадри: 3D-ассети модів Tabletop Simulator, рендер Blender (ml/synthetic/, генератор v7)'


def count_scenes(frames):
    c = {k: Counter() for k in ('type', 'view', 'scale', 'light', 'factions', 'n_factions', 'decor', 'table', 'resolution')}
    for f in frames:
        s = f.get('scene') or {}
        v = s.get('view', {})
        c['type'][s.get('type')] += 1
        c['view'][v.get('kind')] += 1
        c['scale'][v.get('scale')] += 1
        c['resolution']['x'.join(map(str, v.get('resolution', [])))] += 1
        c['light'][s.get('light', {}).get('preset')] += 1
        c['table'][s.get('table')] += 1
        c['n_factions'][str(len(s.get('factions', [])))] += 1
        for x in s.get('factions', []):
            c['factions'][x] += 1
        for x in set(s.get('decor', [])):
            c['decor'][x] += 1
    return {k: dict(v.most_common()) for k, v in c.items()}


def build(out, stream, remap, names):
    S = out / SRC
    for d in ('images', 'labels', 'yolo/images/train', 'yolo/labels/train'):
        (S / d).mkdir(parents=True, exist_ok=True)
    frames, lines, per_class, n_ignore = [], [], Counter(), 0
    for lp in sorted((stream / 'labels').glob('*.json')):
        d = json.load(open(lp))
        stem = f'synthetic_{lp.stem}'
        img = DATA / d['image']
        shutil.copy2(img, S / 'images' / f'{stem}.jpg')
        boxes = [b for b in d['boxes'] if int(b[4]) in remap and b[2] > b[0] and b[3] > b[1]]
        frozen = dict(frame=stem, W=d['W'], H=d['H'], boxes=[list(b) for b in boxes], ignore=d.get('ignore', []),
                      ignore_info=d.get('ignore_info', []), labelled_by=d['source'], description=d.get('description'),
                      scene=d.get('scene'), copied_from=d['image'], label_file=os.path.relpath(lp, DATA))
        json.dump(frozen, open(S / 'labels' / f'{stem}.json', 'w'), indent=0, ensure_ascii=False)
        link = S / 'yolo' / 'images' / 'train' / f'{stem}.jpg'
        if not link.exists():
            os.symlink(f'../../../images/{stem}.jpg', link)
        W, H = d['W'], d['H']
        L, cnt = [], Counter()
        for x1, y1, x2, y2, c, *_ in boxes:
            x1, x2, y1, y2 = max(0, x1), min(W, x2), max(0, y1), min(H, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            L.append(f'{remap[int(c)]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}')
            cnt[NAMES[int(c)]] += 1
        (S / 'yolo' / 'labels' / 'train' / f'{stem}.txt').write_text('\n'.join(L) + ('\n' if L else ''))
        lines.append(f'./images/train/{stem}.jpg')
        per_class.update(cnt)
        n_ignore += len(d.get('ignore', []))
        frames.append(dict(frame=stem, part='train', copied_from=d['image'], sha1=sha1(img), labelled_by=d['source'],
                           boxes=dict(cnt), description=d.get('description'), scene=d.get('scene')))
    (S / 'yolo' / 'train.txt').write_text('\n'.join(lines) + '\n')
    totals = dict(train=dict(frames=len(frames), human=0, boxes=sum(per_class.values()), per_class=dict(per_class),
                             ignore_regions=n_ignore, generator_versions=dict(Counter(f['labelled_by'] for f in frames))))
    prog = json.load(open(stream / 'progress.json')) if (stream / 'progress.json').exists() else {}
    rule = dict(all_train='synthetic frames are training only; val/test = human-labelled real frames (v6 test)',
                generator=dict(seed=prog.get('seed'), rejected_frames=prog.get('rejected_frames', []),
                               note='frame k uses RNG seed*100003+k; rejected = meshes intersected (exact BVH check)'))
    json.dump(dict(source=SRC, what=WHAT, split_rule=rule, totals=totals, frames=frames,
                   dropped={f'{k:05d}': 'rejected by the generator: intersecting meshes' for k in prog.get('rejected_frames', [])}),
              open(S / 'manifest.json', 'w'), indent=1, ensure_ascii=False)
    y = dict(names=dict(enumerate(names)), subsets={k: [remap[c] for c in v] for k, v in SUBSETS.items()}, train='train.txt',
             val='train.txt')
    yaml.safe_dump(y, open(S / 'yolo' / 'data.yaml', 'w'), allow_unicode=True, sort_keys=False)
    return totals, frames


def readme(M):
    n = M['name']
    return f"""# {n} — технічне

Зібрано: {M['built']}, коміт `{M['git']}`, правила оформлення — [STANDARD.md](STANDARD.md).

```
{M['command']}
```

Одне джерело `{SRC}/`: синтетичні кадри генератора v7 (`ml/synthetic/stream.py`, сцени `SYNTHETIC_V7`), мітки — з
маски екземплярів рендера (не модель і не людина). **Усі кадри — train**: за стандартом val/test — лише кадри, розмічені
людиною, тож оцінка — на test датасету `v6_2026-11-09`. Склад — [description.md](description.md), результати — [metrics.md](metrics.md).

## Будова

- `classes.yaml` — 12 класів (ті самі, що у v6): номер у датасеті → назва → id у `ml/classes.py`; підмножини.
- `manifest.json` — збірка, кількості, рамки по класах, розподіли сцен / ракурсів / світла / фракцій / декору.
- `{SRC}/manifest.json` — кожен кадр: звідки скопійовано, sha1, рамки по класах, `description` (речення українською)
  і `scene` (тип сцени, ракурс, світло, фракції, декор, стіл); `dropped` — кадри, відкинуті генератором (перетин мешів).
- `{SRC}/labels/` — заморожені мітки: `boxes` = `[x1, y1, x2, y2, клас (id ml/classes.py), 1.0, "synthetic_simulation"]`,
  `ignore` = `[x1, y1, x2, y2]` фігурок, видимих < 20 % або з боком < 6 px, `ignore_info` — клас і причина (паралельно до
  `ignore`). **Області `ignore` на кадрах НЕ замальовані сірим** (здебільшого це сховані фігурки).
- `{SRC}/yolo/` — `images/train/` (відносні посилання), `labels/train/*.txt`, `train.txt`, `data.yaml` (val = train, лише
  щоб ultralytics запустився; справжня оцінка — нижче).

## Навчити разом з реальними кадрами v6

```
python -m ml.dataset.combine v6_2026-11-09 --name main --sources bgg video_A video_B scan_s1 scan_s2 video_neg phone
python - <<'PY'   # дописати синтетичні кадри в train склеєного конфігу (абсолютні шляхи)
from ml.paths import DATASETS, WORK
d = DATASETS / '{n}' / '{SRC}' / 'yolo'
lines = [str(d / l[2:]) for l in (d / 'train.txt').read_text().split()]
with open(WORK / 'combos' / 'v6_2026-11-09' / 'main' / 'train.txt', 'a') as f: f.write('\\n'.join(lines) + '\\n')
PY
python -m ml.yolo.train_v2 data/work/combos/v6_2026-11-09/main/data.yaml all <запуск> --imgsz 1280
```
(або окремий конфіг, щоб не змішувати з `main`: скопіювати теку комбо під іншою назвою перед дописуванням).

## Оцінити

```
python -m ml.dataset.eval_dataset v6_2026-11-09 runs/<запуск>/weights/last.pt --label <назва> --part test
```

Датасет після збірки не змінюється.
"""


def description(M, sc):
    T = M['totals']['train']
    C = M['classes']

    def tab(title, d, uk=None):
        tot = sum(d.values()) or 1
        rows = '\n'.join(f'| {uk.get(k, k) if uk else k} | {v} | {100 * v / tot:.0f} % |' for k, v in d.items())
        return f'### {title}\n\n| | кадрів | частка |\n| --- | --- | --- |\n{rows}\n'

    UK_T = {'normal': 'звичайна партія', 'clearing_all': 'галявина з усіма типами фігурок', 'cats_birds_crowd': 'скупчення котів і птахів + гнізда',
            'alliance_spread': 'Альянс по всій мапі', 'score_stacks': 'стопки маркерів очок', 'supply_piles': 'купки запасу біля дошки',
            'dice_roll': 'кидок кубиків', 'vagabond_closeup': 'Єнот крупно', 'empty_setup': 'порожня дошка / розставлення',
            'cluttered_table': 'захаращений стіл', 'mixed_crowd': 'великі змішані купи', 'late_game': 'пізня гра'}
    cls = '\n'.join(f"| {c['id']} | `{c['name']}` | {c['scheme_id']} | {T['per_class'].get(c['name'], 0)} |" for c in C)
    return f"""# {M['name']}

Синтетичний датасет: {T['frames']} кадрів, {T['boxes']} рамок, 12 класів, усі кадри — train (оцінка на test `v6_2026-11-09`).
Зібрано {M['built']}. Джерело `{SRC}`: {WHAT}. Мітки — з маски екземплярів рендера; рамки — видимі пікселі;
фігурка без рамки, якщо видно < 20 % або бік < 6 px ({T['ignore_regions']} таких областей у `ignore`, на кадрах не замальовані).
Версії генератора (поле `labelled_by` / `source` кадру): {', '.join(f'`{k}` — {v}' for k, v in T['generator_versions'].items())}
(`v7.1-` / `v7.2-autoexposure` — з нормалізацією експозиції й контрасту як у телефона, `ml/synthetic/post.py: auto_exposure`).
Ассети © Leder Games / автори модів — лише для внутрішнього дослідження.

## Класи

| № | Клас | id у схемі | рамок (train) |
| --- | --- | --- | --- |
{cls}

## Сцени

Кожен кадр має `description` (речення українською) і `scene` у мітці та в `{SRC}/manifest.json`.

{tab('Тип сцени', sc['type'], UK_T)}
{tab('Ракурс', sc['view'], {'top': 'згори (0–10°)', 'oblique': 'під кутом (15–45°)', 'steep': 'низько (45–60°)'})}
{tab('Масштаб', sc['scale'], {'closeup': 'крупний план', 'clearing': 'одна галявина', 'board': 'вся дошка', 'table': 'увесь стіл'})}
{tab('Роздільність', sc['resolution'])}
{tab('Світло', sc['light'], {'daylight_window': 'денне з вікна', 'warm_lamp': 'тепла лампа', 'overhead_office': 'офісне згори',
                            'hard_spot': 'одне жорстке точкове', 'dim_evening': 'приглушене вечірнє', 'mixed': 'вікно + лампа'})}
{tab('Кількість фракцій на кадрі', sc['n_factions'])}
{tab('Фракція присутня', sc['factions'], {'marquise': 'коти', 'eyrie': 'птахи', 'alliance': 'Альянс', 'vagabond': 'Єнот'})}
{tab('Стіл', sc['table'])}
{tab('Декор на столі (кадрів, де є)', sc['decor'])}
## Генератор

Мапа лише Осінь; воїни стоять (7 % перекинуті на спину / обличчя / бік); жетони 1.5–2.0 мм; без глибини різкості;
перетини мешів перевіряються точно (BVH), кадри з перетином відкинуто ({len(M['rejected_frames'])}). Опис генератора:
`ml/synthetic/README.md`.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default=f"v7_simulation_{datetime.date.today().isoformat()}")
    ap.add_argument('--stream', default=str(DATA / 'work' / 'synthetic_simulation' / 'v7_stream'))
    a = ap.parse_args()
    out = DATASETS / a.name
    stream = Path(a.stream)
    if out.exists():
        raise SystemExit(f'{out} exists; datasets are immutable, pick a new name')
    prog = json.load(open(stream / 'progress.json')) if (stream / 'progress.json').exists() else {}
    if prog.get('status') == 'running':
        raise SystemExit('the stream generator is still running (progress.json status=running); stop it first (STOP file)')
    remap, names = subset_ids('all')
    totals, frames = build(out, stream, remap, names)
    classes = [dict(id=k, name=names[k], scheme_id=c) for c, k in remap.items()]
    yaml.safe_dump(dict(classes=classes, subsets={k: [remap[c] for c in v] for k, v in SUBSETS.items()},
                        scheme='ml/classes.py (17 classes; 12 labelled = these)'), open(out / 'classes.yaml', 'w'),
                   allow_unicode=True, sort_keys=False)
    sc = count_scenes(frames)
    M = dict(name=a.name, built=datetime.datetime.now().isoformat(timespec='minutes'), standard='meta/STANDARD.md', git=git_commit(),
             command=f'python -m ml.dataset.build_v7 --name {a.name} --stream {os.path.relpath(stream, ROOT)}',
             splits='all frames train (synthetic); val/test = human-labelled real frames of v6_2026-11-09',
             machine_labels_by='none: labels from the renderer instance masks (ml/synthetic/post.py, MIN_VISIBLE 0.20, MIN_SIDE 6 px)',
             human_weight=1, generator=dict(stream=os.path.relpath(stream, ROOT), seed=prog.get('seed'), status=prog.get('status')),
             sources={SRC: dict(folder=SRC + '/', what=WHAT, parts=totals)}, totals=totals, classes=classes, scenes=sc,
             rejected_frames=prog.get('rejected_frames', []),
             not_included={'rejected frames': f"{len(prog.get('rejected_frames', []))} кадрів генератора з перетином мешів",
                           'earlier synthetic runs': 'data/work/synthetic_simulation/run_2026-11-09 (v1, застарілий) і пілоти'})
    json.dump(M, open(out / 'manifest.json', 'w'), indent=1, ensure_ascii=False)
    (out / 'meta').mkdir()
    shutil.copy2(Path(__file__).with_name('STANDARD.md'), out / 'meta' / 'STANDARD.md')
    (out / 'meta' / 'README.md').write_text(readme(M))
    (out / 'meta' / 'description.md').write_text(description(M, sc))
    (out / 'meta' / 'metrics.md').write_text(metrics(out))
    print('done', out, totals['train']['frames'], 'frames', totals['train']['boxes'], 'boxes')


if __name__ == '__main__':
    main()
