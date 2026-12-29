"""meta/README.md, description.md, metrics.md of a dataset built by ml/dataset/STANDARD.md.

    python -m ml.dataset.dataset_docs <dataset>      # rewrite the three files (metrics.md from meta/metrics.json)

description.md and the metrics table are generated from manifest.json and meta/metrics.json, never edited by hand.
"""
import json
import sys

import yaml

from ml.paths import DATASETS

PARTS = ('train', 'val', 'test')


def readme(D, M):
    n = len(yaml.safe_load(open(D / 'classes.yaml'))['classes'])
    srcs = ' '.join(M['sources'])
    return f"""# {M['name']} — технічне

Зібрано: {M['built']}, коміт `{M['git']}`, правила оформлення — [STANDARD.md](STANDARD.md).

```
{M['command']}
```

Поділ: {M['splits']}. Машинні мітки: `{M['machine_labels_by']}` (модель не бачила val/test кадрів).
Склад і кількості — [description.md](description.md), результати моделей — [metrics.md](metrics.md).

## Будова

- `classes.yaml` — {n} класів: номер у датасеті → назва → id у `ml/classes.py`; підмножини `warriors` / `other` / `all`.
- `manifest.json` — загальний: збірка, джерела, кількості по частинах, рамки по класах, що не взято.
- `<джерело>/` ({', '.join(f'`{s}`' for s in M['sources'])}):
  - `manifest.json` — правило поділу; кожен кадр: частина, звідки скопійовано, sha1, хто розмітив, рамки по класах;
    `dropped` — кадри джерела, що не взяті, і чому;
  - `images/` — копії кадрів; `labels/` — заморожені мітки (`boxes` = `[x1, y1, x2, y2, клас (id ml/classes.py), впевненість, походження]`, пікселі);
  - `yolo/` — `images/{{train,val,test}}/` (відносні посилання на `../../../images`), `labels/…/*.txt`
    (`номер_класу cx cy w h`, 0–1, номери з `classes.yaml`), `train.txt` / `val.txt` / `test.txt`, `data.yaml`.

Датасет після збірки не змінюється: інший склад чи інші мітки — нова версія. Доповнюється лише `meta/metrics.*`.

## Склеїти джерела під формат

Навчання на кількох джерелах бере склеєний конфіг; він генерується в `data/work/combos/{M['name']}/<назва>/`:

```
python -m ml.dataset.combine {M['name']} --name main --sources {srcs}
python -m ml.dataset.combine {M['name']} --name no_scans --sources bgg video_A video_B video_neg phone
```

Результат: `data.yaml` (train з людськими кадрами ×{M['human_weight']}, val — усі val кадри, `subsets`), `test_<джерело>.yaml`
і `test_all.yaml`. Одне джерело можна вчити й без склеювання: `<джерело>/yolo/data.yaml`. Ultralytics треба давати **абсолютний** шлях до
`data.yaml` (у ньому немає `path`, щоб датасет можна було переносити; відносний шлях ultralytics шукає у своїй теці datasets).
Ultralytics кладе поряд з мітками `*.cache` — це не частина датасету, можна видаляти.

## Навчити

```
python -m ml.yolo.train_v2 data/work/combos/{M['name']}/main/data.yaml all      <запуск> --imgsz 1280 --seed 0
python -m ml.yolo.train_v2 data/work/combos/{M['name']}/main/data.yaml warriors <запуск> --imgsz 1280
python -m ml.yolo.train_v2 data/work/combos/{M['name']}/main/data.yaml other    <запуск> --imgsz 1280
```

`warriors` / `other` — ті самі файли з фільтром класів (`classes=` ultralytics), решта класів для моделі — фон.

## Оцінити (рядок у metrics.md)

```
python -m ml.dataset.eval_dataset {M['name']} runs/<запуск>/weights/last.pt --label <назва> [--part val|test]
```

Рахує по кожному джерелу і разом; дописує `meta/metrics.json` і перегенеровує `metrics.md`.
"""


def description(D, M):
    C = yaml.safe_load(open(D / 'classes.yaml'))
    rows = []
    for s, v in M['sources'].items():
        P = v['parts']; cell = lambda p: f"{P[p]['frames']} ({P[p]['human']})" if p in P else '—'
        rows.append(f"| `{s}` | {v['what']} | {cell('train')} | {cell('val')} | {cell('test')} | {sum(P[p]['boxes'] for p in P)} |")
    T = M['totals']; tot = lambda p: f"{T[p]['frames']} ({T[p]['human']})" if p in T else '—'
    rows.append(f"| **разом** | | {tot('train')} | {tot('val')} | {tot('test')} | {sum(T[p]['boxes'] for p in T)} |")
    cls = '\n'.join(f"| {c['id']} | `{c['name']}` | {c['scheme_id']} | " + ' | '.join(str(T[p]['per_class'].get(c['name'], 0)) if p in T else '—' for p in PARTS) + ' |' for c in C['classes'])
    sub = ', '.join(f"`{k}` = {v}" for k, v in C['subsets'].items())
    notin = '\n'.join(f'- **{k}** — {v}' for k, v in M['not_included'].items())
    return f"""# {M['name']}

Джерел: {len(M['sources'])}, {sum(T[p]['frames'] for p in T)} кадрів, {sum(T[p]['boxes'] for p in T)} рамок, {len(C['classes'])} класів.
Зібрано {M['built']}.

## Джерела

Кадри (з них розмічені людиною). Val і test — лише кадри, розмічені людиною; train — людські + машинні (`{M['machine_labels_by']}`).

| Джерело | Що це | train | val | test | Рамок |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(rows)}

## Класи

Рамок по частинах. Підмножини: {sub}.

| № | Клас | id у схемі | train | val | test |
| --- | --- | --- | --- | --- | --- |
{cls}

## Поділ

{M.get('split_text') or DEFAULT_SPLIT}

## Що не взято

{notin}
"""


DEFAULT_SPLIT = '''Усередині кожного джерела: відео й скани — суцільними блоками (час / позиція на скані, камери L і R разом), машинні кадри
в блоках val/test і поруч із ними викинуто; BGG — за автором фото (один автор = один стіл). Межі блоків — у
`<джерело>/manifest.json`. Тест усередині джерела — той самий стіл з нових ракурсів.'''


METRICS_HEAD = """# Метрики

**Як на сторінці розмітки** (основні): кадр цілком + 2×2 тайли, рамки з впевненістю ≥ 0.5. Рамка моделі правильна, якщо
її центр у межах половини рамки людини і клас той самий (одна рамка людини — одна рамка моделі).
- **P** (правильні) — частка рамок моделі, що правильні;
- **R** (знайдено) — частка рамок людини, які модель знайшла.

**mAP50 / mAP50-95** (ultralytics, весь кадр, без тайлів): площа під кривою точність–повнота, рамка правильна при IoU ≥ 0.5
(або в середньому по IoU 0.5…0.95). Строгі до точного краю рамки, тож для фігурок 8–15 px на сканах нижчі.

Кожна клітинка: `P / R` по групі класів моделі (`all`: усі 12, `warriors`: 0–3, `other`: 4–11). Тест і val — лише кадри,
розмічені людиною; кадрів у val/test мало (див. description.md), тож різниця в 1–2 пункти — шум.
"""


def metrics(D):
    p = D / 'meta' / 'metrics.json'
    R = json.load(open(p)) if p.exists() else []
    if not R:
        return METRICS_HEAD + '\n## Результати\n\nЩе немає. Додати: `python -m ml.dataset.eval_dataset` (див. README.md).\n'
    out = [METRICS_HEAD]
    for part in ('test', 'val', 'human'):
        rows = [r for r in R if r['part'] == part]
        if not rows: continue
        srcs = sorted({s for r in rows for s in r['sources']} - {'ALL'}) + ['ALL']
        title = {'human': 'усі кадри, розмічені людиною (лише для моделей, що їх не бачили)'}.get(part, part)
        out.append(f'\n## {title}\n\n| Модель | Класи | Навчена на | ' + ' | '.join(s if s != 'ALL' else '**разом**' for s in srcs) + ' | mAP50 | mAP50-95 |')
        out.append('| --- | --- | --- | ' + ' | '.join('---' for _ in srcs) + ' | --- | --- |')
        for r in rows:
            cells = [f"{r['sources'][s]['P']:.2f} / {r['sources'][s]['R']:.2f}" if s in r['sources'] else '—' for s in srcs]
            out.append(f"| {r['label']} | {r['subset']} | {r.get('trained_on', '?')} | " + ' | '.join(cells) + f" | {r.get('mAP50', '—')} | {r.get('mAP50_95', '—')} |")
    return '\n'.join(out) + '\n'


def write_docs(D):
    M = json.load(open(D / 'manifest.json'))
    (D / 'meta' / 'README.md').write_text(readme(D, M))
    (D / 'meta' / 'description.md').write_text(description(D, M))
    (D / 'meta' / 'metrics.md').write_text(metrics(D))


if __name__ == '__main__':
    write_docs(DATASETS / sys.argv[1])
