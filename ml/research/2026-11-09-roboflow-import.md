# Імпорт датасету Roboflow «ROOT» (shadowjak) як v8

- **Стан:** завершене
- **Результат:** частковий — зібрано датасет `v8_roboflow_2026-11-09` (650 фото, 7 149 рамок), але жодну модель на ньому ще не вчили й не оцінювали, тож користь для детектора невідома
- **Період:** 2026-11-09 … 2026-11-09
- **Код:** `ml/dataset/import_roboflow.py`, `ml/dataset/build_v8.py`; спільні частини — `ml/dataset/detector.py`
  (`Detector`), `ml/dataset/build_v6.py` (`git_commit`, `sha1`), `ml/dataset/dataset_docs.py` (`write_docs`).
  Востаннє змінено в коміті `741a70a`

## Питання

Чи можна дешево додати реальні фото іншого столу й іншої камери, взявши вже розмічений публічний датасет?
Детектору бракує різних столів і камер, а власна розмітка повільна.

## Чому цей підхід

На Roboflow Universe є публічний датасет «ROOT» (workspace `shadowjak-workspace`, проєкт `root-7psom`, версія 4
«Third 650», ліцензія CC BY 4.0): 650 фото гри з телефона 1920×1080, розмічених людиною. Його класи частково
збігаються з нашими (воїни трьох фракцій, будівлі птахів і Альянсу, жетони симпатії). Інші публічні датасети в джерелах
проєкту не розглядались.

## Метод

### Дані

- Експорт Roboflow у форматі YOLOv11 від 2026-11-09 12:57 GMT: `data/sources/roboflow/shadowjak_root_v4/`
  (`data.yaml`, `README.dataset.txt`, `README.roboflow.txt`).
- `train/` — 1 560 зображень (520 фото × 3 аугментовані копії), `valid/` — 130 фото, `test/` немає. Усі 1920×1080.
- Аугментація Roboflow для кожної копії: віддзеркалення по горизонталі й вертикалі (по 50 %), поворот на 0 / 90 /
  −90 / 180° з рівною ймовірністю, яскравість ±15 %. Попередня обробка: автоорієнтація з EXIF.
- 9 класів: Alliance Building, Alliance Token, Alliance Warrior, Bird Building, Bird Warrior, Cat Building, Cat Token,
  Cat Warrior, Clearing. Розмітка — рамки (11 936 у train, 1 134 у valid) і полігони (18 749 у train, 1 820 у valid);
  підраховано за рядками `*/labels/*.txt`.
- За описом датасету — кадри кількох відео одного столу, сусідні кадри схожі.

### Кроки

1. **Імпорт** (`import_roboflow.py`). Для кожного фото береться одна копія: з train — перша за назвою серед трьох
   аугментованих (назви `<фото>_jpg.rf.<хеш>.jpg`), з valid — оригінал.
   - Класи: Cat Warrior → `marquise_warrior`, Bird Warrior → `eyrie_warrior`, Alliance Warrior → `alliance_warrior`,
     Bird Building → `eyrie_building`, Alliance Building → `alliance_building`, Alliance Token → `alliance_token`;
     походження `roboflow_human`, впевненість 1.0. Cat Building, Cat Token і Clearing відкидаються (ми їх не розмічаємо).
   - Полігон перетворюється на його описану рамку.
   - Класи, яких автор не розмічав (`vagabond`, чотири маркери очок, `die`), додає наша модель `runs/v5_all_s0/weights/last.pt`
     через `Detector([w], tiles=True)` (цілий кадр + тайли 2 × 2, кожен до 1024 px). Рамка береться, якщо впевненість ≥ 0.5
     і вона не перекриває жодної рамки автора з IoU ≥ 0.3 (інакше це, мабуть, фігурка, яку автор уже назвав).
     Походження `model:v5_all_s0`.
   - Результат: `data/labels/external/roboflow_shadowjak/frames/<фото>.json` (650 файлів), формат як у `data/labels/`:
     `boxes` = `[x1, y1, x2, y2, клас, впевненість, походження]` у пікселях, плюс `roboflow_split`.
2. **Збирання датасету** (`build_v8.py`) за `data/datasets/STANDARD.md`. Одна тека джерела `roboflow_shadowjak/`: копії фото,
   заморожені мітки, `yolo/` з посиланнями й `.txt`. Усі 650 фото — **train**: мітки чужі й нами не перевірені, тож за
   стандартом не можуть бути val/test. Оцінювати — на тесті `v6_2026-11-09`. Документи `meta/` генерує `dataset_docs.py`.
   Перевірка зображень — `sha1` кожного файлу в `roboflow_shadowjak/manifest.json`.

### Інструменти

- Модель для відсутніх класів: `runs/v5_all_s0/weights/last.pt` (YOLO11s з COCO, `legacy_v5`, 40 епох, 1280 px —
  за `data/datasets/v6_2026-11-09/meta/metrics.md`).
- Ultralytics з `.gpu-env/` (8.3.40), OpenCV, PyYAML.

### Команди

```
source ml/env.sh
python -m ml.dataset.import_roboflow [--weights runs/v5_all_s0/weights/last.pt]
python -m ml.dataset.build_v8 --name v8_roboflow_2026-11-09
```

## Результати

Джерела: `data/datasets/v8_roboflow_2026-11-09/manifest.json`, `meta/description.md`, `roboflow_shadowjak/manifest.json`.

- 650 фото (520 з train Roboflow, 130 з valid), усі 1920×1080, усі train; зібрано 2026-11-09T17:13 з коміту `d047e49`
  (+ незакомічені зміни в `ml/`).
- 7 149 рамок: 6 966 від автора (`roboflow_human`), 183 від нашої моделі (`model:v5_all_s0`).
- Рамок по класах: `marquise_warrior` 2 784, `eyrie_warrior` 1 674, `alliance_warrior` 1 071, `eyrie_building` 726,
  `alliance_token` 371, `alliance_building` 340, `die` 62, `alliance_score` 48, `marquise_score` 34, `eyrie_score` 34,
  `vagabond` 3, `vagabond_score` 2.
- Розмітка фото: 295 — лише рамки автора, 81 — автора й моделі, 21 — лише моделі, **253 — без жодної рамки** (на них
  були лише класи, яких ми не беремо, або нічого).
- Метрик немає: `meta/metrics.md` — «Ще немає». Запусків навчання на v8 у `runs/` немає (жоден `args.yaml` не посилається на
  `v8_roboflow`), у `data/work/combos/` є лише `v6_2026-11-09`.
- Ілюстрація з рамками автора: `data/work/roboflow/shadowjak_sheet.jpg`.

## Висновки

- Імпорт дає 650 реальних фото ще одного столу й телефона з ~7 тис. рамок воїнів, будівель і жетонів без власної розмітки.
- Чужа розмітка неповна для нашої схеми: Бродяги, маркерів очок і кубиків у ній немає, а модель додала їх мало
  (`vagabond` 3, `vagabond_score` 2). Більше третини фото (253) порожні.
- Чи покращує v8 детектор, невідомо: на ньому не вчили. У продукт пішов лише датасет `data/datasets/v8_roboflow_2026-11-09/`.

## Переваги й недоліки

Переваги:

- розмітка людини, безкоштовно, ліцензія CC BY 4.0;
- інший стіл і камера, ніж у наших джерелах.

Недоліки:

- один стіл, кадри з кількох відео: сусідні фото майже однакові, різноманітність менша, ніж каже кількість фото;
- для train взято першу за назвою аугментовану копію, тож частина фото повернута або віддзеркалена;
- рамки автора ми не перевіряли; на ілюстрації є рамки на фігурках у лотках запасу поза дошкою;
- 253 фото без рамок потрапили в train як «порожні», хоча на них можуть бути фігурки класів, які ми відкинули або яких
  автор не розмічав.

## Відкриті питання

- Чи додає v8 щось до v6: навчити модель на v6 + v8 і порівняти з моделлю лише на v6 на тесті v6.
- Чи прибрати 253 порожні фото й копії з поворотом перед навчанням.
- Чи перевірити рамки автора хоча б вибірково (`ml/dataset/review_sheets.py`).

## Пов'язане

- `ml/dataset/README.md` → «Датасети за стандартом (від v6)», `data/datasets/STANDARD.md`.
- Джерело: <https://universe.roboflow.com/shadowjak-workspace/root-7psom/dataset/4>.
- Записи: [синтетика Tabletop Simulator](2026-11-09-synthetic-tabletop-simulator.md) (датасет v7, теж оцінюється на тесті v6).
