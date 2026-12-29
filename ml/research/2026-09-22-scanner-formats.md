# Формати сканера XGRIDS PortalCam: сирі сесії `.xbin` і splat-сцени `.lcc`

- **Стан:** архівоване
- **Результат:** вдалий — обидва формати розібрано без XGRIDS Studio: з `.xbin` дістаємо кадри 4 камер, хмару лідара,
  траєкторію й калібровку; `.lcc` декодуємо в гауссіани для gsplat (разом зі сферичними гармоніками).
- **Період:** 2026-09-22 … 2026-10-16
- **Код:** `ml/xgrids/` (`xbin.py`, `lz4b.py`, `extract_cams.py`, `decode_lidar.py`, `dump_cfg.py`, пробні `probe.py`,
  `walk.py`, `chunks.py`, `topics.py`, `cam_probe.py`, `lidar_probe.py`), `ml/lcc/` (`lcc.py`, `render.py`,
  `LCC_FORMAT.md`); востаннє в коміті `6c14899`. Ранній варіант `tools/lcc.py`, `tools/render.py`,
  `tools/extract_frames.py`, `tools/classify_frames.py`, `docs/LCC_FORMAT.md` лежить у пакеті для студентів
  `data/archive/root_students/root_materials.zip` (не в git).

## Питання

Сканер видає дві речі: сиру сесію `.xbin` (відео камер, лідар, IMU) і готову splat-сцену `.lcc`. Відкривати їх
уміє лише XGRIDS Studio. Щоб використати скан як джерело даних для детектора фігурок (рендери з мітками, реальні
кадри з мітками, хмари точок), треба читати обидва формати самим, у Python.

## Чому цей підхід

Документації й SDK для цих форматів немає, тож формати розбирали реверс-інженерією. Декодер `.lcc` прийшов
готовим з попередньої роботи автора (README пакета для студентів: «`tools/lcc.py` … come from
`../2026_diploma/pipeline`»; розділ про `shcoef.bin` у `LCC_FORMAT.md` датовано 2026-09-17, приклад у ньому —
скан туалету `restroom_2_human`). Для Root його застосували 2026-09-22, у день сканування. Розбір `.xbin` пройшов два
етапи: 2026-09-22 — грубе вирізання потоку H.264 за стартовим кодом SPS (`tools/extract_frames.py` пакета для
студентів); 2026-10-16 — повний розбір контейнера за топіками (`ml/xgrids/`), бо для калібровки, SfM і хмари лідара
потрібні мітки часу кожного кадру, лідар і файли калібровки.

## Метод

### Дані

| | сира сесія (`data/sources/scan/bags/`) | розмір `.xbin`, байт | splat-сцена (`data/sources/scan/root/`) |
| --- | --- | --- | --- |
| скан 1 | `default_2026-09-22-125811` (= `s1`) | 1 127 993 344 | `root-1/lcc-result` |
| скан 2 | `default_2026-09-22-132005` (= `s2`) | 595 828 736 | `root-2/lcc-result` |

Поруч з `.xbin` лежить `project_data/` (`poses.csv`, `gnss.csv`, `preview_photo.jpg`, `log/`, `model/`).

### `.xbin`: контейнер

Усі числа little-endian. Розбір з `ml/xgrids/xbin.py`, `walk.py`, `chunks.py`, `topics.py`.

1. Записи починаються з байта `0x1000`. Заголовок запису: `uint32 L` (довжина всього запису разом із заголовком),
   `uint16 a`, `uint16 b`. Наступний запис — на `off + L`. Кінець — коли `L < 8` або запис виходить за файл.
2. Перший запис (`0x1000`) — таблиця топіків, стиснена LZ4 block: `uint32 us, cs` на `off+16` (розмір розпакованого
   і стисненого), стиснені дані з `off+24`. Розпаковувач LZ4 block без кадру — `lz4b.py` (стандартний алгоритм:
   токен, довжина літералів, 2-байтовий зсув, довжина збігу + 4).
3. Запис даних має `(a, b) == (1, 36)`. Після 8 байтів заголовка: `uint64 t, uint32 sz, uint32 cnt, uint64 t0,
   uint64 t1, uint32 topic_id, uint32 sz2` (`'<QIIQQII'`), корисне навантаження — `sz2` байтів з `off+48`
   (`cnt` — кількість повідомлень, `t0..t1` — час у мкс).
4. Навантаження — послідовність повідомлень protobuf без схеми: кожне повідомлення — поле з wire type 2 (ключ
   varint, довжина varint, байти). Усередині — ті самі поля protobuf (wire 0 varint, 1 — 8 байтів, 2 — довжина +
   байти, 5 — 4 байти). Знакові цілі закодовано zigzag: `zz(n) = (n >> 1) ^ -(n & 1)`.
5. Топіки (`TOPICS` у `xbin.py`): 0 `config_file`, 1 `imu`, 2 `magnetic`, 3 `lidar`, 4 `lidar_to_platform`,
   5 `gnss_data`, 6 `raw_gnss_log`, 14 `camera_left_main`, 16 `camera_left_seco`, 18 `camera_right_main`,
   20 `camera_right_seco`, 21 `project_data`.

### `.xbin`: що з чого дістаємо

- **Кадри камер** (`extract_cams.py <xbin> <out>`): для топіків 14/16/18/20 поле 1 повідомлення — заголовок, у ньому
  поле 2 = `zz(час, мкс)`; поле 5 — шматок потоку H.264. Шматки дописуються в `stream.h264`, час — у `times.txt`
  (секунди, `%.6f`), потім `ffmpeg -y -loglevel error -i stream.h264 -q:v 2 -start_number 0 f%04d.jpg`.
  Вихід — `data/work/s{1,2}_frames/{left_main,left_seco,right_main,right_seco}/`. Камери 4000×3000;
  у `camera.yaml` `camera_0`/`camera_1` — модель `kb4` (риб'яче око, Kannala–Brandt), `camera_2`/`camera_3` —
  `pinhole`. Відповідність, яку використовує `ml/reconstruction/sfm.py`: `left_main`↔`camera_0`,
  `right_main`↔`camera_1`, `left_seco`↔`camera_2`, `right_seco`↔`camera_3`.
- **Лідар** (`decode_lidar.py <xbin> <out.npz> <step>`, 18 процесів): топік 3, кожне `step`-те повідомлення. Поле 1
  — заголовок (поле 2 = `zz(час, мкс)`); кожне поле 2 — точка з полями 1–6: `x, y, z` (zigzag, міліметри),
  інтенсивність (uint8), номер кільця (uint8), `dt` (мкс від часу повідомлення). Вихід `npz`: `t, n, xyz (int32,
  мм), inten, ring, dt`. Збережено `data/work/s{1,2}_lidar.npz`.
- **Конфігурація** (`dump_cfg.py <xbin> <out_dir>`): топіки 0, 4, 21; у повідомленні перше коротке ASCII-поле —
  ім'я файла, наступне поле wire 2 — його вміст. Вихід `data/work/s{1,2}_cfg/`: `camera.yaml` (`intrinsic` fx, fy,
  cx, cy; `distortion`; `camera_model`; `camera_pose` 4×4), `extrinsic_camera_lidar.yaml`,
  `extrinsic_imu_lidar.yaml`, `imu.yaml`, `lidar_param.yaml`, `gnss.csv`, `poses.csv`.
- **Траєкторія** `poses.csv`: рядок `t (с), x, y, z, qx, qy, qz, qw` (порядок кватерніона xyzw перевіряли
  `ml/pointcloud/sharp.py` — обидва порядки; далі всюди xyzw, `scipy Rotation.from_quat(P[:, 4:8])`).

Ранній спосіб (2026-09-22, `tools/extract_frames.py`): знайти в усьому файлі стартовий код SPS `00 00 00 01 67`,
склеїти шматки між сусідніми входженнями в `.h264` і декодувати `ffmpeg -fflags +genpts`. Камери в такому потоці
перемішані; `tools/classify_frames.py` ділить кадри на «передню» камеру й риб'яче око за середньою яскравістю
кутів (поріг 35, у риб'ячого ока чорна віньєтка).

### `.lcc`: splat-сцена

Повний опис — нижче; він замінює `ml/lcc/LCC_FORMAT.md`.

1. Тека сцени: маніфест `<name>.lcc` (JSON), `data.bin` (гауссіани), `shcoef.bin` (лише `fileType: Quality`),
   `assets/poses.json` (траєкторія), `environment.bin`, `index.bin`, `collision.lci`, `attrs.lcp`, `log.txt`.
   Потрібні лише маніфест, `data.bin` і, для кольору з кута огляду, `shcoef.bin`.
2. Маніфест: `totalSplats`, `splats` (розміри рівнів деталізації LOD, записані в `data.bin` підряд, рівень 0 —
   найдетальніший), `boundingBox`, `attributes` (для декодування потрібні `min`/`max` атрибутів `scale` і `shcoef`).
   Константи читаємо з маніфесту кожного скану, бо вони різні.
3. `data.bin`: 32 байти на гауссіан, без заголовка.

   | Байти | Поле | Декодування |
   | --- | --- | --- |
   | 0–11 | позиція, `float32 ×3` | як є, метри |
   | 12–14 | колір RGB, `uint8 ×3` | `/255` (постійна складова кольору) |
   | 15 | непрозорість, `uint8` | `/255` |
   | 16–21 | масштаб, `uint16 ×3` | `s_i = smin_i + u16_i/65535 · (smax_i − smin_i)` — СКВ у метрах, лінійно (не логарифм) |
   | 22–25 | обертання, `uint8 ×4` | порядок (x, y, z, w): `q = (b − 128)/128`, нормувати; **у сканах Root це шум** |
   | 26–31 | нулі | — |

4. `shcoef.bin`: 64 байти на гауссіан, той самий порядок. 16 слів `uint32`: слова 0–14 — коефіцієнти сферичних
   гармонік 1–15 (ступінь 1: 3, ступінь 2: 5, ступінь 3: 7), слово 15 — нуль. У слові: R — біти 0–10 (11 біт),
   G — біти 11–20 (10 біт), B — біти 21–31 (11 біт); `c = lo + q/qmax · (hi − lo)`, `lo/hi` — `min/max` атрибута
   `shcoef`. Нульовий коефіцієнт береться з кольору: `sh0 = (color − 0.5) / 0.28209479`. Для gsplat:
   `colors = concat(sh0, shcoef)`, форма (N, 16, 3), `sh_degree=3`.
5. Обертання: байти 23 і 24 розподілені рівномірно (висновок у `RESULTS.md` пакета для студентів), тож з ними
   витягнуті гауссіани (6:1) рендеряться «хутром» — випадковими голками. Рішення: одиничні кватерніони
   `(1, 0, 0, 0)`. Інші розкладки перебирав `ml/splat/lcc_variants.py` (запис
   [2026-10-16-own-splats-sfm](2026-10-16-own-splats-sfm.md)).
6. `assets/poses.json`: `{"poses": [{"ts", "T": [x, y, z], "R": [w, x, y, z]}, …]}`, та сама метрична система,
   вгору +Z. Камера → світ: `R_c2w = quat2R(R) @ diag(1, −1, −1)`, напрям погляду — третій стовпець. Камера без
   крену: `down = normalize(G − (G·f) f)`, `G = (0, 0, −1)`, `right = normalize(down × f)`, стовпці
   `[right, down, f]`.
7. Рендер (`ml/lcc/render.py`): `gsplat.rasterization(means, quats, scales, opacities, colors, viewmat, K, W, H,
   render_mode="RGB+ED", near_plane=0.05, far_plane=60)`; для риб'ячого ока — `camera_model="fisheye"`,
   `radial_coeffs=[k1..k4]`, `with_ut=True`, `packed=False`.
8. Експорт у стандартний `.ply` 3DGS (для SuperSplat тощо): `f_dc = (color − 0.5)/0.28209479`,
   `opacity = logit(alpha)`, `scale = log(s)`, `rot = (w, x, y, z)`.

Перевірка декодера: `len(data.bin) % 32 == 0`, `len(data.bin)/32 == totalSplats`, позиції в межах `boundingBox`.

### Інструменти

Python 3, NumPy, `mmap`; ffmpeg; для рендера — torch 2.5.1 + CUDA 12.1, gsplat 1.5.3 (`TORCH_CUDA_ARCH_LIST=8.6`);
NVIDIA GeForce RTX 3090, 24 ГБ (з журналу `runs/chain_v2.log` у `root_materials.zip`).

### Команди

```bash
python -m ml.xgrids.extract_cams data/scan/bags/s1/2026-09-22-125811.xbin data/work/s1_frames
python -m ml.xgrids.decode_lidar data/scan/bags/s1/2026-09-22-125811.xbin data/work/s1_lidar.npz 1
python -m ml.xgrids.dump_cfg     data/scan/bags/s1/2026-09-22-125811.xbin data/work/s1_cfg
```

## Результати

- Кадри: скан 1 — 355 кадрів на кожну з 4 камер, скан 2 — 185 (підрахунок `*.jpg` у
  `data/work/s{1,2}_frames/<камера>/`). Пакет для студентів (ранній спосіб) називає 1420 фото скану 1 і 1240 фото
  скану 2 (`STUDENTS.md`); 1420 = 4 × 355, а 1240 з 4 × 185 = 740 не сходиться — причину не встановлено.
- Лідар (`data/work/s{1,2}_lidar.npz`, крок 1): скан 1 — 1220 повідомлень, 24 692 833 точки, 121.9 с; скан 2 —
  650 повідомлень, 13 096 843 точки, 64.9 с.
- Траєкторія: 1190 рядків `poses.csv` скану 1 і 620 скану 2 (`data/work/s{1,2}_cfg/poses.csv`).
- Splat-сцени (маніфести в `data/sources/scan/root/root-{1,2}/lcc-result/`): обидві `version 5.0`,
  `fileType: Quality`, `encoding: COMPRESS`, `studioVersion 1.11.0`, два рівні LOD.
  Скан 1 — 1 257 908 гауссіанів (LOD 0: 838 693, LOD 1: 419 215), 1179 поз; скан 2 — 917 992 (612 024 / 305 968),
  619 поз. Розміри `data.bin`/32 і `shcoef.bin`/64 збігаються з `totalSplats`.
- Ефект одиничних кватерніонів (`RESULTS.md` у `root_materials.zip`, «Splat orientation fix», v1 = сирі
  кватерніони, v2 = одиничні):

  | Що міряли | v1 | v2 |
  | --- | --- | --- |
  | збіги SIFT дошка → фото f0461 | 48 | 268 |
  | придатні фото скану 2 (≥ 25 збігів) | 146 / 370 | 296 / 370 |
  | придатні фото скану 1 | 245 / 710 | 460 / 710 |
  | помилка підрахунку YOLO (метод C) на тих самих 146 фото скану 2 | 36.4 % | 31.5 % |
  | те саме на 296 фото | 51.7 % | 46.6 % |

Артефакти: `data/work/s{1,2}_frames/`, `s{1,2}_lidar.npz`, `s{1,2}_cfg/`; порівняльні рендери кватерніонів —
`out/quat_compare.jpg` у `root_materials.zip`.

## Висновки

- Обидва формати читаються повністю; для нових сканів XGRIDS досить цього запису.
- Байти обертання в експортах PortalCam непридатні — рендеримо з одиничними кватерніонами; кольори з кута огляду
  (`shcoef.bin`) працюють.
- У продукт нічого не пішло: рантайм `rootbot` скан не читає (ADR 0004). Дані, що з цього вийшли, лишилися:
  кадри сканера стали джерелами `scan_s1`/`scan_s2` датасетів (`data/datasets/legacy_v1/real`, далі `v6`).

## Переваги й недоліки

- Переваги: незалежність від XGRIDS Studio; повний доступ до сирих даних (час кожного кадру, лідар, калібровка),
  якого немає в експорті Studio.
- Недоліки: формат розібрано лише настільки, наскільки треба було (IMU, GNSS, `environment.bin`, `index.bin` не
  декодовано); оновлення прошивки сканера може змінити розкладку.

## Чому архівовано

Нових сканів XGRIDS немає й не плануються: джерелом даних стали телефонні відео (`ml/autolabel/`), фото BGG і
синтетика (`ml/synthetic/`). `ml/xgrids` і `ml/lcc` не імпортує жоден модуль: `ml/dataset/lcc_scene.py` має власну
копію декодера `.lcc`. Усі потрібні кадри й хмари вже лежать у `data/work/`.

## Відкриті питання

- Чому ранній спосіб дав 1240 фото скану 2, а розбір за топіками — 740.
- IMU (топік 1), магнітометр (2), GNSS (5, 6), `environment.bin` не розібрано.

## Пов'язане

- ADR [0004](../../docs/decisions/0004-ml-pipeline.md) — винесення ML у `ml/`.
- Записи: [2026-09-22-classic-3d-count](2026-09-22-classic-3d-count.md),
  [2026-09-22-scan-renders-dataset](2026-09-22-scan-renders-dataset.md),
  [2026-10-16-own-splats-sfm](2026-10-16-own-splats-sfm.md),
  [2026-11-08-scan-frame-labels](2026-11-08-scan-frame-labels.md).
- Пакет для студентів: `data/archive/root_students/` (`STUDENTS.md`, `root_materials.zip`, `root_raw_xbin.zip`).
