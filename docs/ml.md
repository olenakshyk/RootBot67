# ML-пайплайн: датасет і детектор фігурок

Тут описано, як ми отримуємо дані й ваги для детектора фігурок (`vision`, V2–V4). Код лежить у `ml/`,
дані в `data/`.

> **`ml/` — це не частина робота.** Пакет `rootbot` ніколи не імпортує `ml`. Рантайм отримує від пайплайну
> тільки файли: ваги в `models/` і, за потреби, еталонні зображення в `data/reference/`.
> Чому так: [ADR 0004](decisions/0004-ml-pipeline.md).

## Як ми сюди прийшли

Перші підходи спиралися на 3D-скан справжньої партії (сканер XGRIDS PortalCam, Gaussian splats): рендери сцени як
симулятор з точними мітками, підрахунок воїнів без нейромережі, власні splats і SfM, мітки для реальних кадрів
сканера, склеювання детекцій з кількох ракурсів, другий етап для купок. Головний висновок з них: колір фракції
визначити легко, уся складність — підрахунок фігурок у купках, тому камера робота дивиться майже зверху
([ADR 0002](decisions/0002-fixed-overhead-camera.md)). Ці підходи заархівовано, їхній код видалено. Ідею, метод,
числа й причину архівації кожного описано в [`ml/research/`](../ml/research/README.md).

## Пайплайн

```mermaid
flowchart LR
    SRC["оригінали<br/>data/sources"] -->|"онлайн-модель,<br/>сторінка розмітки"| LAB["мітки<br/>data/labels/{human,auto}"]
    LAB -->|"ml/dataset<br/>splits.json, build_v6"| DS["датасети<br/>data/datasets"]
    DS -->|ml/dataset/combine| CB["склейка джерел<br/>data/work/combos"]
    CB -->|ml/yolo/train_v2| W["ваги<br/>runs/ → models/"]
```

Джерела кадрів: відео з телефона (розмічене через одну карту фігурок на кліп), фото з BoardGameGeek, кадри сканера, синтетика з ассетів
Tabletop Simulator (`ml/synthetic/`), партії з YouTube (`ml/youtube/`), датасет Roboflow. Формат міток, поділ і
збирання датасетів: [`ml/dataset/README.md`](../ml/dataset/README.md).

## Структура `ml/`

| Тека | Що там | Головні файли |
| --- | --- | --- |
| `ml/dataset/` | Мітки, поділ train / val / test, збирання й склеювання датасетів, онлайн-модель розмітки ([README](../ml/dataset/README.md)) | `make_splits.py`, `build_v6.py`, `combine.py` |
| `ml/yolo/` | Тренування й оцінка детектора, журнал експериментів ([README](../ml/yolo/README.md)) | `train_v2.py`, `augment.py` |
| `ml/synthetic/` | Синтетичні кадри з ассетів Tabletop Simulator ([README](../ml/synthetic/README.md)) | `render_blender.py` |
| `ml/youtube/` | Кадри справжніх партій з YouTube ([README](../ml/youtube/README.md)) | `search.py`, `download.py`, `mine.py` |
| `ml/research/` | Записи досліджень: ідея, метод, результати, чому архівовано ([README](../ml/research/README.md)) | `template.md` |
| `ml/paths.py` | Усі шляхи до даних, від кореня репозиторію | — |
| `ml/env.sh` | GPU-середовище (CUDA, torch) з `.gpu-env/` | — |

Класи: схема v2 з 17 класів для розмітки і цільова підмножина для детекції — [`ml/README.md`](../ml/README.md#класи),
джерело `ml/classes.py`. Новіші моделі (`v2_final_all_*`, `v5_all_*`) навчено на 12 цільових класах, порівняння — у
[записі 2026-11-08](../ml/research/2026-11-08-separate-vs-single-model.md); старіші (`e1`…`e8`, RT-DETR, RF-DETR) — на попередній
схемі з 10 класів (`OLD_CLASSES` у `ml/classes.py`).

> Це **дослідницький код**: короткі скрипти з аргументами в `sys.argv`, без тестів, лінтер на `ml/` вимкнено.
> Коли якийсь крок стає частиною робочого процесу команди, переписуємо його охайно (див. «Що далі»).

## Дані: `data/`, `runs/`, `models/`

Нічого з цього не лежить у git. Розклад тек описано в `ml/paths.py`. Нові теки описує README модуля, що їх пише
(наприклад, `data/work/synthetic_simulation/` — [`ml/synthetic/README.md`](../ml/synthetic/README.md)). Покажчик тек `ml/`: [`ml/README.md`](../ml/README.md).

```text
data/
├── sources/                 # ОРИГІНАЛИ, не змінюються
│   ├── scan/                #   скани XGRIDS: root/root-{1,2}/lcc-result (.lcc), bags/ (.xbin; s1, s2 — посилання)
│   ├── video_2026-11-05/    #   телефонні відео 268094 (розстановка A), 268095 (B), 268096 (без фігурок)
│   ├── bgg_root/            #   фото з BoardGameGeek + відбір (сторінки відбору й розмітки, serve.py)
│   └── tabletop_simulator_root/  # 3D-ассети модів Tabletop Simulator (лише внутрішньо; source.md) — ml/synthetic/
├── labels/                  # МІТКИ: JSON на кадр, рамки [x1, y1, x2, y2, клас (id ml/classes.py), впевненість, …] у пікселях
│   ├── human/               #   зробила або перевірила людина (done = true); завжди перемагає auto
│   │   ├── <джерело>/frames/  рамки на кадрах; scan_s*/ — ще карта фігурок 3D, video_*/ — карта в мм
│   │   └── bgg_root/        #   рамки на фото BGG
│   ├── auto/                #   лише машина (онлайн-модель розмітки); з human не змішуємо
│   └── external/            #   чужа розмітка (roboflow_shadowjak: людина з Roboflow + наша модель для відсутніх класів)
├── splits.json              # train / val / test по джерелах (версія 5 — ml/dataset/make_splits.py)
├── datasets/                # ЗБИРАЄТЬСЯ скриптами, руками не правимо. Правила — ml/dataset/STANDARD.md
│   ├── v9_keep_2026-12-29/  #   v6 + жетон Keep, 13 класів (ml/dataset/build_v9_keep.py)
│   ├── v6_2026-11-09/       #   поточний мультидатасет: meta/, classes.yaml, manifest.json, <джерело>/{images,labels,yolo}
│   │                        #   старі, до стандарту (YOLO), за часом:
│   ├── legacy_v1/           #   стара схема, 10 класів (synth_v1, real, video_*); звідси беруться кадри скану й відео
│   ├── legacy_v2/           #   нічна збірка, раунд 4 (була v2_r4); {warriors,other,all}/, build.py
│   ├── legacy_v3/           #   нічна фінальна (була v2_final); {warriors,other,all}/
│   ├── legacy_v4/           #   legacy_v3 без рендерів скану 1 (була v2_final_nosynth)
│   └── legacy_v5/           #   поділ splits v5, одна папка на 12 класів + фільтр класів (була v5_main)
├── work/                    # проміжне: кадри, SfM, хмари, autolabel/, review/, preview/, звіти c9/, synthetic_simulation/ (ml/synthetic/)
└── archive/                 # не використовується: пакет для студентів, ранній тест, перша розмітка відео
runs/                        # запуски ultralytics: криві, ваги
models/                      # ваги для рантайму й стартові ваги
```

Старі імена (`scan`, `raw`, `labeled`, `autolabel`, `review`, `preview`) лишились посиланнями на нові місця, тож
старі скрипти працюють. Формат міток, `splits.json` і збирання датасетів: [`ml/dataset/README.md`](../ml/dataset/README.md).

Якщо дані лежать деінде, задайте `ROOTBOT67_DATA=/шлях/до/data`.

## Яку модель запускати

На роботі запускаємо **`v9_keep_legacy_boxes_s0`**: YOLO11s, 13 класів (12 цільових і жетон Keep), 1280 px. На 41 тестовому
кадрі 12 цільових класів мають mAP50 0.940, mAP50-95 0.580 ([запис 2026-12-29](../ml/research/2026-12-29-keep-token.md)).

1. Завантажити `v9_keep_legacy_boxes_s0.pt` з [релізу `weights-v9_keep_legacy_boxes_s0`](https://github.com/olenakshyk/RootBot67/releases/tag/weights-v9_keep_legacy_boxes_s0)
   (19 МБ) у `models/`:

   ```bash
   curl -fL -o models/v9_keep_legacy_boxes_s0.pt https://github.com/olenakshyk/RootBot67/releases/download/weights-v9_keep_legacy_boxes_s0/v9_keep_legacy_boxes_s0.pt
   ```

2. Увімкнути її в `config/local.yaml`:

   ```yaml
   vision:
     piece_model:
       type: yolo
       weights: models/v9_keep_legacy_boxes_s0.pt
   ```

**Обмеження:** Keep модель знаходить не завжди: на фото столів, яких немає в навчанні, — 12 з 18 при `vision.min_confidence` 0.4,
найгірше — жетони, менші за 20 px. Якщо Keep не знайдено, після огляду бот вважає його знищеним
(FR-V29 у [requirements/detector.md](requirements/detector.md)). На кадрах з камери робота модель ще не перевірено.

Попередня модель `v5_all_s0` (12 класів, без Keep) — у [релізі `weights-v5_all_s0`](https://github.com/olenakshyk/RootBot67/releases/tag/weights-v5_all_s0).

## Як запускати

Скрипти запускаються **з кореня репозиторію** як модулі:

```bash
source ml/env.sh                                   # CUDA + torch з .gpu-env/
python -m ml.dataset.combine <датасет> --name <склейка> --sources bgg video_A ...
python -m ml.yolo.train_v2 data/work/combos/<датасет>/<склейка>/data.yaml all <запуск> --imgsz 1280
```

Аргументи й приклади запуску — у docstring на початку кожного скрипта.

### Середовище

- **Тренування** потребує NVIDIA GPU, CUDA 12.1, `torch==2.5.1`. Готове середовище лежить у `.gpu-env/` (не в git)
  і вмикається через `source ml/env.sh` (`TORCH_CUDA_ARCH_LIST=8.6` — RTX 3090; змініть під свою карту).
- **Без `.gpu-env/`**: `pip install -e ".[train]"` (див. `pyproject.toml`). torch ставте окремо з індексу
  `https://download.pytorch.org/whl/cu121`, бо пакет з PyPI може бути зібраний під іншу версію CUDA.
- `ml/yolo` потребує ще `matplotlib` (його тягне ultralytics), а в `.gpu-env/` його немає. Запускайте в середовищі,
  де він є, або доставте: `pip install matplotlib`.

## Що далі

1. **Спільні дані через DVC**: `data/labeled`, `data/scan`, `models/` під DVC з віддаленим сховищем (диск,
   Google Drive), щоб команда могла робити `dvc pull` замість копіювання вручну.
2. За висновками досліджень ([`ml/research/`](../ml/research/README.md)): камера майже зверху, крупні плани
   галявин, більше різних розстановок у навчальних даних.
