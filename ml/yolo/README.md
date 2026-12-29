# `ml/yolo/` — навчання детектора фігурок

| Файл | Що робить |
| --- | --- |
| `train_v2.py` | Навчання й оцінка на датасеті схеми v2 (склейка `ml/dataset/combine.py` або `legacy_v5`); підсумок у `runs/<запуск>/tests.json` |
| `augment.py` | Сильна аугментація «під іншу камеру» (`patch_strong`), її вмикає `train_v2.py` |
| `add_class.py` | Додає до навченої моделі один клас, не скидаючи старих; результат — `--init` для `train_v2.py` (донавчання з `--lr0`) |

Запуск з кореня: `source ml/env.sh`, потім
`python -m ml.yolo.train_v2 data/work/combos/<датасет>/<склейка>/data.yaml all <запуск> --imgsz 1280`.

Журнал експериментів (e1…e8, RT-DETR, RF-DETR, ансамблі, купки, схема v2, окремі моделі чи одна) — у записах
досліджень [`ml/research/`](../research/README.md).
