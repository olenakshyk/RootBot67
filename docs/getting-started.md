# Початок роботи

## Швидкий старт

Потрібен **Python 3.10+**.

```bash
git clone https://github.com/olenakshyk/RootBot67.git RootBot
cd RootBot

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# Код і тести, як у CI (vision — OpenCV, потрібен тестам):
pip install -e ".[dev,vision]"

# Усе разом (камера + робот):
pip install -e ".[dev,vision,robot]"

# + камера RealSense (pyrealsense2 є лише для Python <= 3.14):
pip install -e ".[dev,vision,robot,camera]"

# Модель фігурок YOLO (vision.piece_model.type: yolo, тягне torch):
pip install -e ".[ml-model]"

pytest
```

Запуск **без робота і без камери**: рука — `MockArm` (рухи лише пишуться в лог), кадри читаються з теки.
У `config/local.yaml`:

```yaml
robot:
  mock: true
camera:
  source: folder
  folder: data/samples   # свої кадри дошки (.jpg / .png)
```

Ще потрібні дві речі, яких у git немає:

- кадри дошки в `data/samples` (тека з `camera.folder`);
- еталон дошки `data/reference/board_autumn.png` разом з `board_autumn.yaml` поруч (`board.reference_image`).
  Його робить один раз скрипт `scripts/make_board_reference.py`
  ([vision.md → V1](vision.md#v1-дошка-й-планшет-бота)):

```bash
python scripts/make_board_reference.py --image <фото дошки згори> --name board_autumn
python -m rootbot.app.main
```

Перевірити камеру й дошку на кадрі: `python scripts/check_camera.py` (`--live` — вікно наживо).

### Камера RealSense: немає кадрів (`no frame in 5000 ms`)

Перевірено 03.12 на ноутбуці з Ubuntu. Причина - **USB 2**: кольоровому потоку RealSense бракує швидкості.

1. **Яка швидкість USB.** `lsusb -t` або `journalctl -k | grep -i realsense`: `high-speed` - це USB 2 (погано),
   `SuperSpeed` - USB 3 (добре). Кабель-зарядка чи довгий подовжувач дають USB 2 навіть у синьому порту.
2. **Найкраще рішення - кабель USB 3** у порт USB 3. Тоді `camera.source: realsense`, 30 кадрів/с, експозиція
   й баланс білого з конфігу.
3. **Якщо лишається USB 2** - у `config/local.yaml` (приклад у `config/local.example.yaml`):
   ```yaml
   camera:
     source: pipewire
     resolution: [1280, 720]
     pipewire:
       fps: 6
   ```
   - На USB 2 бібліотека RealSense кольорових кадрів не отримує зовсім; при 15-30 кадр/с приходить лише
     верх кадру (решта зелена). 1280x720 і 6 кадр/с дають повні кадри; для знімків з нерухомої руки цього
     досить.
   - 1280x720 з `pipewire.fps: 8` (значення за замовчуванням) не запуститься: на USB 2 така роздільність
     буває лише з 6 або 15 кадр/с.
4. **Камера спить, доки її не «розбудить» застосунок «Камера»** (GNOME Snapshot): відкрити його на ~5 с,
   закрити й одразу запускати наш скрипт. Далі потік тримає сам скрипт. Вимкнення енергозбереження USB
   (`/sys/bus/usb/devices/<порт>/power/control` = `on`) цього не виправило.
5. **Застосунок «Камера» показує картинку, а наш код ні?** RealSense має кілька потоків (два інфрачервоні й
   кольоровий), застосунок може взяти будь-який. Наш код бере кольоровий (`YUY2`, див. `wpctl status`).

> ⚠️ Перед роботою зі **справжньою** рукою прочитайте [hardware-and-safety.md](hardware-and-safety.md).

## Структура репозиторію

```text
.
├── src/rootbot/          # Код робота (один пакет, модулі нижче)
│   ├── common/             # Спільні типи: масті, фракції, координати
│   ├── game/               # Модель гри й правила бота. Без заліза, повністю тестується
│   ├── vision/             # Камера, детекція дошки (без маркерів), фігурок, карт
│   ├── robot/              # Обгортка над xArm SDK, перетворення координат, перенесення фігурок, MockArm
│   └── app/                # Оркестратор ходу, інтерфейс оператора, точка входу
├── config/                 # YAML-конфіги: IP робота, камера, калібрування, модель мапи
├── scripts/                # Утиліти: калібрування, збір датасету, ручне керування рукою
├── tests/                  # pytest-тести (структура повторює src/rootbot), сценарії бота в tests/game/scenarios/
├── hardware/               # CAD пальців захвату, кріплення камери, схема розміщення
├── docs/                   # Документація проєкту
├── data/                   # Кадри, еталони дошки, датасети (не в git)
└── models/                 # Натреновані ваги моделей (не в git)
```

Чому один репозиторій, а не git-сабмодулі: [decisions/0001-monorepo.md](decisions/0001-monorepo.md).

## Конфігурація

Усі параметри — у `config/default.yaml` (коментар біля кожного). Свої значення пиши в `config/local.yaml`: лише те,
що змінюєш, решта береться з `default.yaml`. Почати можна з прикладу:
`cp config/local.example.yaml config/local.yaml`.

Інший файл замість `default.yaml`: `python -m rootbot.app.main --config <файл>`. Тоді `local.yaml` не накладається.

