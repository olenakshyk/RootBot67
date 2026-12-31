# Архітектура

## Принципи

1. **Кожен модуль можна розробляти без інших.** `game` не знає про камеру й робота, `robot` не знає правил гри,
   `vision` не знає, що робить бот. Їх з'єднує лише `app`.
2. **Камера — джерело істини про дошку.** Перед кожним ходом бота стан фігурок будується з кадрів заново.
   Програма пам'ятає тільки те, чого не видно: рахунок, Keep, пріоритети.
3. **Людина взаємодіє з ботом лише через застосунок оператора** ([ADR 0006](decisions/0006-operator-app.md)).

## Модулі

```mermaid
flowchart TB
    subgraph opapp [Застосунок оператора]
        BTN[Хід бота / Карта наказу / Кубики / Карту дано / Кінець гри]
    end
    subgraph app [app]
        MAIN[main]
        SRV[OperatorServer]
        LOOP[Orchestrator]
        MP[MovePlanner]
        BM[BoardMap]
    end
    subgraph game [game]
        BOT[marquise_bot]
        STATE[GameState]
        BOARD[Board]
    end
    subgraph vision [vision]
        PD[Detector]
        BD[board_detector]
        CAMV[camera]
    end
    subgraph robot [robot]
        SC[scan]
        PP[Manipulator]
        ARM[arm]
        GR[gripper]
    end

    MAIN -- запускає --> LOOP
    BTN -- сигнали --> SRV --> LOOP
    LOOP --> MP
    LOOP -- оновлює --> BM
    MP -- читає --> BM
    LOOP --> BOT
    LOOP --> SC
    LOOP --> PD
    LOOP --> PP
    PD --> BD --> CAMV
    SC --> ARM
    PP --> ARM
    PP --> GR
    BOT --> STATE --> BOARD
```

Нижче — зовнішній опис кожного компонента; деталі реалізації — у docstring самого файлу.

### app — точка входу й оркестратор партії

- **`main`** — запускає програму (`python -m rootbot.app.main`): читає конфігурацію, створює всі компоненти
  і запускає `Orchestrator`. Якщо компонент не створився — зупиняється з повідомленням. Наприкінці
  гри рука йде в home, і лише тоді гріппер відкривається; після Ctrl+C чи помилки рука стає на місці, а гріппер
  не відкривається ([Безпечне завершення](hardware-and-safety.md#безпечне-завершення)). Гріппер, рука й камера
  від'єднуються завжди. Код: [`app/main.py`](../src/rootbot/app/main.py).
- **`Orchestrator`** — веде партію: Behaviour Tree на `py_trees` ([ADR 0007](decisions/0007-behaviour-tree.md)). Чекає
  сигналів із застосунку, перед першим ходом знаходить запас воїнів бота ([robot.md](robot.md#що-робот-має-вміти)) і проводить хід — огляд → стан дошки (`vision`) → Світанок → День крок за кроком (`game`) →
  перенесення фігурок (`robot`) → Вечір → home. Невдалий крок повторює, потім чекає людину. Сам нічого не рахує й не
  рухає. Вимоги: [requirements/orchestrator.md](requirements/orchestrator.md). Код: [`app/orchestrator.py`](../src/rootbot/app/orchestrator.py).
- **`MovePlanner`** — дії бота → конкретні переміщення: яких котів узяти й куди поставити (вільне місце в колі галявини за `BoardMap` чи в зоні запасу шукає сам), жетон рахунку.
  Код: [`app/move_planner.py`](../src/rootbot/app/move_planner.py).
- **`BoardMap`** — що де стоїть на дошці зараз: фігурки по галявинах і карта колізій з них ([ADR 0009](decisions/0009-collision-map.md)).
  Змінює лише `Orchestrator`: огляд → `update`, вдале переміщення руки → `move`. Після невдалого карта лишається як була;
  повторний огляд після нього заплановано (#111).
  `MovePlanner` її читає. Код: [`app/collisions/board_map.py`](../src/rootbot/app/collisions/board_map.py).
- **`OperatorServer`** — зв'язок із застосунком оператора: приймає сигнали й віддає поточний стан бота через HTTP API
  (FastAPI + uvicorn у фоновому потоці тієї самої програми, хост і порт у `config/default.yaml` → `operator_server`).
  Приймає лише сигнал, якого бот чекає зараз (`WaitingFor`), і «Кінець гри» будь-коли. Сигнали — через `queue.Queue`, стан — спільний об'єкт під `threading.Lock`
  ([ADR 0006](decisions/0006-operator-app.md)). Вимоги, методи й шляхи HTTP: [requirements/operator-server.md](requirements/operator-server.md).
  Код: [`app/operator_ui.py`](../src/rootbot/app/operator_ui.py), [`app/operator_api.py`](../src/rootbot/app/operator_api.py).
- **`jog_api`** — пульт руки для калібрування й налагодження (не частина гри): HTTP над `JogSession` (`robot/jog.py`)
  і сторінка з кнопками, запуск `scripts/jog_phone.py`. Код: [`app/jog_api.py`](../src/rootbot/app/jog_api.py).

### game — правила бота: стан дошки + карта наказу → дії

- **`Board`** — мапа: 12 галявин, їхні масті, сусіди й пріоритети бота. Завантажується з `config/maps/autumn.yaml`. Код: [`game/board.py`](../src/rootbot/game/board.py).
- **`GameState`** — стан партії: хто що має на кожній галявині. Відповідає на питання правил: хто панує, де вороги, кого бот обирає захисником. Код: [`game/state.py`](../src/rootbot/game/state.py).
- **`marquise_bot`** — бот Механічна Маркіза: Світанок, День (бій / рух / набір) і Вечір за правилами з [game-rules.md](game-rules.md). На вхід стан і карта наказу, на вихід дії; після кидка кубиків `resolve_battle` рахує втрати (`BattleResult`). Карта без вартості крафту (`recruits` повертає `None`) — День повторюється з наступною картою. Код: [`game/marquise_bot.py`](../src/rootbot/game/marquise_bot.py).
- **`actions`** — дії, які видає бот: `Battle` (бій на галявині), `Move` (перемістити воїнів), `Recruit` (набрати воїнів), `Score` (очки), а також `BattleResult` (втрати після бою). Код: [`game/actions.py`](../src/rootbot/game/actions.py).

### vision — кадри огляду → стан дошки

- **`Detector`** — головний клас зору: з кадрів огляду знаходить фігурки й приписує їх до галявин: каже лише, хто де стоїть. Котів у запасі на столі збоку від дошки шукає окремо (`find_supply`). Заплановано: маркери рахунку. Повертає `BoardObservation` і `RecheckRequest` — що варто переглянути, щоб уточнити його (цикл покращень). Код: [`vision/detector.py`](../src/rootbot/vision/detector.py).
- **`PieceDetectorModel`** — модель фігурок за інтерфейсом: кадри → рамки (`PieceBox`). Реалізацію (YOLO тощо) обирає конфіг; поки заглушка. Код: [`vision/piece_detector_model.py`](../src/rootbot/vision/piece_detector_model.py).
- **`BoardMask`** — частина дошки як растр у мм: що треба побачити в огляді (уся дошка, галявини, інше) і скільки її покривають кадри. Код: [`vision/board_mask.py`](../src/rootbot/vision/board_mask.py).
- **`board_detector`** — знаходить дошку на кадрі за її малюнком: `BoardHomography` — піксель ↔ мм дошки й яку частину дошки видно ([vision.md](vision.md)). Вимоги до зору: [requirements/detector.md](requirements/detector.md). Код: [`vision/board_detector.py`](../src/rootbot/vision/board_detector.py).
- **`board_reference`** — еталон дошки: знімок → вирівняне зображення в мм + характерні точки. Готується один раз скриптом `scripts/make_board_reference.py`. Код: [`vision/board_reference.py`](../src/rootbot/vision/board_reference.py).
- **`geometry`** — рамка фігурки на кадрі → точка її основи → точка на площині дошки в мм ([calibration.md](calibration.md)). `Detector` поки переводить рамки в мм через `BoardHomography`. Код: [`vision/geometry.py`](../src/rootbot/vision/geometry.py).
- **`camera`** — кадри для огляду: `PipeWireCamera` бере кольоровий потік RealSense через PipeWire (`camera.source: pipewire`, працює на USB 2), `FolderCamera` читає кадри з теки на диску (`camera.source: folder`). Код: [`vision/camera.py`](../src/rootbot/vision/camera.py).
- **`observation`** — `BoardObservation` — що `vision` повертає в `app`: кількості фігурок по галявинах (`pieces`), де стоїть кожна фігурка по фракціях — вид і точка, разом із Keep (`positions`), галявина Keep (`keep_clearing`), ПО з доріжки рахунку (`scores`, читання маркерів — заплановано), впевненість (`confidence`). Код: [`vision/observation.py`](../src/rootbot/vision/observation.py).

Детектор фігурок навчається окремо в [`ml/`](ml.md); до програми доходять лише ваги в `models/`.

### robot — рука: огляд і перенесення фігурок

- **`Manipulator`** — переносить одну фігурку рукою й гріппером: взяти в одній точці (закрити гріппер), поставити в іншій (відкрити) — галявина або запас на столі. На вхід `PieceMoveTask` і поза дошки з останнього огляду (`BoardObservation.board_pose`, її передає `Orchestrator`); камери не знає. Точки дошки -> основа робота: `transforms.board_point_to_pos_in_base`; висоти — `robot.heights_mm`: `safe` над дошкою, решта над поверхнею під фігуркою (поверхню під джерелом і ціллю дає `PieceMoveTask`, для запасу — `supply.surface_mm`), `grasp` і `release` — для кожного виду фігурки; задачу нижче підлоги `robot.floor_z_mm` відхиляє правило руки (`arm.check_floor`) ще до руху; гріппер закривається до `robot.grasp.close_position` виду фігурки, «нічого не взяли» — помилка. `can_reach` каже без руху, чи дістає рука до найдальшого кута прямокутника (зони запасу). `Manipulator` — інтерфейс: `ArmManipulator` рухає руку, `MockManipulator` (`robot.mock: true`) лише пише задачу в лог. Код: [`robot/manipulator.py`](../src/rootbot/robot/manipulator.py).
- **`Scanner`** — огляд: рука стає в оглядові пози (записані відносно дошки, у систему робота — через позу дошки з останнього огляду) й знімає кадри на зупинках, кожен — `ScanFrame` з позою фланця (спершу майже згори; на `RecheckRequest` детектора сам вирішує, як дознімати). Поки поз немає: один кадр з поточного місця на кожен огляд. Заплановано: кадр зблизька перед захватом. Код: [`robot/scan.py`](../src/rootbot/robot/scan.py).
- **`gripper`** — гріппер руки: позиція 0.0 (закрито) .. 1.0 (відкрито), тип за config `robot.gripper` (`mock` | `ufactory` | `somatic`). Решта коду знає лише `Protocol` `Gripper`. Код: [`robot/gripper.py`](../src/rootbot/robot/gripper.py), деталі: [robot.md](robot.md).
- **`arm`** — рука: `MockArm` (без робота, рухи пишуться в лог) і `XArm` (справжня, через xArm SDK; заплановано). Решта коду знає лише `Protocol` `Arm`, тож вони взаємозамінні. Код: [`robot/arm.py`](../src/rootbot/robot/arm.py).
- **`hand_eye`** — де камера на руці: поза камери для будь-якої пози руки ([calibration.md](calibration.md)). Код: [`robot/hand_eye.py`](../src/rootbot/robot/hand_eye.py).
- **`transforms`** — перетворення точок і поз між системами координат: камера, фланець, робот, дошка. Код: [`robot/transforms.py`](../src/rootbot/robot/transforms.py).

### common — спільні типи

- **`types`** — масті, фракції, номери галявин, кількість фігурок на галявині (`PieceCounts`), карта наказу (`OrderCard`), точка на дошці в мм (`BoardPoint`), прямокутник (`BoardRect`). Контракт між модулями: змінюємо лише через PR, який переглядають власники всіх модулів, що їх використовують. Код: [`common/types.py`](../src/rootbot/common/types.py).

## Цикл ходу бота

<details><summary>Діаграма ходу</summary>

```mermaid
sequenceDiagram
    actor Op as Застосунок оператора
    participant App as app.Orchestrator
    participant Rob as robot
    participant Vis as vision
    participant Game as game

    Op->>App: «Хід бота»
    App->>Rob: огляд дошки
    Rob-->>App: кадри + пози камери
    App->>Vis: кадри
    Vis-->>App: BoardObservation
    App->>Game: Світанок (стан)
    Game-->>App: очки
    Op->>App: карта наказу (order_card)
    loop День крок за кроком: бій → рух → набір
        App->>Game: наступний крок (актуальний стан)
        Game-->>App: дія
        opt Бій
            App->>Op: кубики (кидає бот, застосунок показує, Op лише натискає)
            App->>Game: resolve_battle
            Game-->>App: BattleResult
            App->>Rob: зняти втрати бота, home
            App->>Op: що зняти кожній фракції людей
            Op->>App: зняли, «Хід бота»
            App->>Vis: огляд галявин боїв
        end
        App->>Rob: PieceMoveTask × N
    end
    App->>Game: Вечір
    Rob->>Rob: home
```

</details>

## Де що ще

| Тема | Де |
| --- | --- |
| Системи координат, калібрування камери на руці | [calibration.md](calibration.md) |
| Конфігурація (`config/`) | [config/default.yaml](../config/default.yaml) — коментарі біля кожного параметра |
| ML: датасети й навчання детектора | [ml.md](ml.md), [ADR 0004](decisions/0004-ml-pipeline.md) |
| Вимоги до компонентів (FR / NFR) | [requirements/](requirements/) |
| Що зараз робить людина, а згодом робот | [autonomy.md](autonomy.md) |
| Рішення й чому так | [decisions/](decisions/) |
