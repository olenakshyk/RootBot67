# Вимоги: OperatorServer

Бекенд для застосунку оператора ([ADR 0006](../decisions/0006-operator-app.md),
[architecture.md → app](../architecture.md#app--точка-входу-й-оркестратор-партії)).
Код: [`app/operator_ui.py`](../../src/rootbot/app/operator_ui.py) (сигнали й стан),
[`app/operator_api.py`](../../src/rootbot/app/operator_api.py) (HTTP API),
[`app/static/`](../../src/rootbot/app/static/) (сам застосунок: Preact + htm без збірки). Хто ці сигнали обробляє: [orchestrator.md](orchestrator.md).

Застосунок — майже пульт керування ботом. Що автономніший робот, то менше сигналів потрібно; поки сервер мусить бути.
Що з цього має перейти до робота: [autonomy.md](../autonomy.md).

## Методи

Для застосунку (їх викликають обробники HTTP, див. [HTTP API](#http-api)):

| Метод | Сигнал | Навіщо | Автономно |
| --- | --- | --- | --- |
| `your_turn()` | `YourTurn` | почати хід бота; під час ходу — «я допоміг, продовжуй» | [AUT-4](../autonomy.md#aut-4), [AUT-7](../autonomy.md#aut-7) |
| `end_game()` | `EndGame` | кінець партії | [AUT-6](../autonomy.md#aut-6) |
| `new_game()` | `NewGame` | «Play again» після кінця гри: нова партія без перезапуску програми | — |
| `supply_ready()` | `SupplyReady` | підготовка до гри: воїнів запасу розміщено, рука може подивитися | — |
| `bonus_score(reason)` | `BonusScore` | ПО бота між ходами (`BonusReason`): `card_given` — гравець мав би дати боту карту (Poor Manual Dexterity); `brutal_tactics` — гравець напав на бота й скинув Brutal Tactics; `stand_and_deliver` — гравець зіграв проти бота Stand and Deliver! | [AUT-5](../autonomy.md#aut-5) (`card_given`) |
| `order_card(card)` | `OrderCardRevealed` | відкрита карта наказу: масть + вартість крафту | [AUT-1](../autonomy.md#aut-1) |
| `dice_rolled(rolls, vagabond_swords, armorers=, sappers=)` | `DiceRolled` | кидок кубиків бою (кидок бота, підтверджений застосунком, або введений людиною) і карти захисника (Armorers, Sappers) | [AUT-2](../autonomy.md#aut-2), [AUT-3](../autonomy.md#aut-3) |
| `current_state()` | — | поточний стан бота (`BotStatus`, нижче) | — |

Для `Orchestrator`: `next_signal()` — наступний сигнал без очікування, `set_status(step=..., waiting_for=..., ...)` —
замінити передані поля стану, `reset_status()` — стан з нуля (нова партія).

## HTTP API

FastAPI + uvicorn у фоновому потоці програми (`main` запускає його після створення `OperatorServer` і зупиняє
при завершенні). Застосунок: `http://<ноутбук>:8000/`; опис API для перевірки руками: `http://<ноутбук>:8000/docs`
(Swagger UI від FastAPI). Шляхи API мають перевагу над файлами застосунку.

Схема API зафіксована в [`docs/api/openapi.json`](../api/openapi.json): тест порівнює знімок із поточною схемою,
тож будь-яка зміна API видна в diff. Змінив API — онови знімок: `python scripts/export_openapi.py`.

| Шлях | Метод | Тіло (JSON) | Відповідь |
| --- | --- | --- | --- |
| `POST /signals/your-turn` | `your_turn()` | — | `202` |
| `POST /signals/end-game` | `end_game()` | — | `202` |
| `POST /signals/new-game` | `new_game()` | — | `202` |
| `POST /signals/supply-ready` | `supply_ready()` | — | `202` |
| `POST /signals/bonus-score` | `bonus_score(reason)` | `{"reason": "brutal_tactics"}` | `202` |
| `POST /signals/order-card` | `order_card(card)` | `{"suit": "fox", "craft_cost": ["mouse", "mouse"]}` | `202` |
| `POST /signals/dice` | `dice_rolled(rolls, vagabond_swords, armorers=, sappers=)` | `{"rolls": [3, 0], "vagabond_swords": null, "armorers": false, "sappers": false}` | `202` |
| `GET /state` | `current_state()` | — | `200`, стан (нижче) |
| `GET /meta` | — | — | `200`, довідники для застосунку (нижче) |
| `GET /` | — | — | застосунок оператора (`app/static/`) |

- `suit`: `fox` / `rabbit` / `mouse` / `bird`; `craft_cost`: значення з `fox` / `rabbit` / `mouse` / `any`
  («?»), порожній чи відсутній — немає вартості крафту. Вартість має бути з колоди (FR-S8): 1–3 символи однієї
  масті, по одному `fox` / `rabbit` / `mouse`, 4 × `any` або нічого; інакше `422` з поясненням.
- `reason`: `card_given` / `brutal_tactics` / `stand_and_deliver`; скільки ПО за кожну, рахує бот (`game.bonus_points`).
- `rolls`: два кубики `0..game.die_max` (`0..3`); `vagabond_swords` (≥ 0) лише якщо захищається Бродяга;
  `armorers`, `sappers` (`true` / `false`, без них `false`): захисник скинув цю карту.
  Якщо кидав бот (`battle.rolls` у стані), `rolls` мають бути саме ці: застосунок лише показує кидок і підтверджує
  його, перекинути не можна (FR-S7).
- Хибне тіло → `422`, сигнал у чергу не потрапляє.
- Бот зараз чекає іншого сигналу (FR-S5, FR-S6) → `409`, у `detail` — що відхилено й чого бот чекає.
- `202`: сигнал прийнято в чергу; що з ним зробив бот, видно з `GET /state`.

Відповідь `GET /state`:

```json
{
  "step": "battle in clearing 3 vs vagabond: roll the dice",
  "waiting_for": "dice",
  "scores": {"marquise_bot": 7, "eyrie": 3},
  "message": "",
  "error": null,
  "phase": "daylight",
  "day_again": false,
  "stuck_on": null,
  "game_over": false,
  "battle": {"clearing": 3, "defender": "vagabond", "rolls": [2, 0]},
  "winner": null,
  "notice": null,
  "cards_left": null,
  "supply_count": 14,
  "total_warriors": 25
}
```

Застосунок вибирає екран лише за полями; `step` — підпис для людини, застосунок його не розбирає (зміна тексту
кроку в Python сторінку не ламає).

- `waiting_for` — `supply` (підготовка до гри) / `your_turn` / `order_card` / `dice` / `new_game` (після кінця гри) або `null`: бот зайнятий.
- Ключі `scores` — значення `Faction` (`marquise_bot`, `eyrie`, `alliance`, `vagabond`).
- `phase` — фаза ходу бота: `birdsong` / `daylight` / `evening`; `null` — не його хід.
- `day_again` — поки бот чекає карту наказу: День почався заново, бо попередня карта була без вартості крафту.
  `cards_left` — скільки карт Розкладу в цьому ході ще не відкрито (на початку Дня `game.evening.schedule_size`).
  Коли карт не лишилося, бот іде до Вечора, не питаючи.
- `stuck_on` — крок (вузол дерева, напр. `Recruits`), який людина має доробити руками після збою (AUT-7);
  `error` без `stuck_on` — хід перервано зовсім.
- `game_over` і `winner` — кінець гри й фракція, що набрала `game.win_points` (бот виграє одразу, щойно набрав; люди —
  коли бот побачить це на початку свого ходу). `winner: null`, якщо гру завершив оператор.
- `battle` — бій, для якого бот чекає кубики: з ким бій (мечі Бродяги застосунок питає лише тоді, коли захищається
  він) і `rolls` — кидок бота (`game.dice: software`) або `null`, якщо кубики кидають люди (`manual`).
- `supply_count` — скільки воїнів бота в запасі (`null` — ще не дивилися), `total_warriors` — скільки їх у бота всього
  (`game.recruit.total_warriors`). Застосунок показує «Supply: 14 / 25».
- `notice` — повідомлення бота людям, поки він чекає `seconds` секунд (`orchestrator.notice_s`). Зараз одне:
  після Світанку `{"kind": "birdsong", "points": 4, "clearings": [1, 5], "seconds": 4}` — скільки ПО бот собі
  нарахував і за які галявини; потім бот сам переходить до Дня.

Відповідь `GET /meta` (застосунок бере звідси масті й символи, а в JS лишає лише назви, кольори й значки):

```json
{
  "suits": ["fox", "rabbit", "mouse", "bird"],
  "craft_symbols": ["fox", "rabbit", "mouse", "any"],
  "max_craft_cost": 4,
  "factions": ["marquise_bot", "eyrie", "alliance", "vagabond", "riverfolk", "lizards"],
  "bonus_reasons": ["card_given", "brutal_tactics", "stand_and_deliver"],
  "die_max": 3
}
```

Конфігурація: `config/default.yaml` → `operator_server`: `host` (типово `0.0.0.0`, щоб застосунок на телефоні в
тій самій Wi-Fi мережі бачив сервер), `port` (`8000`; `0` — будь-який вільний, для тестів), `cors_origins`
(інші вебсторінки, яким браузер дозволить звертатися до API; типово `[]`, бо застосунок віддає той самий сервер),
`start_timeout_s`. Порт зайнятий → `TemporaryError`,
`main` повторює спробу (`startup.retries`).

Залежності: `fastapi`, `uvicorn` (основні), `httpx` (dev, для `TestClient` у тестах).

## Функціональні вимоги (FR)

| ID | Вимога |
| --- | --- |
| FR-S1 | Приймає сигнали з таблиці вище (за правилом FR-S5) й передає їх `Orchestrator` у порядку надходження. |
| FR-S2 | На запит віддає поточний стан (`BotStatus`): `step`, `waiting_for` (`WaitingFor`: `supply` / `your_turn` / `order_card` / `dice` / `new_game`, або порожнє — бот зайнятий), `scores`, `message`, `error`, `phase`, `day_again`, `stuck_on`, `game_over`, `battle`, `winner`, `notice`, `cards_left`, `supply_count`, `total_warriors`. |
| FR-S3 | `waiting_for` підказує застосунку, яку кнопку чи форму показати зараз. |
| FR-S4 | Можлива фізична червона кнопка (ESP32), що надсилає ті самі сигнали ([ADR 0006](../decisions/0006-operator-app.md)). |
| FR-S5 | Приймає лише сигнал, якого бот чекає зараз: `EndGame` — завжди; `WaitingFor.SUPPLY` → `SupplyReady`; `YOUR_TURN` → `YourTurn`, `BonusScore` (лише в хід людей); `ORDER_CARD` → `OrderCardRevealed`; `DICE` → `DiceRolled`; `NEW_GAME` → `NewGame`. Будь-який інший сигнал (зокрема коли `waiting_for` порожнє, бот зайнятий) відхиляє з `SignalRejected` — застосунок отримує помилку. |
| FR-S6 | Прийнявши `SupplyReady`, `YourTurn`, `OrderCardRevealed`, `DiceRolled` чи `NewGame`, одразу ставить `waiting_for = None`: повторне натискання (подвійний тап) відхиляється. Перевірка, постановка в чергу й скидання — одна атомарна дія під замком. |
| FR-S7 | `dice_rolled` перевіряє кидок до черги: рівно два цілі значення `0..die_max` (`game.die_max` у конфігу; список із JSON стає кортежем), `vagabond_swords` — порожнє або ціле `>= 0`; якщо в стані є кидок бота (`battle.rolls`), кидок має з ним збігатися. Некоректний кидок відхиляє з `InvalidSignal` (підклас `SignalRejected`, HTTP → `422`). |
| FR-S8 | Карта наказу коректна ще до черги: `OrderCard` сам перевіряє, що масть не `ANY` (це лише «?» у вартості крафту), а у вартості крафту немає `BIRD` і така вартість є в колоді (`craft_cost_in_deck`) (`ValueError`, HTTP → `422`). |
| FR-S9 | `GET /meta` віддає довідники (масті, символи вартості крафту, найбільшу вартість, фракції, `die_max`), щоб застосунок не повторював їх. |

## Нефункціональні вимоги (NFR)

| ID | Вимога |
| --- | --- |
| NFR-S1 | FastAPI + uvicorn у фоновому потоці тієї самої програми, що й `Orchestrator`. |
| NFR-S2 | Сигнали — через `queue.Queue`; стан — спільний об'єкт під `threading.Lock`. |
| NFR-S3 | Сервер не викликає `game`, `vision`, `robot`: лише передає сигнали й віддає стан. |
| NFR-S4 | Аварійна зупинка (E-stop) — апаратна, не через сервер. |

## Застосунок (`app/static/`)

Одна сторінка, екран вибирається за полями стану (`GET /state` раз на секунду, лише поки вкладку видно; після
повернення на вкладку — одразу):

| Стан | Екран | Що робить людина |
| --- | --- | --- |
| `step: "starting"` (стан за замовчуванням) | бот готується | нічого |
| `waiting_for: "supply"` | підготовка: розмістити воїнів запасу (де саме — у `message`); з `error` — бот їх не знайшов або не дістає | ставить воїнів, «Warriors placed» (після помилки «Look again») → `supply-ready` |
| `waiting_for: "your_turn"`, без `phase` і `error` | хід людей | «Start bot turn» → `your-turn` |
| `waiting_for: "your_turn"`, `phase` без `error` | після боїв: зняти свої втрати (що кому — у `message`) | «Pieces removed, continue» → `your-turn` |
| `waiting_for: "your_turn"`, `stuck_on` | потрібна допомога (AUT-7) | доробляє крок руками, «Continue the turn» → `your-turn` |
| `waiting_for: "your_turn"`, `error` без `stuck_on` | хід перервано | «Start bot turn» → `your-turn` |
| `notice` (`kind: "birdsong"`) | повідомлення бота: «оглянув дошку, нарахував N ПО» і смужка до наступного кроку | читає |
| `waiting_for: "order_card"` | карта наказу | масть і вартість крафту → `order-card`; неіснуючу вартість бот відхиляє, помилка під кнопкою |
| `waiting_for: "dice"`, `battle.rolls` | бій, кинув бот | «Roll the dice»: кубики котяться до кидка бота; коли впали, позначити Armorers / Sappers, якщо захисник їх скинув, і «Send to the bot» → `dice`; для Бродяги спершу його мечі |
| `waiting_for: "dice"`, `battle.rolls: null` | бій, кидають люди | вибирає, що випало на кожному кубику, і карти захисника → `dice` |
| `waiting_for: null` | бот ходить | тримає руки подалі від дошки |
| `game_over` (`waiting_for: "new_game"`) | кінець гри: переможець, фінальний рахунок | розставляє дошку заново, «Play again» → `new-game` |

На всіх екранах, крім кінця гри: рахунок, `message` («For the players») і «Other signals»: кнопки ПО між ходами за
`meta.bonus_reasons` («Card given to bot», «Brutal Tactics», «Stand and Deliver!» → `bonus-score`; скільки ПО, сторінка
не пише — це рахує бот) і «End game» (`end-game`, з підтвердженням). Після сигналу кнопка неактивна, поки стан бота не
зміниться (до 8 с), щоб не надіслати двічі. Без зв'язку сторінка показує останній стан і не дає надсилати.
Інтерфейс англійською; шрифти лежать у `app/static/vendor/fonts/`.
Екран гри вміщається у висоту без прокрутки (перевірено на 375 × 812 і 1024 × 768): розміри підлаштовуються під
висоту (`dvh`), на телефоні прев'ю карти наказу сховане; де прокрутка ще лишилась, смуги не видно.
Небо на тлі показує пору доби в грі (`app/static/sky.js`): Світанок — ранок, День (зокрема карта наказу й бій) —
день, Вечір — вечір, хід людей, підготовка й кінець гри — ніч. Кольори плавно перетікають, сонце й місяць ідуть
однією дугою (CSS `@property` і `sin()`/`cos()`; у старих браузерах просто без анімації).

Без руки й камери: `python scripts/serve_operator_app.py [--fail] [--vagabond] [--manual-dice] [--score N]`,
несправжній бот проходить усі екрани (`--fail`: запас спершу не знайдено, потім до нього не дістати, і збій під час набору, `--vagabond`: захищається Бродяга,
`--manual-dice`: кубики вводять люди, `--score 27`: швидко до перемоги).
