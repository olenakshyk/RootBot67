# 0007. Orchestrator — дерево поведінки (Behaviour Tree) на py_trees

## Контекст

Хід бота — це послідовність кроків (огляд → Світанок → День → Вечір), і на кількох кроках бот чекає людину:
карту наказу, кубики, допомогу після збою. Крок може не вдатися (кота не взято), тоді його треба повторити, а якщо
не допомогло — чекати людину й продовжити **з того самого місця**. Ще є сигнали, що приходять будь-коли
(«Карту дано», «Кінець гри»). Вимоги: [requirements/orchestrator.md](../requirements/orchestrator.md).

## Рішення

`Orchestrator` — **Behaviour Tree** на бібліотеці [`py_trees`](https://py-trees.readthedocs.io/) (2.x).
`build_tree()` збирає дерево, `run()` тикає його кожні `orchestrator.tick_period_s`, поки не кінець гри.
Код: [`app/orchestrator.py`](../../src/rootbot/app/orchestrator.py).

## Чому

| Варіант | Мінуси |
| --- | --- |
| Звичайний цикл `while` з `if` | повтори, очікування людини й «продовжити з того самого кроку» розмазуються по коду прапорцями |
| Скінченний автомат (FSM) | для кожної пари станів — свій перехід; додати «повтор» чи «чекати людину» = дописати переходи з **кожного** стану |
| **Behaviour Tree** | повтор, очікування й пріоритети — окремі вузли, які обгортають будь-який крок; дерево видно цілком |

BT — це той самий автомат станів, тільки переходи не пишуться вручну: їх задає будова дерева. Поширене в
робототехніці (ROS 2 Nav2) та іграх.

## Наше дерево

### 1. Партія

Корінь тикається щотику: спершу читає сигнали, потім обирає, що робити, за пріоритетом зліва направо.

```mermaid
flowchart TD
    root["<b>→</b><br/><small>root</small>"]:::control
    signals["ReadSignals"]:::action
    whatNow["<b>?</b><br/><small>what now</small>"]:::control
    preparation["<b>→</b><br/><small>preparation</small>"]:::control
    noZone(["NoSupplyZone?"]):::condition
    findSupply["FindSupply"]:::action
    botTurn["<b>→</b><br/><small>bot turn</small>"]:::control
    turnRequested(["TurnRequested?"]):::condition
    turn["<b>?</b><br/><small>turn</small>"]:::control
    steps["▸ Хід бота<br/><small>steps</small>"]:::subtree
    abort["AbortTurn"]:::action
    bonusScore["<b>→</b><br/><small>bonus score</small>"]:::control
    pending(["BonusScorePending?"]):::condition
    retryScore{"↻ N"}:::decorator
    score["ScoreBetweenTurns"]:::action
    idle["Idle"]:::action

    root --- signals
    root --- whatNow
    whatNow --- preparation
    whatNow --- botTurn
    whatNow --- bonusScore
    whatNow --- idle
    preparation --- noZone
    preparation --- findSupply
    botTurn --- turnRequested
    botTurn --- turn
    turn --- steps
    turn --- abort
    bonusScore --- pending
    bonusScore --- retryScore
    retryScore --- score

    classDef control fill:#e8e8e8,stroke:#444,stroke-width:2px,color:#000
    classDef decorator fill:#efe3f7,stroke:#7a4a99,color:#000
    classDef condition fill:#fff4c2,stroke:#a08400,color:#000
    classDef action fill:#dcebfa,stroke:#2f6aa3,color:#000
    classDef subtree fill:#ffffff,stroke:#444,stroke-dasharray:5 4,color:#000
```


- `preparation`: поки зони запасу немає (початок партії), `FindSupply` чекає, доки люди розмістять воїнів, і шукає
  їх; не знайшов — причина в стані й знову чекати.
- `what now`: підготовка → хід бота, якщо його попросили → ПО між ходами («Карту дано», Brutal Tactics, Stand and
  Deliver!), якщо є → інакше `Idle` (чекати «Хід бота»).
- `turn`: якщо хід дав `FAILURE` — люди набрали 30 ПО (`NobodyWon?`), бот набрав 30 ПО, щойно їх додано (`↻ N`
  тоді не повторює крок), або впав крок без повтору (`StartTurn`,
  `WaitOrderCard`), - `AbortTurn` відправляє руку в home після кінця гри, а інакше лише піднімає її (збій руки - лише в
  лозі й статусі), забуває незавершені дії
  й завершує хід.
- `BonusScorePending?` — є невраховані ПО між ходами (сигнал `BonusScore`) або їхня незавершена дія;
  `ScoreBetweenTurns` по черзі чекає `orchestrator.bonus_score_delay_s`, потім рука пересуває жетон рахунку, і лише
  тоді +ПО.

### 2. Хід бота

Sequence з пам'яттю (`→*`): після `RUNNING` наступний тик продовжує з того самого кроку.

```mermaid
flowchart TD
    steps["<b>→*</b><br/><small>steps</small>"]:::control
    start["StartTurn"]:::action
    retryScan{"↻ N"}:::decorator
    scan["ScanBoard"]:::action
    nobodyWon(["NobodyWon?"]):::condition
    retryBirdsong{"↻ N"}:::decorator
    birdsong["Birdsong"]:::action
    announce["AnnounceBirdsong"]:::action
    repeatDay{"↺ day"}:::decorator
    day["▸ День<br/><small>day</small>"]:::subtree
    retryEvening{"↻ N"}:::decorator
    evening["Evening"]:::action
    retryFinish{"↻ N"}:::decorator
    finish["FinishTurn"]:::action

    steps --- start
    steps --- retryScan
    steps --- nobodyWon
    steps --- retryBirdsong
    steps --- announce
    steps --- repeatDay
    steps --- retryEvening
    steps --- retryFinish
    retryEvening --- evening
    retryFinish --- finish
    retryScan --- scan
    retryBirdsong --- birdsong
    repeatDay --- day

    classDef control fill:#e8e8e8,stroke:#444,stroke-width:2px,color:#000
    classDef decorator fill:#efe3f7,stroke:#7a4a99,color:#000
    classDef condition fill:#fff4c2,stroke:#a08400,color:#000
    classDef action fill:#dcebfa,stroke:#2f6aa3,color:#000
    classDef subtree fill:#ffffff,stroke:#444,stroke-dasharray:5 4,color:#000
```

- `↻ N` — один і той самий декоратор `RetryOrAskHuman` над різними кроками: N =
  `orchestrator.step_retries` повторів, потім рука лише вгору (не в home), статус «потрібна допомога» і `RUNNING`, доки людина не
  натисне «Хід бота». Тоді той самий крок іде знову.
- `NobodyWon?` — умова: `FAILURE`, якщо хтось має `game.win_points` ПО (тоді й кінець гри).
- `AnnounceBirdsong` — пауза `orchestrator.notice_s` після Світанку: застосунок показує, скільки ПО бот нарахував;
  `RUNNING`, поки час не мине.
- `↺ day` (`RepeatDay`) — День ще раз з наступною картою, поки в Розкладі є карти.
- Світанок і Вечір — по одному вузлу: у них немає чекання людини. `FinishTurn` завершує хід лише після того, як рука
  дійшла в home; інакше повтори й людина, а не новий хід. День розписаний по кроках, бо
  там чекання карти й кубиків і чотири різні дії руки, кожна з яких може не вдатися окремо.

### 3. День

```mermaid
flowchart TD
    day["<b>→*</b><br/><small>day</small>"]:::control
    waitCard["WaitOrderCard"]:::action
    retryBattles{"↻ N"}:::decorator
    battles["Battles"]:::action
    retryWaitLosses{"↻ N"}:::decorator
    waitLosses["WaitLossesRemoved"]:::action
    retryRescan{"↻ N"}:::decorator
    rescan["Rescan"]:::action
    retryMoves{"↻ N"}:::decorator
    moves["Moves"]:::action
    retryRecruits{"↻ N"}:::decorator
    recruits["Recruits"]:::action

    day --- waitCard
    day --- retryBattles
    day --- retryWaitLosses
    day --- retryRescan
    day --- retryMoves
    day --- retryRecruits
    retryBattles --- battles
    retryWaitLosses --- waitLosses
    retryRescan --- rescan
    retryMoves --- moves
    retryRecruits --- recruits

    classDef control fill:#e8e8e8,stroke:#444,stroke-width:2px,color:#000
    classDef decorator fill:#efe3f7,stroke:#7a4a99,color:#000
    classDef condition fill:#fff4c2,stroke:#a08400,color:#000
    classDef action fill:#dcebfa,stroke:#2f6aa3,color:#000
    classDef subtree fill:#ffffff,stroke:#444,stroke-dasharray:5 4,color:#000
```

- `WaitOrderCard` — чекає карту наказу: людина відкриває ліву карту Розкладу й вводить у застосунку її масть і
  вартість крафту (тимчасово; згодом рука з камерою). Поки карти немає — `RUNNING`.
- `Battles` — по черзі кожен бій: `RUNNING`, поки не прийде кидок (кидок бота, підтверджений у застосунку, або
  введений людьми, `game.dice`); втрати бота прибирає рука.
- `WaitLossesRemoved` — після боїв рука в home, у статусі — що зняти кожній фракції людей; `RUNNING`, поки люди не
  натиснуть «Хід бота». Без боїв — одразу `SUCCESS`.
- `Rescan` — огляд лише галявин боїв (втрати людей прибирають люди).

**Позначення (для всіх схем):**
- **`→` Sequence** — виконує дітей зліва направо, поки всі успішні; **`?` Fallback** — пробує дітей зліва направо,
  поки один не вдасться; **`*`** — з пам'яттю: після «ще працюю» продовжує з того самого кроку, а не з початку;
- **ромб** — декоратор: змінює, як виконується його єдина дитина. **`↻ N`** — до N повторів
  (`orchestrator.step_retries`), далі чекати людину; **`↺ day`** — День ще раз, якщо карта без вартості крафту;
- **прямокутник** — дія (огляд, рух руки, очки); **овал** — умова, лише перевіряє «так / ні»;
- **пунктир ▸** — піддерево, розгорнуте на наступній схемі; під символом вузла дрібно — його назва в коді.

Дерево **тикають** (tick) з кореня багато разів на секунду. Кожен вузол на тик повертає один із трьох статусів:

| Статус | Значення |
| --- | --- |
| `SUCCESS` | зроблено |
| `FAILURE` | не вдалося / умова хибна |
| `RUNNING` | ще працюю (або чекаю) — тикни мене ще раз |

## Підказки по py_trees

```python
class Wait(py_trees.behaviour.Behaviour):  # свій вузол-дія
    def update(self) -> Status:            # кожен тик повертає SUCCESS / FAILURE / RUNNING
        return Status.RUNNING

py_trees.composites.Sequence("name", memory=True, children=[a, b])   # →*
py_trees.composites.Selector("name", memory=False, children=[a, b])  # ?
tree = py_trees.trees.BehaviourTree(root)
tree.tick()
```

- Дані між вузлами — наш `TurnContext` замість `Blackboard` з py_trees (типи перевіряє mypy).
- Виняток у вузлі `Step` перетворює на `FAILURE`; `FatalError` зупиняє програму.
- Документація: [py-trees.readthedocs.io](https://py-trees.readthedocs.io/).
