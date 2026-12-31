# Рука й гріппер

## Зв'язок

- Ноутбук ↔ контрол-бокс напряму по Ethernet: `enp7s0`, NetworkManager-профіль `xarm`, 192.168.1.100/24,
  `never-default` (інтернет іде Wi-Fi). Рука 192.168.1.201, xArm Studio на `:18333`.
- Перевірено: ping ~2 мс без втрат; відкриті 502/503 (SDK), 18333, 30000–30003. SDK 1.18.4, прошивка v2.6.0.

## Пастка: кути до motion_enable

Поки рука в state 4 з вимкненими моторами, `a.angles` і `a.position` повертали **нулі**
(`joints [0,0,0,0,0,0,0]`, TCP [201.5, 0, 140.5]). Після `motion_enable` + `set_state(0)` — справжні
[0, 14.8, −180.1, 149.8, 0, 75.4, 0], TCP z ≈ 988 (рука витягнута вгору).
**Висновок:** до ввімкнення моторів кутам не вірити; перші рухи — лише відносні (`nudge_arm.py`).

## Гріппер: на руці Somatic, не UFACTORY

- `config/default.yaml` мав `robot.gripper: ufactory`. `UFactoryGripper.connect()` → `set_gripper_mode` code 1,
  контролер **C19** (End Module Communication Error), state 4. Версія гріппера `*.*.*` — UFACTORY не відповідає.
- Драйвер UFACTORY лишив швидкість RS-485 інструмента №11. Драйвер Somatic (`src/rootbot/robot/gripper_somatic.py`,
  у `.gitignore`, приватний протокол Somatic) сам перевіряє швидкість, ставить 115200 і перезавантажує плату,
  а також скидає C19 (`clean_error`).
- Копія драйвера в Telegram старіша (без налаштування RS-485 і скидання C19) — брати версію з репо.
- Перевірка: 0.925 → 0.675 → 0.925. `set_position` повертає позицію **до** руху, `get_position` після паузи — нову.
- `config/local.yaml`: `robot.gripper: somatic`.

## Інше про контролер

- Collision sensitivity була **0** (вимкнено). Код руки ставить 3 при кожному старті; `save_conf` (після
  ідентифікації ваги) зберіг 3 і в контролері.
- Попередження **14** з'являлось після ручних рухів суглобами; з ним `set_collision_sensitivity` повертає code 2,
  тож `create_arm` падає. Лікується `clean_warn()`. Що саме означає 14, не з'ясовано.
- Після `arm.stop()` (Ctrl+C у скриптах) рука в state 4, і наступний `create_arm` падає на `set_tcp_load` з
  code 9 (not ready). Лікується `motion_enable(True)`, `set_mode(0)`, `set_state(0)` перед стартом.
- Аварійна кнопка → controller error 2; скидання `clean_error()` лише після того, як людина відпустила кнопку.
