"""Автоматична ідентифікація навантаження (гріппер Somatic + пінцер + камера) з поточної пози.

УВАГА: iden_tcp_load() сама переводить руку у свою позу [0, 0, 0, 90, 0, 0, ~27]
(суглоб 3 повернувся на 180°) і там лишає. Результат 30.12: 1.761 кг, центр [2.6, -19.4, 96.3] мм
(175 с). На контролері було 1.224 кг @ [5.6, -11.0, 94.9]; ідентифікація його не міняє —
записали окремо set_tcp_load + save_conf (save_conf зберіг і collision sensitivity 3).
"""

import sys
import time

from xarm.wrapper import XArmAPI

a = XArmAPI("192.168.1.201")
try:
    print("before: state", a.state, "error", a.error_code, "warn", a.warn_code)
    print("tcp_load on controller:", a.tcp_load)
    if a.error_code:
        sys.exit(f"controller error {a.error_code}: not running")
    print("set_collision_sensitivity(3):", a.set_collision_sensitivity(3))
    print("motion_enable:", a.motion_enable(enable=True))
    print("set_mode(0):", a.set_mode(0))
    print("set_state(0):", a.set_state(0))
    time.sleep(1.0)
    print("joints:", [round(j, 2) for j in a.angles[:7]])
    if a.state not in (1, 2) or a.error_code:
        sys.exit(f"arm not ready (state {a.state}, error {a.error_code})")
    t0 = time.monotonic()
    code, load = a.iden_tcp_load()
    print(f"iden_tcp_load: code {code}, load {load} ({time.monotonic() - t0:.0f} s)")
    print("joints after:", [round(j, 2) for j in a.angles[:7]])
except BaseException:
    a.emergency_stop()
    raise
finally:
    print("after: state", a.state, "error", a.error_code, "warn", a.warn_code)
    a.disconnect()

# потім (з дозволу Олени), окремо:
#   a.set_tcp_load(1.761, [2.6, -19.4, 96.3], wait=True); a.save_conf()
