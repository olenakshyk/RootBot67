"""Скинути C19 (від спроби драйвером UFACTORY), потім гріппер Somatic: позиція, ±0.25 і назад.

Потрібен приватний драйвер src/rootbot/robot/gripper_somatic.py (не в git, лежить у зіпі).
Результат 30.12: 0.925 -> 0.675 -> 0.925; set_position повертає позицію ДО руху ("confirmed"
показує попереднє значення), get_position після паузи — нове.
"""

import logging
import time

from xarm.wrapper import XArmAPI

from rootbot.robot.gripper_somatic import SomaticGripper

IP = "192.168.1.201"
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

a = XArmAPI(IP)
try:
    print("before: state", a.state, "error", a.error_code, "warn", a.warn_code)
    if a.error_code:
        print("clean_error:", a.clean_error())
        time.sleep(0.5)
    print("after clean: state", a.state, "error", a.error_code, "warn", a.warn_code)
finally:
    a.disconnect()

with SomaticGripper(IP) as g:
    start = g.get_position()
    print(f"gripper position now: {start:.3f}")
    target = start + 0.25 if start < 0.5 else start - 0.25
    print(f"-> {target:.3f}: confirmed {g.set_position(target):.3f}")
    time.sleep(1.5)
    print(f"read: {g.get_position():.3f}")
    print(f"-> {start:.3f}: confirmed {g.set_position(start):.3f}")
    time.sleep(1.5)
    print(f"read: {g.get_position():.3f}")

a = XArmAPI(IP)
print("end: state", a.state, "error", a.error_code, "warn", a.warn_code)
a.disconnect()
