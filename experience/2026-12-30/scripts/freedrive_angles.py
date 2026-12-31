"""Після freedrive: задані (get_joint_pos) проти виміряних (get_joint_states) кутів суглобів.

Результат 30.12 (5 проходів, кисть 99° -> 147° -> 45° -> 59°): різниця 0.00° на всіх суглобах,
FK(виміряних) = get_position до 0.0 мм. Гіпотезу «задані кути відстають після freedrive» спростовано.
"""

import time

import numpy as np
from xarm.wrapper import XArmAPI

a = XArmAPI("192.168.1.201")


def ready(mode):
    a.set_mode(mode)
    a.set_state(0)
    time.sleep(0.5)


def show(tag):
    _, cmd = a.get_servo_angle(is_radian=False)
    _, real = a.get_servo_angle(is_radian=False, is_real=True)
    _, pos = a.get_position(is_radian=False)
    _, fk = a.get_forward_kinematics(real[:7], input_is_radian=False, return_is_radian=False)
    d = np.array(real[:7]) - np.array(cmd[:7])
    print(f"{tag}: mode {a.mode}, state {a.state}")
    print("  commanded", [round(v, 2) for v in cmd[:7]])
    print("  real     ", [round(v, 2) for v in real[:7]])
    print("  diff deg ", np.round(d, 2), " max", round(float(np.abs(d).max()), 2))
    dp = np.array(fk[:3]) - np.array(pos[:3])
    print(
        "  TCP get_position",
        [round(v, 1) for v in pos],
        " FK(real) off by",
        round(float(np.linalg.norm(dp)), 1),
        "mm",
    )


try:
    if a.error_code:
        raise SystemExit(f"controller error {a.error_code}: clear it first")
    a.motion_enable(enable=True)
    ready(0)
    show("start")
    while input("\nHold the arm, Enter = freedrive on, q = quit: ").strip().lower() != "q":
        ready(2)
        input("  move the arm (also rotate the wrist), hold still, Enter = freedrive off ")
        ready(0)
        show("after freedrive")
finally:
    ready(0)
    a.disconnect()
