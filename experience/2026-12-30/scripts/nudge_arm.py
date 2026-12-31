"""Маленький рух: суглоб 7 на +5° відносно і назад.

Відносний рух навмисно: до motion_enable SDK показував усі кути 0.0, а справжні були
[0, 14.8, -180.1, 149.8, 0, 75.4, 0] — абсолютна ціль з нулів повезла б руку через увесь простір.
"""

import sys
import time

from xarm.wrapper import XArmAPI

IP = "192.168.1.201"
STEP_DEG = 5.0
SPEED = 10  # deg/s, robot.debug_joint_speed_deg_s
ACC = 200

a = XArmAPI(IP)
try:
    print("before: state", a.state, "mode", a.mode, "error", a.error_code, "warn", a.warn_code)
    if a.error_code:
        sys.exit(f"controller error {a.error_code}: not moving")
    print("set_collision_sensitivity(3):", a.set_collision_sensitivity(3))
    print("motion_enable:", a.motion_enable(enable=True))
    print("set_mode(0):", a.set_mode(0))
    print("set_state(0):", a.set_state(0))
    time.sleep(1.0)
    print("ready: state", a.state, "error", a.error_code)
    print("joints now:", [round(j, 2) for j in a.angles[:7]])
    print("tcp now:", [round(v, 1) for v in a.position])
    if a.state not in (1, 2) or a.error_code:
        sys.exit("arm is not ready: not moving")

    j7 = a.angles[6]
    code = a.set_servo_angle(
        servo_id=7, angle=STEP_DEG, relative=True, speed=SPEED, mvacc=ACC, wait=True, timeout=20
    )
    print(f"joint 7 +{STEP_DEG}:", code, "now", round(a.angles[6], 2), "(was", round(j7, 2), ")")
    time.sleep(0.5)
    code = a.set_servo_angle(
        servo_id=7, angle=-STEP_DEG, relative=True, speed=SPEED, mvacc=ACC, wait=True, timeout=20
    )
    print(f"joint 7 -{STEP_DEG}:", code, "now", round(a.angles[6], 2))
    print("joints after:", [round(j, 2) for j in a.angles[:7]])
except BaseException:
    a.emergency_stop()
    raise
finally:
    print("after: state", a.state, "error", a.error_code, "warn", a.warn_code)
    a.disconnect()
