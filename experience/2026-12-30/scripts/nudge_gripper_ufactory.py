"""Гріппер UFACTORY: зчитати позицію, зсунути на 0.25 і повернути назад.

УВАГА: на руці стоїть гріппер Somatic, не UFACTORY. Цей скрипт (через UFactoryGripper)
отримав code 1 на set_gripper_mode, контролер став у C19 (зв'язок з кінцевим модулем),
а RS-485 інструмента лишився на швидкості №11 (драйвер Somatic потім повернув 115200).
"""

from rootbot.config import load_config
from rootbot.robot.gripper import create_gripper

cfg = load_config()
with create_gripper(cfg) as g:
    print("gripper:", type(g).__name__)
    start = g.get_position()
    print(f"position now: {start:.3f}")
    target = start + 0.25 if start < 0.5 else start - 0.25
    print(f"-> {target:.3f}:", g.set_position(target), f"read {g.get_position():.3f}")
    print(f"-> {start:.3f}:", g.set_position(start), f"read {g.get_position():.3f}")
