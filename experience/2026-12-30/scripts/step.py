"""Запуск скрипта з PR #112 так, що кожен рух руки й гріппера чекає Enter.

    python step.py scripts/move_warrior.py --from 7 --to 6 --dry-run

Олена спершу хотіла Enter перед кожним рухом. Автоматичне «yes '' |» класифікатор безпеки
Claude Code заблокував (Undermining Oversight), тож Enter тиснула людина у вкладці терміналу.
Пізніше Олена сказала запускати без підтверджень: тоді move_warrior.py --yes напряму, без обгортки.
"""

import functools
import runpy
import sys

from rootbot.common.types import Pose
from rootbot.robot import arm as arm_mod
from rootbot.robot import gripper_somatic


def confirm(what: str) -> None:
    input(f"\n>>> NEXT: {what}\n    Enter = go, Ctrl+C = stop ")


def wrap(cls, name, describe):
    original = getattr(cls, name)

    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        confirm(describe(self, *args, **kwargs))
        return original(self, *args, **kwargs)

    setattr(cls, name, wrapper)


def fmt(p: Pose) -> str:
    return " ".join(f"{v:.1f}" for v in p.to_xyz_rpy())


X = arm_mod.XArm
wrap(X, "move_joints", lambda s, j, *a, **k: f"move_joints {[round(v, 1) for v in j]}")
wrap(X, "move_pose", lambda s, p, *a, **k: f"move_pose to [{fmt(p)}] from [{fmt(s.tcp_pose())}]")
wrap(X, "lift", lambda s, *a, **k: "lift straight up")
wrap(X, "home", lambda s, *a, **k: "home")
wrap(gripper_somatic.SomaticGripper, "set_position", lambda s, p, *a, **k: f"gripper -> {p:.2f}")

script, sys.argv = sys.argv[1], sys.argv[1:]
runpy.run_path(script, run_name="__main__")
