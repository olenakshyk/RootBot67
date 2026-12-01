"""Рука: XArm (справжня, через xArm SDK) і MockArm (без робота, рухи пишуться в лог).

create_arm(cfg) обирає за config: robot.mock.
Решта коду знає лише Protocol Arm, а не конкретний клас,
тож справжня рука підставляється без змін в Orchestrator і Manipulator.

Безпечне завершення (docs/hardware-and-safety.md -> Безпечне завершення):
- stop(): Ctrl+C, фатальна помилка - рука зупиняється на місці й нікуди не їде;
- lift(): збій кроку, чекаємо людину - лише вгору від поточної пози;
- home(): кінець ходу чи гри - спершу lift(), потім у home повільно.
"""

import logging
from typing import Protocol

from rootbot.common.errors import FatalError

log = logging.getLogger(__name__)


class Arm(Protocol):
    """Що вміє будь-яка рука (XArm, MockArm, фейк у тестах). Розширюється разом з Manipulator."""

    def home(self) -> None:
        """Спершу lift(), потім у home на швидкості robot.home_speed_deg_s."""
        ...

    def lift(self) -> None:
        """Вертикально вгору на robot.lift_mm від поточної пози (рух по Z у системі бази, не вище
        robot.workspace_mm.z) на швидкості robot.lift_speed_mm_s. Калібрування дошки не потрібне."""
        ...

    def stop(self) -> None:
        """Зупинитися на місці: перервати поточний рух і нікуди не їхати."""
        ...


class MockArm:
    """Рука без робота: нічого не рухає, лише пише в лог."""

    def __init__(self, lift_mm: float = 0) -> None:
        self.lift_mm = lift_mm

    def home(self) -> None:
        self.lift()
        log.info("MockArm: home")

    def lift(self) -> None:
        log.info(f"MockArm: lift {self.lift_mm} mm")

    def stop(self) -> None:
        log.info("MockArm: stop")


def create_arm(cfg: dict) -> Arm:
    r = cfg["robot"]
    if r.get("mock", False):
        return MockArm(lift_mm=r["lift_mm"])
    raise FatalError("real arm (XArm) is not implemented yet: set robot.mock: true")
