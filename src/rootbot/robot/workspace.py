"""Робоча зона руки (robot.workspace_mm): програмні межі кінця руки в системі бази.

Другий рівень захисту після safety boundary в xArm Studio. Перевіряємо ДО руху: точку поза зоною
рука не отримує.

Підлога robot.floor_z_mm (дошку дряпати не можна) - окремо, її перевіряє сама рука
(arm.check_floor) на кожному русі, тож вона діє навіть з дуже широкою зоною.

Рука може вже стояти поза зоною (напр. висока поза огляду дошки). Тоді дозволено рух, що по
кожній осі поза зоною не віддаляється від неї: так руку можна повернути в зону, а не застрягти.
"""

from __future__ import annotations

from dataclasses import dataclass

AXES = ("x", "y", "z")


@dataclass(frozen=True)
class Workspace:
    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]

    def limits(self, axis: str) -> tuple[float, float]:
        return getattr(self, axis)

    def contains(self, xyz: list[float]) -> bool:
        return all(lo <= v <= hi for v, (lo, hi) in zip(xyz, map(self.limits, AXES), strict=False))

    def refusal(self, current: list[float], target: list[float]) -> str | None:
        """Чому рух current -> target заборонений (None - дозволений). Беруться лише x, y, z."""
        for axis, c, t in zip(AXES, current, target, strict=False):
            lo, hi = self.limits(axis)
            if lo <= t <= hi:
                continue
            if t < lo and c < lo and t >= c:  # уже нижче зони й не віддаляється
                continue
            if t > hi and c > hi and t <= c:  # уже вище зони й не віддаляється
                continue
            return f"{axis} {t:.0f} mm is outside the workspace {lo:g}..{hi:g} (robot.workspace_mm)"
        return None


def create_workspace(cfg: dict) -> Workspace:
    """Межі з robot.workspace_mm. Підлогу (robot.floor_z_mm) тут не беремо: її перевіряє сама рука
    (arm.check_floor) з ясним повідомленням «below the floor»."""
    w = cfg["robot"]["workspace_mm"]
    return Workspace(x=tuple(w["x"]), y=tuple(w["y"]), z=tuple(w["z"]))
