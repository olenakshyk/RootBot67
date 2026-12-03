"""Робоча зона руки (robot.workspace_mm): програмні межі кінця руки в системі бази.

Другий рівень захисту після safety boundary в xArm Studio. Перевіряємо ДО руху: точку поза зоною
рука не отримує.

Низ зони по z піднімається до підлоги robot.floor_z_mm (дошку дряпати не можна); саму
підлогу ще й перевіряє рука (arm.check_floor), тож вона діє й для кодів, що зону не питають.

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
    """Межі з robot.workspace_mm; низ по z - не нижче підлоги robot.floor_z_mm, якщо вона є."""
    r = cfg["robot"]
    w = r["workspace_mm"]
    z_low, z_high = w["z"]
    floor = r.get("floor_z_mm")
    if floor is not None:
        z_low = max(z_low, floor)
    return Workspace(x=tuple(w["x"]), y=tuple(w["y"]), z=(z_low, z_high))
