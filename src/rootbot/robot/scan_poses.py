"""Бібліотека оглядових поз (camera.scan_poses_file), з якої Scanner вибирає, куди стати.

Бібліотеку будує scripts/explore_scan_poses.py: кандидати навколо початкової пози, корисність
кожного перевіряє камера (яку частину дошки видно, які галявини цілком).
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from rootbot.common.types import BoardPoint, ClearingId
from rootbot.robot.arm import JOINTS

POSE_KEYS = ("name", "joints", "sees", "clearings")  # що Scanner бере з пози бібліотеки


def joint_step(a: list[float], b: list[float]) -> float:
    """Найбільший поворот суглоба між двома наборами кутів, градуси."""
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


@dataclass(frozen=True)
class ScanPose:
    """Оглядова поза з бібліотеки: куди стати і що звідти видно (за explore_scan_poses.py)."""

    name: str
    joints: list[float]  # кути суглобів, градуси
    sees: list[BoardPoint]  # видима частина дошки (чотирикутник, мм дошки)
    clearings: frozenset[ClearingId]  # галявини, видимі цілком


def load_scan_poses(path: Path) -> list[ScanPose]:
    """Бібліотека поз у порядку з файлу (перша — початкова).

    ValueError, якщо в позі бракує ключів, не JOINTS кутів або назви повторюються
    (Scanner розрізняє їх за назвою).
    """
    data = yaml.safe_load(path.read_text()) or {}
    entries = data.get("poses") or []
    missing = [
        f"pose {p.get('name', i)!r}: no {', '.join(keys)}"
        for i, p in enumerate(entries)
        if (keys := [k for k in POSE_KEYS if k not in p])
    ]
    if missing:
        raise ValueError(f"{path}: " + "; ".join(missing))
    poses = [
        ScanPose(
            name=p["name"],
            joints=[float(j) for j in p["joints"]],
            sees=[BoardPoint(float(x), float(y)) for x, y in p["sees"]],
            clearings=frozenset(ClearingId(c) for c in p["clearings"]),
        )
        for p in entries
    ]
    names = [p.name for p in poses]
    errors = [
        f"pose {p.name!r}: expected {JOINTS} joint angles, got {len(p.joints)}"
        for p in poses
        if len(p.joints) != JOINTS
    ]
    errors += [f"pose name {n!r} is repeated" for n in sorted(set(names)) if names.count(n) > 1]
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
    return poses
