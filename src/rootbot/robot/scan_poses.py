"""Бібліотека оглядових поз (camera.scan_poses_file), з якої Scanner вибирає, куди стати.

Бібліотеку будує scripts/explore_scan_poses.py: кандидати навколо початкової пози, корисність
кожного перевіряє камера (яку частину дошки видно, які галявини цілком).

Пози записані відносно дошки: `arm_in_board` — фланець (на ньому камера, ADR 0008) у системі
дошки, `sees` — у мм дошки. Тож вони лишаються правильними, коли дошку посунули: Scanner переводить
їх у систему основи через позу дошки з останнього огляду (board_in_base @ arm_in_board).
`board_in_base` бібліотеки — де була дошка, коли її писали: з цього Scanner починає, поки огляду
ще не було. Якщо тоді позу дошки не знали (немає калібрування камери), `board_in_base: null`, і
`arm_in_board` насправді в системі основи робота: такі пози за дошкою не рухаються.

Пози у файлі — [x, y, z (мм), roll, pitch, yaw (градуси)], як у контролера (Pose.from_xyz_rpy).
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from rootbot.common.types import BoardPoint, ClearingId, Pose

POSE_KEYS = ("name", "arm_in_board", "sees", "clearings")  # що Scanner бере з пози бібліотеки


@dataclass(frozen=True)
class ScanPose:
    """Оглядова поза з бібліотеки: куди стати і що звідти видно (за explore_scan_poses.py)."""

    name: str
    arm_in_board: Pose  # фланець у системі дошки
    sees: list[BoardPoint]  # видима частина дошки (чотирикутник, мм дошки)
    clearings: frozenset[ClearingId]  # галявини, видимі цілком


@dataclass(frozen=True)
class ScanPoseLibrary:
    poses: list[ScanPose]  # у порядку з файлу; перша — початкова
    board_in_base: Pose | None = None  # дошка, коли писали бібліотеку; None — невідомо


def pose_from_list(values: list[float]) -> Pose:
    """[x, y, z, roll, pitch, yaw] з файлу -> Pose."""
    if len(values) != 6:
        raise ValueError(f"expected x, y, z, roll, pitch, yaw, got {len(values)} values")
    return Pose.from_xyz_rpy(*(float(v) for v in values))


def pose_to_list(pose: Pose) -> list[float]:
    """Pose -> [x, y, z, roll, pitch, yaw] для файлу (0.1 мм, 0.01 градуса)."""
    x, y, z, roll, pitch, yaw = pose.to_xyz_rpy()
    return [round(x, 1), round(y, 1), round(z, 1), round(roll, 2), round(pitch, 2), round(yaw, 2)]


def load_scan_poses(path: Path) -> ScanPoseLibrary:
    """Бібліотека поз з файлу.

    ValueError, якщо в позі бракує ключів, поза не з 6 чисел або назви повторюються
    (Scanner розрізняє пози за назвою).
    """
    data = yaml.safe_load(path.read_text()) or {}
    entries = data.get("poses") or []
    errors = [
        f"pose {p.get('name', i)!r}: no {', '.join(keys)}"
        for i, p in enumerate(entries)
        if (keys := [k for k in POSE_KEYS if k not in p])
    ]
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
    poses = []
    for p in entries:
        try:
            arm_in_board = pose_from_list(p["arm_in_board"])
        except ValueError as e:
            errors.append(f"pose {p['name']!r}: arm_in_board: {e}")
            continue
        poses.append(
            ScanPose(
                name=p["name"],
                arm_in_board=arm_in_board,
                sees=[BoardPoint(float(x), float(y)) for x, y in p["sees"]],
                clearings=frozenset(ClearingId(c) for c in p["clearings"]),
            )
        )
    names = [p["name"] for p in entries]
    errors += [f"pose name {n!r} is repeated" for n in sorted(set(names)) if names.count(n) > 1]
    board = data.get("board_in_base")
    try:
        board_in_base = None if board is None else pose_from_list(board)
    except ValueError as e:
        errors.append(f"board_in_base: {e}")
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
    return ScanPoseLibrary(poses, board_in_base)
