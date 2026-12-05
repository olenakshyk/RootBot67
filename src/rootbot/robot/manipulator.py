"""Manipulator — перенесення однієї фігурки рукою.

Зовнішній опис: docs/architecture.md -> robot -> Manipulator.

Вхід — задача PieceMoveTask: звідки взяти й куди поставити одну фігурку (мм дошки або запас).

Режим — robot.manipulator:
- log: лише пише задачу в лог, рука й гріппер не рухаються (симуляція, тести, рука ще не
  відкалібрована);
- camera: захват за камерою (robot/visual_pick.py). Де дошка, рука знаходить сама: перед першим
  перенесенням дивиться на дошку з поз robot.board_looks_mm і знаходить її за малюнком
  (VisualPicker.locate_board); так точки дошки стають точками бази робота. Запас — слоти
  supply.slots_mm. Перед рухом обидві точки перевіряються в робочій зоні (robot.workspace_mm). Над
  source рука дивиться камерою, знаходить там фігурку бота, бере її й ставить у target. Невдача —
  PickError: Orchestrator повторює крок, потім кличе людину.

Запас: на старті гри заповнені перші supply.start_count слотів supply.slots_mm (за правилами 14:
25 воїнів мінус 11 на мапі); береться з останнього заповненого слоту, кладеться в перший вільний.
Облік змінюється лише після вдалого перенесення.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from rootbot.common.errors import FatalError
from rootbot.common.types import BoardPoint, Faction
from rootbot.config import ROOT
from rootbot.robot.arm import Arm
from rootbot.robot.gripper import Gripper

if TYPE_CHECKING:
    from rootbot.robot.transforms import BoardToRobot
    from rootbot.robot.visual_pick import VisualPicker

log = logging.getLogger(__name__)

SUPPLY: Literal["supply"] = "supply"  # запас на планшеті фракції бота (config supply)
Location = BoardPoint | Literal["supply"]
MODES = ("log", "camera")


@dataclass(frozen=True)
class PieceMoveTask:
    """Перенести одну фігурку."""

    source: Location  # звідки взяти: мм у системі дошки, або SUPPLY
    target: Location  # куди поставити: мм у системі дошки, або SUPPLY


class ManipulationError(RuntimeError):
    """Задачу не можна виконати ще до руху: точка поза зоною, запас порожній чи повний."""


class Manipulator:
    def __init__(
        self,
        arm: Arm,
        gripper: Gripper,
        picker: VisualPicker | None = None,
        board: BoardToRobot | None = None,
        supply_slots: list[BoardPoint] | None = None,
        supply_count: int | None = None,
        board_looks: list[tuple[float, float]] | None = None,
    ) -> None:
        """picker — None: режим log (лише лог). board — None: знайти дошку камерою з поз board_looks
        (x, y бази) перед першим перенесенням. supply_count — скільки перших слотів заповнено на
        старті (None — усі)."""
        self.arm = arm
        self.gripper = gripper
        self.picker = picker
        self.board = board
        self.board_looks = list(board_looks or [])
        self.supply_slots = list(supply_slots or [])
        n = len(self.supply_slots) if supply_count is None else supply_count
        if not 0 <= n <= len(self.supply_slots):
            raise ValueError(f"supply.start_count {n} does not fit {len(self.supply_slots)} slots")
        self.supply_filled = [i < n for i in range(len(self.supply_slots))]

    def move(self, task: PieceMoveTask) -> None:
        if self.picker is None:
            log.info(f"Manipulator: {task.source} -> {task.target} (motion not implemented)")
            return
        if self.board is None:
            self.locate_board()
        take = self._supply_slot(take=True) if task.source == SUPPLY else None
        put = self._supply_slot(take=False) if task.target == SUPPLY else None
        source = self._xy(task.source, take)
        target = self._xy(task.target, put)
        self._check_reachable(source, "source")
        self._check_reachable(target, "target")
        message = self.picker.move_piece(source, target, Faction.MARQUISE_BOT)
        if take is not None:
            self.supply_filled[take] = False
        if put is not None:
            self.supply_filled[put] = True
        log.info(f"Manipulator: {message}")

    def locate_board(self) -> BoardToRobot:
        """Знайти дошку камерою з поз board_looks; PickError, якщо дошку видно на замало кадрах."""
        if not self.board_looks:
            raise ManipulationError("robot.board_looks_mm is empty: no poses to find the board")
        self.board = self.picker.locate_board(self.board_looks)
        log.info(f"board found by camera, max error {self.board.max_residual_mm:.1f} mm")
        return self.board

    def _supply_slot(self, take: bool) -> int:
        """Індекс слоту запасу: взяти — останній заповнений, покласти — перший вільний."""
        if not self.supply_slots:
            raise ManipulationError("supply.slots_mm is empty: the supply tray is not measured")
        if take:
            filled = [i for i, f in enumerate(self.supply_filled) if f]
            if not filled:
                raise ManipulationError("supply is empty: no warrior left in supply.slots_mm")
            return filled[-1]
        free = [i for i, f in enumerate(self.supply_filled) if not f]
        if not free:
            raise ManipulationError("supply is full: no free slot in supply.slots_mm")
        return free[0]

    def _xy(self, location: Location, slot: int | None) -> tuple[float, float]:
        """Точка дошки або слот запасу -> x, y у базі робота, мм."""
        point = self.supply_slots[slot] if slot is not None else location
        return self.board.to_robot(point)

    def _check_reachable(self, xy: tuple[float, float], what: str) -> None:
        """Поза огляду над xy — у робочій зоні, ще до будь-якого руху."""
        pose = [xy[0], xy[1], self.picker.look_z, 180.0, 0.0, self.picker.yaw]
        reason = self.picker.workspace.refusal(self.arm.tcp_pose(), pose)
        if reason:
            raise ManipulationError(f"{what} ({xy[0]:.0f}, {xy[1]:.0f}) unreachable: {reason}")


def create_manipulator(
    cfg: dict, arm: Arm, gripper: Gripper, camera=None, model=None
) -> Manipulator:
    """Manipulator за config: robot.manipulator (log | camera). Для camera потрібні камера, модель
    фігурок, калібрування камери (robot.camera_plane_file), пози огляду дошки (robot.board_looks_mm)
    і robot.floor_z_mm, інакше FatalError одразу на старті."""
    mode = cfg["robot"].get("manipulator", "log")
    if mode not in MODES:
        raise FatalError(f"robot.manipulator: unknown mode {mode!r}, expected one of {MODES}")
    if mode == "log":
        return Manipulator(arm, gripper)

    from rootbot.robot.visual_pick import PickError, PickSettings, VisualPicker, load_plane
    from rootbot.robot.workspace import create_workspace
    from rootbot.vision.board_detector import create_board_detector

    if camera is None or model is None:
        raise FatalError("robot.manipulator: camera needs the camera and the piece model")
    plane = load_plane(ROOT / cfg["robot"]["camera_plane_file"])
    if plane is None:
        raise FatalError("camera plane not calibrated: run calibrate_camera in jog_phone.py first")
    looks = [tuple(xy) for xy in cfg["robot"].get("board_looks_mm") or []]
    if not looks:
        raise FatalError("robot.board_looks_mm is empty: set the poses to find the board from")
    try:
        picker = VisualPicker(
            arm,
            gripper,
            camera,
            model,
            create_board_detector(cfg),
            create_workspace(cfg),
            PickSettings.from_cfg(cfg),
            plane=plane,
        )
    except PickError as e:
        raise FatalError(str(e)) from e
    supply = cfg.get("supply", {})
    slots = [BoardPoint(x, y) for x, y in supply.get("slots_mm") or []]
    count = supply.get("start_count")
    if slots and count is not None and not 0 <= count <= len(slots):
        raise FatalError(f"supply.start_count {count} does not fit {len(slots)} supply.slots_mm")
    return Manipulator(
        arm, gripper, picker, None, slots, count if slots else None, board_looks=looks
    )
