"""Scanner — огляд дошки: рука стає в оглядові пози, на кожній зупинці кадр (ADR 0005).

Зовнішній опис: docs/architecture.md -> robot -> scan;
докладно: docs/robot.md -> «Огляд дошки».

Пози — з бібліотеки camera.scan_poses_file (scripts/explore_scan_poses.py): для кожної відомо,
яку частину дошки з неї видно і які галявини цілком. Вибір пози:
- scan(None) — лише початкова поза (перша в бібліотеці);
- NOT_VISIBLE — жадібно пози, що найбільше перекривають request.uncovered, поки є що додати;
- інші причини (DISAGREE, LOW_CONFIDENCE, AFTER_BATTLES, NEEDS_SCAN) — пози, з яких вказані галявини
  видно цілком; лише ті, що ще не використовувались у цьому огляді (той самий вид не допоможе);
- SUPPLY — одна поза, з якої видно найбільше request.area (місце збоку від дошки).
Жодна поза не допомагає — порожній список кадрів, Orchestrator більше не перепитує.

Пози бібліотеки — відносно дошки (robot/scan_poses.py). У систему основи їх переводить поза дошки
з останнього огляду (set_board_pose, BoardObservation.board_pose), а до першого огляду — поза
дошки, з якою писали бібліотеку. Тож коли дошку посунули, рука стає туди ж відносно дошки.
Рух — лінійний рух TCP (Arm.move_pose): фланець у позу, TCP = фланець × TCP offset. Недосяжну позу
(IK без розв'язку) рука відхиляє до руху: таку позу пропускаємо з попередженням.
Кадр — ScanFrame з позою фланця, знятою після camera.settle_s (з неї Detector рахує позу дошки).
Огляд — від scan(None) або запиту не лише з переглядів (наприклад, AFTER_BATTLES)
до наступного такого.
Скільки разів переглядати — camera.max_rechecks, цикл веде Orchestrator.

Режим debug (logging.level: debug): кожен кадр зберігається в теку поруч із файлом логу
(logs/<час запуску>/scan_<NNN>_frame_<i>.jpg, JPEG 95) разом зі scan_<NNN>.yaml — причина огляду,
галявини запиту, пози, пози фланця, час. Для розбору помилок і даних для тестів.

Без бібліотеки поз рука не рухається: один кадр з поточного місця на кожен огляд.
Заплановано: кадр зблизька перед захватом, перевірка після place.
"""

import logging
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from rootbot.common.errors import FatalError
from rootbot.common.types import BoardPoint, BoardRect, ClearingId, Pose
from rootbot.config import ROOT
from rootbot.robot.arm import Arm, UnreachableError
from rootbot.robot.scan_poses import ScanPose, ScanPoseLibrary, load_scan_poses, pose_to_list
from rootbot.vision.board_mask import BoardMask
from rootbot.vision.camera import Camera, ScanFrame
from rootbot.vision.observation import RecheckReason, RecheckRequest

log = logging.getLogger(__name__)

# причини переглядів у межах одного огляду; решта запитів починає новий огляд
RECHECKS = {RecheckReason.NOT_VISIBLE, RecheckReason.DISAGREE, RecheckReason.LOW_CONFIDENCE}


class Scanner:
    def __init__(
        self,
        arm: Arm,
        camera: Camera,
        library: ScanPoseLibrary,
        *,
        settle_s: float = 0.0,
        frames_dir: Path | None = None,
    ) -> None:
        self.arm = arm
        self.camera = camera
        self.poses = library.poses
        # пози прив'язані до дошки, лише якщо бібліотеку писали зі знаною позою дошки
        self.follows_board = library.board_in_base is not None
        self.board_in_base = library.board_in_base or Pose.identity()
        self.settle_s = settle_s  # пауза після руху перед кадром (вібрації)
        self.frames_dir = frames_dir  # куди зберігати кадри (debug); None — не зберігати
        self._scans = 0  # скільки оглядів зроблено за запуск
        self._used: set[str] = set()  # пози, з яких уже знімали в цьому огляді

    def set_board_pose(self, board_in_base: Pose | None) -> None:
        """Поза дошки з огляду (None — невідома, лишаємо попередню): від неї рахуються пози."""
        if board_in_base is None:
            return
        if not self.follows_board:
            log.debug("scan: the pose library has no board pose, scan poses stay in the base frame")
            return
        self.board_in_base = board_in_base

    def scan(self, request: RecheckRequest | None = None) -> list[ScanFrame]:
        """Огляд з початкової пози або перегляд того, що просить детектор."""
        if request is None or not set(request.reasons) <= RECHECKS:
            self._used = set()
        if request is None:
            log.info("scan: board")
        else:
            reasons = ", ".join(r.value for r in request.reasons)
            log.info(f"scan: clearings {request.clearings} ({reasons})")
        if self.poses:
            poses, frames = [], []
            for pose in self.choose(request):
                self._used.add(pose.name)  # недосяжну теж: той самий запит її не повторить
                try:
                    frames.append(self.shoot(pose))
                except UnreachableError as e:
                    log.warning(f"scan: pose {pose.name!r} skipped: {e}")
                    continue
                poses.append(pose)
        else:
            poses, frames = [], [ScanFrame(self.camera.capture(), self.arm.flange_pose())]
        self._scans += 1
        if self.frames_dir is not None:
            self._save(frames, request, poses)
        return frames

    def choose(self, request: RecheckRequest | None) -> list[ScanPose]:
        """Пози для огляду чи перегляду (рука не рухається)."""
        if request is None:
            poses = [self.poses[0]]
        elif request.area is not None:
            area = request.area
            poses = [max(self.poses, key=lambda p: _overlap(p.sees, area))]
        elif RecheckReason.NOT_VISIBLE in request.reasons and request.uncovered is not None:
            poses = self._covering(request.uncovered)
        else:
            poses = self._seeing(request.clearings)
        if not poses:
            log.warning(f"scan: no scan pose helps with {request}, no frames")
        else:
            log.info(f"scan: poses {[p.name for p in poses]}")
        return poses

    def arm_in_base(self, pose: ScanPose) -> Pose:
        """Де має стати фланець для пози бібліотеки, за поточною позою дошки."""
        return self.board_in_base @ pose.arm_in_board

    def move_to(self, pose: ScanPose, speed_mm_s: float | None = None) -> None:
        """Фланець — у позу бібліотеки (TCP = фланець × TCP offset); UnreachableError до руху."""
        self.arm.move_pose(self.arm_in_base(pose) @ self.arm.tcp_in_arm(), speed_mm_s)

    def shoot(self, pose: ScanPose, speed_mm_s: float | None = None) -> ScanFrame:
        """Стати в позу, дочекатися, поки рука заспокоїться, і зняти кадр разом з позою фланця."""
        self.move_to(pose, speed_mm_s)
        time.sleep(self.settle_s)
        arm_in_base = self.arm.flange_pose()  # після settle_s: там, звідки знято кадр
        return ScanFrame(self.camera.capture(), arm_in_base)

    def _covering(self, uncovered: BoardMask) -> list[ScanPose]:
        """Жадібно ще не використані пози, що додають найбільше непокритого, поки є що додати."""
        left = uncovered
        rest = [p for p in self.poses if p.name not in self._used]
        seen = {p.name: left.polygon(p.sees) for p in rest}  # растеризувати раз на позу
        chosen: list[ScanPose] = []
        while rest and left.area():
            gain = {p.name: (left & seen[p.name]).area() for p in rest}
            best = max(rest, key=lambda p: gain[p.name])
            if gain[best.name] == 0:
                break
            chosen.append(best)
            left = left - seen[best.name]
            rest.remove(best)
        return chosen

    def _seeing(self, clearings: list[ClearingId]) -> list[ScanPose]:
        """Нові для огляду пози, з яких галявини видно цілком; спершу ті, що бачать більше."""
        left = set(clearings)
        rest = [p for p in self.poses if p.name not in self._used]
        chosen: list[ScanPose] = []
        while left:
            useful = [p for p in rest if p.clearings & left]
            if not useful:
                log.warning(f"scan: no new scan pose sees clearings {sorted(left)} whole")
                break
            best = max(useful, key=lambda p: len(p.clearings & left))
            chosen.append(best)
            left -= best.clearings
            rest.remove(best)
        return chosen

    def _save(
        self, frames: list[ScanFrame], request: RecheckRequest | None, poses: list[ScanPose]
    ) -> None:
        """Кадри огляду + опис (debug)."""
        assert self.frames_dir is not None
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        name = f"scan_{self._scans:03d}"
        for i, frame in enumerate(frames):
            path = self.frames_dir / f"{name}_frame_{i}.jpg"
            cv2.imwrite(str(path), frame.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        meta = {
            "reasons": ["board"] if request is None else [r.value for r in request.reasons],
            "clearings": [] if request is None else [int(c) for c in request.clearings],
            "poses": [p.name for p in poses],
            "arm_in_base": [
                None if f.arm_in_base is None else pose_to_list(f.arm_in_base) for f in frames
            ],
            "frames": len(frames),
            "time": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        }
        (self.frames_dir / f"{name}.yaml").write_text(
            yaml.safe_dump(meta, allow_unicode=True), encoding="utf-8"
        )
        log.debug(f"scan: {len(frames)} frames saved to {self.frames_dir}/{name}_*")


def _overlap(sees: list[BoardPoint], area: BoardRect) -> float:
    """Яку площу area видно з пози, мм²."""
    quads = [np.array([(p.x, p.y) for p in q], np.float32) for q in (sees, area.corners())]
    return float(cv2.intersectConvexConvex(*quads)[0])


def create_scanner(cfg: dict, arm: Arm, camera: Camera, frames_dir: Path | None = None) -> Scanner:
    c = cfg["camera"]
    path = ROOT / c["scan_poses_file"]
    try:
        library = load_scan_poses(path) if path.exists() else ScanPoseLibrary([])
    except ValueError as e:
        raise FatalError(f"camera.scan_poses_file: {e}") from e
    if not library.poses:
        log.warning(
            f"no scan poses in {path} (scripts/explore_scan_poses.py): "
            "every scan is one frame from where the arm stands"
        )
    elif library.board_in_base is None:
        log.warning(
            f"{path} has no board pose (written without camera calibration): scan poses are "
            "in the robot base frame and do not follow a moved board"
        )
    return Scanner(arm, camera, library, settle_s=c["settle_s"], frames_dir=frames_dir)
