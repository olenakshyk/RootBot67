"""Detector — головний клас зору: кадри огляду -> хто де стоїть (BoardObservation).

Зовнішній опис: docs/architecture.md -> vision -> Detector; вимоги: docs/requirements/detector.md.

Три публічні кроки, у такому порядку (цикли й ліміт спроб веде Orchestrator):
1. add_frames(frames, target) — кадри огляду (ScanFrame: зображення + поза руки). Покриття — лише
   гомографія (board_detector), без моделі; для кожного кадру ще поза дошки (BoardPoseEstimator).
   Ціль огляду — BoardMask (уся дошка, галявини, розширені на vision.clearing_margin,
   або інша маска). Повертає RecheckRequest([NOT_VISIBLE], uncovered=маска непокритого),
   поки кадри покривають менше vision.min_coverage цілі, або None. Кадри накопичуються;
   новий огляд починається з `target` або першим add_frames після detect().
2. detect() — перевіряє покриття (неповне — попередження в лог, розпізнає з тим, що є) і запускає
   модель (PieceDetectorModel) один раз на всіх накопичених кадрах. Повертає чернетку
   спостереження й один RecheckRequest з усіма сумнівними галявинами — або None. Причини
   (список reasons, у такому порядку): DISAGREE (кадри дають різну кількість фігурок на галявині),
   LOW_CONFIDENCE (рамки з впевненістю між min_confidence і sure_confidence).
3. refine(observation, frames) — лише після detect(): розпізнає нові кадри й оновлює галявини,
   які на них видно цілком.

Рамка -> точка основи -> мм дошки -> найближча галявина (види ON_CLEARINGS, точки в межах дошки).
Та сама фігурка з різних кадрів (фракція, вид, ближче за vision.merge_mm) — одна фігурка.
Вид і точка кожної фігурки з `pieces` і Keep, по фракціях, — у `positions` (з них Orchestrator
будує карту дошки BoardMap).

Поза дошки в системі основи: оцінка з кожного кадру (BoardPoseEstimator) ->
get_final_pose_estimation один раз на detect() і заново на refine() -> BoardObservation.board_pose
(None, якщо оцінити не вдалося).

Запас котів бота на столі збоку від дошки — окремий погляд: find_supply(frame, area).

Ще не зроблено: маркери рахунку -> scores.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace

from rootbot.common.errors import TemporaryError
from rootbot.common.types import (
    BoardPoint,
    BoardRect,
    ClearingId,
    Faction,
    PieceCounts,
    PieceKind,
    Pose,
)
from rootbot.game.board import Board
from rootbot.game.state import BOT
from rootbot.vision.board_detector import BoardDetector, BoardHomography, create_board_detector
from rootbot.vision.board_mask import BoardMask
from rootbot.vision.board_pose import (
    BoardPoseEstimator,
    create_board_pose_estimator,
    get_final_pose_estimation,
)
from rootbot.vision.camera import ScanFrame
from rootbot.vision.observation import (
    BoardObservation,
    PiecePosition,
    RecheckReason,
    RecheckRequest,
)
from rootbot.vision.piece_detector_model import PieceBox, PieceDetectorModel

log = logging.getLogger(__name__)

Result = tuple[BoardObservation, RecheckRequest | None]  # чернетка + що ще переглянути
COUNTED = {
    PieceKind.WARRIOR: "warriors",
    PieceKind.BUILDING: "buildings",
    PieceKind.TOKEN: "tokens",
    PieceKind.PAWN: "pawn",
}
ON_CLEARINGS = {*COUNTED, PieceKind.KEEP}  # види, що стоять на галявинах


@dataclass(frozen=True, eq=False)
class View:
    """Кадр огляду, на якому знайдено дошку."""

    frame: ScanFrame
    homography: BoardHomography  # піксель кадру <-> мм дошки
    board_pose: Pose | None  # поза дошки в системі основи з цього кадру; None — невідома


@dataclass(frozen=True)
class _Located:
    """Одна рамка, переведена на дошку."""

    frame: int  # номер кадру в наборі
    clearing: ClearingId
    faction: Faction
    kind: PieceKind
    point: BoardPoint  # точка основи, мм дошки
    confidence: float


@dataclass
class _Piece:
    """Одна фігурка після зведення кадрів."""

    clearing: ClearingId
    faction: Faction
    kind: PieceKind
    points: list[BoardPoint] = field(default_factory=list)
    frames: set[int] = field(default_factory=set)

    def point(self) -> BoardPoint:
        n = len(self.points)
        return BoardPoint(sum(p.x for p in self.points) / n, sum(p.y for p in self.points) / n)


class Detector:
    def __init__(
        self,
        board: Board,
        board_detector: BoardDetector,
        model: PieceDetectorModel,
        pose_estimator: BoardPoseEstimator | None,  # None — параметрів камери немає, поза невідома
        *,
        min_confidence: float,
        sure_confidence: float,
        merge_mm: float,
        min_coverage: float,
        clearing_margin: float,
        mask_mm_per_px: float,
        max_pose_spread_mm: float,
        finger_zone: tuple[float, float, float, float] | None = None,
    ) -> None:
        self.board = board
        self.board_detector = board_detector
        self.model = model
        self.pose_estimator = pose_estimator
        self.min_confidence = min_confidence
        self.sure_confidence = sure_confidence
        self.merge_mm = merge_mm
        self.min_coverage = min_coverage
        self.clearing_margin = clearing_margin
        self.mask_mm_per_px = mask_mm_per_px
        self.max_pose_spread_mm = max_pose_spread_mm
        # частки кадру x0, x1, y0, y1, де пальці гріппера (камера на руці): модель бачить
        # фігурки й у них, тож рамки з центром тут відкидаються; None — не відкидати
        self.finger_zone = finger_zone
        self._target = self.board_mask()  # що треба побачити в поточному огляді
        self._views: list[View] = []  # кадри поточного огляду
        # detect() уже був: refine() дозволено, add_frames() почне новий огляд
        self._detected = False

    # --- огляд ---

    def add_frames(
        self, frames: list[ScanFrame], *, target: BoardMask | None = None
    ) -> RecheckRequest | None:
        """Додати кадри огляду. Повертає, чого ще не видно (NOT_VISIBLE), або None — ціль покрито.

        `target` починає новий огляд з цією ціллю; без нього кадри додаються до поточного огляду,
        а після detect() починається новий огляд усієї дошки."""
        if target is not None or self._detected:
            self._target = target if target is not None else self.board_mask()
            self._views, self._detected = [], False
        self._views += self._find_boards(frames)
        uncovered = self._uncovered()
        if uncovered is None:
            return None
        return RecheckRequest(self._touching(uncovered), [RecheckReason.NOT_VISIBLE], uncovered)

    def detect(self) -> Result:
        """Розпізнати накопичені кадри огляду (модель — один раз на всіх)."""
        uncovered = self._uncovered()
        if uncovered is not None:
            coverage = 1 - uncovered.area() / max(self._target.area(), 1)
            log.warning(f"only {coverage:.0%} of the target is visible, detecting with that")
        self._detected = True
        observation, recheck = self._observe(BoardObservation(), self._views)
        observation.board_pose = self._board_pose()
        return observation, recheck

    def refine(self, observation: BoardObservation, frames: list[ScanFrame]) -> Result:
        """Уточнити спостереження новими кадрами: оновлюються галявини, які на них видно цілком;
        поза дошки зводиться заново з усіх кадрів огляду; не звелася — лишається попередня."""
        if not self._detected:
            raise RuntimeError("Detector.refine() before detect()")
        copy = replace(
            observation,
            pieces=dict(observation.pieces),
            positions=dict(observation.positions),
        )
        views = self._find_boards(frames)
        self._views += views
        copy, recheck = self._observe(copy, views)
        copy.board_pose = self._board_pose() or observation.board_pose
        return copy, recheck

    # --- запас ---

    def find_supply(
        self, frame: ScanFrame, area: BoardRect, known: Sequence[BoardPoint] = ()
    ) -> tuple[list[BoardPoint], Pose | None]:
        """Воїни бота в area (мм дошки, поза дошкою): точки основ з одного кадру; усе за межами
        area відкидається. Відомі місця known, яких кадр не бачить, лишаються. Друге значення —
        поза дошки в системі основи з цього ж кадру. TemporaryError — на кадрі немає дошки."""
        views = self._find_boards([frame])
        if not views:
            raise TemporaryError("Can't see the board.")
        seen = [
            point
            for _, box, point in self._boxes_in_mm(views)
            if (box.faction, box.kind) == (BOT, PieceKind.WARRIOR) and area.contains(point)
        ]
        kept = [p for p in known if not views[0].homography.sees(p)]
        return seen + kept, views[0].board_pose

    # --- цілі огляду ---

    def board_mask(self) -> BoardMask:
        """Уся дошка."""
        return BoardMask.whole(self.board_detector.board_size_mm, self.mask_mm_per_px)

    def clearings_mask(self, clearings: list[ClearingId]) -> BoardMask:
        """Галявини, кожна розширена на vision.clearing_margin."""
        whole = self.board_mask()
        mask = whole.empty()
        for c in clearings:
            clearing = self.board[c]
            mask = mask | whole.circle(
                clearing.center, clearing.radius_mm * (1 + self.clearing_margin)
            )
        return mask

    # --- кроки ---

    def _uncovered(self) -> BoardMask | None:
        """Непокрита частина цілі, якщо покрито менше min_coverage; інакше None."""
        homographies = [v.homography for v in self._views]
        if self._target.coverage(homographies) >= self.min_coverage:
            return None
        return self._target - self._target.visible_on(homographies)

    def _observe(self, observation: BoardObservation, views: list[View]) -> Result:
        """Модель на `views` -> фігурки на галявинах, які видно цілком -> чернетка + що уточнити."""
        covered = self._covered(views)
        located = self._locate_pieces(views)
        self._fill(observation, self._merge(located), covered)
        recheck = self._quality_recheck(located, views, covered)
        issues = recheck.clearings if recheck else []
        observation.confidence = 1 - len(issues) / len(covered) if covered else 0.0
        return observation, recheck

    def _find_boards(self, frames: list[ScanFrame]) -> list[View]:
        """Дошка й поза дошки на кожному кадрі; кадри без дошки відкидаються."""
        views = [
            View(f, h, self._estimate_pose(h, f))
            for f in frames
            if (h := self.board_detector.find(f.image)) is not None
        ]
        if len(views) < len(frames):
            log.warning(f"board not found on {len(frames) - len(views)}/{len(frames)} frames")
        return views

    def _estimate_pose(self, view: BoardHomography, frame: ScanFrame) -> Pose | None:
        if self.pose_estimator is None:
            return None
        return self.pose_estimator.estimate(view, frame.arm_in_base)

    def _board_pose(self) -> Pose | None:
        """Пози дошки з усіх кадрів огляду -> одна (кадри без пози не враховуються)."""
        poses = [v.board_pose for v in self._views if v.board_pose is not None]
        if not poses:
            return None
        return get_final_pose_estimation(
            poses, self.board_detector.board_size_mm, self.max_pose_spread_mm
        )

    def _touching(self, mask: BoardMask) -> list[ClearingId]:
        """Галявини, яких торкається маска."""
        return [
            c.id
            for c in self.board.by_priority()
            if (mask & mask.circle(c.center, c.radius_mm)).area() > 0
        ]

    def _covered(self, views: list[View]) -> set[ClearingId]:
        """Галявини, які хоч один кадр бачить цілком."""
        return {c for v in views for c in self._sees(v.homography)}

    def _sees(self, view: BoardHomography) -> set[ClearingId]:
        return {c.id for c in self.board.clearings.values() if view.sees(c.center, c.radius_mm)}

    def _locate_pieces(self, views: list[View]) -> list[_Located]:
        """Рамки на дошці, по галявинах."""
        located = []
        for i, box, point in self._boxes_in_mm(views):
            if box.faction is None or box.kind not in ON_CLEARINGS:
                continue  # нічиє (кубик) або маркер рахунку: не фігурка на галявині
            clearing = self._clearing_at(point)
            if clearing is not None:
                located.append(_Located(i, clearing, box.faction, box.kind, point, box.confidence))
        return located

    def _boxes_in_mm(self, views: list[View]) -> Iterator[tuple[int, PieceBox, BoardPoint]]:
        """Модель на всіх кадрах одним викликом: номер кадру, рамка, точка її основи в мм дошки.
        Рамки на пальцях гріппера й непевні відкинуто."""
        boxes = self.model.detect([v.frame.image for v in views])
        for i, (v, frame_boxes) in enumerate(zip(views, boxes, strict=True)):
            h, w = v.frame.image.shape[:2]
            for box in frame_boxes:
                if box.confidence >= self.min_confidence and not self._on_fingers(box, w, h):
                    yield i, box, v.homography.to_board_mm(*box.base_px())

    def _on_fingers(self, box: PieceBox, w: int, h: int) -> bool:
        """Центр рамки в зоні пальців гріппера (vision.finger_zone)."""
        if self.finger_zone is None:
            return False
        x0, x1, y0, y1 = self.finger_zone
        cx, cy = (box.x1 + box.x2) / 2 / w, (box.y1 + box.y2) / 2 / h
        return x0 <= cx <= x1 and y0 <= cy <= y1

    def _clearing_at(self, point: BoardPoint) -> ClearingId | None:
        """Найближча до точки галявина; None — точка поза дошкою."""
        w, h = self.board_detector.board_size_mm
        if not (0 <= point.x <= w and 0 <= point.y <= h):
            return None
        return min(self.board.clearings.values(), key=lambda c: point.distance_to(c.center)).id

    def _merge(self, located: list[_Located]) -> list[_Piece]:
        """Та сама фігурка з різних кадрів (фракція, вид, поруч) — одна."""
        pieces: list[_Piece] = []
        for r in located:
            same = next(
                (
                    p
                    for p in pieces
                    if (p.clearing, p.faction, p.kind) == (r.clearing, r.faction, r.kind)
                    and r.frame not in p.frames
                    and r.point.distance_to(p.point()) <= self.merge_mm
                ),
                None,
            )
            if same is None:
                pieces.append(_Piece(r.clearing, r.faction, r.kind, [r.point], {r.frame}))
            else:
                same.points.append(r.point)
                same.frames.add(r.frame)
        return pieces

    def _fill(
        self, observation: BoardObservation, pieces: list[_Piece], clearings: set[ClearingId]
    ) -> None:
        """Записати кількості й позиції фігурок і Keep для `clearings` (інші галявини не чіпати)."""
        for clearing in clearings:
            observation.pieces[clearing] = {}
            observation.positions[clearing] = {}
        if observation.keep_clearing in clearings:
            observation.keep_clearing = None
        for piece in pieces:
            if piece.clearing not in clearings:
                continue
            if piece.kind is PieceKind.KEEP:
                observation.keep_clearing = piece.clearing
            elif piece.kind in COUNTED:
                counts = observation.pieces[piece.clearing].setdefault(piece.faction, PieceCounts())
                attr = COUNTED[piece.kind]
                setattr(counts, attr, getattr(counts, attr) + 1)
            else:
                continue
            observation.positions[piece.clearing].setdefault(piece.faction, []).append(
                PiecePosition(piece.kind, piece.point())
            )

    def _quality_recheck(
        self, located: list[_Located], views: list[View], covered: set[ClearingId]
    ) -> RecheckRequest | None:
        """Усі сумнівні галявини одним запитом; reasons — їхні причини: DISAGREE, LOW_CONFIDENCE."""
        disagree = self._disagreeing(located, views) & covered
        low = {r.clearing for r in located if r.confidence < self.sure_confidence} & covered
        if not disagree | low:
            return None
        found = ((RecheckReason.DISAGREE, disagree), (RecheckReason.LOW_CONFIDENCE, low))
        return RecheckRequest(sorted(disagree | low), [reason for reason, where in found if where])

    def _disagreeing(self, located: list[_Located], views: list[View]) -> set[ClearingId]:
        """Галявини, на яких кадри, що бачать їх цілком, дають різну кількість фігурок."""
        counts: dict[ClearingId, list[Counter[tuple[Faction, PieceKind]]]] = {}
        for i, v in enumerate(views):
            for clearing in self._sees(v.homography):
                counter = Counter(
                    (r.faction, r.kind) for r in located if r.frame == i and r.clearing == clearing
                )
                counts.setdefault(clearing, []).append(counter)
        return {c for c, per_frame in counts.items() if any(x != per_frame[0] for x in per_frame)}


def create_detector(cfg: dict, board: Board, model: PieceDetectorModel) -> Detector:
    v = cfg["vision"]
    return Detector(
        board,
        create_board_detector(cfg),
        model,
        create_board_pose_estimator(cfg),
        min_confidence=v["min_confidence"],
        sure_confidence=v["sure_confidence"],
        merge_mm=v["merge_mm"],
        min_coverage=v["min_coverage"],
        clearing_margin=v["clearing_margin"],
        mask_mm_per_px=v["mask_mm_per_px"],
        max_pose_spread_mm=v["board_pose"]["max_spread_mm"],
        finger_zone=tuple(v["finger_zone"]) if v.get("finger_zone") else None,
    )
