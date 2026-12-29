"""MovePlanner — дії бота -> конкретні переміщення фігурок (PieceMoveTask).

Зовнішній опис: docs/architecture.md -> app -> MovePlanner;
вимоги: docs/requirements/orchestrator.md.

Приклад: Move(3 -> 7, 2 воїни) -> яких саме двох котів узяти на галявині 3 і на які вільні місця
галявини 7 поставити.

Що де стоїть на дошці, планувальник читає з BoardMap (docs/decisions/0009-collision-map.md):
її веде Orchestrator — оновлює з огляду й після кожного вдалого переміщення руки. Чи вміщається
кіт і чи пролізуть пальці, каже GraspPlanner, із зазором robot.plan_margin_mm: він не менший за
robot.grasp_margin_mm, тож Manipulator має запас для власного захвату. Вільне місце планувальник
шукає сам: точка в колі галявини (центр і радіус з мапи), найближча до центру, де кіт нікого не
перекриває і пальці схвату можна опустити, нікого не зачепивши. Коли в колі такої точки немає,
пошук іде далі за коло, поки точка лежить на дошці (board.size_mm) і найближча до центру саме цієї
галявини: детектор зараховує фігурку на найближчу галявину, тож там вона лічиться на цю. Коли
немає й там, бере найменш тісну точку кола — найдальшу від найближчої фігурки. Кут пальців для
самого руху знаходить Manipulator. Котами бота вважаються лише його воїни.

Заплановане планувальник тримає як цілі (goals): переміщення, яких рука ще не виконала, разом
з жетоном рахунку. Кота, який уже є джерелом цілі, він удруге не бере, а місця, куди цілі ставлять
фігурки, вважає зайнятими. Свій стан — котів бота (bot_positions) — планувальник бере з огляду
(process) і змінює в done(task), коли рука справді перенесла фігурку; done повертає галявини кінців
задачі для BoardMap.move. drop_goals() забуває всі цілі (перерваний хід). Огляд між плануванням
і done може трохи зсунути ту саму фігурку, тож точку кота з джерелом цілі він зіставляє в межах
match_mm (vision.merge_mm).

Огляд оновлює котів бота лише на галявинах, які бачив; решта галявин зберігає відомі місця, а цілі
лишаються як є. Коли треба взяти з галявини або поставити на галявину, якої планувальник не знає,
він просить огляд — ClearingNeedsScan: Orchestrator оглядає цю галявину й повторює крок. Не знає —
це для взяття менше відомих місць котів бота, не зайнятих цілями, ніж треба взяти, а для
постановки — галявина, якої ще не покрив жоден огляд (BoardMap.scanned).

Запас (SUPPLY) — коти бота в прямокутнику supply_zone на столі збоку від дошки (supply_zone_of).
Зону дає Orchestrator раз на партію, котів у ній — process_supply; далі запас поводиться як ще
одна галявина: набір бере звідти кота, навколо якого найбільше місця, втрати стають на вільні місця
зони, done оновлює картину.

Доріжка рахунку (board.score_track_mm) порожня — жетон рахунку бота не рухається, з попередженням;
інакше в ній рівно game.win_points + 1 клітинка (0..win_points).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from rootbot.app.collisions.board_map import BoardMap
from rootbot.app.collisions.collision_service import CollisionService
from rootbot.app.collisions.grasp_planner import GraspPlanner
from rootbot.app.collisions.gripper_fingers import FingerGeometry, create_finger_geometry
from rootbot.app.collisions.map2d import Map2D
from rootbot.common.errors import FatalError, TemporaryError
from rootbot.common.types import BoardPoint, BoardRect, ClearingId, PieceKind
from rootbot.game.actions import Move, Recruit
from rootbot.game.board import Board
from rootbot.game.state import BOT
from rootbot.robot.manipulator import PieceMoveTask
from rootbot.vision.observation import BoardObservation

log = logging.getLogger(__name__)

SUPPLY: Literal["supply"] = "supply"  # запас котів бота на столі
Place = ClearingId | Literal["supply"]


class ClearingNeedsScan(TemporaryError):
    """Планувальник не знає галявину clearing (або запас, SUPPLY) досить, щоб узяти з неї чи
    поставити на неї: Orchestrator оглядає її й повторює крок."""

    def __init__(self, clearing: Place, reason: str) -> None:
        what = "supply" if clearing == SUPPLY else f"clearing {clearing} needs a scan"
        super().__init__(f"{what}: {reason}")
        self.clearing = clearing


@dataclass(frozen=True)
class _Goal:
    """Заплановане переміщення й галявини його кінців (SUPPLY — запас, None — доріжка рахунку)."""

    task: PieceMoveTask
    source: Place | None
    target: Place | None


class MovePlanner:
    def __init__(
        self,
        board: Board,
        board_map: BoardMap,
        score_track: list[BoardPoint],
        fingers: FingerGeometry,
        plan_margin_mm: float,
        plan_spot_step_mm: float,
        grasp_yaw_step_deg: int,
        match_mm: float,
        supply_spacing_mm: float,
        supply_surface_mm: float,
    ) -> None:
        self.board = board
        self.board_map = board_map  # що де стоїть на дошці; веде Orchestrator, тут лише читання
        self.score_track = score_track  # клітинки доріжки рахунку 0..win_points, мм дошки
        # кінчики пальців обраного схвату й зазор для планування (robot.plan_margin_mm)
        self.grasp = GraspPlanner(CollisionService(), fingers, plan_margin_mm, grasp_yaw_step_deg)
        self.plan_spot_step_mm = plan_spot_step_mm  # крок між кандидатами на вільне місце
        # та сама фігурка в різних оглядах: точки ближче за це (vision.merge_mm)
        self.match_mm = match_mm
        # мін. відстань між центрами котів у зоні запасу (кіт + пальці), supply.spacing_mm
        self.supply_spacing_mm = supply_spacing_mm
        self.supply_surface_mm = supply_surface_mm  # стіл під запасом відносно площини дошки
        self.supply_zone: BoardRect | None = None  # де запас; None — ще не шукали
        self.bot_positions: dict[Place, list[BoardPoint]] = {}  # де коти бота
        self._goals: list[_Goal] = []

    def process(
        self, observation: BoardObservation, clearings: list[ClearingId] | None = None
    ) -> None:
        """Коти бота на галявинах, які бачив огляд: на всіх з observation.positions або лише на
        вказаних clearings. Інші галявини зберігають відомі місця; цілі лишаються як є."""
        if clearings is None:
            clearings = list(observation.positions)
        for c in clearings:
            here = observation.positions.get(c, {})
            # коти бота — лише воїни: будівлю чи жетон не беремо за кота
            self.bot_positions[c] = [
                pos.point for pos in here.get(BOT, []) if pos.kind == PieceKind.WARRIOR
            ]

    def process_supply(self, cats: list[BoardPoint]) -> None:
        """Коти, які зараз стоять у зоні запасу; цілі лишаються як є."""
        self.bot_positions[SUPPLY] = list(cats)

    @property
    def goals(self) -> list[PieceMoveTask]:
        """Заплановані переміщення, яких рука ще не виконала, у порядку планування."""
        return [goal.task for goal in self._goals]

    def move(self, move: Move) -> list[PieceMoveTask]:
        """Цілі: move.count котів з move.src на вільні місця move.dst. Обидві галявини
        перевіряються до будь-якої зміни: невдалий виклик нічого не змінює."""
        self._require_scanned(move.dst)
        sources = self._take(move.src, move.count)
        return [
            self._plan(point, move.src, self.free_spot(move.dst), move.dst) for point in sources
        ]

    def recruit(self, recruit: Recruit) -> list[PieceMoveTask]:
        """Цілі: recruit.count котів із запасу на вільні місця recruit.clearing."""
        self._require_scanned(recruit.clearing)
        c = recruit.clearing
        sources = self._take(SUPPLY, recruit.count)
        return [self._plan(point, SUPPLY, self.free_spot(c), c) for point in sources]

    def remove(self, clearing: ClearingId, count: int) -> list[PieceMoveTask]:
        """Втрати бота, цілі: воїни з галявини назад на вільні місця запасу."""
        sources, spots = self._take(clearing, count), self.supply_spots(count)
        return [
            self._plan(point, clearing, spot, SUPPLY)
            for point, spot in zip(sources, spots, strict=True)
        ]

    def done(self, task: PieceMoveTask) -> tuple[ClearingId | None, ClearingId | None]:
        """Рука виконала task: ціль знято, коти бота оновлені — на галявині source звільнено
        кота, найближчого до source в межах match_mm (огляд міг трохи зсунути ту саму
        фігурку), на галявині target з'являється кіт у target. Ціль жетона рахунку лише знімається.
        Повертає галявини джерела й цілі для BoardMap.move; None — запас або доріжка рахунку.
        Задача, якої немає серед цілей, — ValueError."""
        goal = next((goal for goal in self._goals if goal.task == task), None)
        if goal is None:
            raise ValueError(f"not a pending goal: {task}")
        self._goals.remove(goal)
        source = None if goal.source == SUPPLY else goal.source
        target = None if goal.target == SUPPLY else goal.target
        if goal.source is not None:
            self._release(goal.source, task.source)
        if goal.target is not None:
            self.bot_positions.setdefault(goal.target, []).append(task.target)
        return source, target

    def drop_goals(self) -> None:
        """Забути всі цілі (перерваний хід); картина дошки лишається як є."""
        self._goals.clear()

    def score(self, old: int, new: int) -> list[PieceMoveTask]:
        """Ціль: жетон рахунку бота з клітинки old на new (понад win_points — на останню
        клітинку)."""
        if not self.score_track:
            log.warning("board.score_track_mm is not set: the score token is not moved")
            return []
        last = len(self.score_track) - 1
        old, new = min(old, last), min(new, last)
        if old == new:
            return []
        return [self._plan(self.score_track[old], None, self.score_track[new], None)]

    def free_spot(self, clearing: ClearingId) -> BoardPoint:
        """Найближче до центру місце галявини, де кіт нікого не перекриває і пальці схвату
        можна опустити, нікого не зачепивши. Місця, куди ставлять фігурки цілі, теж зайняті.

        Кільця пошуку йдуть від центру через plan_spot_step_mm. За radius_mm на кільці лишаються
        точки на дошці, найближчі до центру цієї галявини (_counts_as): детектор зарахує фігурку
        там на цю галявину. Пошук закінчується на першому кільці без таких точок. Коли вільного
        місця немає й там — найменш тісне місце в колі галявини: точка, найдальша від найближчої
        до неї фігурки. Галявина, якої планувальник не знає, — ClearingNeedsScan."""
        self._require_scanned(clearing)
        c = self.board[clearing]
        planned = [
            self.board_map.piece_at(PieceKind.WARRIOR, goal.task.target)
            for goal in self._goals
            if goal.target == clearing
        ]
        known = self.board_map.map2d
        map2d = Map2D(known.board_size_mm, known.pieces + planned)
        taken = [piece.center for piece in self.board_map.pieces_on(clearing) + planned]
        best, best_clearance = c.center, -1.0
        for r, ring in _rings(c.center, self.plan_spot_step_mm):
            inside = r <= c.radius_mm
            if not inside:
                ring = [point for point in ring if self._counts_as(point, clearing)]
                if not ring:
                    break
            for point in ring:
                if self._fits(map2d, point):
                    return point
                clearance = _clearance(point, taken)
                if inside and clearance > best_clearance:
                    best, best_clearance = point, clearance
        log.warning(
            f"clearing {clearing}: no free spot, nearest piece {best_clearance:.0f} mm away"
        )
        return best

    def _fits(self, map2d: Map2D, point: BoardPoint) -> bool:
        """Кіт у point нікого не перекриває, і є кут, під яким пальці не зачеплять сусідів."""
        cat = self.board_map.piece_at(PieceKind.WARRIOR, point)
        if cat in map2d.pieces:
            return False  # тут уже стоїть такий самий кіт; GraspPlanner узяв би його за цього
        return self.grasp.fits(map2d, cat) and self.grasp.grasp_yaw(map2d, cat) is not None

    def supply_spots(self, count: int) -> list[BoardPoint]:
        """count вільних місць зони запасу, від її центру назовні: не ближче за supply_spacing_mm
        до котів, до місць цілей і одне до одного, не ближче за supply_spacing_mm / 2 до краю
        дошки. Стільки немає — ClearingNeedsScan."""
        if not count:
            return []
        self._require_scanned(SUPPLY)
        zone = self.supply_zone
        assert zone is not None
        spacing = self.supply_spacing_mm
        center = BoardPoint((zone.x0 + zone.x1) / 2, (zone.y0 + zone.y1) / 2)
        planned = [goal.task.target for goal in self._goals if goal.target == SUPPLY]
        taken = self.bot_positions[SUPPLY] + planned
        spots: list[BoardPoint] = []
        for r, ring in _rings(center, spacing / 2):
            if r > center.distance_to(zone.corners()[0]):
                break
            for point in ring:
                fits = zone.contains(point) and point.x <= -spacing / 2
                if fits and _clearance(point, taken + spots) >= spacing:
                    spots.append(point)
                    if len(spots) == count:
                        return spots
        raise ClearingNeedsScan(SUPPLY, f"{len(spots)} free spots in its zone, {count} needed")

    def _counts_as(self, point: BoardPoint, clearing: ClearingId) -> bool:
        """Точка лежить на дошці й ближча до центру clearing, ніж до центру будь-якої іншої
        галявини: детектор зарахує фігурку в ній на clearing."""
        w, h = self.board_map.map2d.board_size_mm
        if not (0 <= point.x <= w and 0 <= point.y <= h):
            return False
        own = point.distance_to(self.board[clearing].center)
        others = (c.center for c in self.board.clearings.values() if c.id != clearing)
        return all(own < point.distance_to(center) for center in others)

    def _require_scanned(self, clearing: Place) -> None:
        """ClearingNeedsScan, якщо галявину не покрив жоден огляд BoardMap (запас — якщо котів
        у ньому ще не шукали, process_supply)."""
        if clearing == SUPPLY:
            scanned = SUPPLY in self.bot_positions
        else:
            scanned = self.board_map.scanned(clearing)
        if not scanned:
            raise ClearingNeedsScan(clearing, "no scan has covered it")

    def _take(self, clearing: Place, count: int) -> list[BoardPoint]:
        """count відомих місць котів бота на clearing, що не ближче за match_mm до джерела
        жодної цілі (огляд міг трохи зсунути ту саму фігурку). Із запасу — спершу коти, навколо
        яких найбільше місця для пальців. Таких місць менше — ClearingNeedsScan."""
        planned = [goal.task.source for goal in self._goals if goal.source == clearing]
        positions = self.bot_positions.get(clearing, [])
        free = [point for point in positions if self._nearest(planned, point) is None]
        if len(free) < count:
            reason = f"{len(free)} known bot piece positions, {count} needed"
            raise ClearingNeedsScan(clearing, reason)
        if clearing == SUPPLY:
            free.sort(
                key=lambda p: _clearance(p, [q for q in positions if q is not p]), reverse=True
            )
        return free[:count]

    def _release(self, clearing: Place, point: BoardPoint) -> None:
        """Прибирає з bot_positions галявини кота, найближчого до point у межах match_mm."""
        positions = self.bot_positions.get(clearing, [])
        nearest = self._nearest(positions, point)
        if nearest is None:
            log.debug(f"clearing {clearing}: no bot piece near the moved one to release")
            return
        positions.remove(nearest)

    def _nearest(self, points: list[BoardPoint], point: BoardPoint) -> BoardPoint | None:
        """Точка з points, найближча до point, якщо вона не далі за match_mm."""
        near = [q for q in points if q.distance_to(point) <= self.match_mm]
        return min(near, key=point.distance_to, default=None)

    def _plan(
        self,
        source: BoardPoint,
        source_clearing: Place | None,
        target: BoardPoint,
        target_clearing: Place | None,
    ) -> PieceMoveTask:
        """Нова ціль source -> target; повертає її задачу. Кінець у запасі — на поверхні
        supply_surface_mm."""
        task = PieceMoveTask(
            source,
            target,
            source_surface_mm=self._surface(source_clearing),
            target_surface_mm=self._surface(target_clearing),
        )
        self._goals.append(_Goal(task, source_clearing, target_clearing))
        return task

    def _surface(self, clearing: Place | None) -> float:
        """Поверхня під фігуркою на clearing відносно площини дошки: запас — стіл, решта — 0."""
        return self.supply_surface_mm if clearing == SUPPLY else 0.0


def _rings(center: BoardPoint, step: float) -> Iterator[tuple[float, list[BoardPoint]]]:
    """Кандидати на вільне місце кільцями (радіус, точки): центр, потім кільця через `step` мм,
    на кожному кільці точки через ~`step` мм. Перший вільний = найближчий до центру."""
    yield 0.0, [center]
    r = step
    while True:
        n = max(int(2 * math.pi * r / step), 1)
        angles = (2 * math.pi * i / n for i in range(n))
        ring = [BoardPoint(center.x + r * math.cos(a), center.y + r * math.sin(a)) for a in angles]
        yield r, ring
        r += step


def _clearance(point: BoardPoint, taken: list[BoardPoint]) -> float:
    """Відстань від point до найближчої фігурки з taken, мм; без фігурок — нескінченність."""
    return min((point.distance_to(q) for q in taken), default=math.inf)


def supply_zone_of(cats: list[BoardPoint], gap_mm: float, margin_mm: float) -> BoardRect | None:
    """Зона запасу за котами ліворуч від дошки: найбільша група (сусіди не далі за gap_mm),
    прямокутник навколо неї, ширший на margin_mm з кожного боку й обрізаний краєм дошки (x = 0).
    Без котів — None."""
    groups: list[list[BoardPoint]] = []
    rest = list(cats)
    while rest:
        group = [rest.pop()]
        for cat in group:  # група росте під час обходу: сусіди, їхні сусіди, ...
            group += [q for q in rest if q.distance_to(cat) <= gap_mm]
            rest = [q for q in rest if q.distance_to(cat) > gap_mm]
        groups.append(group)
    if not groups:
        return None
    largest = max(groups, key=len)
    xs, ys = [p.x for p in largest], [p.y for p in largest]
    return BoardRect(
        min(xs) - margin_mm, min(ys) - margin_mm, min(max(xs) + margin_mm, 0), max(ys) + margin_mm
    )


def create_move_planner(cfg: dict, board: Board, board_map: BoardMap) -> MovePlanner:
    """MovePlanner з config, що читає board_map. board.score_track_mm порожній або без значення —
    жетон рахунку не рухається; інакше рівно game.win_points + 1 точка (клітинки 0..win_points),
    інша довжина — FatalError."""
    raw_track = cfg["board"].get("score_track_mm") or []
    cells = cfg["game"]["win_points"] + 1
    if raw_track and len(raw_track) != cells:
        raise FatalError(
            f"board.score_track_mm: expected {cells} points (0..{cells - 1}), got {len(raw_track)}"
        )
    track = [BoardPoint(float(x), float(y)) for x, y in raw_track]
    return MovePlanner(
        board,
        board_map,
        track,
        create_finger_geometry(cfg),
        cfg["robot"]["plan_margin_mm"],
        cfg["robot"]["plan_spot_step_mm"],
        cfg["robot"]["grasp_yaw_step_deg"],
        cfg["vision"]["merge_mm"],
        cfg["supply"]["spacing_mm"],
        cfg["supply"]["surface_mm"],
    )
