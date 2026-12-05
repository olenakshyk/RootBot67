"""Захват за камерою: подивитися згори, знайти фігурку моделлю, підійти ближче, взяти, поставити.

Без hand-eye і intrinsics: камера на руці дивиться вниз, і в «позі огляду» (інструмент униз,
кінчики на look_clearance_mm над підлогою, той самий yaw) точка дошки під пікселем (u, v) лежить
на сталому зсуві від фланця: зсув = A @ (u, v) + c (мм, система бази). A і c - «площина камери»
(CameraPlane), калібрується один раз: воїна центрують пальцями (закритий захват сам ставить його
по центру), далі рука сама знімає його з кількох зсувів (calibrate).

Підлогу (robot.floor_z_mm) перевіряє сама рука на кожному русі; тут лише висоти над нею:
огляд - look_clearance_mm, захват - grasp_above_floor_mm. Межі зони - Workspace до кожного руху.
Кожен кадр огляду з рамками зберігається в debug_dir: видно, що бачила модель.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from rootbot.common.types import BoardPoint, Faction, PieceKind
from rootbot.robot.arm import Arm
from rootbot.robot.gripper import Gripper
from rootbot.robot.transforms import BoardToRobot, fit
from rootbot.robot.workspace import Workspace
from rootbot.vision.board_detector import BoardDetector
from rootbot.vision.piece_detector_model import PieceBox, PieceDetectorModel

log = logging.getLogger(__name__)

XY = tuple[float, float]


class PickError(RuntimeError):
    """Фігурку не знайдено, не взято або рух відхилено."""


@dataclass(frozen=True)
class CameraPlane:
    """Піксель кадру в позі огляду -> зсув точки дошки від фланця, мм: A @ (u, v) + c."""

    a: tuple[float, float, float, float]  # A по рядках
    c: tuple[float, float]
    look_z_mm: float  # z фланця в позі огляду, для якої калібровано
    yaw_deg: float
    residual_mm: float = 0.0

    def offset(self, u: float, v: float) -> XY:
        a11, a12, a21, a22 = self.a
        return a11 * u + a12 * v + self.c[0], a21 * u + a22 * v + self.c[1]

    def pixel(self, dx: float, dy: float) -> XY:
        """Обернене: де на кадрі точка зі зсувом (dx, dy) від фланця."""
        a = np.array(self.a).reshape(2, 2)
        u, v = np.linalg.solve(a, [dx - self.c[0], dy - self.c[1]])
        return float(u), float(v)


def fit_plane(pixels: list[XY], offsets: list[XY]) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Найменші квадрати для зсув = A @ піксель + c (6 невідомих, треба 3+ точки не на прямій)."""
    if len(pixels) < 3:
        raise PickError(f"camera calibration needs 3+ detections, got {len(pixels)}")
    m = np.array([[u, v, 1.0] for u, v in pixels])
    target = np.array(offsets)
    sol, *_ = np.linalg.lstsq(m, target, rcond=None)  # (3, 2)
    a, c = sol[:2].T, sol[2]
    residuals = [float(np.linalg.norm(a @ p + c - t)) for p, t in zip(pixels, target, strict=True)]
    return a, c, residuals


def save_plane(plane: CameraPlane, path: Path) -> None:
    data = asdict(plane)
    data["a"], data["c"] = list(plane.a), list(plane.c)
    data["date"] = datetime.now().isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"camera_plane": data}, sort_keys=False), encoding="utf-8")


def load_plane(path: Path) -> CameraPlane | None:
    if not path.exists():
        return None
    d = yaml.safe_load(path.read_text(encoding="utf-8"))["camera_plane"]
    return CameraPlane(
        tuple(d["a"]), tuple(d["c"]), d["look_z_mm"], d["yaw_deg"], d.get("residual_mm", 0.0)
    )


@dataclass(frozen=True)
class Seen:
    box: PieceBox
    xy: XY  # центр рамки в системі бази, мм


@dataclass(frozen=True)
class PickSettings:
    look_clearance_mm: float = 120.0  # кінчики над підлогою в позі огляду
    grasp_above_floor_mm: float = 6.0  # фланець над підлогою при захваті
    descend_speed_mm_s: float = 20.0
    move_speed_mm_s: float = 50.0
    open_position: float = 1.0
    # закрити лише до цього, не до 0.0: повне закриття стискає щосили й фігурка вилітає (03.12).
    # Значення «пальці торкнулися воїна» міряють слайдером гріппера; тут трохи менше за нього.
    close_position: float = 0.15
    empty_below: float = 0.03  # гріппер закрився майже до кінця: нічого не взяв
    settle_s: float = 0.6  # пауза перед кадром (рука стала, камера встигла)
    calib_step_mm: float = 25.0  # крок сітки калібрування камери навколо «воїн у центрі кадру»
    shift_mm: float = 30.0  # зсув руки для оцінки A за зсувом малюнка дошки
    # частки кадру x0, x1, y0, y1: тут пальці гріппера (модель бачить у них фігурки), без рамок
    finger_zone: tuple[float, float, float, float] = (0.50, 0.76, 0.70, 1.0)
    # де на кадрі кінчики пальців (частки, можуть бути за краєм кадру): перша оцінка c
    fingertip_px: tuple[float, float] = (0.62, 1.05)

    @classmethod
    def from_cfg(cls, cfg: dict) -> PickSettings:
        raw = dict(cfg.get("robot", {}).get("visual_pick") or {})
        if "finger_zone" in raw:
            raw["finger_zone"] = tuple(raw["finger_zone"])
        return cls(**raw)


class VisualPicker:
    def __init__(
        self,
        arm: Arm,
        gripper: Gripper,
        camera,
        model: PieceDetectorModel,
        board_detector: BoardDetector | None,
        workspace: Workspace,
        settings: PickSettings,
        plane: CameraPlane | None = None,
        board: BoardToRobot | None = None,
        debug_dir: Path | None = None,
    ) -> None:
        floor = getattr(arm, "floor_z_mm", None)
        if floor is None:
            raise PickError("robot.floor_z_mm is not set: measure the floor first")
        self.arm, self.gripper, self.camera, self.model = arm, gripper, camera, model
        self.board_detector, self.workspace, self.s = board_detector, workspace, settings
        self.floor = float(floor)
        self.plane, self.board, self.debug_dir = plane, board, debug_dir
        self.frame_size = (1280, 720)  # оновлюється з кожного кадру
        self._shot = 0

    # --- рухи ---
    @property
    def look_z(self) -> float:
        return self.plane.look_z_mm if self.plane else self.floor + self.s.look_clearance_mm

    @property
    def yaw(self) -> float:
        return self.plane.yaw_deg if self.plane else self.arm.tcp_pose()[5]

    def _move(self, pose: list[float], speed: float) -> None:
        reason = self.workspace.refusal(self.arm.tcp_pose(), pose)
        if reason:
            raise PickError(f"refused: {reason}")
        self.arm.move_pose(pose, speed)

    def go_look(self, xy: XY) -> None:
        """Поза огляду над xy: спершу вгору (якщо нижче), далі по x, y на висоті огляду."""
        pose = self.arm.tcp_pose()
        yaw = self.yaw
        if pose[2] < self.look_z - 0.5:
            self._move([pose[0], pose[1], self.look_z, *pose[3:]], self.s.descend_speed_mm_s)
        self._move([xy[0], xy[1], self.look_z, 180.0, 0.0, yaw], self.s.move_speed_mm_s)

    # --- зір ---
    def snap(self, tag: str, detect: bool = True) -> tuple[np.ndarray, list[PieceBox]]:
        time.sleep(self.s.settle_s)
        frame = self.camera.capture()
        self.frame_size = (frame.shape[1], frame.shape[0])
        boxes = []
        if detect:
            boxes = [b for b in self.model.detect([frame])[0] if not self._on_fingers(b, frame)]
        self._save(frame, boxes, tag)
        return frame, boxes

    def _on_fingers(self, box: PieceBox, frame: np.ndarray) -> bool:
        h, w = frame.shape[:2]
        x0, x1, y0, y1 = self.s.finger_zone
        cx, cy = (box.x1 + box.x2) / 2 / w, (box.y1 + box.y2) / 2 / h
        return x0 <= cx <= x1 and y0 <= cy <= y1

    def center_offset(self) -> XY:
        """Зсув від фланця до точки дошки в центрі кадру."""
        w, h = self.frame_size
        return self.plane.offset(w / 2, h * 0.4)

    def see(self, xy: XY, tag: str = "look") -> list[Seen]:
        """Подивитися на точку xy так, щоб вона була в центрі кадру (під фланцем її ховають пальці):
        усі знайдені фігурки з координатами в базі (потрібна CameraPlane)."""
        if self.plane is None:
            raise PickError("camera is not calibrated: run the camera calibration first")
        ox, oy = self.center_offset()
        self.go_look((xy[0] - ox, xy[1] - oy))
        fx, fy = self.arm.tcp_pose()[:2]
        _, boxes = self.snap(tag)
        seen = []
        for b in boxes:
            dx, dy = self.plane.offset((b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2)
            seen.append(Seen(b, (fx + dx, fy + dy)))
        return seen

    def locate(
        self,
        near: XY,
        faction: Faction | None,
        kind: PieceKind = PieceKind.WARRIOR,
        max_dist_mm: float = 80.0,
    ) -> XY:
        """Фігурка потрібного виду, найближча до near: огляд, потім ще раз прямо над нею."""
        xy = near
        for tag in ("locate", "refine"):
            found = [
                s
                for s in self.see(xy, tag)
                if s.box.kind == kind and (faction is None or s.box.faction == faction)
            ]
            if not found:
                raise PickError(f"no {kind.value} of {faction} seen near {near} ({tag})")
            best = min(found, key=lambda s: math.dist(s.xy, xy))
            if math.dist(best.xy, near) > max_dist_mm:
                raise PickError(f"nearest {kind.value} is {math.dist(best.xy, near):.0f} mm away")
            xy = best.xy
        return xy

    # --- захват ---
    def pick(self, xy: XY) -> float:
        """Взяти фігурку в xy (центр фігурки, база). Повертає позицію гріппера."""
        self.gripper.set_position(self.s.open_position)
        self.go_look(xy)
        z = self.floor + self.s.grasp_above_floor_mm
        self._move([xy[0], xy[1], z, 180.0, 0.0, self.yaw], self.s.descend_speed_mm_s)
        held = self.gripper.set_position(self.s.close_position)
        self._move([xy[0], xy[1], self.look_z, 180.0, 0.0, self.yaw], self.s.descend_speed_mm_s)
        if held <= self.s.close_position + self.s.empty_below:
            raise PickError(f"nothing in the gripper (closed to {held:.3f})")
        return held

    def place(self, xy: XY) -> None:
        self.go_look(xy)
        z = self.floor + self.s.grasp_above_floor_mm + 1.0
        self._move([xy[0], xy[1], z, 180.0, 0.0, self.yaw], self.s.descend_speed_mm_s)
        self.gripper.set_position(self.s.open_position)
        self._move([xy[0], xy[1], self.look_z, 180.0, 0.0, self.yaw], self.s.descend_speed_mm_s)

    def move_piece(self, source: XY, target: XY, faction: Faction | None) -> str:
        at = self.locate(source, faction)
        held = self.pick(at)
        self.place(target)
        name = faction.value if faction else "piece"
        return f"moved {name} from {fmt(at)} to {fmt(target)} (gripper {held:.2f})"

    # --- калібрування камери ---
    def estimate_a(self, x: float, y: float, look_z: float, yaw: float) -> np.ndarray:
        """A з того, як зсувається малюнок дошки, коли рука зсувається на shift_mm по x і по y
        (фазова кореляція, без моделі). Статична точка: A @ (p' - p) = -зсув руки."""
        d = self.s.shift_mm
        shots = []
        for dx, dy in ((0, 0), (d, 0), (0, d)):
            self._move([x + dx, y + dy, look_z, 180.0, 0.0, yaw], self.s.move_speed_mm_s)
            frame, _ = self.snap(f"shift_{dx:.0f}_{dy:.0f}", detect=False)
            shots.append(self._gray_top(frame))
        sx = image_shift(shots[0], shots[1])
        sy = image_shift(shots[0], shots[2])
        s = np.array([sx, sy]).T  # стовпці: зсув кадру для руки +x, +y
        a = -d * np.linalg.inv(s)
        self._move([x, y, look_z, 180.0, 0.0, yaw], self.s.move_speed_mm_s)
        log.info(f"camera A from board shift: {a.round(4).tolist()} (shifts {sx}, {sy})")
        return a

    def _gray_top(self, frame: np.ndarray) -> np.ndarray:
        """Сірий кадр без нижньої смуги з пальцями (вони рухаються разом з камерою)."""
        h = frame.shape[0]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return gray[: int(h * self.s.finger_zone[2])]

    def _find_c(
        self,
        a: np.ndarray,
        c_guess: np.ndarray,
        warrior: XY,
        look_z: float,
        yaw: float,
        faction: Faction | None,
    ) -> np.ndarray:
        """c з одного кадру, де видно воїна: c = (воїн - фланець) - A @ піксель. Спершу кадр,
        де воїн мав би бути в центрі (за c_guess), далі спіраль кроком у пів кадру."""
        w, h = self.frame_size
        half = np.abs(a @ np.array([w / 2, h / 2]))  # пів кадру в мм (по осях бази, грубо)
        center = a @ np.array([w / 2, h * 0.4]) + c_guess
        base = np.array(warrior) - center
        rings = [(0, 0)] + [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]
        for i, j in rings:
            f = base + np.array([i * half[0], j * half[1]])
            self._move([f[0], f[1], look_z, 180.0, 0.0, yaw], self.s.move_speed_mm_s)
            _, boxes = self.snap(f"search_{i}_{j}")
            found = self._warriors(boxes, faction)
            if len(found) == 1:
                b = found[0]
                p = np.array([(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2])
                return np.array(warrior) - f - a @ p
        raise PickError("calibration: the warrior was not seen from any search position")

    @staticmethod
    def _warriors(boxes: list[PieceBox], faction: Faction | None) -> list[PieceBox]:
        return [
            b
            for b in boxes
            if b.kind == PieceKind.WARRIOR and (faction is None or b.faction == faction)
        ]

    def calibrate(self, faction: Faction | None = None) -> CameraPlane:
        """Воїн уже по центру під пальцями (закритий гріппер поставив його); інших фігурок ближче
        ~15 см бути не повинно. Рука відкриває пальці, піднімається в позу огляду, міряє A за зсувом
        малюнка дошки, ставить воїна в центр кадру й знімає його з сітки 3x3 навколо; з пар
        «піксель - зсув від фланця» виходить CameraPlane (A і c, найменші квадрати)."""
        x, y, _, _, _, yaw = self.arm.tcp_pose()
        self.gripper.set_position(self.s.open_position)
        self.plane = None
        look_z = self.floor + self.s.look_clearance_mm
        pose = self.arm.tcp_pose()
        self._move([pose[0], pose[1], look_z, *pose[3:]], self.s.descend_speed_mm_s)
        a = self.estimate_a(x, y, look_z, yaw)
        w, h = self.frame_size
        tip = np.array([self.s.fingertip_px[0] * w, self.s.fingertip_px[1] * h])
        c = self._find_c(a, -a @ tip, (x, y), look_z, yaw, faction)
        to_center = a @ np.array([w / 2, h * 0.4]) + c  # зсув від фланця до центру кадру
        bx, by = x - to_center[0], y - to_center[1]  # фланець, з якого воїн у центрі кадру
        step = self.s.calib_step_mm
        pixels, offsets = [], []
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                fx, fy = bx + i * step, by + j * step
                self._move([fx, fy, look_z, 180.0, 0.0, yaw], self.s.move_speed_mm_s)
                _, boxes = self.snap(f"calib_{i}_{j}")
                warriors = self._warriors(boxes, faction)
                if len(warriors) != 1:
                    log.warning(f"calibration {i},{j}: {len(warriors)} warriors seen, skipped")
                    continue
                b = warriors[0]
                pixels.append(((b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2))
                offsets.append((x - fx, y - fy))  # воїн відносно фланця
        a, c, residuals = fit_plane(pixels, offsets)
        self.plane = CameraPlane(
            (float(a[0, 0]), float(a[0, 1]), float(a[1, 0]), float(a[1, 1])),
            (float(c[0]), float(c[1])),
            look_z,
            yaw,
            max(residuals),
        )
        self._move([x, y, look_z, 180.0, 0.0, yaw], self.s.move_speed_mm_s)
        log.info(f"camera plane: {len(pixels)} points, max residual {max(residuals):.1f} mm")
        return self.plane

    # --- дошка ---
    def locate_board(self, looks: list[XY], grid: int = 5) -> BoardToRobot:
        """Огляди над кількома точками: на кожному кадрі дошка (гомографія) + CameraPlane дають пари
        «мм дошки - база»; з усіх пар - поза дошки в базі (подібність, як transforms.fit)."""
        if self.board_detector is None:
            raise PickError("no board detector")
        board_pts, tips = [], []
        for n, xy in enumerate(looks):
            self.go_look(xy)
            fx, fy = self.arm.tcp_pose()[:2]
            frame, _ = self.snap(f"board_{n}")
            found = self.board_detector.find(frame)
            if found is None:
                log.warning(f"board look {n}: board not found")
                continue
            h, w = frame.shape[:2]
            for u in np.linspace(0.1, 0.9, grid) * w:
                for v in np.linspace(0.1, 0.75, grid) * h:  # без нижньої смуги з пальцями
                    p = found.to_board_mm(float(u), float(v))
                    dx, dy = self.plane.offset(float(u), float(v))
                    board_pts.append(p)
                    tips.append(np.array([fx + dx, fy + dy, self.floor]))
        if len(board_pts) < 2 * grid:
            raise PickError("board seen on too few looks")
        tf, residuals = fit(board_pts, tips, 0.0)
        self.board = tf
        log.info(f"board from camera: {len(board_pts)} points, max residual {max(residuals):.1f}")
        return tf

    def clearing_xy(self, center_mm: list[float]) -> XY:
        if self.board is None:
            raise PickError("board position unknown: run 'locate board' first")
        return self.board.to_robot(BoardPoint(*center_mm))

    # --- налагодження ---
    def _save(self, frame: np.ndarray, boxes: list[PieceBox], tag: str) -> None:
        if self.debug_dir is None:
            return
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        img = frame.copy()
        for b in boxes:
            cv2.rectangle(img, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (0, 0, 255), 2)
            label = f"{b.faction.value if b.faction else ''} {b.kind.value} {b.confidence:.2f}"
            cv2.putText(img, label, (int(b.x1), int(b.y1) - 4), 0, 0.5, (0, 0, 255), 1)
        self._shot += 1
        cv2.imwrite(str(self.debug_dir / f"{self._shot:03d}_{tag}.jpg"), img)


def image_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """На скільки пікселів зсунувся малюнок з кадру a в кадр b (фазова кореляція)."""
    window = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(a, b, window)
    return float(dx), float(dy)


def fmt(xy: XY) -> str:
    return f"({xy[0]:.0f}, {xy[1]:.0f})"
