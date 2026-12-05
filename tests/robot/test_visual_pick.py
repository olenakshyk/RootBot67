"""Захват за камерою на симуляції: камера «бачить» текстуру дошки під MockArm за відомими A, c,
модель «бачить» воїнів там, де вони є. Калібрування має знайти ці A, c, а захват - воїна."""

import math

import cv2
import numpy as np
import pytest

from rootbot.common.types import Faction, PieceKind
from rootbot.robot.arm import MockArm
from rootbot.robot.visual_pick import (
    CameraPlane,
    PickError,
    PickSettings,
    VisualPicker,
    fit_plane,
    image_shift,
)
from rootbot.robot.workspace import Workspace
from rootbot.vision.piece_detector_model import PieceBox

W, H = 640, 360  # менший кадр - швидші тести
TRUE_A = np.array([[0.02, -0.32], [-0.31, -0.03]])  # мм на піксель, поворот камери ~90°
TRUE_C = np.array([210.0, 95.0])  # мм: кінчики пальців (зсув 0) поза кадром, як на руці
FLOOR = 100.0
WS = Workspace(x=(-1000, 1000), y=(-1000, 1000), z=(FLOOR, 600))
ORIGIN, K = np.array([-200.0, -600.0]), 2.0  # текстура: (r - ORIGIN) * K пікселів
TEXTURE = cv2.GaussianBlur(
    np.random.default_rng(0).integers(0, 255, (2400, 2400), dtype=np.uint8), (0, 0), 3
)


def pixel_of(point, flange):
    return np.linalg.solve(TRUE_A, np.array(point) - np.array(flange) - TRUE_C)


class SimCamera:
    def __init__(self, arm):
        self.arm = arm

    def capture(self):
        f = np.array(self.arm.tcp_pose()[:2])
        m = np.hstack([K * TRUE_A, (K * (f + TRUE_C - ORIGIN)).reshape(2, 1)])
        img = cv2.warpAffine(TEXTURE, m, (W, H), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


class SimModel:
    def __init__(self, arm, warriors):
        self.arm, self.warriors = arm, warriors  # список [x, y], змінюється при перенесенні

    def detect(self, frames):
        f = self.arm.tcp_pose()[:2]
        boxes = []
        for w in self.warriors:
            u, v = pixel_of(w, f)
            if 0 <= u < W and 0 <= v < H:
                boxes.append(
                    PieceBox(
                        u - 8, v - 8, u + 8, v + 8, Faction.MARQUISE_BOT, PieceKind.WARRIOR, 0.9
                    )
                )
        return [boxes for _ in frames]


class SimGripper:
    """Закриття: тримає воїна, якщо кінчики над ним (у межах 6 мм), інакше закривається до 0."""

    def __init__(self, arm, model):
        self.arm, self.model, self.held, self.pos = arm, model, None, 1.0

    def set_position(self, p):
        x, y = self.arm.tcp_pose()[:2]
        if p < 0.5 and self.held is None:
            near = [w for w in self.model.warriors if math.dist(w, (x, y)) < 6]
            if near:
                self.held = near[0]
                self.model.warriors.remove(near[0])
                self.pos = 0.25
                return self.pos
        if p > 0.5 and self.held is not None:
            self.model.warriors.append([x, y])
            self.held = None
        self.pos = p
        return p

    def get_position(self):
        return self.pos


def setup(warriors, plane=None):
    arm = MockArm(floor_z_mm=FLOOR)
    arm.move_pose([400, 0, FLOOR + 3, 180, 0, 93])
    model = SimModel(arm, [list(w) for w in warriors])
    settings = PickSettings(settle_s=0, fingertip_px=(0.5, 1.2))
    picker = VisualPicker(
        arm, SimGripper(arm, model), SimCamera(arm), model, None, WS, settings, plane=plane
    )
    return picker, model


def test_image_shift_sign():
    a = TEXTURE[:200, :300].astype(np.float32)
    b = np.roll(a, (5, 12), axis=(0, 1))  # малюнок зсунувся на +12 по x, +5 по y
    assert image_shift(a, b) == pytest.approx((12, 5), abs=0.2)


def test_fit_plane_recovers_a_and_c():
    pts = [(10, 20), (300, 40), (150, 200), (500, 300)]
    offs = [tuple(TRUE_A @ p + TRUE_C) for p in pts]
    a, c, res = fit_plane(pts, offs)
    assert np.allclose(a, TRUE_A) and np.allclose(c, TRUE_C) and max(res) < 1e-9


def test_calibration_finds_the_camera(tmp_path):
    picker, _ = setup([(400, 0)])  # воїн під пальцями
    picker.frame_size = (W, H)
    plane = picker.calibrate()
    assert np.allclose(np.array(plane.a).reshape(2, 2), TRUE_A, atol=0.01)
    assert np.allclose(plane.c, TRUE_C, atol=2.0)
    assert plane.residual_mm < 1.0


def test_locate_and_move_a_warrior():
    plane = CameraPlane(tuple(TRUE_A.ravel()), tuple(TRUE_C), FLOOR + 120, 93)
    picker, model = setup([(450, 60), (520, -40)], plane)
    picker.frame_size = (W, H)
    at = picker.locate((455, 50), Faction.MARQUISE_BOT)
    assert math.dist(at, (450, 60)) < 1.0
    picker.move_piece((455, 50), (380, 100), Faction.MARQUISE_BOT)
    assert [380, 100] in [[round(v) for v in w] for w in model.warriors]


def test_pick_of_empty_spot_reports_it():
    plane = CameraPlane(tuple(TRUE_A.ravel()), tuple(TRUE_C), FLOOR + 120, 93)
    picker, _ = setup([], plane)
    with pytest.raises(PickError, match="nothing in the gripper"):
        picker.pick((450, 60))


def test_no_floor_no_picker():
    with pytest.raises(PickError, match="floor"):
        VisualPicker(MockArm(), None, None, None, None, WS, PickSettings())
