"""Точки дошки -> система основи робота.

Поза дошки board_in_base — з огляду (BoardObservation.board_pose, docs/vision.md -> V1).
Система дошки права: X уздовж довгої сторони, Y донизу (до доріжки рахунку), отже Z = X × Y дивиться
в стіл, і «над дошкою» — це від'ємний z (docs/calibration.md -> Системи координат). Щоб ніхто
не передав +50 і не встромив схват у стіл, висоту тут задаємо додатною: height_mm над дошкою.
"""

import math

from rootbot.common.types import BoardPoint, Pose


def board_point_to_pos_in_base(
    point: BoardPoint, board_in_base: Pose, height_mm: float = 0.0
) -> tuple[float, float, float]:
    """Точка дошки (мм) на висоті height_mm над площиною дошки -> x, y, z в системі основи, мм."""
    return board_in_base.apply(point.x, point.y, -height_mm)


def residuals_mm(
    board_in_base: Pose, touched: list[tuple[BoardPoint, tuple[float, float, float]]]
) -> list[float]:
    """Перевірка пози дошки залишками: пари «точка дошки — де кінчик пальців її торкнувся»
    (x, y, z основи, мм; напр. точки, збережені в jog_phone.py). Для кожної пари — відстань між
    точкою дошки, переведеною позою, і точкою дотику, мм. Великі залишки — криві intrinsics
    чи hand-eye (docs/calibration.md -> Перевірка всього ланцюжка)."""
    return [
        math.dist(board_point_to_pos_in_base(point, board_in_base), tip) for point, tip in touched
    ]
