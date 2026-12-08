"""GraspPlanner — як пальцям підійти до фігурки, нікого не зачепивши.

Рішення й обмеження: docs/decisions/0009-collision-map.md.

Перебирає кути й розкриття пальців, проєктує кінчики на дошку (gripper_finger_projection) і питає
CollisionService, чи вони в когось врізаються.
"""

from __future__ import annotations

from rootbot.app.collisions.collision_service import CollisionService
from rootbot.app.collisions.gripper_fingers import FingerGeometry, gripper_finger_projection
from rootbot.app.collisions.map2d import Map2D
from rootbot.app.collisions.piece_on_map import PieceOnMap


class GraspPlanner:
    YAW_STEP_DEG = 10  # крок перебору кутів пальців, коли поворот фігурки невідомий

    def __init__(
        self, collisions: CollisionService, fingers: FingerGeometry, margin_mm: float
    ) -> None:
        self.collisions = collisions
        self.fingers = fingers  # кінчики пальців обраного схвату
        self.margin_mm = margin_mm  # зазор між пальцем і фігуркою, яку тримаємо, чи її сусідом

    def fits(self, map2d: Map2D, piece: PieceOnMap) -> bool:
        """Чи фігурка не перекриває жодної фігурки карти (себе, якщо вона на карті, не рахує)."""
        return not self.collisions.collisions(map2d, [piece.outline()], _self_on(map2d, piece))

    def grasp_yaw(self, map2d: Map2D, piece: PieceOnMap) -> float | None:
        """Перший кут пальців (градуси від осі X дошки), під яким схват можна опустити до
        фігурки, не зачепивши жодної іншої.

        Фігурка може бути на карті (беремо її — сама собі не заважає) або ні (ставимо її).
        None — за будь-якого кута пальці зачіпають сусіда, або фігурка ширша за
        `max_opening_mm`.
        """
        options = [
            (yaw, opening)
            for yaw, opening in self._grasp_options(piece)
            if opening <= self.fingers.max_opening_mm
        ]
        if not options:
            return None
        # два кінчики на кожен варіант: фігури 2i і 2i+1 належать варіанту i
        shapes = [
            finger
            for yaw, opening in options
            for finger in gripper_finger_projection(piece.center, yaw, opening, self.fingers)
        ]
        hits = self.collisions.collisions(map2d, shapes, _self_on(map2d, piece))
        blocked = {hit.shape // 2 for hit in hits}
        free = [yaw for i, (yaw, _) in enumerate(options) if i not in blocked]
        return free[0] if free else None

    def _grasp_options(self, piece: PieceOnMap) -> list[tuple[float, float]]:
        """Кандидати (кут пальців, розкриття) у порядку перебору."""
        margin = 2 * self.margin_mm
        if piece.rotation_deg is None:
            opening = 2 * piece.enclosing_radius_mm + margin
            # пальців два, тож кут 180° — той самий, що 0°
            return [(float(yaw), opening) for yaw in range(0, 180, self.YAW_STEP_DEG)]
        length, width = piece.size_mm
        options = [
            ((piece.rotation_deg + 90) % 180, width + margin),  # поперек ширини
            (piece.rotation_deg % 180, length + margin),  # поперек довжини
        ]
        return sorted(options, key=lambda option: option[1])


def _self_on(map2d: Map2D, piece: PieceOnMap) -> PieceOnMap | None:
    """Сама фігурка, якщо вона на карті (тоді її не рахуємо), інакше None."""
    return piece if piece in map2d.pieces else None
