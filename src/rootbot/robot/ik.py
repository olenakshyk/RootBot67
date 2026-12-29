"""Обернена кінематика (IK): поза кінця руки -> кути суглобів, за окремим інтерфейсом.

Решта коду знає лише Protocol InverseKinematics: зараз IK рахує контролер xArm (ControllerIK),
потім можна підставити власний розрахунок з вибором серед кількох розв'язків.
XArm перевіряє нею кожну позу до руху: недосяжна поза — помилка, рука не рухається.
"""

from typing import Any, Protocol

from rootbot.common.types import Pose

JOINTS = 7  # xArm 7


class InverseKinematics(Protocol):
    def solve(self, pose: Pose) -> list[float] | None:
        """Кути суглобів (градуси) для пози TCP у системі основи; None — поза недосяжна."""
        ...


class ControllerIK:
    """IK контролера xArm (get_inverse_kinematics): рука не рухається, лише рахує."""

    def __init__(self, api: Any) -> None:
        self.api = api  # xarm.wrapper.XArmAPI з is_radian=False

    def solve(self, pose: Pose) -> list[float] | None:
        code, angles = self.api.get_inverse_kinematics(
            list(pose.to_xyz_rpy()), input_is_radian=False, return_is_radian=False
        )
        if code != 0 or angles is None:
            return None
        return [float(a) for a in angles[:JOINTS]]
