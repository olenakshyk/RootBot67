"""Рука: XArm (справжня, через xArm SDK) і MockArm (без робота, рухи пишуться в лог).

create_arm(cfg) обирає за config: robot.mock.
Решта коду знає лише Protocol Arm, а не конкретний клас,
тож справжня рука підставляється без змін в Orchestrator і Manipulator.

Рухи — за кутами суглобів (градуси), записаними під час навчання (freedrive): передбачувано,
без оберненої кінематики. Перевірити руку й перший рух: scripts/check_arm.py.
"""

import ipaddress
import logging
from typing import Any, Protocol

from rootbot.common.errors import FatalError, TemporaryError

log = logging.getLogger(__name__)

JOINTS = 7  # xArm 7

# xArm SDK: режими й стан (set_mode / set_state)
MODE_POSITION = 0  # звичайні рухи з коду
MODE_FREEDRIVE = 2  # рука вільна, її ведуть руками (навчання поз)
STATE_READY = 0
CODE_WAIT_TIMEOUT = 100  # APIState.WAIT_FINISH_TIMEOUT: рух не завершився за timeout
COLLISION_SENSITIVITY_MAX = 5  # шкала контролера 0..5


class ArmError(RuntimeError):
    """Рука не виконала команду: ненульовий код SDK або помилка контролера."""


class Arm(Protocol):
    """Що вміє будь-яка рука (XArm, MockArm, фейк у тестах). Розширюється разом з Manipulator."""

    def home(self) -> None: ...

    def joints(self) -> list[float]: ...

    def move_joints(self, joints: list[float], speed_deg_s: float | None = None) -> None: ...

    def close(self) -> None: ...


class MockArm:
    """Рука без робота: нічого не рухає, лише пише в лог і пам'ятає кути."""

    def __init__(self) -> None:
        self._joints = [0.0] * JOINTS

    def home(self) -> None:
        log.info("MockArm: home")

    def joints(self) -> list[float]:
        return list(self._joints)

    def move_joints(self, joints: list[float], speed_deg_s: float | None = None) -> None:
        log.info(f"MockArm: move_joints {joints}")
        self._joints = list(joints)

    def close(self) -> None:
        pass


class XArm:
    """Справжня рука через xarm.wrapper.XArmAPI (кути в градусах).

    Кожна команда SDK повертає код; ненульовий — ArmError з кодом помилки контролера.
    home_joints None — додому не їздити (поза ще не навчена): краще стояти, ніж їхати навмання.
    move_timeout_s — скільки чекати кінця руху; довше — ArmError, а не вічне очікування.

    При старті задає контролеру налаштування з конфігу (None — лишити, як у контролері):
    tcp_offset — точка інструмента від фланця [x, y, z (мм), roll, pitch, yaw (градуси)];
    tcp_load — вага (кг) і центр мас (мм від фланця) захвату з камерою;
    collision_sensitivity — 0..5 (0 вимикає виявлення зіткнень);
    walls_mm — віртуальні стіни (safety boundary): кінець руки не виходить за {x, y, z: [min, max]}.
    У пам'ять контролера не зберігаються (save_conf не викликається): після перезавантаження
    контролера їх знову задає код.
    """

    def __init__(
        self,
        api: Any,
        *,
        speed_deg_s: float,
        acc_deg_s2: float,
        move_timeout_s: float,
        home_joints: list[float] | None = None,
        tcp_offset: list[float] | None = None,
        tcp_load: dict | None = None,
        collision_sensitivity: int | None = None,
        walls_mm: dict[str, list[float]] | None = None,
    ) -> None:
        self.api = api
        self.speed_deg_s = speed_deg_s
        self.acc_deg_s2 = acc_deg_s2
        self.move_timeout_s = move_timeout_s
        self.home_joints = home_joints
        if api.error_code:
            raise ArmError(
                f"xArm controller error {api.error_code}: clear it in xArm Studio and retry"
            )
        self._configure(tcp_offset, tcp_load, collision_sensitivity, walls_mm)
        self._call("motion_enable", enable=True)
        self._set_mode(MODE_POSITION)

    def joints(self) -> list[float]:
        """Поточні кути суглобів, градуси."""
        angles = self._call("get_servo_angle", is_radian=False)
        return [float(a) for a in angles[:JOINTS]]

    def tcp_pose(self) -> list[float]:
        """Поточна поза кінця руки: x, y, z (мм), roll, pitch, yaw (градуси), система основи."""
        pose = self._call("get_position", is_radian=False)
        return [float(p) for p in pose[:6]]

    def inverse_kinematics(self, pose: list[float]) -> list[float]:
        """Кути суглобів для пози кінця руки (обчислює контролер, рука не рухається)."""
        angles = self._call(
            "get_inverse_kinematics", pose, input_is_radian=False, return_is_radian=False
        )
        return [float(a) for a in angles[:JOINTS]]

    def payload_kg(self) -> float:
        """Вантаж на кінці руки з налаштувань контролера (TCP payload), кг."""
        return float(self.api.tcp_load[0])

    def move_joints(self, joints: list[float], speed_deg_s: float | None = None) -> None:
        """Рух у кути суглобів (градуси); повертається, коли рука стала (ArmError за тайм-аутом)."""
        if len(joints) != JOINTS:
            raise ValueError(f"expected {JOINTS} joint angles, got {len(joints)}")
        speed = speed_deg_s or self.speed_deg_s
        log.info(f"XArm: move_joints {[round(j, 1) for j in joints]} at {speed} deg/s")
        self._call(
            "set_servo_angle",
            angle=list(joints),
            speed=speed,
            mvacc=self.acc_deg_s2,
            wait=True,
            timeout=self.move_timeout_s,
            is_radian=False,
        )

    def home(self) -> None:
        if self.home_joints is None:
            log.warning("XArm: robot.home_joints_deg is not set, staying in place")
            return
        self.move_joints(self.home_joints)

    def freedrive(self, on: bool) -> None:
        """Freedrive: руку можна вести руками (навчання поз). Вимкнути перед рухами з коду."""
        log.info(f"XArm: freedrive {'on' if on else 'off'}")
        self._set_mode(MODE_FREEDRIVE if on else MODE_POSITION)

    def close(self) -> None:
        self.api.disconnect()

    def _configure(
        self,
        tcp_offset: list[float] | None,
        tcp_load: dict | None,
        collision_sensitivity: int | None,
        walls_mm: dict[str, list[float]] | None,
    ) -> None:
        """Налаштування контролера з конфігу; set_state(0) після них робить _set_mode."""
        if tcp_offset is not None:
            if len(tcp_offset) != 6:
                raise ValueError(f"robot.tcp_offset: expected 6 values, got {len(tcp_offset)}")
            log.info(f"XArm: TCP offset {tcp_offset}")
            self._call("set_tcp_offset", list(tcp_offset), is_radian=False)
        if tcp_load is not None:
            weight, center = tcp_load["weight_kg"], list(tcp_load["center_mm"])
            log.info(f"XArm: TCP load {weight} kg at {center} mm")
            self._call("set_tcp_load", weight, center)
        if collision_sensitivity is not None:
            if not 0 <= collision_sensitivity <= COLLISION_SENSITIVITY_MAX:
                raise ValueError(
                    f"robot.collision_sensitivity: expected 0..{COLLISION_SENSITIVITY_MAX}, "
                    f"got {collision_sensitivity}"
                )
            log.info(f"XArm: collision sensitivity {collision_sensitivity}")
            self._call("set_collision_sensitivity", collision_sensitivity)
        if walls_mm is not None:
            (x_min, x_max), (y_min, y_max), (z_min, z_max) = (walls_mm[k] for k in "xyz")
            log.info(
                f"XArm: virtual walls x {x_min}..{x_max}, y {y_min}..{y_max}, z {z_min}..{z_max}"
            )
            self._call("set_reduced_tcp_boundary", [x_max, x_min, y_max, y_min, z_max, z_min])
            self._call("set_fence_mode", True)
            # стіни рахуються від точки TCP: з нульовим офсетом це фланець, а не пальці захвату
            offset = tcp_offset if tcp_offset is not None else getattr(self.api, "tcp_offset", None)
            if offset is not None and not any(offset[:3]):
                log.warning(
                    "XArm: TCP offset is zero, so virtual walls stop the flange, not the gripper "
                    "fingers: set robot.tcp_offset or the TCP offset in xArm Studio"
                )

    def _set_mode(self, mode: int) -> None:
        self._call("set_mode", mode)
        self._call("set_state", STATE_READY)

    def _call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Виклик SDK з перевіркою коду. Повертає дані, якщо SDK віддає (code, data)."""
        result = getattr(self.api, name)(*args, **kwargs)
        code, data = result if isinstance(result, tuple) else (result, None)
        if code == CODE_WAIT_TIMEOUT:
            raise ArmError(f"xArm {name}: the motion did not finish in {self.move_timeout_s} s")
        if code != 0:
            raise ArmError(
                f"xArm {name} failed: code {code}, "
                f"controller error {self.api.error_code}, warning {self.api.warn_code}"
            )
        return data


def create_arm(cfg: dict) -> Arm:
    r = cfg["robot"]
    if r.get("mock", False):
        return MockArm()
    try:
        ipaddress.ip_address(r["ip"])
    except ValueError as e:
        raise FatalError(
            f"robot.ip {r['ip']!r} is not an IP address: set it in config/local.yaml"
        ) from e
    try:
        from xarm.wrapper import XArmAPI  # optional dependency (robot)
    except ImportError as e:
        raise FatalError(
            "xarm-python-sdk is not installed: pip install -e '.[robot]', or set robot.mock: true"
        ) from e
    api = XArmAPI(r["ip"], is_radian=False)
    if not api.connected:
        raise TemporaryError(
            f"xArm at {r['ip']} does not answer: Ethernet cable, laptop IP 192.168.1.x?"
        )
    try:
        return XArm(
            api,
            speed_deg_s=r["joint_speed_deg_s"],
            acc_deg_s2=r["joint_acc_deg_s2"],
            move_timeout_s=r["move_timeout_s"],
            home_joints=r.get("home_joints_deg"),
            tcp_offset=r.get("tcp_offset"),
            tcp_load=r.get("tcp_load"),
            collision_sensitivity=r.get("collision_sensitivity"),
            walls_mm=r["workspace_mm"] if r.get("virtual_walls") else None,
        )
    except ArmError as e:
        api.disconnect()
        raise TemporaryError(str(e)) from e
    except ValueError as e:
        api.disconnect()
        raise FatalError(str(e)) from e
