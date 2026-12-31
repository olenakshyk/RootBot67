"""Рука: XArm (справжня, через xArm SDK) і MockArm (без робота, рухи пишуться в лог).

create_arm(cfg) обирає за config: robot.mock.
Решта коду знає лише Protocol Arm, а не конкретний клас,
тож справжня рука підставляється без змін в Orchestrator і Manipulator.

Рухи:
- move_pose(Pose) — лінійний рух TCP (кінчика схвату) у позу в системі основи: шлях — пряма,
  тож рука не пірнає між позами. Позу до руху перевіряє IK (robot/ik.py): недосяжна —
  UnreachableError, рука не рухається;
- move_joints — у кути суглобів, записані під час навчання (freedrive), напр. home.
Поза фланця (flange_pose) — для камери, яка прикручена до фланця (ADR 0008):
фланець = TCP × обернений TCP offset (tcp_in_arm).
Перевірити руку й перший рух: scripts/check_arm.py.

Безпечне завершення (docs/hardware-and-safety.md -> Безпечне завершення):
- stop(): Ctrl+C, фатальна помилка - рука зупиняється на місці й нікуди не їде;
- lift(): збій кроку, чекаємо людину - лише вгору від поточної пози;
- home(): кінець ходу чи гри - спершу lift(), потім у home повільно.

Підлога (robot.floor_z_mm, після калібрування дошки): жоден рух не веде кінець руки нижче.
move_pose перевіряє цільову позу, move_joints - позу в кінці руху (пряма кінематика контролера),
ДО руху. Дошку дряпати не можна ні за яких умов (рішення 03.12).

Рух чекаємо у власному циклі (_wait_motion), а не через wait=True у SDK: SDK чекає відповідь
у `except:` без типу й ковтає Ctrl+C, тож рука доїжджала рух. Наш цикл спить по POLL_S,
Ctrl+C виходить із move_joints / lift одразу, а викликач робить stop().
"""

import ipaddress
import logging
import time
from typing import Any, Protocol

from rootbot.common.errors import FatalError, TemporaryError
from rootbot.common.types import Pose
from rootbot.robot.ik import JOINTS, ControllerIK, InverseKinematics

log = logging.getLogger(__name__)

# xArm SDK: режими й стан (set_mode / set_state)
MODE_POSITION = 0  # звичайні рухи з коду
MODE_FREEDRIVE = 2  # рука вільна, її ведуть руками (навчання поз)
STATE_READY = 0
STATE_MOVING = 1
STATE_PAUSED = 3  # пауза (напр. з xArm Studio): чекаємо далі
STATE_STOP = 4  # зупинити рух; щоб рухатися знову, потрібен set_state(STATE_READY)
# 5 буває коротко й під час звичайного руху; довше STOPPED_POLLS опитувань поспіль - зупинка
STATE_STOPPED = 5
STOPPED_POLLS = 20

# Очікування руху (_wait_motion): стан і кількість команд беруться з потоку звітів SDK, без запитів
POLL_S = 0.05  # як часто дивимося на стан; Ctrl+C спрацьовує не пізніше
START_GRACE_S = 0.5  # рух, який так і не показав «рухаюсь», вважаємо завершеним після цього часу
CLEAR_WAIT_S = 2.0  # після clean_error чекаємо, поки код помилки в звітах стане 0

COLLISION_SENSITIVITY_MAX = 5  # шкала контролера 0..5
STRAIGHT_UP_TOLERANCE = 0.5  # мм і градуси: шум між двома читаннями пози


class ArmError(RuntimeError):
    """Рука не виконала команду: ненульовий код SDK або помилка контролера."""


def describe_error(code: int) -> str:
    """Код помилки контролера з назвою зі списку SDK: "21 (Kinematic Error: Please re-plan...)"."""
    if not code:
        return str(code)
    try:
        from xarm.core.config.x_code import ControllerErrorCodeMap
    except ImportError:
        return str(code)
    text = ControllerErrorCodeMap.get(code, {}).get("en")
    return f"{code} ({text['title']}: {text['desc']})" if text else str(code)


class BelowFloorError(ArmError):
    """Рух вів би кінець руки нижче robot.floor_z_mm: відхилено до руху."""


def is_straight_up(start: list[float], end: list[float]) -> bool:
    """Чи рух start -> end лише вгору: x, y й орієнтація ті самі (180 і -180 градусів - одне)."""
    shift = [abs(end[i] - start[i]) for i in (0, 1)]
    turn = [abs((end[i] - start[i] + 180) % 360 - 180) for i in (3, 4, 5)]
    return end[2] > start[2] and max(shift + turn) <= STRAIGHT_UP_TOLERANCE


def check_floor(
    pose: list[float], floor_z_mm: float | None, name: str, start: list[float] | None = None
) -> None:
    """BelowFloorError, якщо z пози нижче підлоги (None - підлоги ще немає).

    start - звідки рух: рука, що вже нижче підлоги (після freedrive), може їхати прямо вгору, навіть
    якщо ціль ще нижче підлоги. Убік чи з поворотом - ні: пальці дряпали б дошку."""
    if start is not None and is_straight_up(start, pose):
        return
    if floor_z_mm is not None and pose[2] < floor_z_mm:
        raise BelowFloorError(
            f"{name}: z {pose[2]:.1f} mm is below the floor {floor_z_mm:.1f} mm "
            "(robot.floor_z_mm): refused, the arm did not move"
        )


class UnreachableError(ArmError):
    """Поза поза досяжністю руки (IK не має розв'язку): відхилено до руху."""


class Arm(Protocol):
    """Що вміє будь-яка рука (XArm, MockArm, фейк у тестах). Розширюється разом з Manipulator."""

    floor_z_mm: float | None
    """Підлога (robot.floor_z_mm): кінець руки ніколи не нижче; None - ще не калібровано."""

    def home(self) -> None:
        """Спершу lift(), потім у home на швидкості robot.home_speed_deg_s."""
        ...

    def lift(self) -> None:
        """Вертикально вгору на robot.lift_mm від поточної пози (рух по Z у системі бази, не вище
        robot.workspace_mm.z) на швидкості robot.lift_speed_mm_s. Калібрування дошки не потрібне."""
        ...

    def stop(self) -> None:
        """Зупинитися на місці: перервати поточний рух і нікуди не їхати."""
        ...

    def resume(self) -> None:
        """Після stop() чи помилки контролера: стерти помилку, знову приймати рухи. Сама не їде."""
        ...

    def freedrive(self, on: bool) -> None:
        """Рука вільна (її ведуть руками) або знову тримає позу. Вимкнути перед рухами з коду."""
        ...

    def close(self) -> None:
        """Від'єднатися від руки."""
        ...

    def joints(self) -> list[float]: ...

    def move_joints(self, joints: list[float], speed_deg_s: float | None = None) -> None: ...

    def move_pose(self, pose: Pose, speed_mm_s: float | None = None) -> None:
        """Лінійний рух TCP у позу (система основи); повертається, коли рука стала."""
        ...

    def tcp_pose(self) -> Pose:
        """Поза TCP (кінчика схвату) зараз, система основи."""
        ...

    def tcp_in_arm(self) -> Pose:
        """TCP offset: TCP у системі фланця (tcp_in_base = arm_in_base @ tcp_in_arm)."""
        ...

    def flange_pose(self) -> Pose | None:
        """Поза фланця зараз (arm_in_base, ADR 0008); None — невідома (рука не справжня)."""
        ...

    def inverse_kinematics(self, pose: Pose) -> list[float] | None:
        """Кути суглобів для пози TCP (система основи), без руху; None — рука туди не дістає."""
        ...


class MockArm:
    """Рука без робота: нічого не рухає, лише пише в лог і пам'ятає кути й позу TCP.

    Поза фланця невідома (None): рука нікуди не їде, тож позу дошки з кадрів не рахуємо."""

    def __init__(self, lift_mm: float = 0, floor_z_mm: float | None = None) -> None:
        self._joints = [0.0] * JOINTS
        self.lift_mm = lift_mm
        self.floor_z_mm = floor_z_mm
        self._pose = Pose.from_xyz_rpy(300, 0, 300, 180, 0, 0)

    def home(self) -> None:
        self.lift()
        log.info("MockArm: home")

    def lift(self) -> None:
        log.info(f"MockArm: lift {self.lift_mm} mm")

    def stop(self) -> None:
        log.info("MockArm: stop")

    def resume(self) -> None:
        log.info("MockArm: resume")

    def freedrive(self, on: bool) -> None:
        log.info(f"MockArm: freedrive {'on' if on else 'off'}")

    def close(self) -> None:
        log.info("MockArm: close")

    def joints(self) -> list[float]:
        return list(self._joints)

    def move_joints(self, joints: list[float], speed_deg_s: float | None = None) -> None:
        log.info(f"MockArm: move_joints {joints}")
        self._joints = list(joints)

    def move_pose(self, pose: Pose, speed_mm_s: float | None = None) -> None:
        check_floor(pose.to_xyz_rpy(), self.floor_z_mm, "move_pose", start=self._pose.to_xyz_rpy())
        log.info(f"MockArm: move_pose {fmt_pose(pose)}")
        self._pose = pose

    def tcp_pose(self) -> Pose:
        return self._pose

    def tcp_in_arm(self) -> Pose:
        return Pose.identity()

    def flange_pose(self) -> Pose | None:
        return None

    def inverse_kinematics(self, pose: Pose) -> list[float] | None:
        return self.joints()


class XArm:
    """Справжня рука через xarm.wrapper.XArmAPI (кути в градусах).

    Кожна команда SDK повертає код; ненульовий — ArmError з кодом помилки контролера.
    home_joints None — додому не їздити (поза ще не навчена): краще стояти, ніж їхати навмання.
    lift(): прямий рух кінця руки вгору (set_position, лінійно), не вище max_z_mm.
    move_timeout_s — скільки чекати кінця руху; довше — ArmError, а не вічне очікування.
    ik — чим перевіряти досяжність пози до move_pose; None — IK контролера (ControllerIK).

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
        lift_mm: float,
        lift_speed_mm_s: float,
        lift_acc_mm_s2: float,
        max_z_mm: float,
        home_speed_deg_s: float,
        speed_mm_s: float,
        acc_mm_s2: float,
        move_timeout_s: float,
        home_joints: list[float] | None = None,
        floor_z_mm: float | None = None,
        clear_error: bool = False,
        ik: InverseKinematics | None = None,
        tcp_offset: list[float] | None = None,
        tcp_load: dict | None = None,
        collision_sensitivity: int | None = None,
        walls_mm: dict[str, list[float]] | None = None,
    ) -> None:
        self.api = api
        self.floor_z_mm = floor_z_mm
        self.speed_deg_s = speed_deg_s
        self.acc_deg_s2 = acc_deg_s2
        self.lift_mm = lift_mm
        self.lift_speed_mm_s = lift_speed_mm_s
        self.lift_acc_mm_s2 = lift_acc_mm_s2
        self.max_z_mm = max_z_mm
        self.home_speed_deg_s = home_speed_deg_s
        self.speed_mm_s = speed_mm_s
        self.acc_mm_s2 = acc_mm_s2
        self.ik = ik or ControllerIK(api)
        self.move_timeout_s = move_timeout_s
        self.home_joints = home_joints
        if api.error_code and clear_error:
            log.warning(f"XArm: clearing controller error {describe_error(api.error_code)}")
            self._clear_error()
        if api.error_code:
            raise ArmError(
                f"xArm controller error {describe_error(api.error_code)}: "
                "clear it in xArm Studio and retry"
            )
        self._configure(tcp_offset, tcp_load, collision_sensitivity, walls_mm)
        self._call("motion_enable", enable=True)
        self._set_mode(MODE_POSITION)

    def joints(self) -> list[float]:
        """Поточні кути суглобів, градуси."""
        angles = self._call("get_servo_angle", is_radian=False)
        return [float(a) for a in angles[:JOINTS]]

    def tcp_pose(self) -> Pose:
        """Поточна поза TCP у системі основи (контролер: x, y, z мм, roll, pitch, yaw градуси)."""
        pose = self._call("get_position", is_radian=False)
        return Pose.from_xyz_rpy(*(float(p) for p in pose[:6]))

    def tcp_in_arm(self) -> Pose:
        """TCP offset з контролера (заданий robot.tcp_offset або в xArm Studio)."""
        return Pose.from_xyz_rpy(*(float(v) for v in self.api.tcp_offset[:6]))

    def flange_pose(self) -> Pose:
        """Поза фланця в системі основи: TCP × обернений TCP offset."""
        return self.tcp_pose() @ self.tcp_in_arm().inverse()

    def inverse_kinematics(self, pose: Pose) -> list[float] | None:
        """Кути суглобів для пози TCP за self.ik (рука не рухається); None — розв'язку немає."""
        return self.ik.solve(pose)

    def payload_kg(self) -> float:
        """Вантаж на кінці руки з налаштувань контролера (TCP payload), кг."""
        return float(self.api.tcp_load[0])

    def move_joints(self, joints: list[float], speed_deg_s: float | None = None) -> None:
        """Рух у кути суглобів (градуси); повертається, коли рука стала (ArmError за тайм-аутом)."""
        if len(joints) != JOINTS:
            raise ValueError(f"expected {JOINTS} joint angles, got {len(joints)}")
        if self.floor_z_mm is not None:
            end = self._call(
                "get_forward_kinematics",
                list(joints),
                input_is_radian=False,
                return_is_radian=False,
            )
            check_floor([float(v) for v in end[:6]], self.floor_z_mm, "move_joints")
        speed = speed_deg_s or self.speed_deg_s
        log.info(f"XArm: move_joints {[round(j, 1) for j in joints]} at {speed} deg/s")
        self._call(
            "set_servo_angle",
            angle=list(joints),
            speed=speed,
            mvacc=self.acc_deg_s2,
            wait=False,
            is_radian=False,
        )
        self._wait_motion("move_joints")

    def home(self) -> None:
        """Спершу lift(), потім у home повільно (home_speed_deg_s)."""
        self.lift()
        if self.home_joints is None:
            log.warning("XArm: robot.home_joints_deg is not set, staying in place")
            return
        self.move_joints(self.home_joints, speed_deg_s=self.home_speed_deg_s)

    def lift(self) -> None:
        """Вгору на lift_mm від поточної пози, не вище max_z_mm; орієнтація та x, y ті самі."""
        x, y, z, roll, pitch, yaw = self.tcp_pose().to_xyz_rpy()
        target_z = min(z + self.lift_mm, self.max_z_mm)
        if target_z <= z:
            log.info(f"XArm: lift skipped, z {z:.0f} mm is already at the limit {self.max_z_mm}")
            return
        log.info(f"XArm: lift z {z:.0f} -> {target_z:.0f} mm at {self.lift_speed_mm_s} mm/s")
        self.move_pose(Pose.from_xyz_rpy(x, y, target_z, roll, pitch, yaw), self.lift_speed_mm_s)

    def move_pose(self, pose: Pose, speed_mm_s: float | None = None) -> None:
        """Лінійний рух TCP у позу (система основи); повертається, коли рука стала.

        До руху: UnreachableError, якщо IK не має розв'язку; BelowFloorError нижче підлоги.
        ArmError за тайм-аутом."""
        if self.ik.solve(pose) is None:
            raise UnreachableError(f"no IK for {fmt_pose(pose)}: refused, the arm did not move")
        x, y, z, roll, pitch, yaw = pose.to_xyz_rpy()
        start = self.tcp_pose().to_xyz_rpy()
        check_floor([x, y, z, roll, pitch, yaw], self.floor_z_mm, "move_pose", start=start)
        speed = speed_mm_s or self.speed_mm_s
        log.info(f"XArm: move_pose {fmt_pose(pose)} at {speed} mm/s")
        self._call(
            "set_position",
            x=x,
            y=y,
            z=z,
            roll=roll,
            pitch=pitch,
            yaw=yaw,
            speed=speed,
            mvacc=self.acc_mm_s2,
            wait=False,
            is_radian=False,
        )
        self._wait_motion("move_pose")

    def stop(self) -> None:
        """Зупинити рух на місці (set_state 4): перериває й команду, яку контролер ще виконує,
        напр. після Ctrl+C під час move_joints."""
        log.warning("XArm: stop")
        self._call("set_state", STATE_STOP)

    def resume(self) -> None:
        """Після stop() чи помилки контролера: стерти помилку й попередження, увімкнути мотори,
        режим позиції, стан READY. Сама нікуди не їде. Помилка контролера (напр. 21, поза
        досяжністю) інакше лишається й відхиляє кожну наступну команду."""
        log.info(f"XArm: resume (controller error {self.api.error_code})")
        self._clear_error()
        self._call("motion_enable", enable=True)
        self._set_mode(MODE_POSITION)

    def freedrive(self, on: bool) -> None:
        """Freedrive: руку можна вести руками (навчання поз). Вимкнути перед рухами з коду."""
        log.info(f"XArm: freedrive {'on' if on else 'off'}")
        self._set_mode(MODE_FREEDRIVE if on else MODE_POSITION)

    def close(self) -> None:
        self.api.disconnect()

    def _wait_motion(self, name: str) -> None:
        """Чекає, поки надісланий рух закінчиться: рука не в стані «рухаюсь» і черга команд порожня.

        Пауза (стан 3) і короткий стан 5 - чекаємо далі.
        Помилка контролера, зупинка (E-stop, stop()) чи robot.move_timeout_s - ArmError.
        Ctrl+C (KeyboardInterrupt) нічого тут не ловить, він іде до викликача.
        """
        start = time.monotonic()
        started = False
        stopped_polls = 0
        while True:
            time.sleep(POLL_S)
            api = self.api
            if api.error_code:
                raise ArmError(
                    f"xArm {name}: controller error {describe_error(api.error_code)}, "
                    f"warning {api.warn_code}"
                )
            state = api.state
            stopped_polls = stopped_polls + 1 if state == STATE_STOPPED else 0
            if state == STATE_STOP or stopped_polls >= STOPPED_POLLS:
                raise ArmError(f"xArm {name}: the arm stopped (state {state})")
            elapsed = time.monotonic() - start
            if state == STATE_MOVING:
                started = True
            elif state not in (STATE_PAUSED, STATE_STOPPED):
                if (started or elapsed >= START_GRACE_S) and api.cmd_num == 0:
                    return
            if elapsed >= self.move_timeout_s:
                raise ArmError(f"xArm {name}: not finished after {self.move_timeout_s} s")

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

    def _clear_error(self) -> None:
        """clean_error + clean_warn; error_code приходить з потоку звітів із запізненням,
        тож чекаємо, поки він справді стане 0 (до CLEAR_WAIT_S)."""
        self._call("clean_error")
        self._call("clean_warn")
        deadline = time.monotonic() + CLEAR_WAIT_S
        while self.api.error_code and time.monotonic() < deadline:
            time.sleep(POLL_S)

    def _set_mode(self, mode: int) -> None:
        self._call("set_mode", mode)
        self._call("set_state", STATE_READY)

    def _call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Виклик SDK з перевіркою коду. Повертає дані, якщо SDK віддає (code, data)."""
        result = getattr(self.api, name)(*args, **kwargs)
        code, data = result if isinstance(result, tuple) else (result, None)
        if code != 0:
            error = describe_error(self.api.error_code)
            raise ArmError(
                f"xArm {name} failed: code {code}, "
                f"controller error {error}, warning {self.api.warn_code}"
            )
        return data


def create_arm(cfg: dict, clear_error: bool = False) -> Arm:
    """clear_error: стерти помилку контролера при старті (лише ручні інструменти, де людина
    дивиться на руку: jog_phone.py). Гра стартує лише з чистою рукою."""
    r = cfg["robot"]
    if r.get("mock", False):
        return MockArm(lift_mm=r["lift_mm"], floor_z_mm=r.get("floor_z_mm"))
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
            lift_mm=r["lift_mm"],
            lift_speed_mm_s=r["lift_speed_mm_s"],
            lift_acc_mm_s2=r["acc_mm_s2"],
            max_z_mm=r["workspace_mm"]["z"][1],
            home_speed_deg_s=r["home_speed_deg_s"],
            speed_mm_s=r["speed_mm_s"],
            acc_mm_s2=r["acc_mm_s2"],
            move_timeout_s=r["move_timeout_s"],
            home_joints=r.get("home_joints_deg"),
            floor_z_mm=r.get("floor_z_mm"),
            clear_error=clear_error,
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


def fmt_pose(pose: Pose) -> str:
    """x, y, z (мм), roll, pitch, yaw (градуси) з одним знаком після коми — для логів."""
    return "[" + ", ".join(f"{v:.1f}" for v in pose.to_xyz_rpy()) + "]"
