import cv2
import numpy as np
import pytest
import yaml

from rootbot.app import main as main_mod
from rootbot.app.operator_ui import OperatorServer
from rootbot.common.errors import FatalError, TemporaryError
from rootbot.config import load_config
from rootbot.robot.arm import MockArm
from rootbot.robot.gripper import MockGripper

CFG = {"startup": {"retries": 2, "retry_delay_s": 0}}


def test_retry_then_ok():
    calls = []

    def create():
        calls.append(1)
        if len(calls) < 3:
            raise TemporaryError("ще не готово")
        return "ok"

    assert main_mod.create_with_retry("x", create, CFG) == "ok"
    assert len(calls) == 3


def test_retry_gives_up():
    def create():
        raise TemporaryError("не відповідає")

    with pytest.raises(FatalError, match="не відповідає"):
        main_mod.create_with_retry("x", create, CFG)


def test_fatal_is_not_retried():
    calls = []

    def create():
        calls.append(1)
        raise FatalError("немає файла")

    with pytest.raises(FatalError):
        main_mod.create_with_retry("x", create, CFG)
    assert len(calls) == 1


def _config(tmp_path, **overrides):
    cfg = load_config()
    cfg["robot"]["mock"] = True
    cfg["robot"]["gripper"] = "mock"
    cfg["camera"]["source"] = "folder"
    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "f1.jpg").write_bytes(b"")
    cfg["camera"]["folder"] = str(frames)
    cfg["logging"]["dir"] = str(tmp_path / "logs")
    cfg["vision"]["piece_model"]["type"] = "stub"  # ваг у git немає
    cfg["operator_server"]["port"] = 0  # будь-який вільний порт: 8000 може бути зайнятий
    cfg["orchestrator"]["new_game_wait_s"] = 0  # після кінця гри не чекати «Play again»
    cfg["orchestrator"]["new_game_wait_s"] = 0  # після кінця гри не чекати «Play again»
    reference = tmp_path / "board.png"  # еталон дошки: будь-яка текстура з ключовими точками
    texture = np.random.default_rng(0).integers(0, 255, (200, 300, 3), dtype=np.uint8)
    cv2.imwrite(str(reference), cv2.GaussianBlur(texture, (5, 5), 0))
    reference.with_suffix(".yaml").write_text("px_per_mm: 1\n")
    cfg["board"]["reference_image"] = str(reference)
    for key, value in overrides.items():
        section, name = key.split(".")
        cfg[section][name] = value
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True))
    return path


def _server_with_end_game(cfg):
    server = OperatorServer(die_max=cfg["game"]["die_max"])
    server.end_game()  # інакше Orchestrator чекав би сигналів вічно
    return server


def test_main_starts_with_mocks(tmp_path, monkeypatch):
    monkeypatch.setattr(main_mod, "create_operator_server", _server_with_end_game)
    assert main_mod.main(["--config", str(_config(tmp_path))]) == 0


def test_main_stops_on_fatal(tmp_path):
    missing = str(tmp_path / "no_such_folder")  # camera.folder не існує -> FatalError
    assert main_mod.main(["--config", str(_config(tmp_path, **{"camera.folder": missing}))]) == 1


class StuckArm:
    def home(self) -> None:
        raise RuntimeError("arm stuck")

    def stop(self) -> None:
        raise RuntimeError("arm stuck")

    def close(self) -> None:
        pass


@pytest.mark.parametrize("action", ["home", "stop"])
def test_arm_failure_at_exit_is_reported(action):
    server = OperatorServer(die_max=6)
    main_mod.arm_or_report(getattr(StuckArm(), action), server)
    assert server.current_state().error == f"arm {action} failed: arm stuck"


class RecordingArm(MockArm):
    """MockArm, що записує, що й у якому порядку робила рука."""

    def __init__(self) -> None:
        super().__init__(lift_mm=50)
        self.calls: list[str] = []

    def home(self) -> None:
        super().home()
        self.calls.append("home")

    def lift(self) -> None:
        super().lift()
        self.calls.append("lift")

    def stop(self) -> None:
        super().stop()
        self.calls.append("stop")


def _run_main(tmp_path, monkeypatch, run):
    """main з RecordingArm; run - що робить Orchestrator.run. Повертає код виходу й дії руки."""
    arm = RecordingArm()
    monkeypatch.setattr(main_mod, "create_arm", lambda cfg: arm)
    monkeypatch.setattr(main_mod.Orchestrator, "run", lambda self: run())
    code = main_mod.main(["--config", str(_config(tmp_path))])
    return code, arm.calls


def test_game_end_lifts_then_homes(tmp_path, monkeypatch):
    assert _run_main(tmp_path, monkeypatch, lambda: None) == (0, ["lift", "home"])


def _raise(error):
    def run():
        raise error

    return run


@pytest.mark.parametrize(
    ("error", "code"), [(KeyboardInterrupt(), 130), (FatalError("camera lost"), 1)]
)
def test_ctrl_c_and_fatal_error_stop_the_arm_in_place(tmp_path, monkeypatch, error, code):
    assert _run_main(tmp_path, monkeypatch, _raise(error)) == (code, ["stop"])


def test_unexpected_error_stops_the_arm_in_place(tmp_path, monkeypatch):
    arm = RecordingArm()
    monkeypatch.setattr(main_mod, "create_arm", lambda cfg: arm)
    monkeypatch.setattr(main_mod.Orchestrator, "run", lambda self: _raise(RuntimeError("bug"))())
    with pytest.raises(RuntimeError, match="bug"):
        main_mod.main(["--config", str(_config(tmp_path))])
    assert arm.calls == ["stop"]


def test_main_closes_arm_and_camera_at_exit(tmp_path, monkeypatch):
    closed = []

    def recording(create, what):
        def create_and_record(cfg):
            device = create(cfg)
            monkeypatch.setattr(device, "close", lambda: closed.append(what))
            return device

        return create_and_record

    monkeypatch.setattr(main_mod, "create_arm", recording(main_mod.create_arm, "arm"))
    monkeypatch.setattr(main_mod, "create_camera", recording(main_mod.create_camera, "camera"))
    monkeypatch.setattr(main_mod, "create_operator_server", _server_with_end_game)

    assert main_mod.main(["--config", str(_config(tmp_path))]) == 0
    assert closed == ["arm", "camera"]


def test_close_failure_at_exit_is_reported():
    server = OperatorServer(die_max=6)

    def broken() -> None:
        raise RuntimeError("socket gone")

    main_mod.close_or_report("arm", broken, server)
    assert server.current_state().error == "arm close failed: socket gone"


class RecordingGripper:
    """Фейковий гріппер: пише виклики; fail — назви кроків, що кидають помилку."""

    def __init__(self, fail: tuple[str, ...] = ()) -> None:
        self.calls: list[str] = []
        self.fail = fail

    def _record(self, call: str) -> None:
        self.calls.append(call)
        if call in self.fail:
            raise RuntimeError(f"{call} broken")

    def connect(self) -> None:
        self._record("connect")

    def disconnect(self) -> None:
        self._record("disconnect")

    def set_position(self, position: float) -> float:
        self._record(f"set_position {position}")
        return position


def test_main_connects_gripper_passes_it_to_manipulator_and_releases_at_exit(tmp_path, monkeypatch):
    gripper = RecordingGripper()
    manipulator_grippers = []
    real_create_manipulator = main_mod.create_manipulator

    def create_manipulator(cfg, arm, grip, **kw):
        manipulator_grippers.append(grip)
        return real_create_manipulator(cfg, arm, grip, **kw)

    monkeypatch.setattr(main_mod, "create_gripper", lambda cfg: gripper)
    monkeypatch.setattr(main_mod, "create_manipulator", create_manipulator)
    monkeypatch.setattr(main_mod, "create_operator_server", _server_with_end_game)

    assert main_mod.main(["--config", str(_config(tmp_path))]) == 0
    assert manipulator_grippers == [gripper]
    assert gripper.calls == ["connect", f"set_position {main_mod.GRIPPER_OPEN}", "disconnect"]


def test_main_creates_mock_gripper_from_config(tmp_path, monkeypatch):
    grippers = []
    real_create_manipulator = main_mod.create_manipulator

    def create_manipulator(cfg, arm, grip, **kw):
        grippers.append(grip)
        return real_create_manipulator(cfg, arm, grip, **kw)

    monkeypatch.setattr(main_mod, "create_manipulator", create_manipulator)
    monkeypatch.setattr(main_mod, "create_operator_server", _server_with_end_game)

    assert main_mod.main(["--config", str(_config(tmp_path))]) == 0
    assert isinstance(grippers[0], MockGripper)
    assert grippers[0].get_position() == main_mod.GRIPPER_OPEN


def test_gripper_failures_at_exit_are_reported_and_do_not_stop_release():
    server = OperatorServer(die_max=6)
    gripper = RecordingGripper(fail=(f"set_position {main_mod.GRIPPER_OPEN}", "disconnect"))
    main_mod.release_or_report(gripper, server)
    assert gripper.calls == [f"set_position {main_mod.GRIPPER_OPEN}", "disconnect"]
    assert server.current_state().error == "gripper disconnect failed: disconnect broken"


def test_gripper_open_failure_at_exit_is_reported(caplog):
    server = OperatorServer(die_max=6)
    gripper = RecordingGripper(fail=(f"set_position {main_mod.GRIPPER_OPEN}",))
    main_mod.release_or_report(gripper, server)
    assert gripper.calls == [f"set_position {main_mod.GRIPPER_OPEN}", "disconnect"]
    assert (
        server.current_state().error
        == f"gripper open failed: set_position {main_mod.GRIPPER_OPEN} broken"
    )
    assert "gripper open failed" in caplog.text


def test_gripper_failure_at_exit_keeps_fatal_exit_code(tmp_path, monkeypatch):
    gripper = RecordingGripper(fail=("disconnect",))
    monkeypatch.setattr(main_mod, "create_gripper", lambda cfg: gripper)

    def broken_planner(cfg, board, board_map):
        raise FatalError("planner broken")

    monkeypatch.setattr(main_mod, "create_move_planner", broken_planner)
    assert main_mod.main(["--config", str(_config(tmp_path))]) == 1
    assert gripper.calls == ["connect", "disconnect"]  # помилка: гріппер не відкриваємо


@pytest.mark.parametrize("error", [KeyboardInterrupt(), FatalError("camera lost")])
def test_ctrl_c_and_fatal_error_do_not_open_the_gripper(tmp_path, monkeypatch, error):
    gripper = RecordingGripper()
    monkeypatch.setattr(main_mod, "create_gripper", lambda cfg: gripper)
    _run_main(tmp_path, monkeypatch, _raise(error))
    assert gripper.calls == ["connect", "disconnect"]


def test_gripper_stays_closed_when_home_fails(tmp_path, monkeypatch):
    gripper = RecordingGripper()
    monkeypatch.setattr(main_mod, "create_gripper", lambda cfg: gripper)
    monkeypatch.setattr(main_mod, "create_arm", lambda cfg: StuckArm())
    monkeypatch.setattr(main_mod.Orchestrator, "run", lambda self: None)
    assert main_mod.main(["--config", str(_config(tmp_path))]) == 0
    assert gripper.calls == ["connect", "disconnect"]
