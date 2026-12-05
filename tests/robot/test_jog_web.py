"""Пульт для телефона: код доступу, кроки, busy, STOP / Resume, гріппер, точки (MockArm)."""

import threading

import pytest
from fastapi.testclient import TestClient

from rootbot.robot.arm import MockArm
from rootbot.robot.gripper import MockGripper
from rootbot.robot.jog import JogSession
from rootbot.robot.jog_web import JogController, create_app
from rootbot.robot.workspace import Workspace

WS = Workspace(x=(100, 700), y=(-450, 450), z=(-20, 400))


@pytest.fixture
def session(tmp_path):
    return JogSession(MockArm(), MockGripper(), WS, speed_mm_s=50, points_file=tmp_path / "p.yaml")


@pytest.fixture
def client(session):
    app, _ = create_app(session, token="123456")
    return TestClient(app)


def post(client, path, body=None, k="123456"):
    return client.post(f"/api/{path}?k={k}", json=body)


def test_page_is_served_without_code(client):
    r = client.get("/")
    assert r.status_code == 200 and "STOP" in r.text


def test_wrong_or_missing_code_is_refused(client, session):
    assert post(client, "move", {"key": "w"}, k="000000").status_code == 403
    assert client.get("/api/state").status_code == 403
    assert session.arm.tcp_pose()[0] == 300


def test_random_code_has_six_digits(session):
    _, token = create_app(session)
    assert len(token) == 6 and token.isdigit()


def test_move_step_and_state(client):
    post(client, "step", {"key": "3"})
    r = post(client, "move", {"key": "f"})
    assert r.status_code == 200
    assert r.json()["pose"][:3] == [300, 0, 280]
    assert r.json()["step_mm"] == 20


def test_unknown_move_and_out_of_zone(client, session):
    assert post(client, "move", {"key": "z"}).status_code == 400
    session.arm.move_pose([300, 0, 398, 180, 0, 0])
    r = post(client, "move", {"key": "r"})
    assert "refused" in r.json()["message"]
    assert session.arm.tcp_pose()[2] == 398


def test_stop_blocks_moves_until_resume(client, session):
    assert post(client, "stop").json()["stopped"] is True
    r = post(client, "move", {"key": "w"})
    assert r.status_code == 409 and "Resume" in r.json()["detail"]
    post(client, "resume")
    assert post(client, "move", {"key": "w"}).json()["pose"][0] == 305


def test_second_command_while_moving_is_busy(session):
    ctl = JogController(session)
    entered, release = threading.Event(), threading.Event()

    def slow():
        entered.set()
        release.wait(2)
        return "done"

    t = threading.Thread(target=ctl.run, args=(slow,))
    t.start()
    entered.wait(2)
    with pytest.raises(Exception, match="busy"):
        ctl.run(lambda: "second")
    release.set()
    t.join()
    assert ctl.message == "done"


def test_gripper_and_points(client):
    assert post(client, "gripper", {"value": 0.4}).json()["gripper"] == 0.4
    assert post(client, "gripper", {"value": 1.5}).status_code == 400
    assert post(client, "save", {"name": "corner_1"}).json()["points"] == ["corner_1"]
    assert post(client, "save", {"name": "  "}).status_code == 400


def test_tool_down(client, session):
    session.arm.move_pose([400, 10, 200, -89, 69, 143])
    assert post(client, "tool_down").json()["pose"] == [400, 10, 200, 180, 0, 143]


def test_arm_error_is_reported(client, session):
    def broken(pose, speed_mm_s=None):
        raise RuntimeError("controller error 31")

    session.arm.move_pose = broken
    r = post(client, "move", {"key": "w"})
    assert r.status_code == 500 and "controller error 31" in r.json()["detail"]
    assert "Resume" in r.json()["detail"]
    assert post(client, "move", {"key": "w"}).status_code == 409  # далі лише після Resume


def test_state_shows_floor(client, session):
    assert client.get("/api/state?k=123456").json()["floor"] is None
    session.arm.floor_z_mm = 30
    assert client.get("/api/state?k=123456").json()["floor"] == 30


def test_freedrive_blocks_steps_until_locked(client):
    assert post(client, "freedrive", {"value": 1}).json()["freedrive"] is True
    r = post(client, "move", {"key": "w"})
    assert r.status_code == 409 and "Lock" in r.json()["detail"]
    assert post(client, "freedrive", {"value": 0}).json()["freedrive"] is False
    assert post(client, "move", {"key": "w"}).status_code == 200


def test_saving_a_point_while_free_is_refused_but_lock_then_save_works(client):
    post(client, "freedrive", {"value": 1})
    assert post(client, "save", {"name": "a"}).status_code == 409
    post(client, "freedrive", {"value": 0})
    assert post(client, "save", {"name": "a"}).status_code == 200


def test_target_goes_up_first_then_across_at_safe_height(client, session):
    session.arm.floor_z_mm = 280
    session.arm.move_pose([215, 125, 289, 180, 0, 93])
    moves = []
    original = session.arm.move_pose
    session.arm.move_pose = lambda pose, speed_mm_s=None: (moves.append(pose[:3]), original(pose))
    r = post(
        client, "targets", [{"label": "c1", "x": 0, "y": 0}, {"label": "c2", "x": 215, "y": -445}]
    )
    assert r.json()["targets"][1]["label"] == "c2" and moves == []  # задати цілі - не рух
    post(client, "go_target", {"value": 1})
    assert moves == [[215, 125, 330], [215, -445, 330]]


def test_go_without_target(client):
    assert post(client, "go_target", {"value": 0}).status_code == 409


def test_50_mm_step(client):
    post(client, "step", {"key": "4"})
    assert post(client, "move", {"key": "w"}).json()["pose"][0] == 350


def test_actions_run_with_params_and_unknown_is_refused(session):
    got = []
    app, _ = create_app(session, token="123456", actions={"hello": lambda p: got.append(p) or "hi"})
    c = TestClient(app)
    assert post(c, "actions", [{"label": "x", "name": "nope"}]).status_code == 400
    post(c, "actions", [{"label": "Say hi", "name": "hello", "params": {"n": 1}}])
    r = post(c, "run_action", {"value": 0})
    assert r.json()["message"] == "hi" and got == [{"n": 1}]
    assert post(c, "run_action", {"value": 5}).status_code == 409


def test_floor_refusal_is_not_a_stop(client, session):
    session.arm.floor_z_mm = 300
    r = post(client, "move", {"key": "f"})  # 300 - 5 < 300
    assert r.status_code == 200 and "below the floor" in r.json()["message"]
    assert r.json()["stopped"] is False
    assert post(client, "move", {"key": "w"}).status_code == 200  # далі працює без Resume


def test_low_guard_limits_closing_near_the_board(tmp_path):
    from rootbot.robot.gripper import LowGuardGripper

    arm = MockArm()
    g = LowGuardGripper(MockGripper(), arm, below_z_mm=291, min_position=0.2)
    s = JogSession(arm, g, WS, speed_mm_s=50, points_file=tmp_path / "p.yaml")
    app, _ = create_app(s, token="123456")
    c = TestClient(app)
    arm.move_pose([300, 0, 285, 180, 0, 0])
    r = post(c, "gripper", {"value": 0.0})
    assert r.json()["gripper"] == 0.2 and "limited" in r.json()["message"]
    assert r.json()["guard"] == [291, 0.2]
    arm.move_pose([300, 0, 300, 180, 0, 0])
    assert post(c, "gripper", {"value": 0.0}).json()["gripper"] == 0.0


def test_safe_height_goes_straight_up(client, session):
    session.arm.floor_z_mm = 280
    session.arm.move_pose([400, 10, 285, 180, 0, 90])
    assert post(client, "safe_height").json()["pose"] == [400, 10, 330, 180, 0, 90]
