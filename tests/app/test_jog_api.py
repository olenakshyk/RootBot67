"""Пульт для телефона: код доступу, кроки, busy, STOP / Resume, гріппер, точки (MockArm)."""

import threading

import pytest
from fastapi.testclient import TestClient

from rootbot.app.jog_api import create_app
from rootbot.common.types import Pose
from rootbot.robot.arm import MockArm
from rootbot.robot.gripper import MockGripper
from rootbot.robot.jog import JogRefused, JogSession


@pytest.fixture
def session(tmp_path):
    return JogSession(
        MockArm(),
        MockGripper(),
        speed_mm_s=50,
        points_file=tmp_path / "p.yaml",
        steps=[(1, 1), (5, 5), (20, 15), (50, 30)],
        safe_mm=80,
    )


@pytest.fixture
def client(session):
    app, _ = create_app(session, 5, token="123456")
    return TestClient(app)


def post(client, path, body=None, k="123456", query=""):
    return client.post(f"/api/{path}?k={k}{query}", json=body)


def test_page_is_served_without_code(client):
    r = client.get("/")
    assert r.status_code == 200 and "STOP" in r.text


def test_wrong_or_missing_code_is_refused(client, session):
    assert post(client, "move/w", k="000000").status_code == 403
    assert client.get("/api/state").status_code == 403
    assert session.tcp()[0] == pytest.approx(300)


def test_random_code_has_six_digits(session):
    _, token = create_app(session, 5)
    assert len(token) == 6 and token.isdigit()


def test_move_step_and_state(client):
    post(client, "step/2")
    r = post(client, "move/f")
    assert r.status_code == 200
    assert r.json()["pose"][:3] == [300, 0, 280]
    assert r.json()["step_mm"] == 20 and r.json()["steps_mm"] == [1, 5, 20, 50]
    assert post(client, "step/4").status_code == 409


def test_unknown_move(client):
    assert post(client, "move/z").status_code == 400


def test_stop_blocks_moves_until_resume(client, session):
    assert post(client, "stop").json()["stopped"] is True
    r = post(client, "move/w")
    assert r.status_code == 409 and "Resume" in r.json()["detail"]
    post(client, "resume")
    assert post(client, "move/w").json()["pose"][0] == 305


def test_second_command_while_moving_is_busy(session):
    entered, release = threading.Event(), threading.Event()

    def slow():
        entered.set()
        release.wait(2)
        return "done"

    t = threading.Thread(target=session.run, args=(slow,))
    t.start()
    entered.wait(2)
    with pytest.raises(JogRefused, match="busy"):
        session.run(lambda: "second")
    release.set()
    t.join()
    assert session.message == "done"


def test_gripper_and_points(client):
    assert post(client, "gripper/0.4").json()["gripper"] == 0.4
    assert post(client, "gripper/1.5").status_code == 400
    assert post(client, "save/corner_1").json()["points"] == ["corner_1"]
    assert post(client, "save/%20%20").status_code == 400


def test_tool_down(client, session):
    session.arm.move_pose(Pose.from_xyz_rpy(400, 10, 200, -89, 69, 143))
    assert post(client, "tool_down").json()["pose"] == [400, 10, 200, 180, 0, 143]


def test_arm_error_is_reported(client, session):
    def broken(pose, speed_mm_s=None):
        raise RuntimeError("controller error 31")

    session.arm.move_pose = broken
    r = post(client, "move/w")
    assert r.status_code == 500 and "controller error 31" in r.json()["detail"]
    assert "Resume" in r.json()["detail"]
    assert post(client, "move/w").status_code == 409  # далі лише після Resume


def test_state_shows_floor(client, session):
    assert client.get("/api/state?k=123456").json()["floor"] is None
    session.arm.floor_z_mm = 30
    assert client.get("/api/state?k=123456").json()["floor"] == 30


def test_freedrive_blocks_steps_until_locked(client):
    assert post(client, "freedrive", query="&on=true").json()["freedrive"] is True
    r = post(client, "move/w")
    assert r.status_code == 409 and "Lock" in r.json()["detail"]
    assert post(client, "freedrive", query="&on=false").json()["freedrive"] is False
    assert post(client, "move/w").status_code == 200


def test_saving_a_point_while_free_is_refused_but_lock_then_save_works(client):
    post(client, "freedrive", query="&on=true")
    assert post(client, "save/a").status_code == 409
    post(client, "freedrive", query="&on=false")
    assert post(client, "save/a").status_code == 200


def test_target_goes_up_first_then_across_at_safe_height(client, session):
    session.arm.floor_z_mm = 280
    session.arm.move_pose(Pose.from_xyz_rpy(215, 125, 289, 180, 0, 93))
    moves = []
    original = session.arm.move_pose

    def recording(pose, speed_mm_s=None):
        moves.append(pose.to_xyz_rpy()[:3])
        original(pose)

    session.arm.move_pose = recording
    r = post(
        client, "targets", [{"label": "c1", "x": 0, "y": 0}, {"label": "c2", "x": 215, "y": -445}]
    )
    assert r.json()["targets"][1]["label"] == "c2" and moves == []  # задати цілі - не рух
    post(client, "go_target/1")
    assert moves == [pytest.approx([215, 125, 360]), pytest.approx([215, -445, 360])]


def test_go_without_target(client):
    assert post(client, "go_target/0").status_code == 409


def test_50_mm_step(client):
    post(client, "step/3")
    assert post(client, "move/w").json()["pose"][0] == 350


def test_floor_refusal_is_not_a_stop(client, session):
    session.arm.floor_z_mm = 300
    r = post(client, "move/f")  # 300 - 5 < 300
    assert r.status_code == 200 and "below the floor" in r.json()["message"]
    assert r.json()["stopped"] is False
    assert post(client, "move/w").status_code == 200  # далі працює без Resume


def test_too_small_gripper_step_is_refused_not_a_stop(client, session):
    from rootbot.robot.gripper import GripperStepTooSmall

    def tiny(value):
        raise GripperStepTooSmall("gripper: change 0.040 is below the minimal step 0.07")

    session.gripper.set_position = tiny
    r = post(client, "gripper/0.4")
    assert r.status_code == 200 and "minimal step" in r.json()["message"]
    assert r.json()["stopped"] is False


def test_old_tab_with_one_old_code_does_not_block_stop(client):
    for _ in range(20):
        assert client.get("/api/state?k=000000").status_code == 403
    assert post(client, "stop").json()["stopped"] is True


def test_too_many_wrong_codes_block_the_address(client):
    for n in range(5):
        assert post(client, "move/w", k=f"00000{n}").status_code == 403
    assert post(client, "move/w").status_code == 429  # навіть з правильним кодом
    assert client.get("/api/state?k=123456").status_code == 429


def test_safe_height_goes_straight_up(client, session):
    session.arm.floor_z_mm = 280
    session.arm.move_pose(Pose.from_xyz_rpy(400, 10, 285, 180, 0, 90))
    assert post(client, "safe_height").json()["pose"] == [400, 10, 360, 180, 0, 90]
