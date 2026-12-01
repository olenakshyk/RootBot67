"""MockArm і create_arm: безпечне завершення (stop, lift, home спершу піднімає руку)."""

import logging

from rootbot.config import load_config
from rootbot.robot.arm import MockArm, create_arm


def _arm_lines(caplog):
    return [r.getMessage() for r in caplog.records if r.name == "rootbot.robot.arm"]


def test_home_lifts_first(caplog):
    caplog.set_level(logging.INFO, logger="rootbot.robot.arm")
    MockArm(lift_mm=50).home()
    assert _arm_lines(caplog) == ["MockArm: lift 50 mm", "MockArm: home"]


def test_stop_does_not_move(caplog):
    caplog.set_level(logging.INFO, logger="rootbot.robot.arm")
    MockArm(lift_mm=50).stop()
    assert _arm_lines(caplog) == ["MockArm: stop"]


def test_lift_height_comes_from_config(caplog):
    cfg = load_config()
    cfg["robot"]["mock"], cfg["robot"]["lift_mm"] = True, 70
    caplog.set_level(logging.INFO, logger="rootbot.robot.arm")
    create_arm(cfg).lift()
    assert _arm_lines(caplog) == ["MockArm: lift 70 mm"]
