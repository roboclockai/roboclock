"""Targeted Turn regressions from lab A1, including the joint-4 limit after opening."""

import numpy as np
import pytest

from roboclock.policies.teleop.turn import TeleopSkills
from roboclock.policies.vision_llm_primitives.skills import Failed
from roboclock.policies.x5_kinematics import X5Kinematics

TARGET = np.array([0.274, 0.078, 0.981])
AFTER = np.array([-0.98018, 2.46395, 0.53167, 1.55, 0.00657, 1.56258])


@pytest.fixture
def skills():
    home = np.tile([0, 1.60360, 1.29694, -1.27095, 0, 0, 0.04, 0.04], 2)
    arms = [
        X5Kinematics().calibrated(home[:6], [0.27749, y, 1.15209], [-0.00341, 0, 0.99999, 0])
        for y in (0.4795, -0.1205)
    ]
    skill = TeleopSkills(arms, None, home, 50)
    skill.command[0] = AFTER.copy()
    joints = home.copy()
    joints[:6] = AFTER
    skill.obs = {"joint_positions": joints}
    skill.args = {"arm": "left", "angle": np.pi / 2}
    return skill


def plan(skills, monkeypatch, point=TARGET):
    routes = []

    def take(i, point, depth, rotation, route, notes):
        routes.append(route)
        yield

    monkeypatch.setattr(skills, "take_route", take)
    notes = []
    call = {"args": skills.args, "points": {"target": point}}
    next(skills.take_for_turn(0, call, notes))
    return notes[-1], routes[0]


def test_auto_recovers_without_moving_to_seed(skills, monkeypatch):
    rotation, along = skills.approach_frame(0, TARGET, "front")
    with pytest.raises(Failed, match="out of reach"):
        skills.reach(0, TARGET - 0.1 * along, rotation, "approach")
    report, route = plan(skills, monkeypatch)
    assert "Turn top/" in report
    assert route[-1] < 0.001
    np.testing.assert_allclose(route[3][0], AFTER)
    np.testing.assert_array_equal(skills.command[0], AFTER)


def test_explicit_front_cannot_silently_change_axis(skills, monkeypatch):
    skills.args["approach"] = "front"
    with pytest.raises(Failed, match="front/"):
        plan(skills, monkeypatch)
    np.testing.assert_array_equal(skills.command[0], AFTER)


def test_home_seed_after_local_ik_failure(skills, monkeypatch):
    skills.args["approach"] = "top"
    arm = skills.arms[0]
    original = arm.solve

    def local_minimum(target, seed, **kwargs):
        if np.array_equal(seed, AFTER):
            return seed.copy(), 0.03
        return original(target, seed, **kwargs)

    monkeypatch.setattr(arm, "solve", local_minimum)
    report, route = plan(skills, monkeypatch)
    assert "/home" in report
    np.testing.assert_array_equal(route[3][0], AFTER)
    assert route[-1] < 0.001


def test_no_motion_if_retreat_blocked(skills, monkeypatch):
    check = skills.check_turn_route

    def blocked(i, route, stage):
        if stage == "retreat":
            raise Failed("retreat blocked")
        check(i, route, stage)

    monkeypatch.setattr(skills, "check_turn_route", blocked)
    with pytest.raises(Failed, match="retreat blocked"):
        plan(skills, monkeypatch)
    np.testing.assert_array_equal(skills.command[0], AFTER)


@pytest.mark.parametrize("blocked_twice,locked", [(False, False), (True, False), (False, True)])
def test_b3_stall_above_surface(monkeypatch, blocked_twice, locked):
    # Recorded initial poses and head-camera click from household B3 episode 17.
    home = np.tile([0, .94009, 1.33990, -1.40001, 0, 0, .03014, .03014], 2)
    arms = [X5Kinematics().calibrated(home[:6], [x, -.05761, 1.12975],
                                     [-.19901, .67853, -.67852, -.19901])
            for x in (-.001, .599)]
    skill = TeleopSkills(arms, None, home, 50, finger_min=-.03, finger_max=.03014)
    skill.obs = {"joint_positions": home.copy()}
    skill.args = {"arm": "right", "angle": -np.pi / 2, "approach": "top"}
    if locked:
        skill.args["yaw"] = np.deg2rad(-111)
    point = np.array([.303948756, -.142331195, .891701976])
    descents = []

    def travel(i, position, rotation=None, route=None, guard=False, **kwargs):
        if guard:
            descents.append(rotation[:, 1])
            blocked = len(descents) == 1 or blocked_twice
            stop = point + [0, 0, .007] if blocked else position
            route = skill.route(i, stop, rotation)
        skill.command[i] = route[3][-1]
        skill.obs["joint_positions"][8:14] = skill.command[i]
        yield
        return (stop if guard and blocked else None), route[-1]

    def close(i):
        assert len(descents) == 2 and not blocked_twice and not locked
        yield
        return .038, .01, .01

    monkeypatch.setattr(skill, "travel", travel)
    monkeypatch.setattr(skill, "close", close)
    call = {"args": skill.args, "points": {"target": point}}
    notes = []
    task = skill.take_for_turn(1, call, notes)
    if blocked_twice or locked:
        with pytest.raises(Failed, match="Blocked above"):
            list(task)
    else:
        list(task)
        assert "closed: opening 0.038" in notes[-1]
    assert len(descents) == (1 if locked else 2)
    if not locked:
        assert abs(descents[0] @ descents[1]) < .95
