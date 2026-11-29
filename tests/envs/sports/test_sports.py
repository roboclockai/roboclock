"""Temporal predicates and contact requirements, independent of the Isaac runtime."""

import json
from dataclasses import asdict

import numpy as np
import pytest
import yaml

from roboclock.envs.sports.common.config import load_config
from roboclock.envs.sports.common.tasks import WhackMoles

TASKS = {"34": WhackMoles}


def make_task(task_id, difficulty="easy", seed=0):
    return TASKS[task_id](difficulty, seed, load_config())


def state(t):
    return {
        "objects": {
            n: {
                "position": np.array(b.position),
                "orientation": np.array([1.0, 0, 0, 0]),
                "velocity": np.zeros(3),
                "angular_velocity": np.zeros(3),
                "supported": True,
                "robot_contact": False,
                "grasped": False,
            }
            for n, b in t.layout.bodies.items()
        },
        "controls": {
            n: {"activated": False, "contact": False, "exposed": True} for n in t.layout.controls
        },
        "tool_velocity": np.zeros(3),
    }


def advance(t, s, seconds):
    for _ in range(round(seconds / 0.01)):
        t.observe(s, 0.01)


def press(t, s, name, duration=0.04):
    s["controls"][name].update(activated=True, contact=True)
    advance(t, s, duration)
    s["controls"][name].update(activated=False, contact=False)
    advance(t, s, 0.12)


@pytest.mark.parametrize("task_id", TASKS)
def test_serializable_reproducible_plans_and_difficulty_independent_geometry(task_id):
    a, b = make_task(task_id, "easy", 7), make_task(task_id, "hard", 7)
    json.dumps(asdict(a.spec))
    assert asdict(a.layout) == asdict(b.layout)
    assert asdict(a.spec) == asdict(make_task(task_id, "easy", 7).spec)
    assert a.limits["deadline"] > b.limits["deadline"]


def test_decoy_contact_without_depression_fails():
    t = make_task("34")
    s = state(t)
    e = next(e for e in t.events if not e["valid"])
    t.time = e["time"] + 0.1
    s["controls"][e["control"]]["contact"] = True
    advance(t, s, 0.01)
    assert "decoy_hit" in t.violations


@pytest.mark.parametrize(
    "path,value",
    [
        (("sim", "physics_dt"), 0),
        (("sim", "settle_steps"), -1),
        (("scene", "spatial_jitter"), float("nan")),
        (("tasks", "34", "max_time"), 0),
        (("difficulties", "easy", "deadline"), 0),
    ],
)
def test_impossible_or_invalid_config_is_rejected(tmp_path, path, value):
    config = load_config()
    node = config
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    file = tmp_path / "config.yaml"
    file.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        load_config(file)


def test_moles_have_nine_clear_retractable_holes_and_randomized_decoys():
    a, b = make_task("34", seed=0), make_task("34", seed=1)
    assert len(a.layout.controls) == 9
    assert len({e["control"] for e in a.events[:9]}) == 9
    assert a.events != b.events
    assert any(not e["valid"] for e in a.events)
    assert any(e["valid"] for e in a.events)
    h = a.config["scene"]["table_height"]
    for m in a.layout.controls.values():
        assert m.position[2] - m.travel - m.height / 2 > h + 0.008
        assert m.position[2] - m.travel + m.height / 2 < h + 0.085


def test_mole_complete_random_schedule():
    t = make_task("34")
    s = state(t)
    for e in t.events:
        t.time = e["time"] + 0.1
        advance(t, s, 0.01)
        if e["valid"]:
            press(t, s, e["control"])
    t.time = t.mole_up_times[len(t.events) - 1] + t.limits["deadline"]
    advance(t, s, 0.01)
    assert t.joint_success


def test_mole_deadline_starts_at_measured_emergence():
    t = make_task("34", "hard")
    s = state(t)
    for c in s["controls"].values():
        c["exposed"] = False
    t.time = t.events[0]["time"]
    advance(t, s, 0.4)
    assert 0 not in t.mole_up_times
    s["controls"][t.events[0]["control"]]["exposed"] = True
    advance(t, s, 0.01)
    assert t.mole_up_times[0] == pytest.approx(2.41)
    assert t.mole_active(0, 3.0)
    assert not t.mole_active(0, 3.12)


def test_mole_failed_actuator_is_a_physical_failure():
    t = make_task("34")
    s = state(t)
    for c in s["controls"].values():
        c["exposed"] = False
    t.time = t.events[0]["time"]
    advance(t, s, 0.8)
    assert "mole_failed_to_rise_0" in t.physical_failures


def test_pose_angular_velocity_handles_quaternion_sign_and_world_axis():
    from roboclock.physics.geometry import angular_velocity_from_poses

    q = np.array([1.0, 0.0, 0.0, 0.0])
    quarter_turn = np.array([2**-0.5, 0.0, 0.0, 2**-0.5])
    np.testing.assert_allclose(angular_velocity_from_poses(q, -q, 0.01), [0, 0, 0])
    np.testing.assert_allclose(angular_velocity_from_poses(q, quarter_turn, 0.5), [0, 0, np.pi])
    np.testing.assert_allclose(angular_velocity_from_poses(quarter_turn, q, 0.5), [0, 0, -np.pi])
