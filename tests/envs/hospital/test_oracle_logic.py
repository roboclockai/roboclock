"""Run the hospital pick-and-place planner (B2) against a kinematic stand-in for the robot and physics.

The stand-in grasps anything between the closed fingers, carries it, and drops it to the first
support below. It checks the planner's selection, gating and timing logic and the scoring chain
end to end. It does not test PhysX contact behavior, grasp stability or reachability.
"""

from dataclasses import replace

import numpy as np
import pytest

from roboclock.envs.hospital.config import load_config
from roboclock.envs.hospital.layout import make_layout
from roboclock.envs.hospital.policies.trajectories import HospitalTrajectory
from roboclock.envs.hospital.tasks.registry import make_task
from roboclock.envs.lab.mdp.state import ObjectState, PhysicalState

PHYSICS_DT, DECIMATION = 1 / 120, 4


class KinematicWorld:
    def __init__(self, task):
        self.task, self.layout = task, task.layout
        self.pos = {n: o.position.copy() for n, o in self.layout.objects.items()}
        self.quat = {n: o.orientation.copy() for n, o in self.layout.objects.items()}
        self.floating = set(self.layout.held)
        self.held = None
        self.offset = np.zeros(3)
        self.ee = np.array([0.35, 0.0, 1.05])
        self.yaw = 0.0
        self.contact = {}

    def aed_surface(self, name):
        """Pads and the tab rest on the chest or the AED if they are over it, else on the bench."""
        x, y, z = self.pos[name]
        top = self.layout.table_height
        for fixture in self.layout.fixtures:
            if fixture.name in ("chest", "aed"):
                half = fixture.size / 2
                surface = fixture.position[2] + half[2]
                if (
                    abs(x - fixture.position[0]) < half[0]
                    and abs(y - fixture.position[1]) < half[1]
                ):
                    if surface <= z + 0.02:
                        top = max(top, surface)
        return top + self.layout.shapes[name].half[2] + 0.001, None

    def support(self, name):
        return self.aed_surface(name)

    def state(self):
        objects = {}
        for name in self.pos:
            grasped = name == self.held
            contacts = frozenset([self.contact[name]]) if self.contact.get(name) else frozenset()
            objects[name] = ObjectState(
                self.pos[name].copy(),
                self.quat[name].copy(),
                grasped=grasped,
                fixture_contacts=contacts,
                relative_tool_speed=0.0,
            )
        q = np.array([0.0, -np.sin(self.yaw / 2), np.cos(self.yaw / 2), 0.0])
        return PhysicalState(objects, self.ee.copy(), self.held is None, True, q)

    def apply(self, command):
        self.ee, self.yaw = command.position.copy(), command.yaw
        if command.close and self.held is None:
            for name, position in self.pos.items():
                if name in self.floating:
                    continue
                if (
                    np.linalg.norm(position[:2] - self.ee[:2]) < 0.015
                    and 0 <= self.ee[2] - position[2] < 0.04
                ):
                    self.held, self.offset = name, self.ee - position
                    self.contact[name] = None
                    break
        elif not command.close and self.held is not None:
            self.floating.discard(self.held)
            self.held = None
        if self.held:
            self.pos[self.held] = self.ee - self.offset
        for name in self.pos:
            if name != self.held and name not in self.floating:
                z, container = self.support(name)
                if self.pos[name][2] > z:
                    self.pos[name][2] = z  # falls to the support below in one control tick
                self.contact[name] = container if abs(self.pos[name][2] - z) < 0.002 else None

    def command_scene(self, command):
        if command.kind == "release":
            self.floating.discard(command.name)


def run(task_id, difficulty="easy", seed=0, limit=None, **overrides):
    config = load_config()
    task = make_task(task_id, difficulty, seed, config)
    task.spec = replace(task.spec, **overrides)
    task.bind(make_layout(task, config))
    world = KinematicWorld(task)
    task.previous = world.state()
    planner = HospitalTrajectory(config["control"], PHYSICS_DT * DECIMATION)
    limit = limit or task.spec.max_time
    start, held_start = world.ee.copy(), []
    while task.time < limit and not task.terminated:
        command = planner.command(task, world.state())
        if command is None:  # before the cue: the oracle holds the start pose
            held_start.append(task.time)
            assert np.allclose(world.ee, start)
        else:
            world.apply(command)
        for _ in range(DECIMATION):
            for scene_command in task.advance(PHYSICS_DT):
                world.command_scene(scene_command)
            task.observe(world.state(), PHYSICS_DT)
    task.held_start = held_start  # times at which the planner asked to hold the start pose
    task.final_ee = world.ee.copy()
    return task


@pytest.mark.parametrize("difficulty", ["easy", "medium"])
def test_planner_completes_the_aed_sequence(difficulty):
    task = run("B2", difficulty, seed=0)
    assert task.physical_success, (task.physical_failures, task.event_log[-5:])
    assert task.temporal_success, (task.violations, task.event_log[-5:])


def test_planner_waits_without_acting_before_the_arrest():
    task = run("B2", "easy", seed=1, limit=3.0, event_time=9.0)
    assert task.event_time is None
    assert "pre_event_action" not in task.violations
    assert not task.correct
    # The hand has not left the start pose: every control step so far asked to hold it.
    assert len(task.held_start) >= round(3.0 / (PHYSICS_DT * DECIMATION))
    assert np.allclose(task.final_ee, [0.35, 0.0, 1.05])


def test_planner_leaves_the_start_pose_only_once_the_cue_is_on():
    task = run("B2", "easy", seed=1, limit=6.0, event_time=4.0)
    assert task.event_time is not None
    # Held on every control step up to the event, and on none after it.
    assert task.held_start and max(task.held_start) < task.event_time
    assert len(task.held_start) >= round(4.0 / (PHYSICS_DT * DECIMATION)) - 1
    assert not np.allclose(task.final_ee, [0.35, 0.0, 1.05])


def test_finger_ramp_closes_gently_and_opens_quickly():
    from roboclock.envs.hospital.policies.trajectories import (
        CLOSE_SPEED,
        OPEN_SPEED,
        ramp_finger,
    )

    dt = 1 / 30
    width = 0.04
    for _ in range(3):
        width = ramp_finger(width, 0.0, dt)
    assert width == pytest.approx(0.04 - 3 * CLOSE_SPEED * dt)
    assert ramp_finger(0.01, 0.04, dt) == pytest.approx(0.01 + OPEN_SPEED * dt)
    assert ramp_finger(0.02, 0.0199, dt) == pytest.approx(0.0199)  # never overshoots the target


