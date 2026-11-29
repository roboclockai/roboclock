from dataclasses import replace

import numpy as np
import pytest
from helpers import approach_targets, at_target, observe_for, snapshot

from roboclock.envs.lab.mdp.geometry import fits_xy, safe_workspace
from roboclock.envs.lab.policies.trajectories import LabTrajectory, limit_step
from roboclock.physics.contacts import GraspTracker


def test_hover_above_rack_does_not_count(task_factory):
    task = task_factory("C2")
    obj = at_target(task)
    obj = replace(obj, position=obj.position + np.array([0.0, 0.0, 0.03]))
    observe_for(task, snapshot(task, sample_0=obj), duration=0.5)
    assert "sample_0" not in task.insertion_times and "sample_0" not in task.correct


def test_slot_requires_downward_entry_not_side_loading(task_factory):
    task = task_factory("C2")
    obj = at_target(task)
    task.previous = snapshot(
        task, sample_0=replace(obj, position=obj.position + np.array([0.15, 0.0, 0.0]))
    )
    observe_for(task, snapshot(task, sample_0=obj), duration=0.5)
    assert "sample_0" not in task.insertion_times and "sample_0" not in task.correct


def test_center_in_slot_cannot_hide_body_wall_overlap(task_factory):
    task = task_factory("C2")
    target = task.layout.targets[task.layout.assignments["sample_0"]]
    obj = at_target(task)
    obj = replace(obj, position=obj.position + np.array([0.014, 0.0, 0.0]))
    assert target.contains(obj.position)
    assert not fits_xy(task, "sample_0", obj, target)
    state = snapshot(task, sample_0=obj)
    approach_targets(task, state)
    observe_for(task, state, duration=0.5)
    assert "sample_0" not in task.correct


def test_seated_pose_requires_measured_fixture_contact(task_factory):
    task = task_factory("C3")
    state = snapshot(
        task, **{n: at_target(task, n, fixture_contacts=frozenset()) for n in task.active}
    )
    observe_for(task, state, duration=0.5)
    assert not task.correct


def test_grasp_requires_opposing_forces_and_continuous_retention():
    tracker = GraspTracker(minimum_time=0.04)
    origin = np.zeros(3)

    def measure(forces, dt=0.01, velocity=None):
        return tracker.update(
            "sample",
            np.array(forces),
            0.04,
            origin,
            origin,
            origin if velocity is None else velocity,
            origin,
            0.02,
            0.075,
            dt,
        )[0]

    assert not measure([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], 0.1)
    assert not measure([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], 0.02)
    assert not measure([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], 0.01)
    assert not measure([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], 0.02)
    assert measure([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], 0.02)
    assert not measure([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], velocity=np.array([1.0, 0.0, 0.0]))


def test_safe_workspace_requires_whole_sample_inside_bench(task_factory):
    task = task_factory("B1")
    obj = at_target(task, grasped=True)
    assert safe_workspace(task, "sample_0", obj)
    position = obj.position.copy()
    position[0] = task.layout.workspace_bounds[1][0] - 0.005
    assert not safe_workspace(task, "sample_0", replace(obj, position=position))


def test_cartesian_trajectory_caps_speed():
    result = limit_step(np.zeros(3), np.array([2.0, 1.0, 1.0]), 0.3, 1 / 30)
    assert np.linalg.norm(result) == pytest.approx(0.01)
    np.testing.assert_allclose(limit_step(result, result, 0.3, 1 / 30), result)


def test_rack_release_pose_keeps_fingers_above_lip(task_factory):
    task = task_factory("C2")
    planner = LabTrajectory(
        {
            "insertion_speed": 0.07,
            "max_cartesian_speed": 0.35,
            "reactive_speed": 0.65,
            "phase_timeout": 10.0,
        },
        1 / 30,
    )
    planner.sample, planner.phase = "sample_0", "insert"
    state = snapshot(task, sample_0=at_target(task, grasped=True))
    command = planner.command(task, state)
    target = task.layout.targets[task.layout.assignments["sample_0"]]
    assert command.position[2] >= target.rim_z
    assert command.close


def test_hold_uses_same_motion_interval_for_sample_and_tool(task_factory):
    from types import SimpleNamespace

    from roboclock.config import load_config
    from roboclock.envs.lab.backend import IsaacBackend

    task = task_factory("C2")
    backend = IsaacBackend(None, load_config())
    backend.layout = task.layout
    backend._previous_tool = None
    backend._previous_object_positions = {}
    backend.grasps = GraspTracker(minimum_time=0.04)
    pose = np.array([0.4, 0.0, 1.0])
    # Constraint-solver velocities can fluctuate although observed relative pose is constant.
    body = SimpleNamespace(
        get_world_pose=lambda: (pose.copy(), np.array([1.0, 0.0, 0.0, 0.0])),
        get_linear_velocity=lambda: np.array([0.0, 0.0, 1.0]),
    )
    backend.objects = {"sample_0": body}
    backend.contacts = SimpleNamespace(
        prim_paths=["/World/Objects/sample_0"],
        get_contact_force_matrix=lambda **kwargs: np.array(
            [[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]
        ),
    )
    backend.surface_paths = {}
    backend.robot = SimpleNamespace(
        get_joint_positions=lambda: np.array([0.0] * 6 + [0.02, 0.02]),
        get_joint_velocities=lambda: np.zeros(8),
    )
    backend._tool_pose = lambda robot=None: (pose.copy(), np.array([0.0, 0.0, 1.0, 0.0]))
    backend.secondary_robot = backend.robot
    backend.secondary_sample_contacts = SimpleNamespace(
        prim_paths=["/World/Objects/sample_0"],
        get_contact_force_matrix=lambda **kwargs: np.zeros((1, 3, 3)),
    )
    for _ in range(5):
        pose[0] += 0.001
        backend._cached_state = backend._measure_state(0.01)
    assert backend.state().objects["sample_0"].grasped
    assert backend.state().objects["sample_0"].relative_tool_speed == pytest.approx(0.0)
    duration = backend.grasps.durations["sample_0"]
    for _ in range(20):
        backend.state()
    assert backend.grasps.durations["sample_0"] == duration


@pytest.mark.parametrize("task_id", ["C2", "C3"])
def test_full_rig_grid_keeps_sources_in_front_of_targets(task_id, task_factory):
    # Sources sit between the rig and the targets (rig forward = +x).
    task = task_factory(task_id, num_samples=32)
    for obj in task.layout.objects.values():
        radius = task.layout.dimensions[obj.name][0]
        front = min(t.position[0] - t.half_extents[0] - 0.006 for t in task.layout.targets.values())
        assert obj.position[0] + radius * 1.2 < front - 0.002


def test_full_rack_clears_indicator_housing(task_factory):
    from roboclock.envs.lab.layout import indicator_position

    task = task_factory("C2", num_samples=32)
    housing = indicator_position(task)
    for target in task.layout.targets.values():
        # Include the physical walls, not just the interior opening.
        limits = target.half_extents[:2] + np.array([0.004, 0.004]) + np.array([0.0325, 0.020])
        assert np.any(np.abs(target.position[:2] - housing[:2]) > limits + 0.001)
