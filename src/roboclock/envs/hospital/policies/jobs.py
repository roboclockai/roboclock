"""Which item to move next, where it goes, and when grasping/releasing is allowed.

Privileged diagnostic logic: it reads task state and the layout. It is not part of the agent
observation contract and not a validated expert.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Job:
    pick: np.ndarray  # tool-center target at the grasp
    destination: np.ndarray  # object center when released
    yaw: float  # object yaw wanted at release
    hover: np.ndarray | None = None  # where to wait before the grasp is allowed
    grasp_ok: bool = True
    transfer_ok: bool = True
    release_ok: bool = True
    fast: bool = False  # carry quickly after the grasp
    rush: bool = False  # also approach and grasp quickly (deadline runs from an event)


def object_yaw(q) -> float:
    """Yaw modulo pi: the gripper is symmetric, so pick the smaller rotation."""
    yaw = float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
    return (yaw + np.pi / 2) % np.pi - np.pi / 2


class HospitalJobs:
    # -- helpers ----------------------------------------------------------------------------

    def release_height(self, task, name, container):
        target = task.layout.targets[container]
        rest = task.layout.shapes[name].rest_height
        return target.rim_z + rest + 0.010

    def pick_point(self, task, name, state):
        shape = task.layout.shapes[name]
        obj = state.objects[name]
        lift = (
            (0.3 if shape.height > 0.085 else 0.2) * shape.height
            if shape.kind == "cylinder"
            else 0.008
        )
        if shape.kind == "box" and 2 * shape.half[2] > 0.05:
            lift = 0.015
        if task.layout.objects[name].asset in ("aed_pad", "aed_tab"):
            lift = 0.004  # thin parts: the fingertips reach the sides without touching the surface
        return obj.position + np.array([0.0, 0.0, lift])

    def container_job(self, task, state, name, container, offset=(0.0, 0.0), **gates):
        target = task.layout.targets[container]
        destination = np.array(
            [
                target.position[0] + offset[0],
                target.position[1] + offset[1],
                self.release_height(task, name, container),
            ]
        )
        return Job(self.pick_point(task, name, state), destination, 0.0, **gates)

    # -- selection --------------------------------------------------------------------------

    def candidates(self, task, state, exclude=()):
        return [
            n
            for n in task.layout.objects
            if n not in task.correct and n not in task.dropped and n not in exclude
        ]

    def choose(self, task, state, exclude=()):
        tid = task.task_id
        remaining = self.candidates(task, state, exclude)
        if tid == "B2":
            # Free the pads first, then pad 1 and pad 2; the shock button is pressed after that. The pads are
            # welded into the unit until the tab registers as pulled, so nothing else is touched before that.
            if task.tab_time is None:
                return task.tab if task.tab in remaining else None
            for name in (task.tab, *task.pads):
                if name in remaining:
                    return name
            return None
        if getattr(task, "name", "") == "hazardous_drug_spill":
            from roboclock.envs.hospital import spill_scene

            return spill_scene.choose(self, task, state, remaining)
        return None

    # -- description ------------------------------------------------------------------------

    def describe(self, task, state, name) -> Job:
        tid, layout = task.task_id, task.layout
        if tid == "B2":
            event = task.event_time is not None
            shape = layout.shapes[name]
            if name == task.tab:
                # Pull the tab off the AED toward the robot and set it on the bench.
                home = layout.objects[name].position
                pull = np.array(layout.info["aed"]["tab_pull"])
                support = layout.info["aed"].get("support_z", layout.table_height)  # the AED's table
                z = support + shape.rest_height + 0.006
                destination = np.array([*(home[:2] + pull), z])
            else:
                k = task.pads.index(name)
                mark = layout.zones[f"mark_{k}"]
                z = mark.support_z + shape.rest_height + 0.008
                destination = np.array([*mark.center, z])
            job = Job(
                self.pick_point(task, name, state),
                destination,
                0.0,
                grasp_ok=event and (name == task.tab or task.tab_time is not None),
                fast=True,
                rush=True,
            )
            job.hover = self.pick_point(task, name, state) + [0.0, 0.0, 0.10]
            # Before the arrest the planner holds the start pose (HospitalTrajectory.awaiting_cue).
            return job
        if getattr(task, "name", "") == "hazardous_drug_spill":
            from roboclock.envs.hospital import spill_scene

            return spill_scene.describe(self, task, state, name)
        raise ValueError(f"Unknown task {tid}")
