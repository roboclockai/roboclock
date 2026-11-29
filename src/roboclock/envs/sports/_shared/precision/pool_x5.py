"""Rate-limited arm motion of the C1 racking controller on the native X5 rig."""

import numpy as np


def move_cue_arm(rig, side, position, rotation, grip, dt, speed=.25, joint_speed=2.5):
    """Rate-limit consecutive commands, preserving the native drive dynamics."""
    p, _ = rig.pose(side)
    previous = rig.targets.get(side, p)
    delta = np.asarray(position) - previous
    desired = previous + delta * min(1., speed * dt / max(1e-9, np.linalg.norm(delta)))
    rig.targets[side] = desired.copy()
    actual = rig.robot.get_joint_positions()
    ids = rig.arm_ids[side]
    q, error = rig.kin[side].solve(desired, rotation, seed=actual[ids])
    delta = q - rig.command[ids]
    delta *= min(1., joint_speed * dt / max(1e-9, np.max(np.abs(delta))))
    rig.command[ids] += delta
    rig.grip(side, grip)
    return float(np.linalg.norm(np.asarray(position) - p)), error
