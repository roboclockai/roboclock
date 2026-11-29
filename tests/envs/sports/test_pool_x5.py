"""Regression check of the C1 arm command ramp; physical evidence is separate."""
from types import SimpleNamespace

import numpy as np


def test_native_command_ramp_remains_bounded_without_resetting_to_actual():
    from roboclock.envs.sports._shared.precision.pool_x5 import move_cue_arm

    commands = np.full(6, .1)
    rig = SimpleNamespace(
        pose=lambda side: (np.zeros(3), np.eye(3)), targets={},
        robot=SimpleNamespace(get_joint_positions=lambda: np.zeros(6)),
        arm_ids={"right": list(range(6))}, command=commands,
        kin={"right": SimpleNamespace(solve=lambda *a, **kw: (np.full(6, .5), 0.))},
        grip=lambda *args: None,
    )
    move_cue_arm(rig, "right", np.array([.1, 0, 0]), np.eye(3), 0., .01, joint_speed=2.)
    # 0.1 + 2 rad/s * 0.01 s, not actual(0) + 0.02.
    np.testing.assert_allclose(rig.command, .12)
