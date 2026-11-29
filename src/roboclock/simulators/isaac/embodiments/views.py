"""Camera and observation poses for the fixed Dual ARX X5 rig."""

import numpy as np
from scipy.spatial.transform import Rotation


def look_pose(eye, target, up):
    from isaacsim.core.utils.rotations import gf_quat_to_np_array
    from pxr import Gf

    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up))
    return np.asarray(eye), gf_quat_to_np_array(view.GetInverse().ExtractRotationQuat())


def observation_pose(position, yaw=0, side="left"):
    """Collision-clear auxiliary-hand observation pose for the fixed X5 mounting frame."""
    sign = 1 if side == "left" else -1
    base_rotation = Rotation.from_euler("z", yaw)
    target = np.asarray(position) + base_rotation.apply([0.25, sign * 0.36, 0.12])
    rotation = (
        base_rotation.as_matrix()
        @ Rotation.from_euler("z", -50 * sign, degrees=True).as_matrix()
        @ Rotation.from_euler("y", 125, degrees=True).as_matrix()
    )
    return target, rotation, 0.015
