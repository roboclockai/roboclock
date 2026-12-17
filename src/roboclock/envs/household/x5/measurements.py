"""Batched geometric measurements for the household probes. No simulator imports."""

import numpy as np
from scipy.spatial.transform import Rotation as R


def cube_tops(glass_pos, glass_rot, cube_pos, cube_wxyz, mask, corners):
    """Heights in the glass frame of the selected cubes' highest corners."""
    inv = glass_rot.inv()
    centers = inv.apply(np.asarray(cube_pos)[mask]-glass_pos)
    # Only landed cubes contribute. Project all eight corners on the glass axis.
    rotations = R.from_quat(np.asarray(cube_wxyz)[mask][:, [1, 2, 3, 0]])  # simulator wxyz
    axes = (inv*rotations).as_matrix()[:, 2]
    return centers[:, 2]+(axes @ corners.T).max(axis=1)


def container_volumes(points, free, positions, rotations, radius, bottom, top, ml):
    """Count the particles in each cylinder and mark the ones in any container."""
    # A tilted cylinder fits between its two axis endpoints expanded by the
    # radius. Most particles are in a different bottle, far outside this slab.
    # Keep the exact local-frame predicate for every candidate, even if a
    # particle has already been counted in an overlapping measurement volume.
    x = points[:, 0]
    dx = rotations.as_matrix()[:, 0, 2]
    x0 = positions[:, 0]+bottom*dx
    x1 = positions[:, 0]+top*dx
    volumes = []
    for p, inv, lo, hi in zip(positions, rotations.inv(), np.minimum(x0, x1), np.maximum(x0, x1)):
        idx = np.flatnonzero((x >= lo-radius-1e-9) & (x <= hi+radius+1e-9))
        if not len(idx):
            volumes.append(0.)
            continue
        rel = inv.apply(points[idx]-p)
        inside = (rel[:, 0]**2+rel[:, 1]**2 < radius**2) & (rel[:, 2] > bottom) & (rel[:, 2] < top)
        volumes.append(float(inside.sum())*ml)
        free[idx[inside]] = False
    return volumes
