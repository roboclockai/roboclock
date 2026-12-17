"""Suggest a visible upper surface for overhead contact on a locked RGB-D frame."""

import numpy as np
from scipy.ndimage import label


def upper_surface(depth, camera, u, v, point):
    """Look above a low hit (e.g. a ray through a hole in a scanned surface).

    Restrict the search both on screen and in the horizontal plane. Require
    a connected, broad patch and use an observed pixel, never an extrapolation.
    """
    depth = np.asarray(depth)
    h, w = depth.shape[:2]
    x, y = int(u*w/1000), int(v*h/1000)
    radius = round(.08 * min(w, h))
    yy, xx = np.mgrid[max(0, y-radius):min(h, y+radius+1),
                      max(0, x-radius):min(w, x+radius+1)]
    z = depth[yy, xx].reshape(xx.shape)
    valid = np.isfinite(z) & (z > 0)
    k = np.asarray(camera["intrinsics"], dtype=float).copy()
    k[0] *= w / camera["resolution"][0]
    k[1] *= h / camera["resolution"][1]
    pose = np.asarray(camera["pose"])
    rays = np.stack(((xx-k[0, 2])/k[0, 0], (yy-k[1, 2])/k[1, 1], np.ones_like(xx)), -1)
    world = (rays @ pose[:3, :3].T) * np.where(valid, z, 0)[..., None] + pose[:3, 3]
    offset = world - point
    near = np.linalg.norm(offset[..., :2], axis=-1) < .04
    groups, count = label(valid & near & (offset[..., 2] > .04) & (offset[..., 2] < .22))
    if not count:
        return None
    sizes = np.bincount(groups.ravel())[1:]
    best = sizes.argmax()
    if sizes[best] < 12 or sizes[best] < .65 * sizes.sum():
        return None
    patch = groups == best + 1
    low, high = np.percentile(world[patch, 2], [40, 90])
    if high - low > .025:
        return None
    patch &= (world[..., 2] >= low) & (world[..., 2] <= high + .002)
    points = world[patch]
    if len(points) < 8 or np.linalg.eigvalsh(np.cov(points[:, :2].T))[0] < .004**2:
        return None
    index = np.argmin(np.linalg.norm(points - np.median(points, axis=0), axis=1))
    selected = points[index]
    if np.linalg.norm(selected[:2] - point[:2]) > .028:
        return None
    return dict(xyz=selected.tolist(), u=round(1000*int(xx[patch][index])/w),
                v=round(1000*int(yy[patch][index])/h))
