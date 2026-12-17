"""Lightweight C2 practice liquid. Only measured container poses drive the flow."""
from math import sqrt

import numpy as np

from .geometry import (
    BODY_TOP, BOTTLE_R_IN, GLASS_FLOOR, GLASS_R_IN, GLASS_RIM, ML, ML_PER_M,
    MOUTH_Z, NECK_R_IN, SP, fill_grid,
)

KG_PER_ML = .00104
CAPACITY_ML = (GLASS_RIM - GLASS_FLOOR) * ML_PER_M
FULL_ML = np.prod([len(a) for a in fill_grid()]) * ML
UP = np.array([0., 0., 1.])
GRAVITY = 9.81


def _retention_table():
    """Integrate circular slices below a horizontal plane through the lowest lip.

    At rest, only liquid above this plane can drain at the current tilt. The
    approximation ignores sloshing and uses the same wall clearance as the grid.
    """
    cosines = np.linspace(-1., 1., 2001)
    cot = cosines[:, None] / np.sqrt(np.maximum(1. - cosines[:, None]**2, 1e-12))
    volume = np.zeros_like(cosines)
    for lo, hi, radius in ((.006, BODY_TOP, BOTTLE_R_IN), (BODY_TOP, MOUTH_Z, NECK_R_IN)):
        z = lo + (hi-lo) * (np.arange(96) + .5)/96
        r = radius - SP/2
        u = np.clip(((MOUTH_Z-z)*cot - NECK_R_IN)/r, -1., 1.)
        area = r*r * (np.arccos(-u) + u*np.sqrt(1. - u*u))
        volume += area.mean(axis=1)*(hi-lo)*1e6
    return cosines, volume


COSINES, RETAINED_ML = _retention_table()


def _crossing(start, end, rims, normals):
    """First downward rim crossing inside a tumbler, never a side-wall entry."""
    height = np.einsum('ij,ij->i', start-rims, normals)
    fall = normals @ (start-end)
    candidates = np.flatnonzero((height >= 0) & (fall > 0) & (fall >= height))
    for j in candidates:
        hit = start + (end-start)*(height[j]/fall[j])
        offset = hit - rims[j]
        if offset @ offset < GLASS_R_IN**2:
            return j, hit
    return None, end


class ColaFlow:
    """One small ballistic parcel per flowing bottle per 50 Hz measurement."""
    def __init__(self, counter_z):
        self.counter_z = counter_z
        self.bottle = np.full(2, FULL_ML)
        self.glass = np.zeros(6)
        self.spilled = 0.
        self.air = np.zeros(2)
        self.parcels = []
        self.segments = []
        self.previous = None

    def step(self, dt, mouths, axes, bases, normals):
        """Advance from measured poses in metres and return outflow in ml/s."""
        velocity = np.zeros_like(mouths) if self.previous is None or dt <= 0 else (mouths-self.previous)/dt
        self.previous = mouths.copy()
        self.segments.clear()
        if dt <= 0:
            return np.zeros(2)
        retained = np.interp(axes[:, 2], COSINES, RETAINED_ML)
        excess = np.maximum(0., self.bottle-retained)
        # Neck-limited practice flow, in the range of the 30 ml/s C2 pour.
        released = np.minimum(excess, dt*np.minimum(55., 4.*np.sqrt(excess)))
        self.bottle -= released
        for b in np.flatnonzero(released):
            axis = axes[b]
            down = axis*axis[2] - UP
            lip = mouths[b] + down * (NECK_R_IN/max(1e-9, sqrt(down @ down)))
            self.parcels.append((b, released[b], lip, velocity[b] + .20*axis))
        if self.parcels:
            self._fall(dt, bases + GLASS_RIM*normals, normals)
        return released/dt

    def _fall(self, dt, rims, normals):
        remaining = []
        self.air.fill(0.)
        dv = UP * (-GRAVITY*dt)
        for b, ml, start, velocity in self.parcels:
            end = start + (velocity + .5*dv)*dt
            j, hit = _crossing(start, end, rims, normals)
            if j is not None:
                captured = min(ml, CAPACITY_ML-self.glass[j])
                self.glass[j] += captured
                self.spilled += ml-captured
            elif end[2] <= self.counter_z:
                self.spilled += ml
            else:
                self.air[b] += ml
                remaining.append((b, ml, end, velocity+dv))
            self.segments.append((start, hit))
        self.parcels = remaining

    def volumes(self):
        return dict(bottle_ml=self.bottle.tolist(), glass_ml=self.glass.tolist(), spilled_ml=float(self.spilled),
                    air_ml=float(self.air.sum()), air_side_ml=self.air.tolist())
