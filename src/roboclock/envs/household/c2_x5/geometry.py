"""Shared C2 container dimensions (m) and resting fluid grid, independent of USD."""
import numpy as np

BOTTLE_R, BOTTLE_R_IN, BODY_TOP, NECK_R_IN, MOUTH_Z = .027, .024, .26, .011, .315
GLASS_R, GLASS_R_IN, GLASS_FLOOR, GLASS_RIM = .029, .0255, .006, .085
TARGET_ML = 90.
SP = .003  # resting particle spacing
ML = SP**3*1e6
# At rest the liquid sits one particle radius away from the wall.
LIQUID_R = GLASS_R_IN - SP/2
ML_PER_M = np.pi * LIQUID_R**2 * 1e6
LINE_Z = GLASS_FLOOR + TARGET_ML/ML_PER_M


def fill_grid():
    """One bottle, with the original 3.5 mm wall clearance."""
    r = BOTTLE_R_IN-.0035
    coords = np.arange(-r, r+1e-9, SP)
    layer = [(x, y) for x in coords for y in coords if x*x+y*y <= r*r]
    return layer, np.arange(.0095, BODY_TOP-.012, SP)
