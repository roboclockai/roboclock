"""Geometry and dye tint of the A3 packed column (no fluid dynamics)."""

import numpy as np

BED_BOTTOM = 0.275
BED_TOP = 0.665
BAND_SPEED = 0.0035
BED_RADIUS = 0.0228
CLEAR_SOLVENT = np.array([0.985, 0.995, 1.0])


def solution_tint(component_ml, total_ml, colors):
    """Absorption tint accounts for dilution by the collected clear eluent."""
    fractions = np.asarray(component_ml) / max(float(total_ml), 1e-9)
    absorbance = -np.log(0.22 + 0.78 * np.asarray(colors))
    return CLEAR_SOLVENT * np.exp(-(fractions @ absorbance))
