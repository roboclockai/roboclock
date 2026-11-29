"""The collected fractions' tint must follow their dilution."""

import numpy as np

from roboclock.envs.lab.chromatography_visuals import CLEAR_SOLVENT, solution_tint
from roboclock.envs.lab.tasks.registry import make_task


def test_clear_eluent_and_fraction_dilution():
    task = make_task("A3")
    np.testing.assert_allclose(solution_tint([0, 0, 0, 0], 10, task.colors), CLEAR_SOLVENT)
    strong = solution_tint([10, 0, 0, 0], 10, task.colors)
    diluted = solution_tint([10, 0, 0, 0], 20, task.colors)
    assert np.all(strong <= diluted) and np.all(diluted <= CLEAR_SOLVENT)
    assert strong[2] > strong[0]  # Blue fraction remains blue through absorption.
