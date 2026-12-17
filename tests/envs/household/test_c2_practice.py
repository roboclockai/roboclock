"""C2 practice flow and profile selection, without an Isaac runtime."""
import numpy as np
import pytest

from roboclock import practice
from roboclock.envs.household.c2_x5.flow import CAPACITY_ML, FULL_ML, ColaFlow
from roboclock.envs.household.c2_x5.geometry import GLASS_FLOOR, GLASS_RIM, LINE_Z, ML_PER_M
from roboclock.envs.household.tasks.registry import make_task

DT = .02
BASES = np.zeros((6, 3))
BASES[:, 0] = np.arange(6)*.10
NORMALS = np.tile([0., 0., 1.], (6, 1))
UPRIGHT = NORMALS[:2]
POUR = np.array([[1., 0., 0.], [-1., 0., 0.]])
MOUTHS = BASES[[0, 5]] + [[-.015, 0, GLASS_RIM+.035], [.015, 0, GLASS_RIM+.035]]


def check_total(model):
    v = model.volumes()
    assert sum(v["air_side_ml"]) == pytest.approx(v["air_ml"])
    assert sum(v["glass_ml"]) + sum(v["bottle_ml"]) + v["air_ml"] + v["spilled_ml"] == pytest.approx(2*FULL_ML)


def test_fast_flow_only_in_easy_household_c2(monkeypatch):
    from roboclock.envs.household.x5 import episode

    monkeypatch.setattr(episode.importlib, "import_module", lambda name: name)
    for interactive in (True, False):
        with practice.session("household", "C2", enabled=interactive):
            assert episode.sim_module("C2", "easy").endswith(".c2_x5.fast")
            for level in ("medium", "hard"):
                assert episode.sim_module("C2", level).endswith(".c2_x5.sim")
            assert episode.sim_module("A4", "easy").endswith(".a4_x5.sim")


def test_dual_pour_and_tail_after_righting():
    model = ColaFlow(0.)
    assert FULL_ML == pytest.approx(308.88)
    assert (LINE_Z-GLASS_FLOOR)*ML_PER_M == pytest.approx(90.)
    for _ in range(50):
        model.step(DT, MOUTHS, UPRIGHT, BASES, NORMALS)
    assert model.bottle.tolist() == [FULL_ML]*2
    model.step(DT, MOUTHS, POUR, BASES, NORMALS)
    assert np.all(model.air > 0) and not model.glass.any()
    remaining = model.bottle.copy()
    check_total(model)
    for _ in range(10):
        model.step(DT, MOUTHS, UPRIGHT, BASES, NORMALS)
    np.testing.assert_equal(model.bottle, remaining)
    np.testing.assert_allclose(model.glass[[0, 5]], FULL_ML-remaining)
    assert not model.air.any() and not model.segments and model.spilled == 0
    check_total(model)


def test_miss_and_side_entry_are_spills():
    model = ColaFlow(0.)
    mouths = MOUTHS.copy()
    mouths[0, 1] += .04
    mouths[1, 2] = GLASS_RIM-.001
    for _ in range(25):
        model.step(DT, mouths, POUR, BASES, NORMALS)
    assert model.spilled > 15 and not model.glass.any()
    check_total(model)


def test_landing_uses_current_rim_position():
    model = ColaFlow(0.)
    model.step(DT, MOUTHS, POUR, BASES, NORMALS)
    moved = BASES.copy()
    moved[0, 1] += .04
    for _ in range(12):
        model.step(DT, MOUTHS, UPRIGHT, moved, NORMALS)
    assert model.glass[0] == 0 and model.spilled > 0
    assert model.spilled == pytest.approx(model.glass[5])
    check_total(model)


def test_overflow_and_tilt_dependent_residual():
    model = ColaFlow(0.)
    for _ in range(600):
        model.step(DT, MOUTHS, POUR, BASES, NORMALS)
    assert model.glass[0] == pytest.approx(CAPACITY_ML)
    assert model.spilled > 0 and not model.air.any()
    assert 0 < model.bottle[0] < FULL_ML
    for _ in range(350):
        model.step(DT, MOUTHS, -UPRIGHT, BASES, NORMALS)
    assert not model.bottle.any() and not model.air.any()
    check_total(model)


def test_six_glasses_through_existing_judge():
    model = ColaFlow(0.)
    task = make_task("C2", "easy", 0)

    def advance(axes, released=False):
        model.step(DT, mouths, axes, BASES, NORMALS)
        task.update({k: v for k, v in model.volumes().items() if k in task.SIGNALS})
        task.update(dict(bottle_released_upright=(released, released)))
        task.advance(DT)

    for i in range(3):
        mouths = MOUTHS + [[.1*i, 0, 0], [-.1*i, 0, 0]]
        advance(UPRIGHT)
        for _ in range(400):
            advance(-UPRIGHT)
            if model.glass[i] >= 88.:
                break
        assert task.served_count() == 2*i
        for _ in range(60):
            advance(UPRIGHT)
        assert task.served_count() == 2*(i+1)
        check_total(model)
    assert not task.physical_success
    for _ in range(60):
        advance(UPRIGHT, True)
    assert task.physical_success and "all_served" in task.events


def test_partial_tilt_stops_as_the_surface_recedes():
    model = ColaFlow(0.)
    angle = np.deg2rad(85)
    axes = UPRIGHT.copy()
    axes[0] = [np.sin(angle), 0., np.cos(angle)]
    for _ in range(220):
        rate = model.step(DT, MOUTHS, axes, BASES, NORMALS)
    assert rate.tolist() == [0., 0.]
    assert 0 < model.glass[0] < 80
    assert model.bottle[1] == FULL_ML and not model.glass[1:].any()
    assert model.spilled == 0
    check_total(model)


def test_stream_inherits_sideways_motion_of_the_mouth():
    model = ColaFlow(0.)
    previous = MOUTHS.copy()
    previous[0, 1] -= .012
    model.step(DT, previous, UPRIGHT, BASES, NORMALS)
    model.step(DT, MOUTHS, POUR, BASES, NORMALS)
    for _ in range(12):
        model.step(DT, MOUTHS, UPRIGHT, BASES, NORMALS)
    assert model.glass[0] == 0 and model.glass[5] > 0
    assert model.spilled == pytest.approx(model.glass[5])
    check_total(model)
