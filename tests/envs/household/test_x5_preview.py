"""Interactive scene composition and geometric measurement equivalence."""

import itertools

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roboclock.envs.household.x5.measurements import container_volumes, cube_tops


def test_landed_ice_height_matches_each_oriented_corner():
    rng = np.random.default_rng(10)
    corners = np.array(list(itertools.product([-1, 1], repeat=3))) * [0.015, 0.014, 0.007]
    for count in [1, 7, 16]:
        center = rng.normal(size=3)
        glass = Rotation.random(random_state=rng)
        positions = rng.normal(size=(16, 3))
        rotations = Rotation.random(16, random_state=rng)
        landed = np.arange(16) < count
        rng.shuffle(landed)
        quats = rotations.as_quat()[:, [3, 0, 1, 2]]
        # Waiting or moving cubes must not affect the liquid level.
        expected = []
        for i in np.flatnonzero(landed):
            world = positions[i] + rotations[i].apply(corners)
            expected.append(glass.inv().apply(world - center)[:, 2].max())
        actual = cube_tops(center, glass, positions, quats, landed, corners)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_tilted_container_counts_match_full_scan_and_preserve_spill_mask():
    rng = np.random.default_rng(4)
    centers = rng.normal(scale=0.1, size=(6, 3))
    centers[1] = centers[0]  # overlapping measurements still count independently
    rotations = Rotation.from_euler("y", np.array([0, 0, 90, -90, 137, 180])[:, None], degrees=True)
    radius, lo, hi = 0.026, -0.002, 0.317
    points = np.vstack([
        rng.normal(scale=0.17, size=(15000, 3)),
        centers[0] + np.array([[0, 0, lo], [0, 0, hi], [radius, 0, 0], [0, 0, 0]]),
    ])
    expected_free = rng.random(len(points)) > 0.1
    free = expected_free.copy()
    expected = []
    for center, rotation in zip(centers, rotations):
        x, y, z = rotation.inv().apply(points - center).T
        inside = (x**2 + y**2 < radius**2) & (z > lo) & (z < hi)
        expected.append(inside.sum() * 0.027)
        expected_free &= ~inside
    actual = container_volumes(points, free, centers, rotations, radius, lo, hi, 0.027)
    assert actual == expected
    np.testing.assert_array_equal(free, expected_free)


def test_preview_keeps_background_transform_and_disabled_colliders(tmp_path, monkeypatch):
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from roboclock.envs.household.x5 import scene_lib as lib

    # Exercise reference composition with an actual sublayer, without requiring
    # the external kitchen asset pack or starting a GPU session.
    source = Usd.Stage.CreateNew(str(tmp_path / "source.usda"))
    root = UsdGeom.Xform.Define(source, "/Room").GetPrim()
    source.SetDefaultPrim(root)
    wall = UsdGeom.Cube.Define(source, "/Room/Wall")
    UsdPhysics.CollisionAPI.Apply(wall.GetPrim())
    source.GetRootLayer().Save()

    def room(stage):
        prim = UsdGeom.Xform.Define(stage, "/World/Kitchen")
        prim.GetPrim().GetReferences().AddReference("./source.usda")
        lib.freeze(prim.GetPrim())
        prim.AddTranslateOp().Set(Gf.Vec3d(-0.2, -1.1, 0))
        stage.DefinePrim("/World/Kitchen/ActionGraph", "OmniGraph")
        return {}

    monkeypatch.setattr(lib, "kitchen", room)
    initial = Usd.Stage.CreateNew(str(tmp_path / "initial.usda"))
    lib.preview_kitchen(initial, tmp_path)
    initial.GetRootLayer().Save()
    sim = Usd.Stage.CreateNew(str(tmp_path / "sim.usda"))
    sim.GetRootLayer().subLayerPaths.append("./initial.usda")
    assert sim.GetPrimAtPath("/World/Backdrop").IsInstance()
    proxy = sim.GetPrimAtPath("/World/Backdrop/Kitchen/Wall")
    assert proxy.IsInstanceProxy() and not proxy.HasAPI(UsdPhysics.CollisionAPI)
    pos = UsdGeom.XformCache().GetLocalToWorldTransform(proxy).ExtractTranslation()
    np.testing.assert_allclose(pos, [-0.2, -1.1, 0])
    assert not sim.GetPrimAtPath("/World/Backdrop/Kitchen/ActionGraph").IsActive()
