"""Interactive camera contracts, without launching Isaac."""

import pytest

from roboclock.envs.registry import create_env


@pytest.mark.parametrize("domain,task", [("industry", "B2"), ("hospital", "B1"), ("sports", "B1")])
@pytest.mark.parametrize("realtime", [True, False])
def test_camera_contract(monkeypatch, domain, task, realtime):
    monkeypatch.setattr("roboclock.simulators.isaac.version.require_isaac6", lambda *_: None)
    if domain == "industry":
        from roboclock.envs.industry.env import IndustryEnv

        monkeypatch.setattr(IndustryEnv, "_configure_renderer", lambda self: None)
    env = create_env(domain, task, "easy", runtime=object(), depth=True, teleop_realtime=realtime)
    try:
        spaces = env.observation_space.spaces
        assert spaces["rgb"].shape == (480, 640, 3)
        assert spaces["depth"].shape == (480, 640)
        for side in ("left", "right"):
            assert spaces[f"{side}_wrist_rgb"].shape == ((240, 320, 3) if realtime else (480, 640, 3))
            assert spaces[f"{side}_wrist_depth"].shape == spaces[f"{side}_wrist_rgb"].shape[:2]
    finally:
        env.close()


def test_preview_waits_for_rgb_and_depth_after_pose_sync(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock, call

    from roboclock.simulators.isaac.preview import Preview

    events = Mock()
    physx = SimpleNamespace(get_physx_interface=lambda: events.physics)
    monkeypatch.setitem(sys.modules, "omni", SimpleNamespace(physx=physx))
    monkeypatch.setitem(sys.modules, "omni.physx", physx)
    monkeypatch.setattr("roboclock.simulators.isaac.rendering.capture_camera", events.capture)
    Preview(True).render()
    assert events.mock_calls == [call.physics.update_transformations(False, True), call.capture(1)]


def test_preview_budget_excludes_sleep_and_responds_to_load():
    from roboclock.policies.teleop.pacing import FrameBudget

    budget = FrameBudget()
    assert budget.interval(1) == 0.5
    budget.previous = (0, 100)
    budget.step(0.02, 100.01)
    budget.rendered(0.05)
    assert budget.work == pytest.approx(0.5)
    assert budget.interval(1) == pytest.approx(0.05 / 0.42)
    budget.step(0.02, 110)
    assert budget.work == pytest.approx(0.5)
    budget.work = 0.9
    assert 0.2 < budget.interval(1) < 1
    budget.work = 3
    assert budget.interval(1) * 3 == pytest.approx(0.05 / 0.08)
    assert budget.interval(0.1) == pytest.approx(0.01)
    budget.work = 0.5
    budget.rendered(0.24)
    assert budget.interval(1) == pytest.approx(0.24 / 0.42)
    for _ in range(20):
        budget.rendered(0.02)
    assert budget.interval(1) == 0.1


def test_industry_contact_projection():
    from types import SimpleNamespace

    import numpy as np

    from roboclock.envs.industry.native.arx_cell_task import normal_impulse

    rng = np.random.default_rng(1)
    for _ in range(100):
        a, b = rng.normal(size=(2, 3)).astype(np.float32).tolist()
        assert normal_impulse(SimpleNamespace(impulse=a, normal=b)) == pytest.approx(abs(np.dot(a, b)))


def test_cached_grasp_forces_keep_duration_and_release():
    import numpy as np

    from roboclock.physics.contacts import GraspTracker

    reference, batched = GraspTracker(), GraspTracker()
    for force in (0, 0.02, 0.15, 0.2, 0.0):
        forces = np.array([[force, 0, 0], [-force, 0, 0]])
        args = ("item", forces, 0.02, *np.zeros((4, 3)), 0.01, 0.04, 0.02)
        assert reference.update(*args) == batched.update(*args, norms=np.linalg.norm(forces, axis=-1))
        assert reference.durations == batched.durations


def test_liquid_ring_update_matches_rebuild():
    import numpy as np

    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    from roboclock.simulators.isaac.visual_geometry import author_mesh, revolved, update_revolved

    stage = Usd.Stage.CreateInMemory()
    mesh = author_mesh(stage, "/phase", revolved([(0, 0), (0.1, 0.2), (0, 0.2)]))
    for level in (0.0, 0.05, 0.13):
        profile = [(0, 0), (0.2, max(level, 0.0001)), (0, level)]
        update_revolved(mesh, profile)
        points, uv, indices = revolved(profile)
        np.testing.assert_allclose(mesh.GetPointsAttr().Get(), points, atol=1e-8)
        np.testing.assert_allclose(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get(), uv, atol=1e-8)
        np.testing.assert_array_equal(mesh.GetFaceVertexIndicesAttr().Get(), indices)


def test_tube_crossing_matches_full_column_bisection():
    import numpy as np

    from roboclock.envs.lab.tube_liquid import TubeLiquid

    model = TubeLiquid()
    rng = np.random.default_rng(77)
    for fill in (0, .03, .35, .82, .95, 1):
        for slope in (0, .01, .5, 2, 8):
            model.volume = model.capacity * fill
            normal = np.r_[rng.normal(size=2) * slope, 1.]
            model.normal = n = normal / np.linalg.norm(normal)
            model.solve_level()
            level = model.level
            lo = float(np.min(model.xy @ n[:2] + model.base * n[2]))
            hi = float(np.max(model.xy @ n[:2] + model.top * n[2]))
            for _ in range(28):
                model.level = (lo + hi) / 2
                if float(np.sum(model.heights(model.xy) - model.base) * model.area) < model.volume:
                    lo = model.level
                else:
                    hi = model.level
            assert level == (lo + hi) / 2


def test_ward_occupancy_matches_per_well_predicate():
    from types import SimpleNamespace

    import numpy as np

    from roboclock.envs.hospital.bedside.ward_c4 import in_well, measure

    rng = np.random.default_rng(144)
    targets = {
        str(i): SimpleNamespace(position=np.array([i * .05, 0, 0]),
                                half_extents=np.array([.02, .02, .04]), support_z=.76)
        for i in range(6)
    }
    shape = SimpleNamespace(height=.10, radius=.011)
    shapes = dict.fromkeys(range(12), shape)
    backend = SimpleNamespace(layout=SimpleNamespace(shapes=shapes, targets=targets))
    for _ in range(20):
        objs = {i: SimpleNamespace(
            position=np.array([.05 * (i % 6), 0, .81]) + rng.normal(size=3) * .014,
            orientation=np.r_[1., rng.normal(size=3) * .04]) for i in shapes}
        expected = {key: i for i, obj in objs.items() for key, target in targets.items()
                    if in_well(shape, obj, target, lenient=True)}
        assert measure(backend, SimpleNamespace(objects=objs))["ward_c4"]["occupancy"] == expected


def test_preview_partitions_keep_hull_and_use_fewer_pieces():
    import numpy as np

    from roboclock.envs.industry.native.v2.convex_partition import contact_volumes

    points = np.random.default_rng(5).normal(size=(80, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    _, official = contact_volumes(points, realtime=False)
    _, preview = contact_volumes(points, realtime=True)
    assert preview["pieces"] < official["pieces"]
    assert preview["partition_volume"] == pytest.approx(official["original_volume"])
    assert preview["max_outward_error"] < 1e-8
