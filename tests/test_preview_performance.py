"""Checks for the interactive Isaac fast paths without starting Kit."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def test_preview_settings_are_scoped_even_on_build_failure(monkeypatch):
    from roboclock.simulators.isaac.preview import scene_settings

    threads = "/persistent/physics/numThreads"
    cylinders = "/physics/collisionApproximateCylinders"
    original = {threads: 8, cylinders: False}
    values = original.copy()
    settings = SimpleNamespace(get=values.get, set=values.__setitem__)
    monkeypatch.setitem(
        sys.modules,
        "carb",
        SimpleNamespace(settings=SimpleNamespace(get_settings=lambda: settings)),
    )
    with scene_settings(False, cylinders=True):
        assert values == original
    with pytest.raises(RuntimeError), scene_settings(True, cylinders=True):
        assert values == {threads: 0, cylinders: True}
        raise RuntimeError("build failed")
    assert values == original


def test_preview_race_preserves_bore_and_rolling_radius():
    from roboclock.envs.industry.native.bearing_arx_task import race_sections

    vertices = np.array([[0.013, -0.011, 0.0], [0.0, 0.011, 0.035]])
    for points, _ in race_sections(vertices):
        xz = points[:, [0, 2]]
        radial = xz.mean(axis=0)
        radial /= np.linalg.norm(radial)
        assert min(xz @ radial) == pytest.approx(0.013)
        assert max(np.linalg.norm(xz, axis=1)) == pytest.approx(0.035)
        assert np.ptp(points[:, 1]) == pytest.approx(0.022)


def test_only_pan_post_pairs_are_unscored():
    from roboclock.envs.industry.native.palette_arx_task import resting_on_feeder

    pan, post = "/World/Pans/Pan0_0", "/World/FeederPosts/Color0_0"
    assert resting_on_feeder(pan, post) and resting_on_feeder(post, pan)
    for other in ("/World/ARX/left/link7", "/World/Palettes/Case0", "/World/Carriers/Carrier1"):
        assert not resting_on_feeder(pan, other)
        assert not resting_on_feeder(post, other)


def test_preview_pose_matches_rigid_transform():
    from roboclock.simulators.isaac.embodiments.rig import preview_pose

    rng = np.random.default_rng(17)
    mount = Rotation.from_euler("y", 90, degrees=True)
    for rotation in Rotation.random(100, random_state=rng):
        p, offset = rng.normal(size=(2, 3))
        position, q = preview_pose(p, np.roll(rotation.as_quat(), 1) * 1.001, offset)
        np.testing.assert_allclose(position, p + rotation.apply(offset), atol=1e-12)
        actual = Rotation.from_quat(np.roll(q, -1))
        np.testing.assert_allclose(actual.as_matrix(), (rotation * mount).as_matrix(), atol=1e-12)


def test_nearby_ik_respects_bounds_and_falls_back():
    from roboclock.simulators.isaac.embodiments.kinematics import USDKinematics

    kin = USDKinematics.__new__(USDKinematics)
    kin.low, kin.high = -np.ones(6), np.ones(6)
    kin.error_and_jacobian = lambda q, target, rot: (q - target, np.eye(6))
    kin.solve = lambda target, rot, seed: (seed, 1.0)
    start = np.full(6, 0.95)
    q, error = kin.solve_nearby(start + 0.01, None, start)
    np.testing.assert_allclose(q, start + 0.01)
    assert error < 1e-6
    q, error = kin.solve_nearby(start + 0.1, None, start)
    np.testing.assert_array_equal(q, start)
    assert error == 1.0


@pytest.mark.parametrize("realtime", [False, True])
def test_single_rate_capture_is_opt_in_at_startup(monkeypatch, realtime):
    from roboclock.simulators.isaac import compat, diagnostics, runtime

    options = {}
    app = SimpleNamespace(__file__=__file__, SimulationApp=options.update)
    monkeypatch.setitem(sys.modules, "isaacsim", app)
    monkeypatch.setattr(runtime, "installed_version", lambda: "6.0.1")
    monkeypatch.setattr(runtime, "required_python", lambda version: sys.version_info[:2])
    monkeypatch.setattr(diagnostics, "select_headless_driver", lambda: None)
    monkeypatch.setattr(
        diagnostics, "graphics_status", lambda: dict(libraries={}, vulkan_gpu_enumeration=True)
    )
    monkeypatch.setattr(compat, "apply", lambda: [])
    runtime.IsaacRuntime(realtime=realtime)
    args = options["extra_args"]
    assert ("--/rtx/hydra/supportMultiTickRate=false" in args) == realtime
    assert ("--/app/updateOrder/checkForHydraRenderComplete=1000" in args) == realtime
    assert "--/app/hydraEngine/waitIdle=true" in args


def test_auto_recovery_is_bounded_and_manual_pacing_is_unchanged(monkeypatch):
    from roboclock.policies.teleop import policy
    from roboclock.policies.teleop.pacing import FrameBudget

    budget = FrameBudget(work=0.5, last_capture=0.4)
    instance = SimpleNamespace(
        frozen=False, pace=(0.0, 0.0), speed=1.0, auto_fps=True, budget=budget
    )
    monkeypatch.setattr(policy.time, "monotonic", lambda: 1.4)
    policy.TeleopPolicy._pace(instance, 1.0)
    assert instance.pace == (0.0, 0.0)
    budget.work = 0.95
    assert budget.recovery(1.0) == pytest.approx(0.1)
    budget.work = 1.01
    assert budget.recovery(1.0) == 0.0
    instance.auto_fps = False
    budget.work = 0.5
    policy.TeleopPolicy._pace(instance, 1.0)
    assert instance.pace == (1.4, 1.0)


def test_profiler_reports_errors_and_finishes_sweep_before_failing(monkeypatch, tmp_path):
    import json
    import runpy
    from contextlib import nullcontext
    from pathlib import Path

    script = Path(__file__).parents[1] / "scripts" / "teleop" / "profile_tasks.py"
    main = runpy.run_path(str(script))["main"]
    output = tmp_path / "timings.jsonl"
    rows = iter([dict(rtf=0.97), ValueError("camera missing"), dict(rtf=1.00)])

    def sample(*args):
        item = next(rows)
        if isinstance(item, ValueError):
            raise item
        return item

    monkeypatch.setitem(main.__globals__, "IsaacRuntime", lambda **kw: nullcontext())
    monkeypatch.setitem(
        main.__globals__, "create_env", lambda *a, **kw: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setitem(main.__globals__, "paced", sample)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "lab",
            "--tasks",
            "A1",
            "B1",
            "C1",
            "--paced",
            "--min-rtf",
            "0.98",
            "--output",
            str(output),
        ],
    )
    with pytest.raises(RuntimeError, match="lab/A1, lab/B1"):
        main()
    written = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["task"] for row in written] == ["A1", "B1", "C1"]
    assert written[1]["error"] == "camera missing"
    assert written[2]["rtf"] == 1


def test_chess_return_after_lift_needs_no_ik():
    from roboclock.envs.sports.adapters.chess import RETIRE_RETURN_JOINT_SPEED, retire_command
    from roboclock.envs.sports.joints import joint_step_speed

    rig = SimpleNamespace(
        arm_ids={"left": np.arange(6)},
        grip_ids={"left": [6, 7]},
        command=np.arange(16, dtype=float),
    )
    robot = SimpleNamespace(get_joint_positions=lambda: np.ones(16))
    view = SimpleNamespace(rig=rig, robot=robot, active_side="left")
    backend = SimpleNamespace(states={"black": {"tool_position": np.array([0.0, 0.0, 1.1])}})
    adapter = SimpleNamespace(backend=backend, views={"black": view}, home={"black": np.zeros(16)})
    dt = 0.02
    result = retire_command(adapter, "black", SimpleNamespace(dt=dt), dict(lifted=True))
    expected = 1 - joint_step_speed(RETIRE_RETURN_JOINT_SPEED, 30, dt) * dt
    np.testing.assert_allclose(result[:6], expected)
    np.testing.assert_array_equal(result[8:], rig.command[8:])
