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
