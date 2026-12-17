"""Opt-in model evaluation with lightweight cameras and wall-clock pacing."""

import json
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from test_evaluator_time_model import CountingPolicy, FakeEnv

from roboclock import cli
from roboclock.envs import create_env
from roboclock.envs.observation import Observation
from roboclock.evaluation import evaluator, pacing

PLAN = [{"task_id": "A1", "difficulty": "easy", "seed": 0, "control_delay": 0.004}]


class Wall:
    def __init__(self):
        self.now = 42.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, dt):
        self.sleeps.append(dt)
        self.now += dt


def test_pacing_rebases_after_a_stall(monkeypatch):
    wall = Wall()
    monkeypatch.setattr(pacing, "time", wall)
    clock = pacing.EpisodeClock(3.0)
    clock.pace(3.02)
    wall.now += 2.0
    clock.pace(3.04)
    clock.pace(3.06)
    assert wall.sleeps == pytest.approx([0.02, 0.02])
    assert clock.metrics(3.06, 2)["rtf"] == pytest.approx(0.06 / 2.04)


def test_preparing_vision_turns_preserves_actions_and_query_ticks(monkeypatch):
    from test_vision_llm_primitives import Bench, answer, start

    def play(prepare):
        bench = Bench()
        replies = [
            answer(("move_by", {"arm": "right", "by": [0, 0, 0.02]}), ("wait", {"seconds": 0.2})),
            answer(("move_by", {"arm": "right", "by": [0, 0, -0.02]})),
        ]
        policy, sent = start(monkeypatch, bench, replies)
        actions, queries = [], []
        for tick in range(80):
            obs = bench.observation()
            action = policy.prepare_action(obs) if prepare else None
            if action is None:
                action = policy.act(obs)
            if policy.queried:
                queries.append(tick)
            actions.append(action.copy())
            bench.apply(action)
        assert len(sent) == len(queries) >= 2
        return actions, queries

    original, times = play(False)
    prepared, prepared_times = play(True)
    assert prepared_times == times
    np.testing.assert_array_equal(prepared, original)


@pytest.mark.parametrize("model", ["block", "streaming", "concurrent"])
def test_pacing_preserves_policy_timing_and_physics(tmp_path, monkeypatch, model):
    wall = Wall()
    monkeypatch.setattr(pacing, "time", wall)
    monkeypatch.setattr(evaluator, "load_policy", lambda *_: CountingPolicy(reported=0.012))
    traces = []
    for enabled in (False, True):
        env = FakeEnv(0.184)
        env.realtime_env = enabled
        output = tmp_path / str(enabled)
        summary = evaluator.evaluate(env, PLAN, "test:make", output, time_model=model, policy_hz=25)
        row = json.loads((output / "episodes.jsonl").read_text())
        manifest = json.loads((output / "manifest.json").read_text())
        assert manifest["realtime_env"] is row["realtime_env"] is enabled
        if model == "concurrent":
            assert summary["overall"]["mean_concurrent_sim_time"] == row["concurrent_sim_time"]
            assert summary["overall"]["mean_floored_queries"] == row["floored_queries"]
        traces.append((env.timeline, row["query_times_s"], row["measured_inference_latencies_s"]))
        if enabled:
            assert row["episode_wall_time_s"] == pytest.approx(0.184)
            assert row["rtf"] == pytest.approx(1)
            assert row["render_fps"] == 0
            assert summary["overall"]["mean_rtf"] == pytest.approx(1)
        else:
            assert wall.sleeps == [] and "rtf" not in row
    assert traces[0] == traces[1]


@pytest.mark.parametrize("domain", ["lab", "hospital", "household", "industry", "sports"])
def test_model_camera_profile_for_each_domain(monkeypatch, domain):
    monkeypatch.setattr("roboclock.simulators.isaac.version.require_isaac6", lambda *_: None)
    if domain == "lab":
        monkeypatch.setattr(
            "roboclock.envs.lab.env.LabEnv.make_backend",
            lambda *_: SimpleNamespace(robodojo_cameras=True, close=lambda: None),
        )
    if domain == "industry":
        monkeypatch.setattr("roboclock.envs.industry.env.IndustryEnv._configure_renderer", lambda _: None)
    env = create_env(domain, "B1", "easy", runtime=object(), depth=True, realtime_env=True)
    try:
        assert env.realtime_env
        for key, size in [("rgb", (480, 640)), ("left_wrist_rgb", (240, 320)), ("right_wrist_rgb", (240, 320))]:
            assert env.observation_space[key].shape == (*size, 3)
            assert env.observation_space[key.replace("rgb", "depth")].shape == size
    finally:
        env.close()


@pytest.mark.parametrize("policy, model", [
    ("roboclock.envs.lab.policies.xvla:make", "concurrent"),
    ("roboclock.envs.lab.policies.openwam:make", "concurrent"),
    ("roboclock.envs.lab.policies.openwam:make", "streaming"),
    ("roboclock.policies.vision_llm_primitives:make", "concurrent"),
    ("roboclock.policies.vision_llm_primitives:make", "block"),
])
def test_cli_keeps_model_and_delivers_preview_observations(monkeypatch, tmp_path, policy, model):
    from envs.lab import test_openwam_policy, test_xvla_policy
    from test_vision_llm_primitives import Bench, answer, spaces

    from roboclock.envs.lab.policies import openwam, xvla

    monkeypatch.setattr(pacing, "time", Wall())
    monkeypatch.setattr(cli, "import_symbol", lambda *_: lambda **kw: nullcontext(object()))
    monkeypatch.setattr(xvla, "xpolicylab_connection", test_xvla_policy.FakeServer)
    monkeypatch.setattr(openwam, "xpolicylab_connection", test_openwam_policy.FakeServer)
    messages = []

    def chat(url, body, *args, **kwargs):
        if model == "concurrent":
            assert threading.current_thread() is not threading.main_thread()
        messages.append(body)
        return answer(("wait", {"seconds": 0.2}))

    monkeypatch.setattr("roboclock.policies.vision_llm_primitives.policy.request_chat", chat)

    class Rig(FakeEnv):
        def __init__(self):
            super().__init__(0.56)
            self.action_space, self.observation_space = spaces()
            self.bench = Bench()
            self.captures = 0

        def observation(self):
            self.bench.time = self.task.time
            data = self.bench.observation()
            images = {}
            for key in ("rgb", "left_wrist_rgb", "right_wrist_rgb"):
                size = (480, 640) if key == "rgb" else (240, 320)
                data.pop(key)
                images[key] = np.full((*size, 3), 90, np.uint8)
                images[key.replace("rgb", "depth")] = np.ones(size, np.float32)

            def render():
                assert threading.current_thread() is threading.main_thread()
                self.captures += 1
                return images

            return Observation(data, images, render, lambda: self.task.time)

        def close(self):
            pass

    env = Rig()

    def factory(domain, task, difficulty, **kw):
        assert kw["realtime_env"] and kw["depth"]
        assert difficulty == "medium"
        env.realtime_env = True
        return env

    monkeypatch.setattr(cli, "create_env", factory)
    timing = [] if model == "concurrent" else ["--time-model", model]
    assert cli.main([
        "eval", "--task", "A1", "--seeds", "1", "--difficulty", "medium",
        "--policy", policy, *timing, "--policy-hz", "25",
        "--inference-latency", "zero" if "vision_llm" in policy else "measured",
        "--realtime-env", "--depth", "--output", str(tmp_path),
    ]) == 0
    row = json.loads((tmp_path / "episodes.jsonl").read_text())
    assert row["policy"] == policy and row["time_model"] == evaluator.TIME_MODELS[model]
    assert row["realtime_env"] and row["queries"] > 0
    assert row["rendered_observations"] == env.captures > 0
    assert row["render_fps"] == pytest.approx(env.captures / row["episode_wall_time_s"])
    if "vision_llm" in policy:
        assert row["queries"] == len(messages) == env.captures >= 2
        parts = messages[0]["messages"][-1]["content"]
        assert sum(part["type"] == "image_url" for part in parts) == 3
