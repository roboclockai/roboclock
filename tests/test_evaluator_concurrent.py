"""Concurrent time model: queries on a worker thread while the simulation runs, with the results
of the streaming model."""

import json
import threading
import time

import numpy as np
import pytest
from test_evaluator_time_model import FakeEnv, ticks_of

from roboclock.envs import observation as lazy
from roboclock.evaluation import evaluator

PLAN = [{"task_id": "A1", "difficulty": "easy", "seed": 0, "control_delay": 0.0}]


class Policy:
    """Returns chunks [10k, 10k + 1, ...] of `length` actions. Each query really takes
    `seconds` (list: one per query, the last repeating) and may report its own latency."""

    def __init__(self, seconds=0.0, reported=None, length=1, threshold=None, tokens=None):
        self.seconds = seconds if isinstance(seconds, list) else [seconds]
        self.reported, self.length, self.threshold = reported, length, threshold
        if tokens is not None:
            self.inference_model, self.last_output_tokens = "test/model", tokens

    def reset(self, observation):
        self.seen, self.applied, self.remaining, self.log = [], [], [], []
        self.threads, self.ticks, self.overlapping = [], [], 0
        self.busy = False

    def act_chunk(self, observation):
        assert not self.busy
        self.busy = True
        self.log.append("act")
        query = len(self.seen)
        self.seen.append(observation["time"])
        self.threads.append(threading.current_thread())
        before = self.env.ticks
        time.sleep(self.seconds[min(query, len(self.seconds) - 1)])
        self.ticks.append((before, self.env.ticks))
        if self.reported is not None:
            self.last_inference_latency = self.reported
        self.busy = False
        first = 10.0 * (query + 1)
        return np.arange(first, first + self.length, dtype=np.float32)[:, None]

    def on_action(self, query, index):
        self.overlapping += self.busy
        self.log.append("on_action")
        self.applied.append((query, index))

    def wants_query(self, remaining):
        self.overlapping += self.busy
        self.remaining.append(remaining)
        return self.threshold is None or remaining <= self.threshold


def run(monkeypatch, output, policy, env=None, delay=0.0, max_time=0.2, **kwargs):
    env = env or FakeEnv(max_time)

    def load(_name, loaded_env):
        policy.env = loaded_env
        return policy

    monkeypatch.setattr(evaluator, "load_policy", load)
    evaluator.evaluate(env, [{**PLAN[0], "control_delay": delay}], "module:factory", output, **kwargs)
    row = json.loads((output / "episodes.jsonl").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    return env, row, manifest


@pytest.fixture
def speeds(tmp_path):
    path = tmp_path / "speeds.yaml"
    path.write_text("models:\n  test/model:\n    max_tokens_per_s: 1000\n    ttft_s: 0.010\n")
    return path


# Reported latencies (never below the 1 ms the query really takes) make both runs deterministic.
CASES = {
    "one action per query": dict(policy=dict(reported=0.030)),
    "latency of a whole period": dict(policy=dict(reported=0.040)),
    "latency inside one period": dict(policy=dict(reported=0.013)),
    "chunks replace chunks": dict(policy=dict(reported=0.030, length=4), max_time=0.3),
    "long latency, last action holds": dict(policy=dict(reported=0.100, length=2)),
    "skipped observations": dict(policy=dict(reported=0.030, length=3, threshold=0), max_time=0.4),
    "control delay": dict(policy=dict(reported=0.030, length=4), delay=0.010),
    "episode ends under a query": dict(policy=dict(reported=0.150, length=2)),
    "25 Hz policy": dict(policy=dict(reported=0.030, length=4), policy_hz=25, max_time=0.4),
    "zero latency": dict(policy=dict(), inference_latency="zero"),
    "zero latency, chunks": dict(
        policy=dict(length=3, threshold=0), inference_latency="zero", delay=0.004
    ),
    "ideal latency": dict(policy=dict(tokens=30), inference_latency="ideal", ideal=True),
}


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_concurrent_gives_what_streaming_gives(monkeypatch, tmp_path, speeds, case):
    case = dict(case)
    settings = case.pop("policy")
    if case.pop("ideal", False):
        case["model_speeds"] = speeds
    runs = {}
    for time_model in ("streaming", "concurrent"):
        policy = Policy(seconds=0.001, **settings)
        env, row, manifest = run(
            monkeypatch, tmp_path / time_model, policy, time_model=time_model, **case
        )
        runs[time_model] = env, row, policy
    (streaming, expected, reference), (concurrent, row, policy) = runs.values()
    assert manifest["time_model"] == row["time_model"] == "streaming_concurrent"
    assert concurrent.timeline == streaming.timeline  # same targets on every physics tick
    assert policy.seen == reference.seen
    # The policy is called in the same order: on_action calls due under a query follow it.
    assert policy.log == reference.log
    assert policy.applied == reference.applied and policy.remaining == reference.remaining
    for key in ("queries", "query_times_s", "stream_interval", "mean_action_delay"):
        assert row[key] == expected[key], key
    if case.get("inference_latency") != "zero":  # zero mode records each query's wall time
        assert row["mean_inference_latency"] == pytest.approx(expected["mean_inference_latency"])
    assert row["floored_queries"] == 0
    assert policy.overlapping == 0
    assert all(thread is not threading.main_thread() for thread in policy.threads)
    assert all(thread is threading.main_thread() for thread in reference.threads)


@pytest.mark.parametrize("realtime", [False, True])
def test_default_advances_physics_during_inference(monkeypatch, tmp_path, realtime):
    policy = Policy(seconds=0.060, length=4)
    env = FakeEnv(0.5)
    env.realtime_env = realtime
    env, row, manifest = run(monkeypatch, tmp_path, policy, env=env)
    assert manifest["time_model"] == row["time_model"] == "streaming_concurrent"
    assert manifest["realtime_env"] == row["realtime_env"] == realtime
    assert row["queries"] >= 4
    # The first query has nothing to bound it yet; the simulation waits for it.
    assert policy.ticks[0] == (0, 0)
    # From then on the simulation advances under act(): by up to the query's wall time, less
    # the period it may still end in.
    advanced = [after - before for before, after in policy.ticks[1:]]
    assert all(5 <= ticks <= 0.060 / 0.004 + 5 for ticks in advanced[:-1]), advanced
    assert row["concurrent_sim_time"] >= sum(advanced) * 0.004 - 1e-9 > 0.1
    # It never passes a query's result: each takes effect its measured latency after tau_s.
    assert row["floored_queries"] == 0
    latencies = row["measured_inference_latencies_s"]
    assert all(0.060 <= latency < 0.2 for latency in latencies)
    spans = ticks_of(env.timeline)
    assert spans[None] == (0, int(np.ceil(latencies[0] / 0.004 - 1e-9)) - 1)
    starts, tau_s = [spans[10.0 * (query + 1)][0] for query in range(3)], 0.0
    for query, start in enumerate(starts):
        tau_s = max(tau_s, row["query_times_s"][query])
        tau_s += latencies[query]
        assert start == int(np.ceil(tau_s / 0.004 - 1e-9))
    assert policy.overlapping == 0


def test_zero_latency_never_overlaps(monkeypatch, tmp_path):
    policy = Policy(seconds=0.010)
    _, row, _ = run(
        monkeypatch, tmp_path, policy, time_model="concurrent", inference_latency="zero"
    )
    assert row["queries"] == 10 and row["concurrent_sim_time"] == 0
    assert all(before == after for before, after in policy.ticks)


@pytest.mark.parametrize("realtime", [False, True])
def test_constant_server_latency_with_client_stall_matches_reference(monkeypatch, tmp_path, realtime):
    # A stall in transport or client-side work must not extend a stable server report.
    def play(schedule):
        env = FakeEnv(0.16)
        env.realtime_env = realtime
        policy = Policy(seconds=[0.001, 0.110, 0.001], reported=0.020)
        return run(monkeypatch, tmp_path / schedule, policy, env=env, time_model=schedule)

    reference, expected, _ = play("streaming")
    actual, row, _ = play("concurrent")
    assert row["floored_queries"] == 0
    assert row["query_times_s"] == expected["query_times_s"]
    assert actual.timeline == reference.timeline


def test_a_report_below_what_the_simulation_ran_counts_from_there(monkeypatch, tmp_path):
    # The server's reported time itself drops after the first query.
    class FasterServer(Policy):
        def act_chunk(self, obs):
            self.reported = 0.060 if not self.seen else 0.0
            return super().act_chunk(obs)

    policy = FasterServer(seconds=[0.0, 0.050])
    env, row, _ = run(monkeypatch, tmp_path, policy, time_model="concurrent", max_time=0.4)
    assert row["floored_queries"] >= 1
    assert policy.seen == sorted(set(policy.seen))
    # Each result still takes effect no earlier than the simulation had run to.
    spans = ticks_of(env.timeline)
    starts = [spans[target][0] for target in sorted(t for t in spans if t is not None)]
    assert starts == sorted(starts)
    assert all(start >= after for start, (_, after) in zip(starts, policy.ticks))


def test_observations_render_on_the_main_thread_at_their_time(monkeypatch, tmp_path):
    class CameraEnv(FakeEnv):
        def reset(self, seed, options):
            self.renders = []
            return super().reset(seed, options)

        def render(self):
            self.renders.append((round(self.task.time, 9), threading.current_thread()))
            return {"rgb": np.zeros((2, 2, 3), np.uint8)}

        def observation(self):
            state = super().observation()
            return lazy.Observation(state, ("rgb",), self.render, lambda: self.task.time)

    class ImagePolicy(Policy):
        def act_chunk(self, observation):
            actions = super().act_chunk(observation)  # the simulation has moved on by now
            assert observation["rgb"].shape == (2, 2, 3)
            return actions

    policy = ImagePolicy(seconds=0.030, length=3)
    env, row, _ = run(
        monkeypatch, tmp_path, policy, env=CameraEnv(0.4), time_model="concurrent"
    )
    assert [t for t, _ in env.renders] == pytest.approx(policy.seen)
    assert all(thread is threading.main_thread() for _, thread in env.renders)
    assert row["rendered_observations"] == row["queries"] == len(env.renders) >= 4
    assert any(after > before for before, after in policy.ticks)


def test_errors_of_a_query_are_raised_by_the_evaluator(monkeypatch, tmp_path):
    class Broken(Policy):
        def act_chunk(self, observation):
            if len(self.seen) == 2:
                raise KeyError("model")
            return super().act_chunk(observation)

    with pytest.raises(KeyError, match="model"):
        run(monkeypatch, tmp_path, Broken(seconds=0.030), time_model="concurrent")


def test_an_empty_chunk_is_rejected(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="empty action chunk"):
        run(monkeypatch, tmp_path, Policy(length=0), time_model="concurrent")


def test_a_query_may_restart_the_episode(monkeypatch, tmp_path):
    attempts = []

    class Operator(Policy):
        def reset(self, observation):
            super().reset(observation)
            attempts.append(len(attempts) + 1)

        def act_chunk(self, observation):
            if len(attempts) == 1 and len(self.seen) == 2:
                raise evaluator.RestartEpisode()
            return super().act_chunk(observation)

    _, row, _ = run(monkeypatch, tmp_path, Operator(seconds=0.030), time_model="concurrent")
    assert attempts == [1, 2] and row["attempt"] == 2
    assert row["termination_reason"] == "time_budget"


def test_policies_without_chunks_run_concurrently_too(monkeypatch, tmp_path):
    class Single:
        def reset(self, observation):
            self.count, self.threads = 0, []

        def act(self, observation):
            self.threads.append(threading.current_thread())
            time.sleep(0.030)
            self.count += 1
            return np.full(1, self.count, dtype=np.float32)

    policy = Single()
    env, row, _ = run(monkeypatch, tmp_path, policy, time_model="concurrent", max_time=0.3)
    assert row["queries"] == policy.count >= 4 and row["concurrent_sim_time"] > 0
    assert all(thread is not threading.main_thread() for thread in policy.threads)
    targets = [target for target in ticks_of(env.timeline) if target is not None]
    assert targets == sorted(targets)


def test_the_xpolicylab_client_runs_concurrently_as_it_streams(monkeypatch, tmp_path):
    """The remote policy client end to end: the same requests (gripper state of the action in
    effect included) and the same joint targets on every physics tick as in streaming."""
    import gymnasium as gym

    from roboclock.envs.lab.policies import xpolicylab
    from roboclock.envs.lab.robot import HOME

    class Server:
        def __init__(self):
            self.requests, self.threads = [], []

        def request(self, message_type, payload, **_):
            if message_type != "infer":
                return {"ok": True}
            self.threads.append(threading.current_thread())
            state = payload["observation"]["state"]
            self.requests.append({key: np.asarray(value).tolist() for key, value in state.items()})
            time.sleep(0.025)
            query = len(self.requests)
            actions = [
                {
                    **{key: np.asarray(value, dtype=np.float32) for key, value in state.items()},
                    "left_ee_joint_state": np.float32([(query + i) % 7 / 7]),
                    "right_ee_joint_state": np.float32([(query * 3 + i) % 5 / 5]),
                }
                for i in range(6)
            ]
            return {"actions": actions, "latency_ms": 60.0}  # the server's own report

    class RigEnv(FakeEnv):
        def __init__(self, max_time):
            super().__init__(max_time)
            self.action_space = gym.spaces.Box(-10.0, 10.0, (16,), dtype=np.float32)

        def observation(self):
            return {
                "rgb": np.zeros((72, 96, 3), dtype=np.uint8),
                "joint_positions": np.tile(HOME, 2).astype(np.float32),
                "instruction": "stack the bowls",
                "sim_time": np.array([self.task.time], dtype=np.float32),
            }

        def set_action(self, action):
            self.target = tuple(np.asarray(action).round(5).tolist())

    runs = {}
    for time_model in ("streaming", "concurrent"):
        server = Server()
        monkeypatch.setattr(xpolicylab, "connection", lambda server=server: server)
        monkeypatch.setattr(evaluator, "load_policy", lambda _name, _env: xpolicylab.make())
        env = RigEnv(0.6)
        evaluator.evaluate(env, PLAN, "module:factory", tmp_path / time_model, time_model=time_model)
        row = json.loads((tmp_path / time_model / "episodes.jsonl").read_text())
        runs[time_model] = env, row, server
    (streaming, expected, reference), (concurrent, row, server) = runs.values()
    assert row["queries"] == expected["queries"] >= 5
    assert server.requests == reference.requests
    assert len({tuple(r["left_ee_joint_state"]) for r in server.requests}) > 2
    assert concurrent.timeline == streaming.timeline and len(set(concurrent.timeline)) > 10
    assert row["query_times_s"] == expected["query_times_s"]
    assert row["floored_queries"] == 0 and row["concurrent_sim_time"] > 0
    assert all(thread is not threading.main_thread() for thread in server.threads)


@pytest.mark.parametrize("model", ["streaming", "concurrent"])
@pytest.mark.parametrize("mode", ["zero", "measured", "ideal"])
def test_cached_actions_are_free_and_do_not_displace_the_query(
    monkeypatch, tmp_path, model, mode, speeds
):
    class Cached:
        inference_model = "test/model"

        def reset(self, obs):
            self.step = self.requests = 0
            self.queried = True
            self.applied = []

        def will_query(self, obs):
            return self.step % 3 == 0

        def act(self, obs):
            self.queried = self.will_query(obs)
            if self.queried:
                self.requests += 1
                self.last_output_tokens = 30  # 10 ms TTFT + 30 ms decoding
                self.last_inference_latency = 0.04
            else:
                # Reusing these on a cache hit would fail both latency modes.
                self.last_output_tokens = None
                self.last_inference_latency = -1
            self.step += 1
            return np.float32([self.step])

        def on_action(self, query, index):
            self.applied.append((query, index))

    policy = Cached()
    env, row, _ = run(
        monkeypatch, tmp_path, policy, time_model=model, inference_latency=mode,
        model_speeds=speeds, max_time=0.36, delay=0.02,
    )
    assert row["queries"] == policy.requests < policy.step
    assert row["query_output_tokens"] == [30] * policy.requests
    assert row["mean_inference_latency"] == pytest.approx(0.04)
    assert row["mean_action_delay"] == pytest.approx(0.02 if mode == "zero" else 0.06)
    first = 5 if mode == "zero" else 15
    spans = ticks_of(env.timeline)
    assert [spans[i][0] for i in (1, 2, 3)] == [first, first + 5, first + 10]
    assert policy.applied[:4] == [(0, 0), (0, 1), (0, 2), (1, 0)]
    assert row.get("floored_queries", 0) == 0


def test_a_legacy_cache_hit_never_advances_by_the_stale_ttft(monkeypatch, tmp_path):
    class Legacy:
        inference_model = "test/model"

        def reset(self, obs):
            self.queried = True
            self.last_output_tokens = 0

        def act(self, obs):
            self.queried = obs["time"] == 0
            if not self.queried:
                time.sleep(0.01)
            return [1 if self.queried else 2]

    speeds = tmp_path / "speeds.yaml"
    speeds.write_text("models:\n  test/model: {max_tokens_per_s: 1000, ttft_s: 0.06}\n")
    env, row, _ = run(
        monkeypatch, tmp_path / "out", Legacy(), max_time=0.14,
        time_model="concurrent", inference_latency="ideal", model_speeds=speeds,
    )
    assert row["queries"] == 1 and row["floored_queries"] == 0
    assert env.timeline[::5] == [None, None, None, 1, 2, 2, 2]


@pytest.mark.parametrize("model", ["streaming", "concurrent"])
def test_reused_output_buffer_cannot_change_an_earlier_chunk(monkeypatch, tmp_path, model):
    class Buffered(Policy):
        def act_chunk(self, observation):
            self.buffer[:] = super().act_chunk(observation)
            return self.buffer

    policy = Buffered(seconds=[0, 0.035], reported=0.06, length=3)
    policy.buffer = np.empty((3, 1), dtype=np.float32)
    env, row, _ = run(monkeypatch, tmp_path, policy, max_time=0.18, time_model=model)
    assert env.timeline[::5] == [None, None, None, 10, 11, 12, 20, 21, 22]
    assert row.get("floored_queries", 0) == 0
    assert len(set(policy.threads)) == 1


def test_simulator_error_drains_worker_before_propagating(monkeypatch, tmp_path):
    class BrokenSim(FakeEnv):
        def advance_latency(self, seconds):
            if self.ticks >= 5:
                raise RuntimeError("sim failure")
            super().advance_latency(seconds)

    policy = Policy(seconds=[0, 0.08], reported=0.02)
    with pytest.raises(RuntimeError, match="sim failure"):
        run(monkeypatch, tmp_path, policy, env=BrokenSim(), time_model="concurrent")
    assert len(policy.threads) == 2
    assert not policy.busy and not policy.threads[-1].is_alive()


def test_overlap_counts_only_ticks_before_early_termination(monkeypatch, tmp_path):
    policy = Policy(seconds=[0, 0.08], reported=0.02)
    _, row, _ = run(monkeypatch, tmp_path, policy, max_time=0.024, time_model="concurrent")
    assert row["concurrent_sim_time"] == pytest.approx(0.004)
    assert row["floored_queries"] == 0


@pytest.mark.parametrize("model", ["streaming", "concurrent"])
def test_evaluator_counts_server_requests_only(monkeypatch, model):
    import gymnasium as gym
    from envs.lab.test_xvla_policy import FakeServer, make_policy, observation

    class RigEnv(FakeEnv):
        def observation(self):
            return observation(round(self.task.time * 25))

    server = FakeServer()
    policy = make_policy(monkeypatch, server)
    env = RigEnv(0.6)
    env.action_space = gym.spaces.Box(-10, 10, (16,), dtype=np.float32)
    obs, _ = env.reset(0, {})
    policy.reset(obs)
    calls = evaluator._Calls()
    runner = evaluator._run_concurrent if model == "concurrent" else evaluator._run_streaming
    runner(env, policy, obs, 0.02, "measured", 2, calls)
    assert policy.frame == 9  # ten 25 Hz frames after 180 ms inference and 20 ms control
    assert len(server.requests) == calls.row()["queries"] == 1
    assert calls.measured == [0.18]


def test_diagnostic_oracle_only_runs_on_the_simulator_thread(monkeypatch, tmp_path):
    class Oracle:
        def reset(self, observation):
            pass

        def act(self, observation):
            assert threading.current_thread() is threading.main_thread()
            return observation["joint_positions"]

    monkeypatch.setattr(evaluator, "load_policy", lambda *_: Oracle())
    evaluator.evaluate(FakeEnv(), PLAN, "oracle", tmp_path, time_model="concurrent")
    row = json.loads((tmp_path / "episodes.jsonl").read_text())
    assert row["concurrent_sim_time"] == row["floored_queries"] == 0


@pytest.mark.parametrize("client", ["xvla", "openwam", "g05", "awomo", "vpp2", "internw0", "wallx"])
def test_client_chunk_playback_matches_streaming(monkeypatch, client):
    """Use each client's protocol stub, including its history and frame checks."""
    import importlib

    import gymnasium as gym

    fixture = importlib.import_module(f"envs.lab.test_{client}_policy")

    class Rig(FakeEnv):
        frame = 0

        def observation(self):
            # Test images encode the history frame. Keep the clock in simulator time.
            obs = fixture.observation(self.frame)
            self.frame += 1
            obs["sim_time"][0] = self.task.time
            return obs

        def set_action(self, action):
            self.target = tuple(action)

    results = []
    for runner in (evaluator._run_streaming, evaluator._run_concurrent):
        server = fixture.FakeServer()
        policy = fixture.make_policy(monkeypatch, server)
        env = Rig(3.2)
        env.action_space = gym.spaces.Box(-10, 10, (16,), dtype=np.float32)
        obs, _ = env.reset(0, {})
        policy.reset(obs)
        calls = evaluator._Calls()
        # Awomo requires every observation exactly 40 ms apart.
        mode = "zero" if client == "awomo" else "measured"
        extra = runner(env, policy, obs, 0, mode, 2, calls)
        requests = server.queries if client == "awomo" else server.requests
        assert 2 <= len(requests) == len(calls.measured) < env.frame
        assert extra.get("floored_queries", 0) == 0
        results.append((calls.times, calls.measured, env.timeline))
    assert results[0] == results[1]
