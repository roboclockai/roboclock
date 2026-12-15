"""Browser teleoperation policy without Isaac Sim: a fake observation stream and a real
websocket client drive the policy."""

import asyncio
import json
import socket
import threading
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

aiohttp = pytest.importorskip("aiohttp")

from roboclock.envs.lab.robot import ARM_DOF, DOF  # noqa: E402
from roboclock.policies.teleop import policy as teleop  # noqa: E402
from roboclock.policies.teleop import server as teleop_server  # noqa: E402
from roboclock.policies.x5_kinematics import X5Kinematics, transform  # noqa: E402

START = np.array([0.0, 1.0, 1.0, -0.6, 0.0, 0.0])


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def observation(joints, t, arms):
    ee = []
    for i, arm in enumerate(arms):
        pose = arm.tool_pose(joints[DOF * i : DOF * i + ARM_DOF])
        x, y, z, w = Rotation.from_matrix(pose[:3, :3]).as_quat()
        ee += [*pose[:3, 3], w, x, y, z]
    return {
        "joint_positions": joints.astype(np.float32),
        "ee_pose": np.array(ee, dtype=np.float32),
        "gripper_width": np.array([2 * joints[ARM_DOF], 2 * joints[DOF + ARM_DOF]]),
        "sim_time": np.array([t]),
        "instruction": "test task",
        "rgb": np.zeros((48, 64, 3), np.uint8),
        "left_wrist_rgb": np.zeros((24, 32, 3), np.uint8),
    }


class Client:
    """A browser stand-in on its own thread: sends key states and commands, records frames."""

    def __init__(self, port):
        self.port, self.frames, self.status = port, set(), {}
        self.loop = asyncio.new_event_loop()
        self.connected = threading.Event()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        asyncio.run_coroutine_threadsafe(self._open(), self.loop).result(5)

    async def _open(self):
        self.session = aiohttp.ClientSession()
        page = await self.session.get(f"http://127.0.0.1:{self.port}/")
        assert "RoboClock teleop" in await page.text()
        self.socket = await self.session.ws_connect(f"http://127.0.0.1:{self.port}/ws")
        asyncio.ensure_future(self._receive())

    async def _receive(self):
        async for message in self.socket:
            if message.type == aiohttp.WSMsgType.BINARY:
                self.frames.add(message.data[1 : 1 + message.data[0]].decode())
            else:
                self.status = json.loads(message.data)

    def send(self, **data):
        asyncio.run_coroutine_threadsafe(self.socket.send_str(json.dumps(data)), self.loop).result(5)
        time.sleep(0.05)


@pytest.fixture()
def rig(monkeypatch):
    port = free_port()
    monkeypatch.setattr(teleop_server, "_SERVER", None)
    monkeypatch.setenv("TELEOP_PORT", str(port))
    monkeypatch.setenv("TELEOP_FPS", "1000")
    arms = [
        X5Kinematics(base=transform(np.eye(3), [0.0, 0.3, 0.75])),
        X5Kinematics(base=transform(np.eye(3), [0.0, -0.3, 0.75])),
    ]
    joints = np.zeros(2 * DOF)
    joints[:ARM_DOF] = joints[DOF : DOF + ARM_DOF] = START
    joints[ARM_DOF : DOF] = joints[DOF + ARM_DOF :] = 0.044
    policy = teleop.make()
    client = Client(port)
    return policy, client, arms, joints


def run(policy, arms, joints, t, steps, keys=None, client=None):
    for _ in range(steps):
        if keys is not None:
            client.send(keys=keys)  # heartbeat, as the page does every 0.1 s
        action = policy.act(observation(joints, t, arms))
        joints = action.astype(float)
        t += 0.02
    return joints, t


def test_keys_move_selected_arm_and_freeze(rig):
    policy, client, arms, joints = rig
    policy.reset(observation(joints, 0.0, arms))
    start = arms[0].tool_pose(joints[:ARM_DOF])[:3, 3]

    # The episode starts frozen: act blocks until Enter.
    threading.Timer(0.3, client.send, kwargs=dict(command="start")).start()
    began = time.monotonic()
    joints, t = run(policy, arms, joints, 0.0, 1)
    assert time.monotonic() - began >= 0.25
    assert {"head", "left_wrist"} <= client.frames

    # W moves the left tool point forward (+x) about speed * time, the right arm stays.
    right_before = joints[DOF:].copy()
    joints, t = run(policy, arms, joints, t, 25, keys=["KeyW"], client=client)
    moved = arms[0].tool_pose(joints[:ARM_DOF])[:3, 3] - start
    assert moved[0] == pytest.approx(0.12 * 0.5, abs=0.02)
    assert abs(moved[1]) < 0.01 and abs(moved[2]) < 0.01
    np.testing.assert_allclose(joints[DOF:], right_before, atol=1e-6)

    # Released keys hold the pose; the gripper closes on Space.
    client.send(keys=[])
    held = joints.copy()
    client.send(command="gripper")
    joints, t = run(policy, arms, joints, t, 30)
    np.testing.assert_allclose(joints[:ARM_DOF], held[:ARM_DOF], atol=1e-6)
    assert joints[ARM_DOF] == pytest.approx(0.0, abs=1e-6)
    assert client.status["gripper"]["left"] == "closed"

    # Frozen: act blocks; "." lets 0.1 s of simulation pass, then it blocks again.
    client.send(command="freeze")
    threading.Timer(0.2, client.send, kwargs=dict(command="step")).start()
    threading.Timer(0.6, client.send, kwargs=dict(command="freeze")).start()
    began = time.monotonic()
    joints, t = run(policy, arms, joints, t, 7)
    assert time.monotonic() - began >= 0.55


def test_realtime_pacing(rig, monkeypatch):
    policy, client, arms, joints = rig
    policy.reset(observation(joints, 0.0, arms))
    client.send(command="start")
    began = time.monotonic()
    run(policy, arms, joints, 0.0, 26)  # 0.5 s of simulation after the pace is set
    assert time.monotonic() - began == pytest.approx(0.5, abs=0.1)
    client.send(command="speed", value="down")  # 1.0 -> 0.5
    began = time.monotonic()
    run(policy, arms, joints, 1.0, 11)  # 0.2 s of simulation at half speed
    assert time.monotonic() - began == pytest.approx(0.4, abs=0.1)


def test_stale_keys_are_dropped(rig):
    policy, client, arms, joints = rig
    client.send(keys=["KeyW"])
    assert policy.server.held_keys() == {"KeyW"}
    time.sleep(teleop_server.KEY_TIMEOUT + 0.1)
    assert policy.server.held_keys() == frozenset()


def test_episode_result_reaches_page(rig):
    policy, client, arms, joints = rig
    policy.reset(observation(joints, 0.0, arms))
    row = {"task_id": "A1", "difficulty": "easy", "seed": 0, "task_success": True,
           "temporal_success": False, "termination_reason": "time_budget"}

    def judged():
        time.sleep(0.3)
        assert client.status["state"] == "finished"
        assert client.status["result"]["task_success"] is True
        client.send(command="restart")

    threading.Thread(target=judged).start()
    assert policy.episode_finished(row) == "restart"  # waits for the operator
    threading.Timer(0.2, client.send, kwargs=dict(command="continue")).start()
    assert policy.episode_finished(row) == "continue"


def test_restart_button_abandons_the_attempt(rig):
    from roboclock.evaluation.evaluator import RestartEpisode

    policy, client, arms, joints = rig
    policy.reset(observation(joints, 0.0, arms))
    client.send(command="restart")  # ignored before the episode starts
    client.send(command="start")
    joints, t = run(policy, arms, joints, 0.0, 3)
    client.send(command="restart")
    with pytest.raises(RestartEpisode):
        run(policy, arms, joints, t, 1)


def primitive_state(client, state, timeout=2.0):
    """Whether the page is told, within `timeout`, that the latest primitive is in `state`."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if (client.status.get("primitive") or {}).get("state") == state:
            return True
        time.sleep(0.02)
    return False


def test_primitive_buttons_run_skills(rig):
    """A primitive sent by the page is checked, played out by the primitives' skills while the
    keys are ignored, and reported; afterwards the keys drive the arm from where it ended."""
    policy, client, arms, joints = rig
    policy.reset(observation(joints, 0.0, arms))
    client.send(command="start")
    joints, t = run(policy, arms, joints, 0.0, 2)
    start = arms[0].tool_pose(joints[:ARM_DOF])[:3, 3]

    # A call that fails the check never moves the arm and says why.
    client.send(command="primitive", name="turn", args={})
    joints, t = run(policy, arms, joints, t, 2)
    assert primitive_state(client, "refused")
    assert "angle" in client.status["primitive"]["result"]

    # move_by on the selected (left) arm: W held meanwhile changes nothing.
    client.send(command="primitive", name="move_by", args={"by": [0.0, 0.0, 0.05]})
    joints, t = run(policy, arms, joints, t, 3, keys=["KeyW"], client=client)
    assert primitive_state(client, "running")
    assert 'move_by(arm="left"' in client.status["primitive"]["call"]
    client.send(command="primitive", name="home", args={})  # one at a time
    joints, t = run(policy, arms, joints, t, 1)
    assert primitive_state(client, "refused")
    for _ in range(40):
        joints, t = run(policy, arms, joints, t, 10, keys=["KeyW"], client=client)
        if policy.active is None:
            break
    assert primitive_state(client, "done")
    done = client.status["history"][-1]
    assert done["state"] == "done" and done["call"].startswith("move_by") and done["end"] > done["start"]
    moved = arms[0].tool_pose(joints[:ARM_DOF])[:3, 3] - start
    np.testing.assert_allclose(moved, [0.0, 0.0, 0.05], atol=0.01)

    # The keys take over from where the primitive ended.
    client.send(keys=[])
    joints, t = run(policy, arms, joints, t, 2)
    before = arms[0].tool_pose(joints[:ARM_DOF])[:3, 3]
    joints, t = run(policy, arms, joints, t, 10, keys=["KeyR"], client=client)
    after = arms[0].tool_pose(joints[:ARM_DOF])[:3, 3]
    assert 0.005 < after[2] - before[2] < 0.05 and abs(after[0] - before[0]) < 0.01

    # Stop abandons a running primitive; the arm holds. A pixel target without depth fails.
    client.send(keys=[])
    client.send(command="primitive", name="wait", args={"seconds": 30})
    joints, t = run(policy, arms, joints, t, 3)
    client.send(command="stop")
    held = joints.copy()
    joints, t = run(policy, arms, joints, t, 3)
    assert primitive_state(client, "stopped") and policy.active is None
    np.testing.assert_allclose(joints, held, atol=1e-6)
    client.send(command="primitive", name="grasp", args={"object": {"u": 500, "v": 500}})
    joints, t = run(policy, arms, joints, t, 2)
    assert primitive_state(client, "failed")
    assert "--depth" in client.status["primitive"]["result"]


def test_episode_end_stops_a_running_primitive(rig):
    policy, client, arms, joints = rig
    policy.reset(observation(joints, 0.0, arms))
    client.send(command="start")
    joints, t = run(policy, arms, joints, 0.0, 2)
    client.send(command="primitive", name="wait", args={"seconds": 30})
    joints, t = run(policy, arms, joints, t, 3)
    assert primitive_state(client, "running")
    threading.Timer(0.3, client.send, kwargs=dict(command="continue")).start()
    assert policy.episode_finished({"task_id": "A1", "task_success": False}) == "continue"
    assert policy.active is None and primitive_state(client, "stopped")


@pytest.mark.parametrize("depth", [False, True])
def test_realtime_camera_contract(depth):
    from roboclock.envs.lab.rig_cameras import camera_spec, observation_spaces, zero_images

    for realtime in (True, False):
        images = zero_images(depth, realtime=realtime)
        spaces = observation_spaces(depth, realtime=realtime)
        assert images.keys() == spaces.keys()
        assert all(spaces[k].contains(v) for k, v in images.items())
        assert images["rgb"].shape == (480, 640, 3)
        assert ("depth" in images) == depth
        for side in ("left", "right"):
            assert images[side + "_wrist_rgb"].shape == ((240, 320, 3) if realtime else (480, 640, 3))
            assert (side + "_wrist_depth" in images) == depth
    assert camera_spec("cam_left_wrist")["resolution"] == (640, 480)


def test_realtime_rate_control(rig, monkeypatch):
    _, client, arms, joints = rig
    monkeypatch.delenv("TELEOP_FPS")
    policy = teleop.make_realtime()
    policy.reset(observation(joints, 0.0, arms))
    assert policy.fps == 5
    client.send(command="camera_fps", value=2)
    client.send(command="camera_fps", value=0)
    client.send(command="camera_fps", value=True)
    time.sleep(0.1)
    policy._commands(0)
    assert policy.fps == 2 and policy.speed == 1 and policy.frozen


def test_preview_syncs_pose_before_render_and_restores_settings(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock, call

    from roboclock.envs.lab.rig_cameras import RigCameras

    events = Mock()
    context = events.context
    context.get_physx_update_transformations_settings.return_value = (True, True, False)
    world = events.world
    world.get_physics_context.return_value = context
    backend = SimpleNamespace(config={"sim": {"teleop_realtime": True, "no_render": True}}, world=world)
    rig = RigCameras(backend)
    rig.no_render = False
    physx = SimpleNamespace(get_physx_interface=lambda: events.physics)
    monkeypatch.setitem(sys.modules, "omni", SimpleNamespace(physx=physx))
    monkeypatch.setitem(sys.modules, "omni.physx", physx)
    rig.grab = lambda depth: {"rgb": np.zeros((1, 1, 3))}
    rig.start_stream()
    context.set_physx_update_transformations_settings.assert_called_once_with(False, False)
    events.reset_mock()
    rig.read(0.1)
    rig.read(0.1)
    assert events.mock_calls == [call.physics.update_transformations(False, True), call.world.render()]
    rig.close()
    context.set_physx_update_transformations_settings.assert_called_once_with(True, True, False)


def test_start_records_each_web_attempt_separately(rig, tmp_path):
    from roboclock.evaluation.evaluator import RestartEpisode

    policy, client, arms, joints = rig
    policy.server.record_dir = tmp_path
    for attempt in range(2):
        policy.reset(observation(joints, 0, arms))
        assert len(list(tmp_path.iterdir())) == attempt
        client.send(command="start", record=True)
        _, t = run(policy, arms, joints, 0, 2)
        folder = policy.server.recording.folder
        payload = b"\x1a\x45\xdf\xa3" + bytes([attempt])
        asyncio.run_coroutine_threadsafe(client.socket.send_bytes(payload), client.loop).result(5)
        if attempt == 0:
            client.send(command="restart")
            with pytest.raises(RestartEpisode):
                run(policy, arms, joints, t, 1)
        else:
            threading.Timer(0.15, client.send, kwargs=dict(command="continue")).start()
            policy.episode_finished({"score": 100})
        client.send(video_end=True)
        assert (folder / "page.webm").read_bytes() == payload
        rows = [json.loads(line) for line in (folder / "actions.jsonl").read_text().splitlines()]
        assert any("action" in row and "ee_pose" in row for row in rows)
        summary = json.loads((folder / "result.json").read_text())
        assert summary["outcome"] == ("gave_up" if attempt == 0 else "finished")
        if attempt:
            assert summary["result"]["score"] == 100
    assert len(list(tmp_path.iterdir())) == 2


def test_task_catalog_and_hint_files():
    from roboclock.policies.teleop.picker import catalog, selection

    options = catalog()
    assert len(options) == 5
    assert sum(len(group["tasks"]) for group in options.values()) == 60
    for domain, group in options.items():
        for task in group["tasks"]:
            choice = dict(domain=domain, task=task, difficulty="easy", seed=0)
            assert selection(options, choice) == choice
            image = teleop_server.PAGE.parent / "hints" / f"{domain}-{task}.webp"
            assert image.read_bytes()[8:12] == b"WEBP"
    for bad in (dict(domain="../"), dict(task="Z0"), dict(difficulty="unknown"), dict(seed=True), dict(seed=-1)):
        with pytest.raises(ValueError):
            selection(options, {**choice, **bad})


def test_picker_respects_episode_boundaries(rig):
    from roboclock.policies.teleop.picker import SwitchTask, catalog

    policy, _, arms, joints = rig
    server = policy.server
    choice = dict(domain="sports", task="B1", difficulty="easy", seed=2)
    with pytest.raises(ValueError):
        server.request_task(choice)
    server.catalog = catalog()
    policy.reset(observation(joints, 0, arms))
    server.request_task(choice)
    with pytest.raises(SwitchTask):
        policy._commands(0)
    server.begin_loading(choice)
    assert not server.frames and not server.keys
    for state in ("running", "loading", "restarting"):
        server.publish_status(state=state)
        with pytest.raises(ValueError):
            server.request_task(choice)
    server.publish_status(state="finished")
    server.request_task(choice)
    assert server.pop_commands() == [{"command": "continue"}]
    assert server.pending_task == choice


def test_game_parallel_and_independent_stop(rig):
    policy, client, arms, joints = rig
    policy.reset(observation(joints, 0.0, arms))
    client.send(command="start")
    move = {"name": "move_by", "args": {"by": [0, 0, 0.05]}}
    client.send(command="game", moves={"left": move, "right": move})
    after, t = run(policy, arms, joints, 0.0, 3)
    assert len(policy.game) == 2
    for base in (0, DOF):
        assert not np.allclose(after[base:base + ARM_DOF], joints[base:base + ARM_DOF])
    client.send(command="stop", value="left")
    held, t = run(policy, arms, after, t, 3)
    assert list(policy.game) == [1]
    np.testing.assert_allclose(held[:DOF], after[:DOF])
    assert not np.allclose(held[DOF:], after[DOF:])
    client.send(command="game", moves={"left": {"name": "close"}})
    end, t = run(policy, arms, held, t, 60)
    assert not policy.game
    assert end[ARM_DOF] < held[ARM_DOF]
    assert end[DOF + ARM_DOF] == held[DOF + ARM_DOF]


def test_game_validates_both_arms_before_moving(rig):
    policy, client, arms, joints = rig
    policy.reset(observation(joints, 0.0, arms))
    client.send(command="start")
    client.send(command="game", moves={"left": {"name": "close"}, "right": {"name": "grasp"}})
    after, _ = run(policy, arms, joints, 0.0, 3)
    assert policy.history[-1]["state"] == "refused"
    np.testing.assert_allclose(after, joints)


def test_game_second_arm_can_join_and_stop_both(rig):
    policy, client, arms, joints = rig
    policy.reset(observation(joints, 0.0, arms))
    client.send(command="start")
    step = {"name": "move_by", "args": {"by": [0, 0, 0.05]}}
    client.send(command="game", moves={"right": step})
    joints, t = run(policy, arms, joints, 0.0, 2)
    assert list(policy.game) == [1]
    client.send(command="game", moves={"left": step})
    joints, t = run(policy, arms, joints, t, 2)
    assert set(policy.game) == {0, 1}
    client.send(command="stop")
    after, _ = run(policy, arms, joints, t, 2)
    assert not policy.game
    np.testing.assert_allclose(after, joints)
    assert [entry["state"] for entry in policy.history] == ["stopped", "stopped"]


def test_click_uses_displayed_wrist_pose_and_depth(rig):
    from roboclock.envs import robodojo_rig

    policy, _, arms, joints = rig
    obs = observation(joints, 0.0, arms)
    obs["depth"] = np.ones((48, 64), np.float32)
    for side in ("left", "right"):
        obs[side + "_wrist_rgb"] = np.zeros((24, 32, 3), np.uint8)
        obs[side + "_wrist_depth"] = np.full((24, 32), 0.25, np.float32)
    policy.reset(obs)
    policy._publish(obs, 0, force=True)
    click = dict(frame=policy.server.frame_id, u=500, v=500)
    obs["ee_pose"][0] += 0.2
    obs["left_wrist_depth"].fill(0)
    policy._publish(obs, 1, force=True)
    for i, side in enumerate(("left", "right")):
        tool = arms[i].tool_pose(joints[i * DOF:i * DOF + ARM_DOF])
        mount = tool @ np.linalg.inv(arms[i].tool) @ robodojo_rig.wrist_camera_in_link6()
        expected = mount[:3, 3] - 0.25 * mount[:3, 2]
        point = policy.server.locate(dict(click, camera=side + "_wrist"))
        np.testing.assert_allclose(point["xyz"], expected, atol=1e-6)
    assert "xyz" in policy.server.locate(dict(click, camera="head"))
    assert "error" in policy.server.locate(dict(click, camera="left_wrist", frame=policy.server.frame_id))
    assert "error" in policy.server.locate(dict(click, camera="head", frame=-1))
