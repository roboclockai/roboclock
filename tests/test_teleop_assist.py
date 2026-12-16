"""Offline tests for the browser's frame locking, cue and grip checks."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roboclock.policies.teleop.assist import head_crop, turn_hint
from roboclock.policies.teleop.policy import TeleopPolicy
from roboclock.policies.teleop.server import TeleopServer
from roboclock.policies.x5_kinematics import X5Kinematics, transform


@pytest.mark.parametrize("override,expected", [(None, 8784), ("12345", 12345)])
def test_picker_and_policy_share_port(monkeypatch, override, expected):
    from roboclock.policies.teleop import server

    monkeypatch.delenv("TELEOP_PORT", raising=False)
    if override:
        monkeypatch.setenv("TELEOP_PORT", override)
    monkeypatch.setattr(server, "_SERVER", None)
    monkeypatch.setattr(server, "TeleopServer", lambda host, port: TeleopServer(host, port, offline=True))
    picker = server.get_server()
    assert picker.port == expected
    assert TeleopPolicy().server is picker


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.setenv("TELEOP_FPS", "1000")
    server = TeleopServer(offline=True)
    policy = TeleopPolicy(server=server)
    monkeypatch.setattr(policy, "_pace", lambda now: None)
    joints = np.tile([0., 1., 1., -.6, 0., 0., .044, .044], 2)
    pose = []
    for y in (.3, -.3):
        tool = X5Kinematics(base=transform(np.eye(3), [0, y, .75])).tool_pose(joints[:6])
        quat = Rotation.from_matrix(tool[:3, :3]).as_quat()
        pose.extend([*tool[:3, 3], *np.roll(quat, 1)])
    obs = dict(joint_positions=joints, ee_pose=np.asarray(pose), gripper_width=np.array([.088, .088]),
               sim_time=np.zeros(1), instruction="test", rgb=np.zeros((48, 64, 3), np.uint8),
               left_wrist_rgb=np.zeros((24, 32, 3), np.uint8))
    policy.reset(obs)
    policy._publish(obs, 0., force=True)
    server.commands.append(dict(command="start"))

    def tick(*commands):
        server.commands.extend(commands)
        action = policy.act(obs)
        obs["joint_positions"] = action.copy()
        obs["sim_time"] += .02
        return action

    return policy, server, obs, tick


def test_locate_keeps_rim_and_surface_from_same_displayed_frame(harness):
    _, server, _, _ = harness
    camera = dict(intrinsics=np.array([[200, 0, 100], [0, 200, 100], [0, 0, 1]]),
                  pose=np.diag([1., -1., -1., 1.]), resolution=(200, 200))
    depth = np.full((200, 200), .85)
    depth[94:107, 114:127] = 1.
    server.publish_frames({}, {"head": (depth, camera)})
    frame = server.frame_id
    server.publish_frames({}, {"head": (np.full_like(depth, .65), camera)})
    saved = server.locate(dict(camera="head", u=600, v=500, frame=frame))
    np.testing.assert_allclose(saved["xyz"], [.1, 0, -1])
    np.testing.assert_allclose(saved["into"], [.085, 0, -1])
    for _ in range(12):
        server.publish_frames({})
    assert "error" in server.locate(dict(camera="head", u=600, v=500, frame=frame))
    np.testing.assert_allclose(saved["into"], [.085, 0, -1])


def quick(timeout=1):
    return dict(command="primitive", name="move_by",
                args=dict(by=[0, 0, -.01], speed=.45, when=dict(u=500, v=500, timeout=timeout)))


def test_smart_target_uses_visible_patch_in_locked_head_frame(harness):
    _, server, _, _ = harness
    camera = dict(intrinsics=np.array([[200, 0, 100], [0, 200, 100], [0, 0, 1]]),
                  pose=np.diag([1., -1., -1., 1.]), resolution=(200, 200))
    depth = np.full((200, 200), .86)
    depth[96:105, 96:105] = 1.
    server.publish_frames({}, {"head": (depth, camera), "left_wrist": (depth, camera)})
    request = dict(camera="head", frame=server.frame_id, u=500, v=500)
    assert "upper" not in server.locate(request)
    newer = np.ones_like(depth)
    newer[93:95, 98:101] = .86  # sparse returns cannot override the click
    newer[90, 90] = np.inf
    server.publish_frames({}, {"head": (newer, camera)})
    selected = server.locate(dict(request, smart=True))
    assert selected["xyz"] == [0, 0, -1]
    upper = selected["upper"]
    assert upper["xyz"][2] == -.86
    assert depth[upper["v"]//5, upper["u"]//5] == .86
    assert "upper" not in server.locate(dict(request, smart=True, frame=server.frame_id))
    assert "upper" not in server.locate(dict(request, smart=True, camera="left_wrist"))
    rgb = np.zeros((200, 200, 3), np.uint8)
    assert head_crop(rgb, camera, np.array(upper["xyz"]))
    assert head_crop(rgb, camera, np.array([0, 0, 1])) is None


def repeated(mode="green", count=2, timeout=2):
    return dict(command="primitive", name="press", args=dict(when=dict(u=500, v=500, timeout=timeout)),
                assist=dict(signal=mode, repeat=count))


@pytest.mark.parametrize("options", [
    {"repeat": 0}, {"repeat": True}, {"repeat": 13}, {"repeat": 1.5}, {"signal": "auto"},
    {"hover": True}, {"unknown": 1}, None,
])
def test_bad_assistance_never_queues_motion(harness, options):
    p, server, _, tick = harness
    tick(dict(repeated(), assist=options))
    assert p.history[-1]["state"] == "refused" and not server.status["busy"]


def test_cannot_repeat_without_watch_or_repeat_another_action(harness):
    p, server, _, tick = harness
    for request in [dict(repeated(), args={}), dict(quick(), assist=dict(repeat=2))]:
        tick(request)
        assert p.history[-1]["state"] == "refused" and not server.status["busy"]


@pytest.mark.parametrize("mode,on", [
    ("green", (90, 221, 146)), ("red", (220, 30, 55)), ("change", (220, 220, 220))])
def test_each_press_requires_new_cue_and_ignores_reverse_edge(harness, monkeypatch, mode, on):
    p, server, obs, tick = harness
    strokes = []

    def press(call, notes):
        strokes.append(p.skills.time)
        yield from p.skills.step()
        return "stroke"

    monkeypatch.setattr(p.skills, "skill_press", press)
    tick(repeated(mode))
    assert server.status["progress"] == "Press 1/2"
    for color, expected in [(on, 1), (on, 1), ((0, 0, 0), 1), (on, 2)]:
        obs["rgb"][:] = color
        for _ in range(12):
            tick()
        assert len(strokes) == expected
    assert p.history[-1]["state"] == "done" and not server.status["watching"]
    assert server.status["progress"] is None


def test_signal_active_at_arming_and_timeout_retry_only_unfinished(harness, monkeypatch):
    p, server, obs, tick = harness
    strokes = []

    def press(call, notes):
        strokes.append(p.skills.time)
        yield from p.skills.step()
        return "stroke"

    monkeypatch.setattr(p.skills, "skill_press", press)
    obs["rgb"][:] = [0, 200, 0]
    tick()
    tick()  # publish the green frame after the initial t=0 frame
    tick(repeated(timeout=.5))
    assert "Waiting for reset" in server.status["progress"]
    for _ in range(4):
        tick()
    assert not strokes
    obs["rgb"][:] = [180, 155, 25]
    for _ in range(3):
        tick()
    obs["rgb"][:] = [0, 200, 0]
    for _ in range(40):
        tick()
    assert len(strokes) == 1
    assert p.history[-1]["state"] == "failed" and "1/2" in p.history[-1]["result"]
    assert server.status["retry"]["assist"] == {"signal": "green", "repeat": 1}
    tick(repeated())
    tick(dict(command="stop"))
    assert not server.status["watching"] and server.status["progress"] is None
    assert p.history[-1]["state"] == "stopped"


@pytest.mark.parametrize("miss", ["approach", "lateral", "short", "return", None])
def test_press_checks_position_and_retracts_after_short_stroke(harness, monkeypatch, miss):
    p, server, obs, tick = harness
    skill = p.skills
    at = skill.tool(0)[:3, 3].copy()
    visited = []

    def travel(i, position, **kwargs):
        route = kwargs["route"]
        visited.append(route[1])
        at[:] = route[1]
        skill.command[i] = route[3][-1].copy()
        if (len(visited) == 1 and miss == "approach") or (len(visited) == 3 and miss == "return"):
            at[0] += .04
        if len(visited) == 2:
            if miss == "short":
                at[:] = visited[0]
            if miss == "lateral":
                at[:] += route[2][:, 0] * .05
        yield from skill.step()
        return None, 0.

    monkeypatch.setattr(skill, "actual", lambda i: at.copy())
    monkeypatch.setattr(skill, "travel", travel)
    tick(dict(command="primitive", name="press", args={}))
    for _ in range(40):
        if not p.active:
            break
        tick()
    assert len(visited) == (1 if miss == "approach" else 3)
    assert server.status["primitive"]["state"] == ("failed" if miss else "done")
    np.testing.assert_allclose(visited[-1], visited[0])


def test_hover_stops_on_block_even_if_controller_returns(harness, monkeypatch):
    p, server, _, tick = harness
    skill = p.skills
    start = skill.tool(0)[:3, 3]
    target = start - [0, 0, .08]

    def travel(i, position, **kwargs):
        assert kwargs["guard"]
        yield from skill.step()
        return None, 0.

    monkeypatch.setattr(skill, "travel", travel)
    tick(dict(command="primitive", name="move", args=dict(to=dict(xyz=target.tolist()), height=.04),
              assist=dict(hover=True)))
    tick()
    assert server.status["primitive"]["state"] == "failed"
    assert "40 mm" in p.history[-1]["result"]
    assert server.status["retry"]["assist"]["hover"]


def test_unreachable_final_hover_refuses_entire_route(harness, monkeypatch):
    from roboclock.policies.vision_llm_primitives.skills import Failed

    p, server, _, tick = harness
    skill = p.skills
    start = skill.tool(0)[:3, 3]
    target = start - [.05, 0, .10]
    stages = []
    original = type(skill).reach

    def reject_last(self, i, goal, rotation, name):
        stages.append(name)
        if name == "Hover":
            raise Failed("Final position unreachable")
        return original(self, i, goal, rotation, name)

    monkeypatch.setattr(type(skill), "reach", reject_last)
    monkeypatch.setattr(skill, "travel", lambda *a, **k: pytest.fail("Moved before preflight"))
    tick(dict(command="primitive", name="move", args=dict(to=dict(xyz=target.tolist()), height=.04),
              assist=dict(hover=True)))
    assert stages == ["Traverse", "Hover"]
    assert server.status["primitive"]["state"] == "failed"
    np.testing.assert_allclose(skill.tool(0)[:3, 3], start)


def test_turn_does_not_infer_slip_from_camera_rotation_alone():
    from PIL import Image

    before = Image.new("RGB", (64, 48), "white")
    after = Image.new("RGB", (64, 48), "black")
    assert "Possible slip" in turn_hint(before, after, 90, 88, .034)
    assert "Possible slip" not in turn_hint(before, after, 90, 88, -.002)
    assert "fell short" in turn_hint(None, None, 90, 54, 0)
    assert "unavailable" in turn_hint(None, None, 90, 54, 0)


def test_quick_stroke_uses_only_visible_changes_and_fires_once(harness):
    policy, server, obs, tick = harness
    initial = tick(quick())
    assert server.status["watching"]
    obs["rgb"][:5, :5] = 255
    for _ in range(4):
        np.testing.assert_allclose(tick(), initial)
    obs["rgb"][20:29, 28:37] = 255
    tick()  # publish the changed frame
    assert not np.allclose(tick(), initial)
    assert not server.status["watching"]
    for _ in range(40):
        tick()
    assert len(policy.history) == 1 and policy.history[-1]["state"] == "done"
    assert "triggered" in policy.history[-1]["result"]


@pytest.mark.parametrize("stop", [True, False])
def test_stop_or_timeout_never_fires_and_reset_clears_retry(harness, stop):
    policy, server, obs, tick = harness
    initial = tick(quick(.1))
    if stop:
        tick(dict(command="stop"))
    for _ in range(10):
        np.testing.assert_allclose(tick(), initial)
    obs["rgb"][:] = 255
    for _ in range(4):
        np.testing.assert_allclose(tick(), initial)
    assert not server.status["busy"] and not server.status["watching"]
    assert server.status["primitive"]["state"] == ("stopped" if stop else "failed")
    if not stop:
        retry = server.status["retry"]
        assert retry["args"]["when"]["timeout"] == .1
        tick(dict(command="primitive", name="move_by", args=dict(by=[0, 0, .01]), recovery=True))
        for _ in range(25):
            tick()
        assert server.status["retry"] == retry
    policy.reset(obs)
    assert server.status["retry"] is None


@pytest.mark.parametrize("gaps,rises,state", [
    ([.019], [.015], "failed"),            # narrowing on trial lift
    ([.029], [.004], "failed"),            # obstructed
    ([.029, .009], [.02, .08], "failed"),  # loss after initial check
    ([.029, .029], [.02, .08], "done"),
    ([], [], "done"),                      # explicit grip only
])
def test_lift_check_stops_before_carry_without_opening(harness, monkeypatch, gaps, rises, state):
    policy, server, obs, tick = harness
    skills = policy.skills
    origin = skills.tool(0)[:3, 3]
    moves = []

    def take(*args):
        skills.fingers[0] = .0045
        obs["gripper_width"][0] = .029
        yield from skills.step()

    def travel(i, target, route):
        moves.append(route[2] - origin[2])
        obs["gripper_width"][0] = gaps[len(moves)-1]
        obs["left_wrist_rgb"][:] = 100
        yield from skills.step()

    monkeypatch.setattr(skills, "take", take)
    monkeypatch.setattr(skills, "reach", lambda i, position, *args: position)
    monkeypatch.setattr(skills, "travel", travel)
    monkeypatch.setattr(skills, "actual", lambda i: origin + [0, 0, rises[len(moves)-1] if moves else 0.])
    tick(dict(command="primitive", name="grasp", args=dict(object=dict(xyz=[.3, .1, 1]), lift=.08 if gaps else 0)))
    for _ in range(18):
        tick()
    np.testing.assert_allclose(moves, [.02, .08][:len(gaps)])
    assert server.status["primitive"]["state"] == state
    assert policy.fingers[0] == pytest.approx(.0045)
    assert bool(server.status["retry"]) == (state == "failed")
    if gaps:
        assert server.grip_review["before"] != server.grip_review["after"]
        assert "changed" in server.grip_review["hint"]
    policy.reset(obs)
    assert server.grip_review is None


@pytest.mark.parametrize("axis", [[0, 1, 0], [1, 0, 0]])
def test_pour_tilts_in_place_without_opening_or_regrasping(harness, axis):
    policy, server, obs, tick = harness
    policy.fingers[0] = policy.gripper_goal[0] = .012
    obs["gripper_width"][0] = .024
    start = policy.skills.tool(0).copy()
    for angle in (15, -15):
        args = dict(angle=np.deg2rad(angle), hinge=dict(axis=axis))
        tick(dict(command="primitive", name="turn", args=args))
        for _ in range(60):
            if not policy.active:
                break
            assert tick()[6] == pytest.approx(.012)
        assert server.status["primitive"]["state"] == "done"
        tool = policy.skills.tool(0)
        np.testing.assert_allclose(tool[:3, 3], start[:3, 3], atol=.003)
        delta = Rotation.from_matrix(tool[:3, :3] @ start[:3, :3].T)
        expected = np.array(axis) * (15 if angle > 0 else 0)
        np.testing.assert_allclose(np.rad2deg(delta.as_rotvec()), expected, atol=1)


@pytest.mark.parametrize("mode,expected", [("original", "done"), ("hybrid", "done"), ("contact", "failed")])
def test_contact_service_missing(harness, monkeypatch, mode, expected):
    policy, server, _, tick = harness
    monkeypatch.delenv("TELEOP_CONTACT_URL", raising=False)
    taken = []

    def take(*args):
        taken.append(args)
        yield from policy.skills.step()

    monkeypatch.setattr(policy.skills, "take", take)
    tick(dict(command="primitive", name="grasp", planner=mode,
              args=dict(object=dict(xyz=[.3, .1, 1]), lift=0)))
    tick()
    assert server.status["primitive"]["state"] == expected
    assert bool(taken) == (mode != "contact")
    assert ("fallback" in server.status["primitive"]["result"]) == (mode == "hybrid")


def test_contact_locked_wrist_cloud_and_tcp(harness, monkeypatch):
    import io
    import json
    from roboclock.policies.teleop import contact

    _, server, _, _ = harness
    pose = transform(Rotation.from_euler("z", 90, degrees=True).as_matrix(), [.2, .1, 0])
    camera = dict(intrinsics=np.array([[1000, 0, 32], [0, 1000, 24], [0, 0, 1]]),
                  resolution=(64, 48), pose=pose)
    key = "left_wrist"
    server.publish_frames({key: np.full((48, 64, 3), 120, np.uint8)}, {key: (np.ones((48, 64)), camera)})
    pick = server.locate(dict(camera=key, u=500, v=500, frame=server.frame_id))
    for _ in range(15):
        server.publish_frames({})
    frame = server.grasp_frame(pick["pick"])

    def segment(url, rgb, u, v, timeout):
        assert rgb.mean() == 120 and u == v == 500
        return np.ones((48, 64), bool), .99

    def predict(request, timeout):
        cloud = np.frombuffer(request.data, "<f4").reshape(-1, 4)
        np.testing.assert_allclose(cloud[24*64+12], [-.02, 0, 1, 1])
        g = transform(np.eye(3), [0, 0, .8966])
        return io.BytesIO(json.dumps([dict(pose=g.tolist(), contact=[-.02, 0, 1],
                                            score=.9, opening=.05)]).encode())

    monkeypatch.setattr(contact, "point_request", segment)
    monkeypatch.setattr(contact.urllib.request, "urlopen", predict)
    rows, pose, tree, scene = contact.infer(frame, "sam", "http://test")
    args = (pose, tree, frame[-1], .08, np.eye(3))
    _, center, rotation = contact.candidate(rows[0], *args)
    np.testing.assert_allclose(center, [.2, .1, 1])
    np.testing.assert_allclose(rotation, np.eye(3), atol=1e-7)
    assert contact.candidate(dict(rows[0], contact=[-.1, 0, 1]), *args) is None
    assert contact.candidate(rows[0], pose, tree, frame[-1], .03, np.eye(3)) is None
    assert not contact.obstructed(scene, center, rotation, .08, .1)
    assert contact.obstructed(np.array([center + [0, .045, -.02]]), center, rotation, .08, .1)


def test_model_grasp_runs_real_ik_from_locked_pick(harness, monkeypatch):
    from concurrent.futures import Future
    from roboclock.policies.teleop import contact

    policy, server, obs, tick = harness
    monkeypatch.setenv("TELEOP_CONTACT_URL", "http://test")
    policy.skills.sam3_url = "http://sam"
    tool = policy.skills.tool(0)
    center = tool[:3, 3]
    jaw, along = tool[:3, 1], tool[:3, 2]
    touch = center - jaw*.02
    grasp = transform(np.column_stack((jaw, np.cross(along, jaw), along)), center - along*.1034)
    row = dict(pose=grasp, contact=touch, score=.95, opening=.05)
    camera = dict(intrinsics=np.array([[100, 0, 32], [0, 100, 24], [0, 0, 1]]),
                  resolution=(64, 48), pose=transform(np.eye(3), center - [0, 0, 1]))
    server.publish_frames({"head": obs["rgb"]}, {"head": (np.ones((48, 64)), camera)})
    pick = server.locate(dict(camera="head", u=500, v=500, frame=server.frame_id))
    prediction = Future()
    monkeypatch.setattr(contact.WORKER, "submit", lambda *args: prediction)
    initial = tick(dict(command="primitive", name="grasp", planner="contact", pick=pick["pick"],
                        args=dict(object=dict(xyz=pick["xyz"]), lift=0)))
    assert policy.skills.progress == "Planning grasp"
    prediction.set_result(([row], np.eye(4), contact.cKDTree([touch]), np.empty((0, 3))))
    motions = []
    for _ in range(300):
        motions.append(tick())
        if policy.active is None:
            break
    entry = server.status["primitive"]
    assert entry["state"] == "done", entry
    assert "Contact-GraspNet score" in entry["result"]
    assert np.max(np.abs(np.array(motions)[:, :6] - initial[:6])) > .01
    np.testing.assert_allclose(policy.skills.tool(0)[:3, 3], center, atol=.005)


def test_stop_pending_contact_does_not_fallback(harness, monkeypatch):
    from concurrent.futures import Future
    from roboclock.policies.teleop import contact

    policy, server, obs, tick = harness
    monkeypatch.setenv("TELEOP_CONTACT_URL", "http://test")
    policy.skills.sam3_url = "http://sam"
    camera = dict(intrinsics=np.eye(3), resolution=(64, 48), pose=np.eye(4))
    server.publish_frames({"head": obs["rgb"]}, {"head": (np.ones((48, 64)), camera)})
    pick = server.locate(dict(camera="head", u=0, v=0, frame=server.frame_id))
    pending = Future()
    monkeypatch.setattr(contact.WORKER, "submit", lambda *args: pending)
    before = tick(dict(command="primitive", name="grasp", planner="hybrid", pick=pick["pick"],
                       args=dict(object=dict(xyz=pick["xyz"]))))
    after = tick(dict(command="stop"))
    assert pending.cancelled()
    assert server.status["primitive"]["state"] == "stopped"
    np.testing.assert_allclose(before, after)


def test_contact_depth_at_edge_and_invalid_span():
    from roboclock.policies.teleop.two_point import contact_pixel, geometry
    from roboclock.policies.vision_llm_primitives.skills import Failed

    depth = np.ones((20, 20))
    depth[9:12, 10:13] = .8
    camera = dict(intrinsics=np.array([[100, 0, 10], [0, 100, 10], [0, 0, 1]]),
                  pose=np.eye(4), resolution=(20, 20))
    np.testing.assert_allclose(contact_pixel(depth, camera, 500, 500), [0, 0, .8])
    with pytest.raises(Failed, match="Span"):
        geometry([[0, 0, 0], [.08, 0, 0]], "two_6d", 0, .088)
    with pytest.raises(Failed, match="edges"):
        geometry([[0, 0, 0], [.04, 0, .08]], "two_top", .02, .088)


@pytest.mark.parametrize("mode,depth", [("two_top", .02), ("two_6d", 0.)])
def test_two_point_preview_and_execute(harness, mode, depth):
    policy, server, obs, tick = harness
    center = np.array([.33, .3, .80 if mode == "two_top" else .90])
    camera = dict(intrinsics=np.array([[100, 0, 32], [0, 100, 24], [0, 0, 1]]),
                  resolution=(64, 48), pose=transform(np.eye(3), center - [0, 0, 1-depth]))
    server.publish_frames({"head": obs["rgb"]}, {"head": (np.ones((48, 64)), camera)})
    picks = [server.locate(dict(camera="head", u=500, v=v, frame=server.frame_id, contact=True))["pick"]
             for v in (450, 550)]
    if mode == "two_6d":
        from roboclock.policies.vision_llm_primitives.skills import Failed
        tick(dict(command="preview_contacts", mode="two_top", depth=0., picks=picks, request="vertical"))
        with pytest.raises(Failed, match="No feasible"):
            policy.contact_job[1].result(timeout=10)
        tick()
        assert "error" in server.status["contact_preview"]
    start = tick(dict(command="preview_contacts", mode=mode, depth=depth, picks=picks, request="test"))
    policy.contact_job[1].result(timeout=10)
    np.testing.assert_allclose(tick(), start)
    plan = server.status["contact_preview"]
    np.testing.assert_allclose(plan["center"], center)
    assert plan["opening"] == pytest.approx(.058)
    if mode == "two_6d":
        # Vertical IK fails at this height. Search must find a tilted alternative.
        assert plan["angle"] != 0
    command = dict(command="primitive", name="grasp", planner=mode, preview="test",
                   args=dict(object=dict(xyz=plan["center"]), lift=0))
    tick(dict(command, preview="old"))
    assert server.status["primitive"]["state"] == "refused"
    tick(command)
    for _ in range(400):
        tick()
        if policy.active is None:
            break
    assert server.status["primitive"]["state"] == "done", server.status["primitive"]
    np.testing.assert_allclose(policy.skills.tool(0)[:3, 3], center, atol=.005)
    tick(command)
    assert server.status["primitive"]["state"] == "refused"
