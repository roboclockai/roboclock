"""Keyboard teleoperation of the Dual ARX X5 from a browser, as a roboclock policy.

Each control step `act` reads the keys the browser holds, moves the selected arm's tool-point
target in the world frame, solves the arm's joints for it (pure-Python kinematics, calibrated
from the first observation like the move_eef agent) and returns the joint targets. In interactive preview the camera
interval adapts to measured physics and rendering cost. A numeric TELEOP_FPS fixes the
interval at TELEOP_SPEED / TELEOP_FPS simulated seconds.

Pacing. The operator's thinking time must not leave the task clock unfair, so the policy
reports zero inference latency and paces the simulation itself:

- realtime (speed 1.0): simulation time follows wall time, or falls behind it when the
  simulator cannot keep up (the status shows the achieved ratio);
- slow motion (speed < 1): one simulated second takes 1/speed wall seconds;
- frozen: the episode starts frozen and P freezes it at any time; while frozen no simulation
  time passes, and "." advances it by STEP_SECONDS.

Primitives. The page also has a button per manipulation primitive of
roboclock.policies.vision_llm_primitives (move, grasp, place, press, push, pull, turn, home,
wait, ...). A click sends ``{"command": "primitive", "name": ..., "args": {...}}``; the call is
checked like a model's tool call and played out by the same closed-loop skills, one control
step per `act`, while the keys are ignored. A click in any camera is resolved using the
displayed frame and retained as a world point. A separate head pixel can trigger an
action on a visible colour change. Picking a 3D point needs ``--depth``. "stop" abandons the running primitive and
the arms hold where they are. The call, its result and its start and end on the task clock go
to the page and to the TELEOP_LOG.

Run with ``roboclock eval ... --policy roboclock.policies.teleop:make`` (add ``--depth`` for
pixel targets).
"""

import copy
import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from roboclock import practice
from roboclock.envs import robodojo_rig
from roboclock.envs.lab.robot import ARM_DOF, DOF, JOINT_HIGH, JOINT_LOW
from roboclock.envs.rates import CONTROL_DT, CONTROL_HZ
from roboclock.evaluation.evaluator import RestartEpisode
from roboclock.policies.teleop.assist import AssistedSkills, check_assist
from roboclock.policies.teleop.pacing import FrameBudget
from roboclock.policies.teleop.picker import SwitchTask, hospital_feedback, observation_hint
from roboclock.policies.teleop.server import get_server
from roboclock.policies.vision_llm import USD_TO_OPTICAL, rig_camera
from roboclock.policies.vision_llm_primitives.geometry import arm_capsules, capsules_gap
from roboclock.policies.vision_llm_primitives.settings import OPEN_WIDTH, opening_range
from roboclock.policies.vision_llm_primitives.skills import Failed
from roboclock.policies.vision_llm_primitives.tools import SPEC, check_call, describe
from roboclock.policies.x5_kinematics import X5Kinematics, pose_matrix

SIDES = ("left", "right")
FINGER_OPEN = float(JOINT_HIGH[ARM_DOF])  # m per finger, jaws fully open
GRIPPER_TIME = 0.5  # s for a full open or close
STEP_SECONDS = 0.1  # s of simulation one "." advances while frozen
SPEEDS = (0.1, 0.25, 0.5, 1.0)
IK_ITERATIONS = 20
TRACK_LIMIT = 0.02  # m the solved tool point may lag its target before the target is pulled back
BEHIND_RESET = 0.25  # s of wall time the simulation may lag the pace before the pace is reset

# KeyboardEvent.code -> (linear direction in the operator frame: forward, left, up) or
# (angular axis in the operator frame) for the selected arm(s).
LINEAR = {
    "KeyW": (1, 0, 0), "KeyS": (-1, 0, 0),
    "KeyA": (0, 1, 0), "KeyD": (0, -1, 0),
    "KeyR": (0, 0, 1), "KeyF": (0, 0, -1),
}
ANGULAR = {
    "KeyQ": (0, 0, 1), "KeyE": (0, 0, -1),  # yaw about world up
    "KeyI": (0, 1, 0), "KeyK": (0, -1, 0),  # pitch about the operator's left axis
    "KeyJ": (-1, 0, 0), "KeyL": (1, 0, 0),  # roll about the operator's forward axis
}
FINE = ("ShiftLeft", "ShiftRight")
# The primitives a button can run: every tool of the primitives agent but `together`, which
# pairs two calls of one model turn.
PRIMITIVES = tuple(name for name in SPEC if name != "together")
HISTORY = 8  # finished primitives the page lists

_EPISODES = 0  # episodes this process has teleoperated (the evaluator makes a policy per episode)


def env_float(name, default):
    return float(os.environ.get(name, str(default)))


class TeleopPolicy:
    def __init__(self, *, realtime=False, server=None):
        self.server = server if server is not None else get_server()
        self.realtime = realtime
        automatic = os.getenv("TELEOP_FPS", "auto").lower() == "auto"
        self.auto_fps = realtime and automatic
        self.fps = (5.0 if realtime else 10.0) if automatic else env_float("TELEOP_FPS", 10.0)
        self.default_speed = self.speed = env_float("TELEOP_SPEED", practice.rate())
        self.linear_speed = env_float("TELEOP_LINEAR", 0.12)  # m/s, tool point
        self.angular_speed = env_float("TELEOP_ANGULAR", 0.8)  # rad/s
        self.fine_scale = env_float("TELEOP_FINE", 0.25)  # Shift held
        self.joint_speed = env_float("TELEOP_JOINT_SPEED", 0.6)  # rad/s, under every rig's cap
        log = os.environ.get("TELEOP_LOG")
        self.log_dir = Path(log) if log else None
        if not (0 < self.speed <= 1 and self.fps > 0):
            raise ValueError("TELEOP_SPEED must be in (0, 1] and TELEOP_FPS > 0")
        self.kinematics = X5Kinematics()
        self.finger_min, self.finger_max = 0.0, FINGER_OPEN
        self.open_width = OPEN_WIDTH  # m the jaws open at most, for the primitives
        self.sam3_url = os.environ.get("VISION_LLM_SAM3_URL")  # optional, as for the primitives agent
        # Operator inputs are not a model: nothing is charged, the policy paces the clock itself.
        self.last_inference_latency = 0.0
        self.queried = True

    def set_spaces(self, action_space, observation_space):
        low = np.asarray(action_space.low, dtype=float)
        high = np.asarray(action_space.high, dtype=float)
        self.finger_min = min(0.0, float(low[ARM_DOF]))  # closes as far as the object allows
        self.finger_max = float(high[ARM_DOF])
        spaces = getattr(observation_space, "spaces", None) or {}
        width = float(np.min(spaces["gripper_width"].high)) if "gripper_width" in spaces else None
        self.open_width = opening_range(2 * self.finger_max, width)

    # ------------------------------------------------------------------ episode
    def reset(self, observation):
        global _EPISODES
        _EPISODES += 1
        self.server.pop_commands()  # clicks from the previous attempt do not carry over
        self.episode = _EPISODES
        self.speed = self.default_speed
        joints = np.asarray(observation["joint_positions"], dtype=float)
        measured = np.asarray(observation["ee_pose"], dtype=float)
        self.arms = [
            self.kinematics.calibrated(
                joints[DOF * i : DOF * i + ARM_DOF], measured[7 * i : 7 * i + 3], measured[7 * i + 3 : 7 * i + 7]
            )
            for i in range(2)
        ]
        forward = self.arms[0].base[:3, 0] + self.arms[1].base[:3, 0]
        forward[2] = 0.0
        forward /= max(np.linalg.norm(forward), 1e-9)
        up = np.array([0.0, 0.0, 1.0])
        # Columns: the operator's forward, left and up axes in the world frame.
        self.frame = np.column_stack([forward, np.cross(up, forward), up])
        self.command = [joints[DOF * i : DOF * i + ARM_DOF].copy() for i in range(2)]
        self.home = [command.copy() for command in self.command]
        self.targets = [arm.tool_pose(command) for arm, command in zip(self.arms, self.command)]
        self.fingers = [float(joints[DOF * i + ARM_DOF]) for i in range(2)]
        self.gripper_goal = list(self.fingers)
        self.homing = [False, False]
        selection = self.server.status.get("selection") or {}
        chess = selection.get("domain") == "sports" and selection.get("task") == "A1"
        self.selected = (1,) if chess else (0,)
        camera = rig_camera(self.arms[0].base, self.arms[1].base)
        self.skills = AssistedSkills(
            self.arms, camera, joints, float(CONTROL_HZ), self.finger_min, self.sam3_url, self.open_width / 2
        )
        self.game = {}  # arm index -> (log entry, independent motion generator, fresh)
        self.active = None  # the running primitive: (entry for the page, its skill generator, not yet stepped)
        self.request = None
        self.retry = None
        self.contact_job = self.contact_plan = None
        self.server.publish_status(contact_preview=None)
        self.server.rim_radius = self.skills.settings["rim_radius"]
        self.server.publish_grip_review(None)
        self.view = None  # the head view the page was last sent: what a clicked pixel refers to
        self.observation = observation
        self.primitives, self.history = 0, []
        self.instruction = str(observation["instruction"])
        self.started = False
        self.frozen = True
        self.step_until = None
        self.last_time = None
        self.last_frame = -math.inf
        self.last_clock = -math.inf
        self.pace = None  # (wall, sim) the pace is measured from
        self.budget = FrameBudget()
        self.ratio = None  # achieved simulated seconds per wall second
        self.ratio_mark = None
        self.log = None
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            self.log = (self.log_dir / f"episode{self.episode:03d}-{stamp}.jsonl").open("w", encoding="utf-8")
            self._write(event="reset", instruction=self.instruction)
        self.server.publish_status(
            episode=self.episode, instruction=self.instruction, sim_time=self._now(observation),
            state="waiting", speed=self.speed, selected=self._selected_name(), achieved=None,
            gripper=self._gripper_names(), primitive=None, history=[], moving=[], rotation_frames=True,
            busy=False, watching=False, progress=None, retry=None,
            realtime=self.realtime, camera_fps="auto" if self.auto_fps else self.fps, stream_fps=None,
            observation_hint=observation_hint(selection or self.server.fixed_task or {})
            if "depth" in observation else "Use the wrist views to check alignment.",
            result=None,
        )
        print(f"[teleop] episode {self.episode} ready; press Enter in the browser to start", flush=True)

    # ------------------------------------------------------------------ control
    def act(self, observation):
        now = self._now(observation)
        self.observation = observation
        self._commands(now)
        if self.frozen and not self._stepping(now):
            self._publish(observation, now, force=True)
            self._wait_frozen(observation, now)
        dt = CONTROL_DT if self.last_time is None else min(max(now - self.last_time, 0.0), 0.1)
        self.last_time = now
        keys = self.server.held_keys()
        if self.active is not None:
            action = self._advance(observation, now)  # a primitive has the arms: keys are ignored
        else:
            if self.game:
                self._advance_game(observation, now)
            else:
                self._move(keys, dt)
            self._grippers(dt)
            action = self._action()
        if self.log is not None or self.server.recording is not None:
            self._write(
                t=round(now, 4), keys=sorted(keys), action=np.round(action, 5).tolist(),
                ee_pose=np.round(np.asarray(observation["ee_pose"], dtype=float), 5).tolist(),
                targets=[np.round(target[:3, 3], 5).tolist() for target in self.targets],
            )
        self._publish(observation, now)
        self._pace(now)
        if self.auto_fps and not self.frozen:
            self.budget.previous = (now, time.monotonic())
        return action

    def _move(self, keys, dt):
        scale = self.fine_scale if any(key in keys for key in FINE) else 1.0
        linear = sum((np.array(LINEAR[key], float) for key in keys if key in LINEAR), np.zeros(3))
        angular = sum((np.array(ANGULAR[key], float) for key in keys if key in ANGULAR), np.zeros(3))
        velocity = self.frame @ linear * self.linear_speed * scale
        spin = self.frame @ angular * self.angular_speed * scale
        limit = self.joint_speed * dt
        for i in range(2):
            if self.homing[i]:
                step = np.clip(self.home[i] - self.command[i], -limit, limit)
                self.command[i] = self.command[i] + step
                self.targets[i] = self.arms[i].tool_pose(self.command[i])
                self.homing[i] = bool(np.abs(self.home[i] - self.command[i]).max() > 1e-4)
                continue
            if i not in self.selected or not (velocity.any() or spin.any()):
                continue
            target = self.targets[i].copy()
            target[:3, 3] += velocity * dt
            if spin.any():
                target[:3, :3] = Rotation.from_rotvec(spin * dt).as_matrix() @ target[:3, :3]
            joints, _ = self.arms[i].solve(target, self.command[i], iterations=IK_ITERATIONS)
            joints = self.command[i] + np.clip(joints - self.command[i], -limit, limit)
            reached = self.arms[i].tool_pose(joints)
            # An unreachable (or joint-speed-limited) target is pulled back to where the arm
            # is, so releasing the key stops the arm instead of letting it chase a far target.
            if np.linalg.norm(reached[:3, 3] - target[:3, 3]) > TRACK_LIMIT:
                target = reached
            self.command[i], self.targets[i] = joints, target

    def _grippers(self, dt):
        rate = (self.finger_max - min(self.finger_min, 0.0)) / GRIPPER_TIME * dt
        for i in range(2):
            self.fingers[i] += float(np.clip(self.gripper_goal[i] - self.fingers[i], -rate, rate))

    def _action(self):
        out = np.zeros(2 * DOF, dtype=np.float32)
        for i in range(2):
            out[DOF * i : DOF * i + ARM_DOF] = np.clip(self.command[i], JOINT_LOW[:ARM_DOF], JOINT_HIGH[:ARM_DOF])
            out[DOF * i + ARM_DOF : DOF * (i + 1)] = min(max(self.fingers[i], self.finger_min), self.finger_max)
        return out

    # ------------------------------------------------------------------ primitives
    def _game_status(self):
        self.server.publish_status(moving=[SIDES[i] for i in self.game])

    def _start_game(self, message, now):
        """Validate the whole submission before starting either side on this tick."""
        moves = message.get("moves")
        pending = {}
        try:
            if self.active or not isinstance(moves, dict) or not 1 <= len(moves) <= 2:
                raise ValueError("Finish the current action and submit one move per arm.")
            for side, move in moves.items():
                i = SIDES.index(side)
                if i in self.game or not isinstance(move, dict):
                    raise ValueError(f"{side} arm is busy or the move is invalid")
                name, args = move.get("name"), move.get("args", {})
                if name in ("open", "close"):
                    pending[i] = (name, {"arm": side})
                    continue
                frame = "world"
                if name == "plane":
                    # A 2D destination always uses the arm height at execution, even for a staged pair.
                    xy = args.get("xy") if isinstance(args, dict) else None
                    if not isinstance(xy, list) or len(xy) != 2:
                        raise ValueError("Plane needs two world coordinates.")
                    height = float(self.observation["ee_pose"][7 * i + 2])
                    name, args = "move", {"to": {"xyz": [*xy, height]}, "height": 0.0}
                if name == "move_by" and isinstance(args, dict):
                    args = dict(args)
                    frame = args.pop("frame", "world")
                    if frame not in ("world", "wrist"):
                        raise ValueError("Unknown translation frame.")
                if name == "turn" and isinstance(args, dict):
                    args = dict(args)
                    frame = args.pop("frame", "world")
                    if frame not in ("world", "wrist", "target"):
                        raise ValueError("Unknown rotation frame.")
                allowed = {"move": {"to", "height"}, "move_by": {"by"}, "turn": {"angle", "hinge"}}
                if name not in allowed or not isinstance(args, dict) or set(args) != allowed[name]:
                    raise ValueError("Expected a Game move, step or rotation.")
                if name == "move":
                    args = {**args, "approach": "keep"}
                if name in ("move", "move_by") and "speed" in move:
                    args = {**args, "speed": move["speed"]}
                checked = check_call(name, {**args, "arm": side}, self.open_width)
                if name == "move_by" and frame == "wrist":
                    rotation = self.arms[i].tool_pose(self.command[i])[:3, :3]
                    checked["by"] = (rotation @ checked["by"]).tolist()
                if name == "turn":
                    hinge = checked.get("hinge", {})
                    required = {"axis", "pivot"} if frame == "target" else {"axis"}
                    if set(hinge) != required or (frame == "target" and "xyz" not in hinge["pivot"]):
                        raise ValueError("Target rotation needs a 3D pivot. Other frames rotate in place.")
                    axis = np.asarray(hinge["axis"])
                    if not np.isclose(np.linalg.norm(axis), 1):
                        raise ValueError("Expected a unit rotation axis.")
                    if frame == "wrist":
                        # Use the same starting pose as Skills.swing. A paired move may
                        # have been staged before the wrist reached this orientation.
                        rotation = self.arms[i].tool_pose(self.command[i])[:3, :3]
                        hinge["axis"] = (rotation @ axis).tolist()
                pending[i] = (name, checked)
        except (ValueError, TypeError) as error:
            self.primitives += 1
            return self._record({"id": self.primitives, "call": "Game", "start": now}, "refused", str(error), now)

        self.homing = [False, False]
        for i, (name, args) in pending.items():
            self.primitives += 1
            entry = {"id": self.primitives, "call": describe(name, args), "start": round(now, 3)}
            if self.log is not None or self.server.recording is not None:
                self._write(t=round(now, 4), primitive=entry["id"], event="primitive_start", call=entry["call"],
                            received=message.get("received"))
            if name in ("open", "close"):
                self.gripper_goal[i] = self.finger_max if name == "open" else self.finger_min
                self._record(entry, "done", f"{SIDES[i]} gripper set to {name}", now)
                continue
            # Like Skills.run_pair, share joint arrays but keep each call's clock and arguments separate.
            skill = copy.copy(self.skills)
            skill.command[i] = self.command[i].copy()
            skill.fingers[i] = self.fingers[i]
            if name == "move":
                skill.view = self.view
                if skill.view is None:
                    skill.look(self.observation)
            motion = skill.run({"name": name, "args": args}, self.observation)
            self.game[i] = (entry, motion, True)
            self.server.publish_status(primitive={**entry, "state": "queued" if self.frozen else "running"})
        self._game_status()

    def _finish_game(self, i, now, state="stopped", result="Stopped by operator"):
        entry, motion, _ = self.game.pop(i)
        motion.close()
        self.skills.waiting[i] = False
        self._record(entry, state, result, now)
        self._game_status()

    def _advance_game(self, observation, now):
        finished = {}
        for i, (entry, motion, fresh) in self.game.items():
            try:
                motion.send(None if fresh else observation)
                if fresh:
                    self.game[i] = (entry, motion, False)
                    self.server.publish_status(primitive={**entry, "state": "running"})
            except StopIteration as done:
                finished[i] = ("done", done.value or "done")
            except Failed as error:
                finished[i] = ("failed", str(error))

        # Each trajectory was checked against a stationary peer. Check the combined
        # next joint targets too, including when one arm has already finished.
        def gap(commands):
            return capsules_gap(*(arm_capsules(arm, joints) for arm, joints in zip(self.arms, commands)))

        proposed = [self.skills.command[i] if i in self.game else self.command[i] for i in range(2)]
        distance = gap(proposed)
        if distance < self.skills.settings["arm_clearance"] and distance < gap(self.command) - 1e-8:
            for i in list(self.game):
                self._finish_game(i, now, "stopped", "Stopped to preserve clearance between arms.")
            return
        for i in self.game:
            self.command[i] = proposed[i].copy()
            self.targets[i] = self.arms[i].tool_pose(self.command[i])
        for i, result in finished.items():
            self._finish_game(i, now, *result)

    def _start_primitive(self, message, now):
        """Check one primitive call from the page and hand the arms to its skill."""
        name = message.get("name")
        raw = message.get("args")
        raw = dict(raw) if isinstance(raw, dict) else {}
        self.primitives += 1
        entry = {"id": self.primitives, "call": f"{name}(...)", "start": round(now, 3)}
        if self.active is not None:
            return self._record(entry, "refused", f"{self.active[0]['call']} is still running; stop it first", now)
        if self.game:
            return self._record(entry, "refused", "Stop Game motion first.", now)
        if name not in PRIMITIVES:
            return self._record(entry, "refused", f"unknown primitive {name!r}; the primitives are {list(PRIMITIVES)}", now)
        if "arm" in SPEC[name][0] and "arm" not in raw:
            if len(self.selected) != 1:
                return self._record(entry, "refused", f"{name} moves one arm: select left or right", now)
            raw = {"arm": SIDES[self.selected[0]], **raw}
        try:
            args = check_call(name, raw, self.open_width)
            assist = check_assist(name, args, message.get("assist", {}))
        except (ValueError, TypeError) as problem:
            return self._record(entry, "refused", str(problem), now)
        planner = message.get("planner", "original") if name == "grasp" else "original"
        plan = None
        if planner in ("two_top", "two_6d"):
            plan = self.contact_plan
            if (not plan or plan["request"] != message.get("preview") or planner != plan["mode"]
                    or plan["arm"] != args["arm"] or args["arm"] != self._selected_name()
                    or args["object"].get("xyz") != plan["center"]
                    or args.keys() - {"arm", "object", "lift", "squeeze", "when"}):
                return self._record(entry, "refused", "Preview again. Only lift and squeeze can override a contact plan.", now)
            args["opening"] = plan["opening"]
            self.contact_plan = None
        elif planner not in ("original", "hybrid", "contact"):
            return self._record(entry, "refused", "Unknown grasp planner", now)
        entry["call"] = describe(name, args)
        if name == "grasp" and "planner" in message:
            entry["call"] += f" · planner={planner}"
        if assist:
            entry["call"] += " · " + ", ".join(f"{key}={value}" for key, value in assist.items())
        for i in range(2):  # the skills take over from where the keys left the arms
            self.skills.command[i] = self.command[i].copy()
            self.skills.fingers[i] = self.fingers[i]
        self.skills.waiting = [False, False]
        self.homing = [False, False]
        if self.view is not None:
            self.skills.view = self.view
        else:
            self.skills.look(self.observation)
        call = {"name": name, "args": args}
        if plan:
            call["contact_plan"] = plan
            entry["call"] += f" · contacts={plan['contacts']} angle={plan['angle']} depth={plan['depth']}"
        elif planner != "original":
            call.update(planner=planner, frame=self.server.grasp_frame(message.get("pick")))
        self.request = dict(name=name, args=raw)
        if plan:
            self.request["contacts"] = True
        if assist:
            call["assist"] = assist
            self.request["assist"] = assist.copy()
        if not (message.get("recovery") and name == "move_by"):
            self.retry = None
        if name in ("grasp", "turn"):
            self.skills.review = None
            self.server.publish_grip_review(None)
        self.active = (entry, self.skills.run(call, self.observation), True)
        self.server.publish_status(primitive={**entry, "state": "queued" if self.frozen else "running"},
                                   busy=True, retry=self.retry)
        if self.log is not None or self.server.recording is not None:
            self._write(t=round(now, 4), primitive=entry["id"], event="primitive_start", call=entry["call"],
                        received=message.get("received"), **({"contact_plan": plan} if plan else {}))

    def _advance(self, observation, now):
        """One control step of the running primitive; returns the joint targets to send."""
        entry, skill, fresh = self.active
        previous = self.skills.watching, self.skills.progress
        try:
            skill.send(None if fresh else observation)
            if previous != (self.skills.watching, self.skills.progress):
                self.server.publish_status(watching=self.skills.watching, progress=self.skills.progress)
            if fresh:
                self.active = (entry, skill, False)
                self.server.publish_status(primitive={**entry, "state": "running"})
        except StopIteration as done:
            self._end_primitive("done", done.value or "done", now)
        except Failed as error:
            self._end_primitive("failed", str(error), now)
        return self.skills.action()

    def _end_primitive(self, state, text, now):
        """Give the arms back to the keys, holding where the skill left them."""
        entry = self.active[0]
        self.active = None
        if state == "failed" and self.retry is None and not self.request.get("contacts"):
            self.retry = self.request
            options = self.retry.get("assist", {})
            if "repeat" in options:
                options["repeat"] -= self.skills.completed
        if self.request["name"] in ("grasp", "turn"):
            self.server.publish_grip_review(self.skills.review)
        self.server.rim_radius = self.skills.settings["rim_radius"]
        self.server.publish_status(busy=False, watching=False, progress=None, retry=self.retry)
        self.skills.waiting = [False, False]
        for i in range(2):
            self.command[i] = self.skills.command[i].copy()
            self.targets[i] = self.arms[i].tool_pose(self.command[i])
            self.fingers[i] = float(self.skills.fingers[i])
            self.gripper_goal[i] = self.fingers[i]
        self._record(entry, state, text, now)

    def _record(self, entry, state, text, now):
        entry = {**entry, "state": state, "result": text, "end": round(now, 3)}
        self.history = [*self.history, entry][-HISTORY:]
        self.server.publish_status(primitive=entry, history=self.history, gripper=self._gripper_names())
        if self.log is not None or self.server.recording is not None:
            self._write(t=round(now, 4), primitive=entry["id"], event="primitive_" + state, call=entry["call"], result=text)

    # ------------------------------------------------------------------ operator commands
    def _preview_contacts(self, message):
        from .two_point import preview

        if self.contact_job:
            self.contact_job[2].set()
            self.contact_job = None
        self.contact_plan = None
        request = message.get("request")
        if not isinstance(request, str) or not request:
            return
        cancel = threading.Event()
        try:
            self.contact_job = request, preview(self, message, cancel), cancel
        except Failed as exc:
            self.server.publish_status(contact_preview=dict(request=request, error=str(exc)))

    def _commands(self, now):
        if self.contact_job and self.contact_job[1].done():
            request, future, _ = self.contact_job
            self.contact_job = None
            try:
                self.contact_plan = dict(request=request, **future.result())
                self.server.publish_status(contact_preview=self.contact_plan)
            except Failed as exc:
                self.server.publish_status(contact_preview=dict(request=request, error=str(exc)))
            except Exception as exc:
                self.server.publish_status(contact_preview=dict(request=request, error=f"Preview failed: {exc}"))
        for message in self.server.pop_commands():
            command, value = message.get("command"), message.get("value")
            if command == "preview_contacts":
                self._preview_contacts(message)
                continue
            if command == "_switch" and not self.started:
                for i in list(self.game):
                    self._finish_game(i, now)
                if self.active:
                    self.active[1].close()
                if self.log is not None:
                    self.log.close()
                raise SwitchTask()
            if command == "start":
                self.started, self.frozen = True, False
                self.pace = None
            elif command == "freeze" and self.started:
                self.frozen = not self.frozen
                self.pace = None
            elif command == "step" and self.started and self.frozen:
                self.step_until = now + STEP_SECONDS
            elif command == "camera_fps" and self.realtime:
                if value == "auto":
                    self.auto_fps = True
                    self.budget = FrameBudget()
                    self.server.publish_status(camera_fps="auto")
                elif type(value) in (float, int) and value in (1, 2, 5, 10):
                    self.auto_fps = False
                    self.fps = float(value)
                    self.server.publish_status(camera_fps=self.fps)
            elif command == "practice_rate" and practice.active() and value in SPEEDS:
                self.speed = float(value)
                self.pace = None
            elif command == "speed":
                faster = value == "up"
                index = min(range(len(SPEEDS)), key=lambda k: abs(SPEEDS[k] - self.speed))
                self.speed = SPEEDS[max(0, min(len(SPEEDS) - 1, index + (1 if faster else -1)))]
                self.pace = None
            elif command == "arm" and value in ("left", "right", "both"):
                self.selected = (0, 1) if value == "both" else (SIDES.index(value),)
            elif command == "gripper":
                for i in self.selected:  # "open" / "close", or a toggle (the Space key)
                    closing = self.gripper_goal[i] > (self.finger_min + self.finger_max) / 2
                    if value in ("open", "close"):
                        closing = value == "close"
                    self.gripper_goal[i] = self.finger_min if closing else self.finger_max
            elif command == "game":
                self._start_game(message, now)
                continue
            elif command == "primitive":
                self._start_primitive(message, now)
                continue  # logged with its call
            elif command == "stop":
                for i in list(self.game):
                    if value is None or value == SIDES[i]:
                        self._finish_game(i, now)
                for i in range(2):
                    if value is None or value == SIDES[i]:
                        self.gripper_goal[i] = self.fingers[i]
                        self.homing[i] = False
                if self.active is not None:
                    self.active[1].close()
                    self._end_primitive("stopped", "stopped by the operator; the arms hold where they are", now)
            elif command == "restart" and self.started:
                if self.log is not None or self.server.recording is not None:
                    self._write(t=round(now, 4), command=command, value=value)
                    self._write(event="restarted")
                    if self.log is not None:
                        self.log.close()
                        self.log = None
                self.server.publish_status(state="restarting", sim_time=round(now, 4), result=None)
                raise RestartEpisode()
            elif command == "home":
                for i in self.selected:
                    self.homing[i] = True
            else:
                continue
            if self.log is not None or self.server.recording is not None:
                self._write(t=round(now, 4), command=command, value=value)
        self.server.publish_status(speed=self.speed, selected=self._selected_name(), gripper=self._gripper_names())

    def _stepping(self, now):
        if self.step_until is None:
            return False
        if now < self.step_until - 1e-9:
            return True
        self.step_until = None
        return False

    def _wait_frozen(self, observation, now):
        """Block (no simulation time passes) until the operator starts, unfreezes or steps."""
        self.server.publish_status(state="waiting" if not self.started else "frozen", sim_time=now)
        while self.frozen and self.step_until is None:
            time.sleep(0.02)
            self._commands(now)
        self.server.publish_status(state="running" if not self.frozen else "stepping")
        self.last_frame = -math.inf

    # ------------------------------------------------------------------ frames and pacing
    def _publish(self, observation, now, force=False):
        wall = time.monotonic()
        if self.auto_fps:
            if force:
                self.budget.previous = None
            self.budget.step(now, wall)
            interval = self.budget.interval(self.speed)
            if self.pace is not None and not self.frozen:
                lag = wall - self.pace[0] - (now - self.pace[1]) / self.speed
                if lag > 0.02 and self.budget.recovery(self.speed) > 0:
                    # Give control ticks priority after a slow capture. Keep
                    # publishing even when the requested speed is unreachable.
                    interval = max(interval, 0.5 * self.speed)
        else:
            interval = self.speed / self.fps
        if self.skills.watching and self.auto_fps:
            # Sample visible cues promptly on light scenes. Expensive cameras
            # keep a render budget, and a manual frame rate stays in force.
            interval = min(interval, max(0.1, 2 * (self.budget.capture or 0.0)) * self.speed)
        if not force and now - self.last_frame < interval - 1e-9:
            # Keep elapsed time responsive without consulting hidden task events.
            if wall - self.last_clock >= 0.1:
                self._publish_clock(now)
            return
        self.last_frame = now
        keys = getattr(observation, "image_keys", None) or [
            key for key in observation.keys() if key.endswith("rgb")
        ]
        images = {self._camera_name(key): observation[key] for key in keys if key.endswith("rgb")}
        # A pixel the operator clicks is a pixel of this frame: keep it, with its depth.
        self.view = {key: np.array(observation[key]) for key in ("rgb", "depth") if key in observation}
        self.skills.live_rgb = self.view.get("rgb")
        pose = np.asarray(observation["ee_pose"], dtype=float)
        views = {}
        cameras = {"head": self.skills.camera}
        tools = {}
        if "depth" in self.view:
            views["head"] = (self.view["depth"], self.skills.camera)
        for i, side in enumerate(SIDES):
            name = side + "_wrist"
            measured = pose[7 * i : 7 * (i + 1)]
            tool = pose_matrix(measured[:3], measured[3:])
            tools[side] = dict(position=measured[:3].tolist(), rotation=tool[:3, :3].tolist(),
                               width=float(observation["gripper_width"][i]))
            if name not in images:
                continue
            # Undo the tool offset to get link6, then apply the calibrated wrist mount.
            optical = tool @ np.linalg.inv(self.arms[i].tool) @ robodojo_rig.wrist_camera_in_link6()
            optical[:3, :3] = optical[:3, :3] @ USD_TO_OPTICAL
            model = robodojo_rig.WRIST_CAMERA
            camera = dict(pose=optical, intrinsics=robodojo_rig.intrinsics(model), resolution=model["resolution"])
            cameras[name] = camera
            if name + "_depth" in observation:
                views[name] = (np.array(observation[name + "_depth"]), camera)
        # Keep calibration attached to the JPEG batch. A wrist may have moved by the next click.
        calibration = {}
        for name, camera in cameras.items():
            w, h = camera["resolution"]
            k = camera["intrinsics"]
            calibration[name] = dict(pose=camera["pose"].tolist(),
                                     lens=[k[0, 0] / w, k[1, 1] / h, k[0, 2] / w, k[1, 2] / h])
        self.server.publish_frames(images, views, geometry=dict(cameras=calibration, tools=tools))
        self.server.publish_status(
            tool={side: np.round(pose[7 * i : 7 * i + 3], 3).tolist() for i, side in enumerate(SIDES)}
        )
        if self.auto_fps and not force:
            self.budget.rendered(time.monotonic() - wall)
        stream_fps = None
        if self.ratio_mark is not None and wall > self.ratio_mark[0] and not force and self.pace is not None:
            stream_fps = round(1 / (wall - self.ratio_mark[0]), 1)
            ratio = (now - self.ratio_mark[1]) / (wall - self.ratio_mark[0])
            self.ratio = ratio if self.ratio is None else 0.7 * self.ratio + 0.3 * ratio
        self.ratio_mark = (wall, now)
        self._publish_clock(
            now, stream_fps=stream_fps, achieved=None if self.ratio is None else round(self.ratio, 3),
            state="frozen" if self.frozen and self.step_until is None else "running",
        )

    def _publish_clock(self, now, **status):
        self.last_clock = time.monotonic()
        self.server.publish_status(sim_time=round(now, 3), **status)

    def _pace(self, now):
        """Sleep so that simulation time runs at `speed` times wall time, never faster."""
        if self.frozen:
            return
        wall = time.monotonic()
        if self.pace is None:
            self.pace = (wall, now)
            self.ratio_mark = None
            return
        due = self.pace[0] + (now - self.pace[1]) / self.speed
        if due > wall:
            time.sleep(due - wall)
        elif wall - due > BEHIND_RESET:
            # Retain only the part of a single GPU stall the machine can
            # recover. Never accumulate debt for a persistently slow simulation.
            recovery = self.budget.recovery(self.speed) if self.auto_fps else 0.0
            if wall - due > recovery:
                self.pace = (wall - recovery, now)

    def episode_finished(self, row):
        """Called by the evaluator with the episode's result row: shown to the operator, who
        chooses to run the episode again or to continue. Returns "restart" or "continue"."""
        result = {
            key: row.get(key)
            for key in ("task_id", "difficulty", "seed", "task_success", "temporal_success",
                        "joint_success", "termination_reason", "score", "sports_format",
                        "easy_rules_revision", "practice_revision")
            if key in row
        }
        if practice.active():
            result.setdefault("difficulty", "easy")
        if result.get("difficulty") == "easy":
            if "attempt" in row:
                result["attempt"] = row["attempt"]
            if practice.active("hospital") or row.get("environment") == "hospital":
                feedback = hospital_feedback(row)
                if feedback:
                    result["feedback"] = feedback
            if practice.active("lab", "B4"):
                if "sample_spilled" in (row.get("physical_failures") or []):
                    result["termination_reason"] = "sample spilled"
                elif row.get("deadline_missed"):
                    result["termination_reason"] = "response deadline missed"
        for i in list(self.game):
            self._finish_game(i, self.last_time or 0.0, result="Episode ended")
        if self.active is not None:  # the episode ended under a running primitive
            self.active[1].close()
            self._end_primitive("stopped", "the episode ended while it ran", self.last_time or 0.0)
        final_time = row.get("elapsed_time", self.last_time)
        timing = {} if final_time is None else dict(sim_time=round(final_time, 3))
        self.server.publish_status(state="finished", result=result, **timing)
        print(f"[teleop] episode {self.episode} finished; restart or continue in the browser", flush=True)
        # Wait for the operator: "restart" runs the same episode again (this row goes to
        # restarted_attempts.jsonl), "continue" keeps it and goes on (or ends the run).
        choice = None
        while choice is None:
            for message in self.server.pop_commands():
                if message.get("command") in ("restart", "continue"):
                    choice = message["command"]
            time.sleep(0.05)
        if self.log is not None:
            self._write(event="finished", result=result, choice=choice)
            self.log.close()
            self.log = None
        self.server.publish_status(state="restarting" if choice == "restart" else "continuing")
        return choice

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _now(observation):
        return float(np.ravel(observation["sim_time"])[0])

    @staticmethod
    def _camera_name(key):
        return "head" if key == "rgb" else key.removesuffix("_rgb")

    def _selected_name(self):
        return "both" if len(self.selected) == 2 else SIDES[self.selected[0]]

    def _gripper_names(self):
        middle = (self.finger_min + self.finger_max) / 2
        return {side: ("open" if self.gripper_goal[i] > middle else "closed") for i, side in enumerate(SIDES)}

    def _write(self, **row):
        self.server.record_action(**row)
        if self.log is not None:
            self.log.write(json.dumps(row) + "\n")
            self.log.flush()


def make_realtime():
    return TeleopPolicy(realtime=True)


def make():
    return TeleopPolicy()
