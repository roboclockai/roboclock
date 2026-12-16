"""Preflight targeted wrist turns for the browser without advancing the simulation."""

import copy
import math

import numpy as np
from scipy.spatial.transform import Rotation

from roboclock.policies.vision_llm import IK_WAYPOINTS
from roboclock.policies.vision_llm_primitives.skills import ORIENTATION_MISS, Failed, Skills
from roboclock.policies.x5_kinematics import transform


class BlockedTurn(Failed):
    """The open hand stopped above the selected surface."""


class TeleopSkills(Skills):
    def advance_to_grip(self, i, point, depth, rotation, route, notes):
        contact = yield from super().advance_to_grip(i, point, depth, rotation, route, notes)
        if (contact is not None and "angle" in self.args and "hinge" not in self.args
                and depth > 0 and rotation[2, 2] < -.999 and contact[2] > point[2] + .003):
            raise BlockedTurn("Blocked above the target. Jaws left open.")
        return contact

    def approach_routes(self, i, position, rotation):
        """Solve the standoff pose from distinct seeds. Never move to a seed itself."""
        arm = self.arms[i]
        start = self.tool(i)
        goal = transform(rotation, position)
        seeds = [("current", self.command[i]), ("home", self.home[i]),
                 ("midrange", (arm.low + arm.high) / 2)]
        solutions = []
        for label, seed in seeds:
            joints, miss = arm.solve(goal, seed, iterations=30)
            if any(np.max(np.abs(joints - prev)) < 0.01 for prev in solutions):
                continue
            solutions.append(joints)
            off = self.off_by(arm.tool_pose(joints)[:3, :3], rotation)
            if miss > self.q("tolerance") or off > ORIENTATION_MISS:
                yield label, None, f"approach {miss*1000:.1f} mm / {math.degrees(off):.1f} deg off"
                continue
            # Prefer the existing straight approach. For another IK branch, trace
            # the same line backwards from its solution, checking continuity below.
            if label == "current":
                path, residual = self.ik_path(i, start, position, rotation)
            else:
                reverse = copy.copy(self)
                reverse.command = self.command.copy()
                reverse.command[i] = joints
                back, _ = reverse.ik_path(i, reverse.tool(i), start[:3, 3], start[:3, :3])
                path = back[::-1].copy()
                path[0] = self.command[i]
                residual = miss
            yield label, (start, position, rotation, path, residual), None

    def check_turn_route(self, i, route, stage):
        start, position, rotation, path, miss = route
        arm = self.arms[i]
        off = self.off_by(arm.tool_pose(path[-1])[:3, :3], rotation)
        if miss > self.q("tolerance") or off > ORIENTATION_MISS:
            raise Failed(f"{stage} {miss*1000:.1f} mm / {math.degrees(off):.1f} deg off")
        if np.max(np.abs(np.diff(path, axis=0))) > math.pi / 2:
            raise Failed(f"{stage} would jump between IK branches")
        for phase, joints in zip(np.linspace(0, 1, IK_WAYPOINTS + 1)[1:-1], path[1:-1]):
            expected = start[:3, 3] + phase * (position - start[:3, 3])
            if np.linalg.norm(arm.tool_pose(joints)[:3, 3] - expected) > self.q("tolerance"):
                raise Failed(f"{stage} leaves the intended path")
        self.keep_clear(i, path, "candidate rejected")

    def preview_turn(self, i, route, point, depth, angle):
        """Check a nominal no-contact path on private commands. Guarded execution
        still replans from the actual stop once the fingers meet the object."""
        trial = copy.copy(self)
        trial.command = self.command.copy()
        rotation = route[2]
        along = rotation[:, 2]
        grip = point + depth * along
        turned = Rotation.from_rotvec(-along * angle).as_matrix() @ rotation
        paths = []
        for stage, pos, rot in (
            ("approach", route[1], rotation),
            ("grip", grip, rotation),
            ("turn", grip, turned),
            ("retreat", grip - along * self.q("retreat"), turned),
        ):
            if stage != "approach":
                start = trial.tool(i)
                path, miss = trial.ik_path(i, start, pos, rot)
                route = start, pos, rot, path, miss
            trial.check_turn_route(i, route, stage)
            trial.command[i] = route[3][-1]
            paths.append(route[3][1:])
        joints = np.vstack(paths)
        arm = self.arms[i]
        margin = float(np.min(np.minimum(joints - arm.low, arm.high - joints)))
        distance = float(np.abs(np.diff(np.vstack([self.command[i], joints]), axis=0)).sum())
        return margin, distance

    def plan_turn(self, i, call, notes):
        args = call["args"]
        approaches = [args["approach"]] if "approach" in args else ["top", "front"]
        if "approach" not in args and ("yaw" in args or "tilt" in args):
            approaches = ["top"] if "yaw" in args else ["front"]
        choices, errors = [], []
        for approach in approaches:
            details = []
            point, depth, yaw = self.refined(call, "target", approach, 0.01, details)
            rotation, along = self.approach_frame(i, point, approach, yaw)
            position = point - along * self.q("standoff")
            # The parallel jaws are symmetric about their axis.
            variants = [("normal", rotation)]
            if approach != "keep" and "roll" not in args.get("tilt", {}):
                variants.append(("flipped", rotation @ np.diag([-1, -1, 1])))
            for variant, rot in variants:
                for seed, route, error in self.approach_routes(i, position, rot):
                    label = f"{approach}/{variant}/{seed}"
                    if error:
                        errors.append(f"{label}: {error}")
                        continue
                    try:
                        margin, distance = self.preview_turn(i, route, point, depth, args["angle"])
                    except Failed as exc:
                        errors.append(f"{label}: {exc}")
                        continue
                    rank = (round(route[-1] / 0.001), -min(margin, 0.15), distance)
                    choices.append((rank, label, point, depth, route, details))
        if not choices:
            summary = []
            for approach in approaches:
                issues = [e for e in errors if e.startswith(approach + "/")]
                summary.append(next((e for e in issues if "approach " not in e), issues[0]))
            raise Failed("Turn unreachable; no motion. " + "; ".join(summary))
        _, label, point, depth, route, details = min(choices, key=lambda c: c[0])
        notes.extend(details)
        notes.append(f"Turn {label}, approach error {route[-1]*1000:.2f} mm")
        return point, depth, route

    def take_for_turn(self, i, call, notes):
        point, depth, route = self.plan_turn(i, call, notes)
        try:
            yield from self.take_route(i, point, depth, route[2], route, notes)
        except BlockedTurn:
            args = call["args"]
            if "yaw" in args or "tilt" in args or args.get("approach") == "keep" or call.get("objects"):
                raise
            # Centre the jaw sweep on the line between the bases to reduce
            # front/back overhang at both descent and release.
            baseline = self.arms[1].base[:3, 3] - self.arms[0].base[:3, 3]
            yaw = math.atan2(baseline[1], baseline[0]) - args["angle"] / 2
            if abs(route[2][:2, 1] @ [math.cos(yaw), math.sin(yaw)]) > .996:
                raise
            back = self.route(i, route[1], route[2])
            self.check_turn_route(i, back, "back off")
            yield from self.travel(i, None, route=back)
            if np.linalg.norm(self.actual(i) - route[1]) > .005:
                raise Failed("Could not back off for another grasp") from None
            notes.append(f"Retrying above target with jaw yaw {math.degrees(yaw):.1f} deg")
            retry = dict(call, args=dict(args, approach="top", yaw=yaw))
            point, depth, route = self.plan_turn(i, retry, notes)
            yield from self.take_route(i, point, depth, route[2], route, notes)
