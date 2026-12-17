"""Browser-only manipulation checks using the operator's cameras and robot sensors."""

import base64
import copy
import io

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from roboclock.policies.vision_llm import SIDES
from roboclock.policies.vision_llm_primitives.geometry import UP
from roboclock.policies.vision_llm_primitives.perception import rgb_at
from roboclock.policies.vision_llm_primitives.settings import FINGER_CLOSED
from roboclock.policies.vision_llm_primitives.skills import Failed

from .turn import TeleopSkills

TEST_LIFT = 0.020  # metres, part of the requested lift
SETTLE = 0.08  # seconds for the fingers to follow after a slip
POSITION_LIMIT = .015  # maximum measured miss at a staging or return pose, metres


def check_assist(name, args, options):
    """Validate browser controls separately from the shared primitive protocol."""
    if not isinstance(options, dict) or options.keys() - {"hover", "repeat", "signal"}:
        raise ValueError("Unknown assistance option.")
    repeat = options.get("repeat", 1)
    if type(repeat) is not int or not 1 <= repeat <= 12:
        raise ValueError("Repeat must be an integer from 1 to 12.")
    if repeat > 1 and (name != "press" or "when" not in args):
        raise ValueError("Repeat needs a Press with a visible signal.")
    if "signal" in options:
        if options["signal"] not in ("change", "green", "red") or not ("when" in args or "watch" in args):
            raise ValueError("Choose Change, Green or Red and pick a signal.")
    if "hover" in options and (options["hover"] is not True or name != "move" or args.get("height", 0) < .02):
        raise ValueError("Safe Hover needs a move at least 2 cm above the target.")
    return dict(options)


def signal_state(mode, rgb, baseline, change):
    """Return active and clear with a dead band to avoid rearming on noise."""
    if mode == "change":
        distance = np.linalg.norm(rgb - baseline)
        return distance >= change, distance < .6 * change
    r, g, b = rgb
    value, other = (g, r) if mode == "green" else (r, g)
    margin = value - max(other, b)
    return value >= 75 and margin >= 30, value < 55 or margin < 20


def wrist_image(observation, side):
    key = side + "_wrist_rgb"
    if key not in observation:
        return None
    pixels = np.asarray(observation[key])
    if pixels.ndim != 3 or pixels.shape[2] < 3 or not pixels.size:
        return None
    image = Image.fromarray(pixels[..., :3].astype(np.uint8))
    image.thumbnail((280, 210))
    return image


def thumbnail(image):
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=85)
    return base64.b64encode(out.getvalue()).decode("ascii")


def head_crop(rgb, camera, point):
    """Same head-camera rectangle before approach and after release, including context."""
    if rgb is None or camera is None:
        return None
    pose = np.asarray(camera["pose"])
    local = pose[:3, :3].T @ (point - pose[:3, 3])
    if local[2] <= 0:
        return None
    uv = (np.asarray(camera["intrinsics"]) @ local)[:2] / local[2] / camera["resolution"]
    if not np.all((0 <= uv) & (uv < 1)):
        return None
    h, w = rgb.shape[:2]
    size = max(1, round(.48 * min(w, h)))
    x, y = np.clip(np.rint(uv * [w, h] - size/2), 0, [w-size, h-size]).astype(int)
    image = Image.fromarray(rgb[y:y+size, x:x+size, :3].astype(np.uint8))
    image.thumbnail((280, 280))
    return thumbnail(image)


def wrist_change(before, after):
    """Appearance near the X5 jaw midpoint, which projects to (0.50, 0.65)."""
    def patch(image):
        w, h = image.size
        return np.asarray(image, dtype=float)[int(.56*h):int(.74*h)+1, int(.46*w):int(.54*w)+1]

    if before is None or after is None or before.size != after.size:
        return "unavailable"
    a, b = patch(before), patch(after)
    if np.mean(np.abs(a - b)) >= 30:
        return "changed"
    if np.max(np.std(a, axis=(0, 1))) < 8:
        return "low detail"
    return "similar"


def compare_wrist(before, after):
    """Background motion, reflections and occlusion can all change this patch."""
    return {
        "unavailable": "Wrist comparison unavailable. Check the grip before carrying.",
        "changed": "View between jaws changed. Check for a slip before carrying.",
        "low detail": "Low detail between jaws. Check the wrist images before carrying.",
        "similar": "Similar wrist view between jaws. Confirm the object moved with the hand.",
    }[wrist_change(before, after)]


def turn_hint(before, after, asked, measured, gap_change):
    """Angles here describe the hand. A rotating camera cannot prove object motion."""
    view = wrist_change(before, after)
    warning = ""
    if abs(asked - measured) > max(8, .15 * abs(asked)):
        warning = "Turn fell short or deviated. "
    if abs(gap_change) > .005:
        warning += "Possible slip. "
    elif view == "changed":
        warning += "Camera rotated with the hand. "
    return (f"Hand {measured:+.0f}° of {asked:+.0f}° · jaw view {view} · gap change "
            f"{gap_change*1000:+.0f} mm. {warning}Check the object marker or visible effect.")


class AssistedSkills(TeleopSkills):
    watching = False
    progress = None
    completed = 0
    signal = "change"
    reviewing_turn = False
    live_rgb = None
    review = None

    def run(self, call, observation):
        options = call.get("assist", {})
        count = options.get("repeat", 1)
        self.signal = options.get("signal", "change")
        self.completed = 0
        reports = []
        try:
            for index in range(count):
                if count > 1:
                    self.progress = f"Press {index+1}/{count}"
                report = yield from super().run(call, observation)
                reports.append(report)
                self.completed += 1
                observation = self.obs
        except Failed as error:
            if count == 1:
                raise
            raise Failed(f"{self.completed}/{count} strokes checked. {error}") from None
        finally:
            self.progress = None
        if count == 1:
            return reports[0]
        return f"{count}/{count} strokes checked. " + " | ".join(reports)

    def watch(self, pixel, timeout):
        """Use the same RGB frames as the stream. Never render at control frequency."""
        image = (self.view or {}).get("rgb")
        if image is None:
            raise Failed("No head image to watch.")
        radius = self.settings["watch_radius"]
        before = rgb_at(image, pixel, radius)
        change = self.settings["watch_change"]
        # Each subsequent press must observe a reset, then a new rising edge.
        # Keep the first reference even if the previous stroke ended on green.
        if self.live_rgb is not None:
            image = self.live_rgb
        _, armed = signal_state(self.signal, rgb_at(image, pixel, radius), before, change)
        stage = self.progress
        if not armed:
            self.progress = " · ".join(filter(None, (stage, "Waiting for reset")))
        deadline = self.time + timeout
        self.watching = True
        try:
            while self.time < deadline - 1e-7:
                yield from self.step()
                if self.time > deadline + 1e-6:
                    break
                if self.live_rgb is None or self.live_rgb is image:
                    continue
                image = self.live_rgb
                now = rgb_at(image, pixel, radius)
                active, clear = signal_state(self.signal, now, before, change)
                if clear:
                    self.progress = stage
                armed = armed or clear
                if armed and active:
                    return dict(t=self.time, before=before.round().astype(int).tolist(),
                                after=now.round().astype(int).tolist())
            if self.signal != "change" or self.completed:
                raise Failed(f"No fresh {self.signal} cue within {timeout:g} s. Check the head view.")
            return None
        finally:
            self.watching = False
            self.progress = stage

    def plan_stages(self, i, stages):
        """Check the entire route on private commands before moving the arm."""
        trial = copy.copy(self)
        trial.command = self.command.copy()
        routes = []
        for goal, rotation, name in stages:
            route = trial.reach(i, goal, rotation, name)
            if route[-1] > POSITION_LIMIT:
                raise Failed(f"{name} misses by {route[-1]*1000:.0f} mm. No motion.")
            trial.command[i] = route[3][-1]
            routes.append(route)
        return routes

    def check_position(self, i, goal, stage, contact=None):
        miss = np.linalg.norm(self.actual(i) - goal)
        if contact is not None or miss > POSITION_LIMIT:
            self.command[i] = self.measured(i).copy()
            raise Failed(f"{stage} blocked or missed by {miss*1000:.0f} mm. Check the wrist and re-aim.")
        return miss

    def skill_move(self, call, notes):
        if not call.get("assist", {}).get("hover"):
            return (yield from super().skill_move(call, notes))
        i, args = self.arm(call), call["args"]
        goal = call["points"]["to"] + UP * args["height"]
        rotation, _ = self.approach_frame(i, goal, args.get("approach", "keep"), args.get("yaw"))
        start = self.tool(i)[:3, 3]
        transit = max(start[2], goal[2] + .04)
        stages = []
        if np.linalg.norm(start[:2] - goal[:2]) > .01:
            if transit - start[2] > .005:
                stages.append((start + UP * (transit-start[2]), None, "Lift"))
            stages.append((goal + UP * (transit-goal[2]), rotation, "Traverse"))
        stages.append((goal, rotation, "Hover"))
        try:
            routes = self.plan_stages(i, stages)
        except Failed:
            # A folded arm may not reach straight up at its base. For a higher
            # destination, gain clearance on the way out, well short of the target.
            if goal[2] < start[2] + .04 or np.linalg.norm(goal[:2]-start[:2]) < .20:
                raise
            rise = start + .6 * (goal - start)
            rise[2] = goal[2]
            stages = [(rise, None, "Rising approach"), (goal, rotation, "Hover")]
            routes = self.plan_stages(i, stages)
        for route, (point, _, stage) in zip(routes, stages):
            contact, _ = yield from self.travel(i, None, route=route, guard=True,
                                                fingers=self.gripper_target(args))
            miss = self.check_position(i, point, stage, contact)
        notes.append(f"Hover checked · {miss*1000:.0f} mm from requested position")
        notes.append(self.orientation_note(i, rotation))
        return "Check the wrist before contact."

    def skill_press(self, call, notes):
        i, args = self.arm(call), call["args"]
        point = call["points"].get("target")
        standoff = self.q("press_standoff")
        if point is None:
            tool = self.tool(i)
            rotation, along, start = tool[:3, :3], tool[:3, 2], tool[:3, 3]
            point = start + along * standoff
        else:
            rotation, along = self.approach_frame(i, point, args.get("approach", "top"), args.get("yaw"))
            start = point - along * standoff
        end = point + along * args.get("depth", .015)
        approach, stroke, retract = self.plan_stages(i, [
            (start, rotation, "Press approach"), (end, rotation, "Press stroke"),
            (start, rotation, "Press return")])
        contact, _ = yield from self.travel(i, None, route=approach, fingers=FINGER_CLOSED, guard=True)
        self.check_position(i, start, "Press approach", contact)
        origin = self.actual(i)
        yield from self.travel(i, None, route=stroke, speed=self.q("approach_speed"))
        yield from self.hold(self.q("hold"))
        reached = self.actual(i)
        distance = float((reached - origin) @ along)
        delta = reached - point
        lateral = np.linalg.norm(delta - along * (delta @ along))
        notes.append(f"Stroke {distance*1000:.0f} mm, lateral miss {lateral*1000:.0f} mm")
        # A stalled descent may have stopped partway along its commanded path.
        if not np.array_equal(self.command[i], stroke[3][-1]):
            retract = self.reach(i, start, rotation, "Press return")
        yield from self.travel(i, None, route=retract)
        miss = self.check_position(i, start, "Press return")
        back = float((reached - self.actual(i)) @ along)
        if back < .5 * standoff and distance >= .5 * standoff:
            raise Failed("Retraction too short. Check the wrist and lift before retrying.")
        if lateral > POSITION_LIMIT or delta @ along < -.008 or distance < .5 * standoff:
            raise Failed("Stroke short or off target. Retracted. Check the wrist before retrying.")
        return f"Retracted {back*1000:.0f} mm, return error {miss*1000:.0f} mm. Check the visible effect."

    def skill_turn(self, call, notes):
        self.reviewing_turn = "target" in call["points"]
        try:
            if self.reviewing_turn:
                target = call["points"]["target"]
                image = self.live_rgb if self.live_rgb is not None else (self.view or {}).get("rgb")
                scene = head_crop(image, self.camera, target)
            report = yield from super().skill_turn(call, notes)
            if self.reviewing_turn and self.review and scene and "rgb" in self.obs:
                after = head_crop(np.asarray(self.obs["rgb"]), self.camera, target)
                if after:
                    self.review.update(scene_before=scene, scene_after=after)
            return report
        finally:
            self.reviewing_turn = False
            self.turn_start = None

    def take_route(self, i, point, depth, rotation, route, notes):
        yield from super().take_route(i, point, depth, rotation, route, notes)
        if self.reviewing_turn:
            measured = self.arms[i].tool_pose(self.measured(i))[:3, :3]
            self.turn_start = wrist_image(self.obs, SIDES[i]), measured, self.width(i)

    def let_go(self, i, along, out):
        if self.reviewing_turn:
            before, rotation, width = self.turn_start
            after = wrist_image(self.obs, SIDES[i])
            current = self.arms[i].tool_pose(self.measured(i))[:3, :3]
            axis = (np.asarray(self.args["hinge"].get("axis", UP)) if "hinge" in self.args
                    else -rotation[:, 2])
            delta = Rotation.from_matrix(current @ rotation.T).as_rotvec()
            measured = np.degrees(delta @ axis / np.linalg.norm(axis))
            asked = np.degrees(self.args["angle"])
            if abs(measured) > 175 and abs(asked) >= 175 and asked * measured < 0:
                measured += np.sign(asked) * 360
            hint = turn_hint(before, after, asked, measured, self.width(i)-width)
            if before is not None and after is not None:
                self.review = dict(kind="turn", side=SIDES[i], before=thumbnail(before),
                                   after=thumbnail(after), hint=hint)
            out = f"{hint} {out}"
        return (yield from super().let_go(i, along, out))

    def skill_grasp(self, call, notes):
        i = self.arm(call)
        side = SIDES[i]
        approach = call["args"].get("approach", "top")
        point, depth, yaw = self.refined(call, "object", approach, 0.02, notes)
        selected = None
        if call.get("planner", "original") != "original":
            from .contact import plan

            selected = yield from plan(self, call, i, point, notes)
        if "contact_plan" in call:
            from .two_point import execute

            yield from execute(self, i, call["contact_plan"], notes)
        elif selected is None:
            yield from self.take(i, point, approach, depth, yaw, notes)
        else:
            center, rotation, route, score = selected
            notes.append(f"Contact-GraspNet score {score:.3f}, center {center.round(4).tolist()}")
            yield from self.take_route(i, center, 0., rotation, route, notes)
        lift = self.q("lift")
        if lift <= 0:
            return "Grip only. No lift check."
        initial, start = self.width(i), self.actual(i)[2]
        origin = self.tool(i)[:3, 3].copy()
        before = wrist_image(self.obs, side)
        # An empty close can stop at a nonzero commanded gap, even on a rigid object.
        free_gap = max(0.0, 2 * self.fingers[i])
        for height in dict.fromkeys((min(lift, TEST_LIFT), lift)):
            route = self.reach(i, origin + UP * height, None, "the lift")
            yield from self.travel(i, None, route=route)
            yield from self.hold(SETTLE)
            gap, rise = self.width(i), self.actual(i)[2] - start
            notes.append(f"lift {rise*1000:.0f} mm, gap {gap*1000:.1f} mm")
            lost = (gap < self.q("min_opening")
                    or initial - gap >= max(0.004, 0.30 * initial)
                    or (initial - free_gap >= 0.004 and gap <= free_gap + 0.0015))
            blocked = rise < 0.5 * height and height >= 0.01
            if not (lost or blocked or height == lift):
                continue
            after = wrist_image(self.obs, side)
            hint = compare_wrist(before, after)
            if before is not None and after is not None:
                self.review = dict(side=side, before=thumbnail(before), after=thumbnail(after), hint=hint)
            if lost or blocked:
                issue = "Possible slip" if lost else "Lift obstructed"
                raise Failed(f"{issue}. Stopped with grip unchanged. Check wrist, reselect and retry.")
            return f"{self.where(i)}. {hint}"
