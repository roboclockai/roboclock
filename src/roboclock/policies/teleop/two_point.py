"""Operator-selected jaw contacts. The X5 tool frame is the grasp center."""
from concurrent.futures import ThreadPoolExecutor
import copy

import numpy as np
from scipy.spatial.transform import Rotation

from roboclock.policies.vision_llm_primitives.skills import Failed

WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="two-point-ik")
MARGIN = .005  # each side, metres


def contact_pixel(depth, camera, u, v):
    """Stay on the clicked surface at silhouettes instead of voting across an edge."""
    from roboclock.policies.vision_llm import pixel_to_world

    z = np.asarray(depth).reshape(depth.shape[:2])
    h, w = z.shape
    x, y = int(u*w/1000), int(v*h/1000)
    d = float(z[y, x])
    if not np.isfinite(d) or d <= 0:
        return None
    # Only the 5x5 window is read by pixel_to_world.
    patch = z[max(0, y-2):y+3, max(0, x-2):x+3]
    same = np.isfinite(patch) & (patch > 0) & (np.abs(patch - d) < .006)
    if same.sum() < 3:
        return None
    return pixel_to_world({"depth": np.broadcast_to(np.median(patch[same]), z.shape)},
                          camera, u, v, (1000, 1000))[0]


def geometry(points, mode, depth, limit):
    a, b = np.asarray(points, dtype=float)
    center = (a+b)/2
    jaw = b-a
    if mode == "two_top":
        if not 0 <= depth <= .15:
            raise Failed("Choose a depth from 0 to 150 mm.")
        if abs(jaw[2]) > .015:
            raise Failed("Top edges differ by over 15 mm. Pick both on the same surface.")
        center[2] -= depth
        jaw[2] = 0
    elif mode != "two_6d" or depth != 0:
        raise Failed("Invalid contact mode or depth.")
    width = float(np.linalg.norm(jaw))
    if not np.isfinite(center).all() or not .003 <= width <= limit - 2*MARGIN + 1e-8:
        raise Failed(f"Span {width*1000:.1f} mm. Pick 3–{(limit-2*MARGIN)*1000:.1f} mm apart (5 mm each side).")
    return center, jaw/width, width


def orientations(jaw, current, mode):
    down = np.array([0., 0., -1.])
    along = down - jaw * (down @ jaw)
    if np.linalg.norm(along) < 1e-6:
        along = np.cross(jaw, [0., 1., 0.])
    along /= np.linalg.norm(along)
    if jaw @ current[:, 1] < 0:
        jaw = -jaw
    angles = [0]
    if mode == "two_6d":
        for angle in range(15, 91, 15):
            angles.extend([angle, -angle])
    for angle in angles:
        z = Rotation.from_rotvec(jaw*np.deg2rad(angle)).apply(along)
        for y in (jaw, -jaw):
            yield angle, np.column_stack((np.cross(y, z), y, z))


def checked_route(trial, i, point, rotation, stage):
    route = trial.route(i, point, rotation)
    trial.check_turn_route(i, route, stage)
    actual = trial.tool(i, route[3][-1])
    if route[-1] > .005 or trial.off_by(actual[:3, :3], rotation) > np.deg2rad(10):
        raise Failed(f"{stage} exceeds 5 mm or 10° IK error")
    return route


def search(trial, i, points, mode, depth, canceled):
    center, jaw, width = geometry(points, mode, depth, 2*trial.finger_max)
    start = trial.command[i]
    current = trial.tool(i)[:3, :3]
    reason = "unreachable"
    for angle, rotation in orientations(jaw, current, mode):
        if canceled.is_set():
            raise Failed("Canceled")
        pre = center - rotation[:, 2]*trial.q("standoff")
        try:
            trial.command[i] = start
            route = checked_route(trial, i, pre, rotation, "Approach")
            trial.command[i] = route[3][-1]
            grip = checked_route(trial, i, center, rotation, "Grip")
        except Failed as exc:
            reason = str(exc)
            continue
        # Prefer the least tilt, then the nearer wrist symmetry. No motion in preview.
        return dict(mode=mode, arm=("left", "right")[i], contacts=points, center=center.tolist(),
                    rotation=rotation.tolist(), pre=pre.tolist(), width=width, depth=depth,
                    opening=min(width + 2*MARGIN, 2*trial.finger_max), angle=angle,
                    miss=max(route[-1], grip[-1]))
    raise Failed(f"No feasible contact pose. {reason}")


def preview(policy, message, canceled):
    if policy.active or policy.game or len(policy.selected) != 1:
        raise Failed("Stop motion and select one arm.")
    picks = message.get("picks")
    if not isinstance(picks, list) or len(picks) != 2 or not all(type(p) is int for p in picks):
        raise Failed("Select two contacts.")
    frames = [policy.server.grasp_frame(p) for p in picks]
    if any(f is None for f in frames):
        raise Failed("Contacts expired. Pick again.")
    points = [f[-1].tolist() for f in frames]
    depth = message.get("depth", 0)
    if type(depth) not in (int, float):
        raise Failed("Invalid depth.")
    trial = copy.copy(policy.skills)
    trial.command = [q.copy() for q in policy.command]
    trial.settings = trial.settings.copy()
    trial.args = {}
    trial.obs = {"joint_positions": np.array(policy.observation["joint_positions"])}
    return WORKER.submit(search, trial, policy.selected[0], points, message.get("mode"), depth, canceled)


def execute(skills, i, plan, notes):
    # Recheck the same pose from the current commands, including the other arm.
    rotation = np.asarray(plan["rotation"])
    center = np.asarray(plan["center"])
    trial = copy.copy(skills)
    trial.command = skills.command.copy()
    approach = checked_route(trial, i, np.asarray(plan["pre"]), rotation, "Approach")
    trial.command[i] = approach[3][-1]
    checked_route(trial, i, center, rotation, "Grip")
    notes.append(f"two contacts, {plan['angle']}° tilt, {plan['width']*1000:.1f} mm span")
    yield from skills.take_route(i, center, 0., rotation, approach, notes)
