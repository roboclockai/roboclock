"""Click-constrained Contact-GraspNet proposals in the X5 tool frame. Distances in metres."""

from concurrent.futures import ThreadPoolExecutor
import copy
import io
import json
import os
import time
import urllib.request

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from roboclock.policies.vision_llm_primitives.perception import point_request
from roboclock.policies.vision_llm_primitives.skills import Failed

WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="click-grasp")


def infer(frame, sam_url, url):
    image, depth, camera, u, v, click = frame
    rgb = np.asarray(Image.open(io.BytesIO(image)).convert("RGB"))
    picked = point_request(sam_url, rgb, u, v, timeout=4)
    if picked is None or not .3 <= picked[1] <= 1:
        raise ValueError("no confident mask")
    mask = picked[0]
    if mask.shape != rgb.shape[:2] or not mask[int(v*len(mask)/1000), int(u*mask.shape[1]/1000)]:
        raise ValueError("mask misses click")
    depth = np.asarray(depth).squeeze()
    h, w = depth.shape
    y, x = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[y, x]
    k = np.array(camera["intrinsics"], dtype=float)
    k[0] *= w / camera["resolution"][0]
    k[1] *= h / camera["resolution"][1]
    cloud = np.column_stack(((x-k[0, 2])*z/k[0, 0], (y-k[1, 2])*z/k[1, 1], z))
    pose = np.asarray(camera["pose"])
    world = cloud @ pose[:3, :3].T + pose[:3, 3]
    distance = np.linalg.norm(world - click, axis=1)
    target = mask[y*mask.shape[0]//h, x*mask.shape[1]//w] & (distance < .15)
    if target.sum() < 16 or distance[target].min() > .01:
        raise ValueError("insufficient target depth")
    packed = np.column_stack((cloud, target)).astype("<f4")
    req = urllib.request.Request(url.rstrip("/") + "/grasps", data=packed.tobytes(),
                                 headers={"Content-Type": "application/octet-stream"})
    with urllib.request.urlopen(req, timeout=5) as response:
        rows = json.load(response)
    if not isinstance(rows, list):
        raise ValueError("invalid model response")
    return rows, pose, cKDTree(world[target]), world[(~target) & (distance < .35)]


def candidate(row, pose, tree, click, opening, current):
    grasp = np.asarray(row["pose"], dtype=float)
    contact = np.asarray(row["contact"], dtype=float)
    width, score = float(row["opening"]), float(row["score"])
    if grasp.shape != (4, 4) or contact.shape != (3,) or not 0 < width <= .15 or not 0 < score <= 1:
        return None
    if not np.isfinite(grasp).all() or not np.isfinite(contact).all():
        return None
    r = grasp[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=.001) or np.linalg.det(r) < .999:
        return None
    contact = pose[:3, :3] @ contact + pose[:3, 3]
    if tree.query(contact)[0] > .005:
        return None
    # NVlabs build_6d_grasp: X closes, Z advances. Project the contact onto
    # the approach line to remove the Panda palm offset (including center_to_tip).
    g = pose @ grasp
    jaw, along = g[:3, 0], g[:3, 2]
    half = (g[:3, 3] - contact) @ jaw
    center = contact + half * jaw
    delta = np.linalg.norm(center - click)
    if not .001 < 2*half <= min(opening, width) + 1e-6 or delta > .06:
        return None
    if jaw @ current[:, 1] < 0:
        jaw = -jaw
    rotation = np.column_stack((np.cross(jaw, along), jaw, along))
    quality = score * np.exp(-.5*(delta/.04)**2)
    return quality, center, rotation


def obstructed(scene, center, rotation, opening, standoff):
    # Approximate swept open fingers and palm during the straight insertion.
    x, y, z = ((scene - center) @ rotation).T
    y = np.abs(y)
    fingers = (np.abs(x) < .012) & (np.abs(y - opening/2 - .005) < .005) & (z < .012)
    palm = (np.abs(x) < .025) & (y < opening/2 + .012) & (z < -.055)
    return np.any((fingers | palm) & (z > -standoff - .09))


def choose(skills, i, click, prediction):
    rows, pose, tree, scene = prediction
    opening = skills.args.get("opening", 2 * skills.finger_max)
    current = skills.tool(i)[:3, :3]
    choices = []
    for row in rows:
        try:
            choice = candidate(row, pose, tree, click, opening, current)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if choice is not None:
            choices.append(choice)
    standoff = skills.q("standoff")
    for score, center, rotation in sorted(choices, key=lambda c: -c[0])[:12]:
        if obstructed(scene, center, rotation, opening, standoff):
            continue
        trial = copy.copy(skills)
        trial.command = skills.command.copy()
        try:
            for stage, goal in (("approach", center - rotation[:, 2]*standoff), ("grip", center)):
                route = trial.route(i, goal, rotation)
                trial.check_turn_route(i, route, stage)
                joints = route[3][-1]
                actual = trial.tool(i, joints)
                if route[-1] > .005 or trial.off_by(actual[:3, :3], rotation) > np.deg2rad(10):
                    raise Failed("pose error")
                if stage == "approach":
                    approach = route
                trial.command[i] = joints
            return center, rotation, approach, score
        except Failed:
            # Let Stop take effect between expensive IK trials.
            yield from skills.step()
    raise Failed("no feasible click-matched grasp")


def plan(skills, call, i, click, notes):
    frame = call.get("frame")
    url = os.getenv("TELEOP_CONTACT_URL")
    start = time.monotonic()
    try:
        if any(k in skills.args for k in ("approach", "tilt", "yaw", "depth")):
            raise Failed("use default approach without yaw, tilt or depth for automatic planning")
        if not url or not skills.sam3_url:
            raise Failed("set TELEOP_CONTACT_URL and VISION_LLM_SAM3_URL")
        if frame is None or not np.allclose(frame[-1], click, atol=1e-5):
            raise Failed("select the target again")
        skills.progress = "Planning grasp"
        future = WORKER.submit(infer, frame, skills.sam3_url, url)
        try:
            while not future.done():
                if time.monotonic() - start > 10:
                    raise Failed("planning timed out")
                yield from skills.step()
            try:
                prediction = future.result()
            except Exception as exc:
                raise Failed(f"perception unavailable ({str(exc)[:120]})") from exc
        finally:
            future.cancel()
        skills.progress = "Checking grasp paths"
        return (yield from choose(skills, i, click, prediction))
    except Failed as exc:
        if call["planner"] == "contact":
            raise
        notes.append(f"Original fallback: {exc}")
        return None
    finally:
        skills.progress = None
        notes.append(f"planning {time.monotonic()-start:.3f}s wall")
