"""Measure unpaced RGB-D throughput or the actual teleop loop with Auto pacing."""

import argparse
import json
import time
import traceback
from contextlib import closing
from pathlib import Path

import numpy as np

from roboclock import practice
from roboclock.envs.rates import CONTROL_HZ
from roboclock.envs.registry import create_env
from roboclock.policies.teleop.picker import catalog
from roboclock.policies.teleop.server import TeleopServer, encode_jpeg
from roboclock.simulators.isaac.runtime import IsaacRuntime


def sample(obs):
    for key in ("rgb", "left_wrist_rgb", "right_wrist_rgb"):
        image = obs[key]
        if image.ndim != 3 or not image.any():
            raise ValueError(f"Invalid image for {key}")
        encode_jpeg(image)
        depth_key = key.replace("rgb", "depth")
        if obs[depth_key].shape != image.shape[:2]:
            raise ValueError(f"Depth does not match {key}")


def measure(env, args):
    start = time.perf_counter()
    obs, _ = env.reset(seed=args.seed)
    action = np.clip(obs["joint_positions"], env.action_space.low, env.action_space.high)
    sample(obs)
    for _ in range(10):
        obs, _, ended, truncated, _ = env.step(action)
        if ended or truncated:
            raise ValueError("Ended during warmup")
    sample(obs)
    reset = time.perf_counter() - start
    origin = float(obs["sim_time"][0])
    frames = []
    steps = []
    for step in range(round(args.seconds * CONTROL_HZ)):
        start = time.perf_counter()
        obs, _, ended, truncated, _ = env.step(action)
        steps.append(time.perf_counter() - start)
        if (step + 1) % (CONTROL_HZ // args.fps) == 0:
            start = time.perf_counter()
            sample(obs)
            frames.append(time.perf_counter() - start)
        if ended or truncated:
            break
    elapsed = float(obs["sim_time"][0]) - origin
    if not frames or elapsed <= 0:
        raise ValueError("Insufficient samples")
    return dict(warmup_s=round(reset, 2), sim_s=round(elapsed, 3), samples=len(frames),
                step_ms=round(1000 * np.mean(steps), 3),
                p95_step_ms=round(1000 * np.percentile(steps, 95), 3),
                camera_ms=round(1000 * np.mean(frames), 2),
                rtf=round(elapsed / (sum(steps) + sum(frames)), 3))


def paced(env, args, domain, task):
    """Use the real controller and frame publisher at 1×, with no connected clients."""
    from roboclock.policies.teleop.policy import TeleopPolicy

    server = TeleopServer(offline=True)
    server.begin_loading(dict(domain=domain, task=task, seed=args.seed, difficulty=args.difficulty))
    policy = TeleopPolicy(realtime=True, server=server)
    policy.speed = 1.0
    policy.auto_fps = True
    obs, _ = env.reset(seed=args.seed)
    policy.set_spaces(env.action_space, env.observation_space)
    policy.reset(obs)
    sample(obs)
    server.commands.append(dict(command="start"))
    steps, captures = [], []
    warmup = CONTROL_HZ
    for i in range(warmup + args.seconds * CONTROL_HZ):
        if i == warmup:
            origin = float(obs["sim_time"][0])
            initial = server.frame_id
            start = time.perf_counter()
        frame = server.frame_id
        action = policy.act(obs)
        tick = time.perf_counter()
        obs, _, ended, truncated, _ = env.step(action)
        if i >= warmup:
            steps.append(time.perf_counter() - tick)
            if server.frame_id != frame:
                captures.append(policy.budget.last_capture)
        if ended or truncated:
            if i < warmup:
                raise ValueError("Ended during warmup")
            break
    wall = time.perf_counter() - start
    sim = float(obs["sim_time"][0]) - origin
    frames = server.frame_id - initial
    if not captures or len(captures) != frames or len(server.frames) != 3:
        raise ValueError("Missing camera samples")
    return dict(sim_s=round(sim, 3), wall_s=round(wall, 3), samples=frames,
                step_ms=round(1000 * np.mean(steps), 3),
                p95_step_ms=round(1000 * np.percentile(steps, 95), 3),
                camera_ms=round(1000 * np.mean(captures), 2),
                max_camera_ms=round(1000 * max(captures), 2),
                stream_fps=round(frames / wall, 2), rtf=round(sim / wall, 3))


def main():
    options = catalog()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domains", nargs="+", choices=options)
    parser.add_argument("--tasks", nargs="+")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--fps", choices=[1, 2, 5, 10], type=int, default=2)
    timing.add_argument("--paced", action="store_true", help="Run the 1× Auto controller offline")
    parser.add_argument("--difficulty", type=practice.canonical_difficulty, choices=["easy", "medium", "hard"], default="easy")
    parser.add_argument("--seconds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--min-rtf", type=float, help="Fail after the sweep if a task errors or misses this ratio"
    )
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    if args.min_rtf is not None and not (0 < args.min_rtf < float("inf")):
        parser.error("--min-rtf must be positive and finite")
    missed = []
    with IsaacRuntime(headless=True, realtime=True) as rt, args.output.open("a") as log:
        for domain in args.domains:
            for task in args.tasks or options[domain]["tasks"]:
                row = dict(domain=domain, task=task, seed=args.seed, difficulty=args.difficulty,
                           fps="auto" if args.paced else args.fps)
                print("BEGIN", domain, task, flush=True)
                try:
                    with practice.session(domain, task, args.difficulty == "easy"), closing(
                        create_env(domain, task, args.difficulty, runtime=rt, depth=True, teleop_realtime=True)
                    ) as env:
                        row.update(paced(env, args, domain, task) if args.paced else measure(env, args))
                except Exception as exc:
                    traceback.print_exc()
                    row["error"] = str(exc)[:180]
                print(json.dumps(row), file=log, flush=True)
                print("RESULT", row, flush=True)
                if args.min_rtf is not None and row.get("rtf", 0) < args.min_rtf:
                    missed.append(f"{domain}/{task}")
        if missed:
            raise RuntimeError(f"Missed minimum RTF {args.min_rtf:g} or failed: {', '.join(missed)}")


if __name__ == "__main__":
    main()
