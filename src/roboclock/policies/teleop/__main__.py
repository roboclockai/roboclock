"""Run a persistent, selectable teleop session with one Isaac runtime."""

import argparse
import time
import traceback
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from roboclock import practice
from roboclock.envs.registry import create_env
from roboclock.evaluation.evaluator import episode_plan, evaluate
from roboclock.simulators.isaac.runtime import IsaacRuntime

from .picker import SwitchTask, catalog, selection
from .server import get_server


def serve(runtime, server, current, root):
    while True:
        domain, task = current["domain"], current["task"]
        difficulty, seed = current["difficulty"], current["seed"]
        server.begin_loading(current)
        try:
            with practice.session(domain, task, difficulty == "easy"):
                run_episode(runtime, root, domain, task, difficulty, seed)
        except SwitchTask:
            pass
        except Exception as exc:
            traceback.print_exc()
            server.publish_status(state="load_error", instruction=f"Could not load {domain} {task}. {str(exc)[:240]}")
            while not server.pending_task:
                time.sleep(0.1)
        current = server.pending_task or current


def run_episode(runtime, root, domain, task, difficulty, seed):
    plan = episode_plan([task], [difficulty], [seed], environment=domain)
    policy = "roboclock.policies.teleop.policy:make_realtime"
    with closing(create_env(domain, task, difficulty, runtime=runtime, depth=True, teleop_realtime=True)) as env:
        evaluate(env, plan, policy, root / domain / uuid4().hex, inference_latency="zero")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", default="lab")
    parser.add_argument("--task", default="A1")
    parser.add_argument("--difficulty", default="easy")
    parser.add_argument("--seed", type=int, default=0)
    options = catalog()
    current = selection(options, vars(parser.parse_args()))
    server = get_server()
    server.catalog = options
    server.begin_loading(current)
    with IsaacRuntime(headless=True, realtime=True) as runtime:
        serve(runtime, server, current, Path("results/teleop"))


if __name__ == "__main__":
    main()
