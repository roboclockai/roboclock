"""Run disjoint episode plans in fresh simulator processes and merge in plan order."""

import json
import multiprocessing
import os
from multiprocessing.connection import wait
from pathlib import Path
from tempfile import TemporaryDirectory

from roboclock.evaluation.metrics import aggregate

_REMOTE_CLIENTS = ("awomo", "g05", "internw0", "openwam", "vpp2", "wallx", "xpolicylab", "xvla")


def _worker(run, args, plan, index, directory, url):
    # Spawn gives each simulator its own main thread, policy cache and event loop.
    args.output = directory
    os.environ["ROBOCLOCK_WORKER_INDEX"] = str(index)
    if url:
        os.environ["XPOLICYLAB_URL"] = url
    for name in ("XPOLICYLAB_LOG", "VISION_LLM_LOG"):
        if os.environ.get(name):
            path = Path(os.environ[name])
            os.environ[name] = str(path.with_name(f"{path.stem}.worker{index}{path.suffix}"))
    for name in ["ROBOCLOCK_ISAAC_PORTABLE_ROOT", *(f"{c.upper()}_FRAME_DIR" for c in _REMOTE_CLIENTS)]:
        if root := os.environ.get(name):
            os.environ[name] = str(Path(root) / f"worker{index}")
    raise SystemExit(run(args, plan))


def _run_workers(processes):
    # Kit fast shutdown can exit the process directly. Use the OS exit status
    # and the files on disk, without requiring a final message from Python.
    pending = {}
    try:
        for process in processes:
            process.start()
            pending[process.sentinel] = process
        while pending:
            for handle in wait(pending):
                process = pending.pop(handle)
                process.join()
                if process.exitcode:
                    raise RuntimeError(f"{process.name} exited with status {process.exitcode}")
    finally:
        for process in pending.values():
            if process.is_alive():
                process.terminate()
        for process in pending.values():
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()


def _merge(directories, plan, output, stream):
    count = len(directories)
    rows = [None] * len(plan)
    restarts = []
    for index, directory in enumerate(directories):
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        lines = (directory / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
        expected = plan[index::count]
        if manifest["plan"] != expected or len(lines) != len(expected):
            raise RuntimeError(f"Worker {index} produced an incomplete or unexpected plan")
        rows[index::count] = [dict(json.loads(line), worker_index=index) for line in lines]
        redo = directory / "restarted_attempts.jsonl"
        if redo.exists():
            restarts.append(redo.read_text(encoding="utf-8"))
        if index == 0:
            combined = dict(manifest, plan=plan, workers=count)
    summary = aggregate(rows)
    if restarts:
        with (output / "restarted_attempts.jsonl").open("x", encoding="utf-8") as target:
            target.writelines(restarts)
    for row in rows:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
    stream.flush()
    for name, data in (("manifest.json", combined), ("summary.json", summary)):
        with (output / name).open("x", encoding="utf-8") as target:
            json.dump(data, target, indent=2, allow_nan=False)
    return summary


def evaluate_parallel(args, plan, run):
    """One process per worker. Each reuses its simulator across its assigned episodes."""
    if args.policy.startswith("roboclock.policies.teleop"):
        raise ValueError("The interactive teleop server needs --workers 1")
    urls = [url.strip() for url in os.environ.get("XPOLICYLAB_URLS", "").split(",") if url.strip()]
    if urls or args.policy.partition(":")[0] in {
        f"roboclock.envs.lab.policies.{client}" for client in _REMOTE_CLIENTS
    }:
        if len(set(urls[:args.workers])) != args.workers:
            raise ValueError("Set XPOLICYLAB_URLS to a distinct server URL per worker")
    else:
        urls = [None] * args.workers

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    for name in ("summary.json", "manifest.json", "restarted_attempts.jsonl", "workers"):
        if (output / name).exists():
            raise FileExistsError(f"Output already exists: {output / name}")
    ctx = multiprocessing.get_context("spawn")
    with (output / "episodes.jsonl").open("x", encoding="utf-8") as stream:
        with TemporaryDirectory(dir=output) as staging:
            directories = [Path(staging) / str(i) for i in range(args.workers)]
            processes = [
                ctx.Process(
                    name=f"roboclock-worker-{i}", target=_worker,
                    args=(run, args, plan[i::args.workers], i, directory, urls[i]),
                )
                for i, directory in enumerate(directories)
            ]
            try:
                _run_workers(processes)
                return _merge(directories, plan, output, stream)
            except BaseException:
                # Preserve completed episodes for diagnosis and recovery.
                Path(staging).rename(output / "workers")
                raise
