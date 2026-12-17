"""Exercise the real process boundary without loading a GPU simulator."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_evaluator_time_model import FakeEnv

from roboclock import cli
from roboclock.evaluation import evaluator
from roboclock.evaluation.parallel import evaluate_parallel

SWEEP = Path(__file__).resolve().parents[1] / "scripts/xpolicylab/sweep"


def _run_fake(args, plan):
    # Each process writes an identifiable row for every assigned seed.
    env = FakeEnv(0.06)
    env.realtime_env = getattr(args, "realtime_env", False)
    env.episode_metadata = lambda: dict(
        pid=os.getpid(),
        worker=int(os.environ["ROBOCLOCK_WORKER_INDEX"]),
        server=os.environ["XPOLICYLAB_URL"],
    )
    evaluator.evaluate(env, plan, "hold", args.output, time_model=args.time_model)


def _fail(args, plan):
    if plan[0]["seed"] == 1:
        return 7
    _run_fake(args, plan)


def _incomplete(args, plan):
    _run_fake(args, plan[:1])


def test_cli_workers_run_in_processes_and_preserve_plan_order(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "_run_simulator", _run_fake)
    monkeypatch.setenv("XPOLICYLAB_URLS", "ws://one,ws://two")
    output = tmp_path / "run"
    assert cli.main([
        "eval", "--env", "lab", "--task", "A1", "--difficulty", "easy",
        "--seeds", "5", "--workers", "2", "--time-model", "concurrent",
        "--realtime-env", "--output", str(output),
    ]) == 0
    rows = [json.loads(line) for line in (output / "episodes.jsonl").read_text().splitlines()]
    assert [row["seed"] for row in rows] == list(range(5))
    assert [row["worker"] for row in rows] == [0, 1, 0, 1, 0]
    assert [row["worker_index"] for row in rows] == [0, 1, 0, 1, 0]
    assert len({row["pid"] for row in rows}) == 2
    assert all(row["pid"] != os.getpid() for row in rows)
    assert [row["server"] for row in rows] == ["ws://one", "ws://two"] * 2 + ["ws://one"]
    assert {row["time_model"] for row in rows} == {"streaming_concurrent"}
    assert all(row["realtime_env"] and row["rtf"] > 0 for row in rows)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["realtime_env"]
    assert manifest["workers"] == 2 and [item["seed"] for item in manifest["plan"]] == list(range(5))
    assert json.loads((output / "summary.json").read_text())["overall"]["episodes"] == 5
    assert list(output.rglob("episodes.jsonl")) == [output / "episodes.jsonl"]


@pytest.mark.parametrize("runner, message", [(_fail, "status 7"), (_incomplete, "incomplete")])
def test_worker_failure_leaves_no_success_summary(monkeypatch, tmp_path, runner, message):
    monkeypatch.setenv("XPOLICYLAB_URLS", "ws://one,ws://two")
    args = argparse.Namespace(output=tmp_path, workers=2, policy="hold", time_model="concurrent")
    plan = evaluator.episode_plan(["A1"], ["easy"], range(5))
    with pytest.raises(RuntimeError, match=message):
        evaluate_parallel(args, plan, runner)
    assert not (tmp_path / "summary.json").exists()
    assert (tmp_path / "workers").is_dir()


def test_stateful_servers_are_not_shared(monkeypatch, tmp_path):
    monkeypatch.setenv("XPOLICYLAB_URLS", "ws://one,ws://one")
    args = argparse.Namespace(output=tmp_path, workers=2, policy="roboclock.envs.lab.policies.xvla:make")
    with pytest.raises(ValueError, match="distinct server"):
        evaluate_parallel(args, [{}, {}], _run_fake)
    assert not list(tmp_path.iterdir())


def test_invalid_worker_count_does_not_start_simulation(capsys):
    with pytest.raises(SystemExit):
        cli.main(["eval", "--workers", "0"])
    assert "--workers must be positive" in capsys.readouterr().err


def test_cli_offers_two_schedules_and_preserves_legacy_commands(monkeypatch, capsys):
    with pytest.raises(SystemExit) as result:
        cli.main(["eval", "--help"])
    help_text = capsys.readouterr().out
    assert result.value.code == 0
    assert "--time-model {block,concurrent}" in help_text and "streaming" not in help_text
    with pytest.raises(SystemExit) as result:
        cli.main(["eval", "--time-model", "other"])
    message = capsys.readouterr().err
    assert result.value.code == 2 and "block or concurrent" in message and "streaming" not in message

    monkeypatch.setattr(cli, "_run_simulator", lambda args, plan: args.time_model)
    args = ["eval", "--env", "lab", "--task", "A1", "--difficulty", "easy", "--seeds", "1"]
    assert cli.main(args) == "block"
    for policy in ("oracle", "roboclock.policies.teleop:make", "roboclock.policies.teleop.policy:make_realtime"):
        assert cli.main([*args, "--policy", policy]) == "block"
    for policy in ("roboclock.envs.lab.policies.xvla:make", "roboclock.envs.lab.policies.openwam:make",
                   "roboclock.policies.vision_llm_primitives:make"):
        model_args = [*args, "--policy", policy]
        assert cli.main(model_args) == "concurrent"
        assert cli.main([*model_args, "--realtime-env"]) == "concurrent"
        assert cli.main([*model_args, "--time-model", "block"]) == "block"
    assert cli.main([*args, "--time-model", "streaming"]) == "streaming"


@pytest.mark.parametrize("settings, model, expected", [
    ({}, "qwen38", "concurrent measured 0.02 1 2"),
    ({}, "qwen35_4b", "concurrent measured 0.02 1 1"),
    ({}, "openwam", "concurrent measured 0.02 2 1"),
    ({"LATENCY": "zero"}, "qwen38", "concurrent zero 0 3 1"),
    ({"TIME_MODEL": "block"}, "xvla", "block zero 0 3 1"),
])
def test_sweep_default_timing_and_server_slots(settings, model, expected):
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; model_cfg "$2"; echo "$TIME_MODEL $LATENCY $CONTROL_DELAY '
         '$SLOTS_PER_GPU $SLOT_GPU_STRIDE"', "test", str(SWEEP / "common.sh"), model],
        env={"PATH": os.environ["PATH"], **settings}, check=True, capture_output=True, text=True,
    )
    assert result.stdout.strip() == expected


@pytest.mark.parametrize("model, realtime", [
    ("xvla", False), ("xvla", True), ("openwam", True), ("nv/test", True),
])
def test_sweep_forwards_time_model_and_rejects_mixed_resume(tmp_path, model, realtime):
    sweep = SWEEP
    fake = tmp_path / "fake-simulator"
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o700)
    root = tmp_path / model.replace("/", "_")
    for name in ("logs", "qlog", "out"):
        (root / name).mkdir(parents=True)
    env = dict(os.environ, START_STAGGER="0",
               LOAD_MAX="100000", START_LOCK=str(tmp_path / "lock"), SWEEP_ROOT=str(tmp_path),
               SIM_PYTHON=str(fake), REALTIME_ENV=str(int(realtime)), NVIDIA_API_KEY="dummy",
               VLM_AGENT="primitives")
    for key in ("TIME_MODEL", "LATENCY", "CONTROL_DELAY"):
        env.pop(key, None)
    subprocess.run(
        ["bash", str(sweep / "episode.sh"), model, "0", "6200", "lab", "A1", "0", "1"],
        check=True, env=env, timeout=15,
    )
    argv = (root / "logs/lab_A1_s0.log").read_text().splitlines()
    assert argv[argv.index("--time-model") + 1] == "concurrent"
    assert argv[argv.index("--inference-latency") + 1] == "measured"
    assert float(argv[argv.index("--control-delay") + 1]) == 0.02
    assert ("--realtime-env" in argv) == realtime
    if model == "nv/test":
        assert "--depth" in argv and "roboclock.policies.vision_llm_primitives:make" in argv
    else:
        assert f"roboclock.envs.lab.policies.{model}:make" in argv
    prior = root / "out/lab_A1_s0"
    prior.mkdir()
    old_model = "streaming_concurrent" if realtime else "block_and_replay"
    (prior / "episodes.jsonl").write_text(json.dumps({"time_model": old_model}) + "\n")
    result = subprocess.run(
        [sys.executable, str(sweep / "queue.py"), str(root / "out"), str(root / "queue.txt")],
        capture_output=True, env=dict(env, REPO=str(sweep.parents[2]), ENVS="lab"), text=True,
    )
    expected = "another REALTIME_ENV" if realtime else "another time model"
    assert result.returncode != 0 and expected in result.stderr
    (prior / "episodes.jsonl").write_text(json.dumps({
        "time_model": "streaming_concurrent", "realtime_env": realtime,
        "inference_latency_mode": "zero", "control_delay": 0,
    }) + "\n")
    result = subprocess.run(
        result.args, capture_output=True, env=dict(env, REPO=str(sweep.parents[2]), ENVS="lab"), text=True,
    )
    assert result.returncode != 0 and "another LATENCY" in result.stderr
