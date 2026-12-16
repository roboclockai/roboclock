"""Check the Easy schedule and export offline diagnostics without Isaac.

Run with PYTHONPATH=src python scripts/teleop/audit_timing.py --output /tmp/timing.csv
"""

import argparse
import csv
import math
from pathlib import Path

from roboclock import practice, practice_timing
from roboclock.envs.registry import environment_names, get_environment, import_symbol
from roboclock.evaluation import throughput


def check_window(domain, key, task):
    """Check feasibility of the timetable alone. Physical motion needs a simulation."""
    spec = task.spec
    horizon = spec.max_time
    assert practice.rate() == 1 and math.isfinite(horizon) and horizon > 0
    if (domain, key) in throughput.ORACLE_TIMES:
        ref = throughput.oracle_time(domain, key, getattr(spec, "num_samples", None))
        origin = getattr(spec, "timing", {}).get("time_origin", 0.0)
        due = origin + throughput.budgets(ref, easy_task=(domain, key))["easy"]
        assert due <= horizon
        assert throughput.judge([due], 1, True, ref, "easy", start=origin, task=(domain, key))["joint_success"]
        assert not throughput.judge([due + 0.1], 1, True, ref, "easy", start=origin, task=(domain, key))[
            "joint_success"
        ]
        assert not throughput.stalled(due - 0.1, None, ref, difficulty="easy", start=origin, task=(domain, key))
    elif domain == "lab":
        if key.startswith("B"):
            assert (
                spec.event_time + (spec.transfer_deadline if key == "B1" else spec.max_latency)
                < horizon
            )
        elif key == "A3":
            assert task.intervals[-1][1] < horizon
            assert all(0 < task.gap_limit < (end - start) * .02 for start, end in task.intervals)
        elif key in ("A5", "A6"):
            assert task.loading_limit + spec.valid_end + task.transfer_limit <= horizon
        else:
            assert 0 < spec.valid_start < spec.valid_end < horizon
    elif domain == "hospital":
        if spec.windows:
            assert all(0 < start < end < horizon for start, end in spec.windows)
            assert all(a[1] < b[0] for a, b in zip(spec.windows, spec.windows[1:]))
            if key == "A2":
                assert task.scoring_start == task.window_open - 0.5
                assert task.scoring_end == task.window_close + 0.5
                assert task.scoring_end + task.hold_after <= horizon
            if key == "A3":
                assert spec.num_items == len(task.scoring_windows) == len(task.windows) == 2
                for i, (start, end) in enumerate(task.windows):
                    assert math.isclose(end - start, 4)
                    assert task.scoring_windows[i] == (start - 0.5, end + 0.5)
                    for edge in task.scoring_windows[i]:
                        assert task.current_window(edge) is None
                        assert task.current_window(edge, scoring=True) == i
                assert task.scoring_windows[-1][1] + task.hold_after <= horizon + 1e-9
        else:
            assert spec.event_time + spec.response_limit < horizon
            if key == "B5":
                assert task.allow_touch and task.hold_required < spec.response_limit
    elif domain == "household":
        if key == "A1":
            flow = spec.max_flow_g_s * spec.flow_coefficient
            assert 0 < spec.band[0] < spec.band[1] < spec.jar_sugar_g
            assert spec.band[1] / flow + 2 * spec.release_dwell < horizon
        if key == "A2":
            assert min(b - a for a, b in zip(task.due, task.due[1:])) > spec.coast_s
            assert (task.due[0] + spec.coast_s) / spec.time_scale + spec.settle_s < horizon
        if key == "A3":
            start, end = practice_timing.golden_band(spec)
            assert (
                0
                < start - task.contact_time
                < end - task.contact_time
                < horizon - spec.release_dwell
            )
        if key == "A4":
            assert spec.target_g / spec.max_flow_ml_s < spec.budget_s <= horizon - spec.settle_s
        if key == "B1":
            headroom = spec.headroom_l - spec.normal_flow_l_s * spec.time_scale * spec.surge_time
            assert headroom > 0 and spec.surge_time + spec.closure_dwell < horizon
        if key == "B2":
            assert spec.release_time + spec.stop_hold_s + spec.hold_s < horizon
        if key == "B3":
            fade = spec.off_tau * math.log(spec.spread / spec.out_threshold)
            assert spec.ignition_time + fade + spec.observe_out_s < horizon
        if key == "C1":
            assert spec.pickup_times[-1] < horizon
    elif domain == "industry":
        r = spec.resolved
        if key == "A1":
            assert 0 < r["process_min_s"] < r["process_max_s"] < horizon
        if key == "A2":
            lo, hi = r["loading_sector_deg"]
            # The highlighted carrier's local offset points along -Y.
            start = (r["rotor_initial_deg"] - 90 - hi) % 360 / abs(r["rotation_deg_s"])
            assert math.isclose((hi - lo) / abs(r["rotation_deg_s"]), r["window_s"])
            assert start + r["window_s"] < horizon
        if key == "A3":
            lo, hi = r["window_relative_s"]
            assert 0 < lo < hi < horizon - r["dispense_onset_s"]
        if key in ("B1", "B2", "B3"):
            onset = r[{"B1": "leak_onset_s", "B2": "warning_onset_s", "B3": "gate_release_s"}[key]]
            assert onset + r["response_deadline_s"] < horizon
    elif domain == "sports":
        timing = spec.timing
        if key == "A1":
            assert len(timing["moves"]) % 2 == 0
            assert 0 < len(timing["moves"][1::2]) * timing["clock_deadline"] < horizon
        if key == "A2":
            assert timing["shot_start"] + timing["shot_clock"] + timing["flight_grace"] <= horizon
        if key == "B1":
            from roboclock.envs.sports.arcade.tasks import MalletMoles

            moles = MalletMoles("easy", spec.seed, task.native_config)
            assert (
                moles.events[-1]["time"] + moles.settings["rise_timeout"] + timing["deadline"]
                <= horizon
            )
        if key == "B2":
            from roboclock.envs.sports.arena.boxing import schedule

            for command in schedule(task.native_config["workflow"], spec.seed):
                for cue in command["cues"]:
                    assert cue + timing["cue_response"] + timing["guard_deadline"] <= horizon
        if key == "B3":
            cfg = task.native_config["workflow"]
            from roboclock.envs.sports.bench_press.process import HumanEffort
            from types import SimpleNamespace

            effort = HumanEffort(SimpleNamespace(config=task.native_config))
            # The nominal trajectory must leave room for both hands to close.
            # Actual contact and descent detection still require a physics run.
            after_stall = effort.fatigue_at + cfg["fatigue_stall"]
            check_at = after_stall + cfg["fatigue_descent_ramp"] + timing["catch_deadline"]
            assert 0 < cfg["descent_threshold"] < cfg["fatigue_descent_speed"]
            assert effort.target(check_at)[2] > cfg["human_danger_height"]
            assert check_at + cfg["rack_dwell"] < timing["timeout"]
            assert (
                cfg["catch_dwell"]
                < timing["catch_deadline"]
                < timing["timeout"] - cfg["rack_dwell"]
            )
            assert timing["timeout"] <= horizon
        if key == "B4":
            cfg = task.native_config["freeze"]
            assert len(cfg["red_windows"]) >= cfg.get("required_stops", 3)
            for start, end in cfg["red_windows"]:
                assert (
                    start + timing["response_limit"] + cfg["stable_dwell"] < end < timing["horizon"]
                )
        if key == "B5":
            cfg = task.native_config["tasks"]["32"]
            assert cfg["interval"] > timing["note_window"] * 2
            assert (
                timing["first_note"] + (cfg["rounds"] - 1) * cfg["interval"] + timing["note_window"] + 0.7
                <= horizon
            )
        if key == "C3":
            assert timing["deadlines"][-1] < horizon


def rows(seeds):
    for domain in environment_names():
        env = get_environment(domain)
        build = import_symbol(env.task_factory)
        keys = sorted(import_symbol(env.task_registry))
        for key in keys:
            for seed in range(seeds):
                with practice.session(domain, key):
                    task = build(key, "easy", seed)
                    try:
                        check_window(domain, key, task)
                        text = practice.instruction(task, task.gen_instruction())
                        clock = practice.timer(task, 0.0)
                        assert text and clock
                    except Exception as exc:
                        raise ValueError(f"{domain}/{key} seed {seed}") from exc
                    row = (
                        domain,
                        key,
                        seed,
                        practice.rate(),
                        round(task.spec.max_time, 4),
                        clock,
                        text,
                    )
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Specify at least one seed")
    data = list(rows(args.seeds))
    with args.output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "Domain",
                "ID",
                "Seed",
                "Speed",
                "Initial episode cap (s)",
                "Initial diagnostic (offline)",
                "Scoring notes (offline)",
            )
        )
        writer.writerows(data)
    print(f"Checked {len(data)} schedules for {len(data)//args.seeds} tasks")


if __name__ == "__main__":
    main()
