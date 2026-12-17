"""Practice overrides stay in the interactive episode, including across task switches."""

import pytest

from roboclock import practice
from roboclock.envs.registry import environment_names, get_environment, import_symbol
from roboclock.evaluation import throughput
from roboclock.policies.teleop.picker import catalog


def build(domain, task, seed=0):
    return import_symbol(get_environment(domain).task_factory)(task, "easy", seed)


@pytest.mark.parametrize("close_after,success", [(18, True), (21, False)])
def test_household_b1_manual_correction_window(close_after, success):
    with practice.session("household", "B1"):
        task = build("household", "B1")
        close_at = task.spec.surge_time + close_after
        while not task.terminated:
            task.update(dict(lever_opening=float(task.time < close_at),
                             hand_on_lever=close_at - 0.5 <= task.time < close_at))
            task.advance(0.02)
        assert task.joint_success is success
        if not success:
            assert "overflow_limit" in task.violations
            assert task.time - task.events["event"] == pytest.approx(20.15, abs=0.03)


def test_picker_and_evaluator_share_one_easy():
    from roboclock.policies.teleop.picker import selection

    choices = catalog()
    assert set(choices) == set(environment_names())
    for domain, group in choices.items():
        assert group["difficulties"] == ["easy", "medium", "hard"]
        for task in group["tasks"]:
            legacy = dict(domain=domain, task=task, difficulty="teleop_easy", seed=0)
            assert selection(choices, legacy) == {**legacy, "difficulty": "easy"}
            official = build(domain, task)
            with practice.session(domain, task):
                interactive = build(domain, task)
                assert repr(interactive.spec) == repr(official.spec)
                assert interactive.gen_instruction() == official.gen_instruction()
            assert practice.rate() == 1


@pytest.mark.parametrize(
    "domain,task,seconds",
    [
        ("lab", "C2", 18),
        ("lab", "C3", 20),
        ("hospital", "C1", 120),
        ("hospital", "C2", 96),
        ("hospital", "C3", 192),
        ("hospital", "C4", 192),
        ("household", "C2", 210),
    ],
)
def test_batch_profile_changes_judging_and_horizon(domain, task, seconds):
    with practice.session(domain, task):
        spec = build(domain, task).spec
        q = getattr(spec, "num_samples", 1)
        original = throughput.oracle_time(domain, task, q)
        limit = seconds * q
        assert spec.max_time == 1.25 * limit
        assert not throughput.stalled(limit - 0.1, None, original, difficulty="easy", task=(domain, task))
        assert throughput.judge([limit], 1, True, original, "easy", task=(domain, task))["joint_success"]
        assert not throughput.judge([limit + 1], 1, True, original, "easy", task=(domain, task))["joint_success"]
    assert not throughput.judge([limit], 1, True, original, "medium", task=(domain, task))["joint_success"]


def test_practice_lab_windows():
    for task, seconds in dict(B1=9, B2=10, B3=10, B4=10, B5=18, B6=4, B7=4).items():
        with practice.session("lab", task):
            assert build("lab", task).spec.max_latency == seconds
    for task in ("A5", "A6"):
        with practice.session("lab", task):
            model = build("lab", task)
            assert model.loading_limit == 25 and model.transfer_limit == 12
            assert "12 s" in model.gen_instruction()


def test_nonlab_practice():
    with practice.session("industry", "A2"):
        s = build("industry", "A2").spec.resolved
        assert s["window_s"] == 24 and s["rotation_deg_s"] == -2.5
    with practice.session("industry", "B3"):
        s = build("industry", "B3").spec.resolved
        assert s["response_deadline_s"] == 7 and s["rolling_drag"] > 0
    with practice.session("sports", "B3"):
        assert build("sports", "B3").spec.timing["catch_deadline"] == 12
    with practice.session("sports", "C3"):
        assert build("sports", "C3").spec.timing["deadlines"] == [25, 41, 57, 73, 89, 105]
    with practice.session("household", "A4"):
        assert build("household", "A4").spec.max_flow_ml_s == 8
    with practice.session("hospital", "A4"):
        assert build("hospital", "A4").spec.response_limit == 45


def test_practice_feedback_and_early_loss():
    with practice.session("lab", "B5"):
        task = build("lab", "B5")
        task.event_time = 4.3
        assert practice.timer(task, 4.3) == "Respond · 18.00s"
        assert "18 s" in practice.instruction(task, task.gen_instruction())
    with practice.session("lab", "B4"):
        task = build("lab", "B4")
        assert practice.timer(task, 0) == "Await signal"
        task.event_time = 7
        assert "8.00s" in practice.timer(task, 9)
        task.physical_failures.append("sample_spilled")
        assert task.terminated and not task.joint_success
    standard = build("lab", "B4")
    standard.physical_failures.append("sample_spilled")
    assert standard.terminated
    with practice.session("hospital", "C4"):
        assert practice.timer(build("hospital", "C4"), 10) == "Batch · 182.0s"
    with practice.session("household", "A4"):
        assert "115.0s" in practice.timer(build("household", "A4"), 0)


@pytest.mark.parametrize(
    "volume,accepted", [(93.60, False), (99.99, False), (100, True), (119.99, True), (120, False)]
)
def test_lab_phase_separation_keeps_easy_limits_at_real_time(volume, accepted):
    from types import SimpleNamespace

    standard = build("lab", "A2")
    with practice.session("lab", "A2"):
        task = build("lab", "A2")
        assert practice.rate() == 1
        assert task.minimum_volume == standard.minimum_volume == 100
        assert task.maximum_volume == standard.maximum_volume == 120
        assert task.completion_dwell == standard.completion_dwell == 0.4
        for model in (standard, task):
            model.volume = volume
            model.lower_remaining = 120 - volume
            closed = SimpleNamespace(controls={"opening": 0.0, "robot_contact": True})
            model.observe(closed, 0.004)
            assert not model.joint_success
            for _ in range(99):
                model.advance(0.004)
                model.observe(closed, 0.004)
            assert model.joint_success is accepted


def test_lab_phase_clocks_follow_flow_and_measured_actions():
    with practice.session("lab", "A2"):
        task = build("lab", "A2")
        task.volume = 93.6
        assert practice.timer(task, 45) == "Fill · 93.60/100 mL"
        task.volume = task.minimum_volume
        assert practice.timer(task, 45).startswith("Close")
        text = practice.instruction(task, task.gen_instruction())
        assert "at or above 100 mL and below 120 mL" in text
        assert "target band lasts 4 s" in text
    with practice.session("lab", "A3"):
        task = build("lab", "A3")
        assert practice.timer(task, 11) == "Align F1 · 1.0s"
        assert practice.timer(task, 12) == "Hold F1 · 9.0s"
        assert practice.timer(task, 21) == "Align F2 · 20.0s"
    for key, start, end, verb in (("A5", 17, 23, "Lift"), ("A6", 31, 39, "Exit")):
        from dataclasses import replace

        with practice.session("lab", key):
            task = build("lab", key)
            assert practice.timer(task, 1) == "Immerse · 24.0s"
            task.source_entry_time = 5
            task.spec = replace(task.spec, valid_start=start, valid_end=end)
            assert practice.timer(task, start - 1) == "Wait · 1.0s"
            assert practice.timer(task, start).startswith(verb)
            task.lift_time = task.action_time = start + 1
            task.exit_time = start + 1 if key == "A6" else None
            assert practice.timer(task, start + 2) == "Settle · 11.0s"
    with practice.session("lab", "B1"):
        task = build("lab", "B1")
        task.event_time, task.action_time = 3, 10
        assert practice.timer(task, 10) == "Place · 18.0s"


def test_ward_clocks_use_opening_or_break_not_seed_schedule():
    with practice.session("hospital", "A1"):
        task = build("hospital", "A1")
        assert practice.timer(task, 6).startswith("Open")
        task.open_time = 3
        assert practice.timer(task, 6) == "Await band"
        assert practice.timer(task, task.window_open) == "Close · 9.00s"
    with practice.session("hospital", "B3"):
        task = build("hospital", "B3")
        tip = task.spec.event_time
        assert practice.timer(task, tip + 0.1) == "Await signal"
        task.event_time = tip + 0.3
        assert practice.timer(task, tip + 0.3) == f"Contain · {task.containment_limit:.2f}s"
        task.contain_time = tip + 10.3
        assert practice.timer(task, tip + 10.3) == f"Finish · {task.spec.response_limit - 10:.2f}s"


def test_cooking_clock_pauses_off_pan():
    with practice.session("household", "A3"):
        task = build("household", "A3")
        initial = practice.timer(task, 0)
        assert initial.startswith("Heat") and practice.timer(task, 20) == initial
        task.contact_time += 45
        assert task.spec.band[0] < task.doneness < task.spec.band[1]
        assert practice.timer(task, 55).startswith("Golden")
        task.first_side = task.doneness
        assert practice.timer(task, 56).startswith("Withdraw")


def test_sports_and_industry_timers_follow_native_clocks():
    from types import SimpleNamespace

    with practice.session("sports", "A1"):
        task = build("sports", "A1")
        assert "d2 to d4" in practice.instruction(task, task.gen_instruction())
        task.adapter = SimpleNamespace(
            t=SimpleNamespace(actor="white", turn_index=1, turn_complete=False, clock_start=9)
        )
        assert practice.timer(task, 10) == "WHITE d2d4 · 39.00s"
    with practice.session("sports", "A2"):
        task = build("sports", "A2")
        start = task.spec.timing["shot_start"]
        assert practice.timer(task, start - 0.01) == "Await READY"
        assert practice.timer(task, start) == "Release · 20.00s"
        task.adapter = SimpleNamespace(t=SimpleNamespace(release=start + 15))
        assert practice.timer(task, start + 20) == "Flight · 4.0s"
    with practice.session("sports", "C2"):
        task = build("sports", "C2")
        assert practice.timer(task, 1) == "Prepare · 1.0s"
        assert practice.timer(task, 2) == "Batch · 125.64s"
    with practice.session("sports", "B5"):
        task = build("sports", "B5")
        assert practice.timer(task, 20) == "Beat 1 ends · 4.5s"
        assert practice.timer(task, 25) == "Beat 2 opens · 0.5s"
    with practice.session("industry", "B3"):
        task = build("industry", "B3")
        assert practice.timer(task, 0) == "Await signal"
        task.outcome = {"scene_events": {"zone_entry_s": 9.1}}
        task.bearing_inside = False
        assert practice.timer(task, 9.6) == "Outside / partial · 6.50s"
        task.bearing_inside = True
        assert practice.timer(task, 9.6) == "Stop · 6.50s"
        task.outcome["measured_events"] = {"arrest_confirmed_s": 12}
        assert practice.timer(task, 13) == "Recover · 67.0s"
    with practice.session("industry", "A2"):
        task = build("industry", "A2")
        task.carrier_angle_deg = -56
        assert practice.timer(task, 4) == "Carrier · -56.0°"
        task.carrier_angle_deg = -65
        assert practice.timer(task, 5) == "Release · -65.0°"
    for key in ("C1", "C2", "C3", "C4"):
        with practice.session("industry", key):
            task = build("industry", key)
            assert "without a newly credited step" not in task.gen_instruction()
        assert "without a newly credited step" not in build("industry", key).gen_instruction()


def test_practice_text_and_clock_do_not_leak_to_benchmark():
    for domain, group in catalog().items():
        for key in group["tasks"]:
            with practice.session(domain, key):
                task = build(domain, key)
                original = task.gen_instruction()
                text = practice.instruction(task, original)
                assert text and practice.timer(task, 0)
                if (domain, key) in throughput.ORACLE_TIMES:
                    ref = throughput.oracle_time(
                        domain, key, getattr(task.spec, "num_samples", None)
                    )
                    assert f"{throughput.budgets(ref, easy_task=(domain, key))['easy']:g} s" in text
            assert practice.timer(task, 0) == ""
            assert practice.instruction(task, original) == original
