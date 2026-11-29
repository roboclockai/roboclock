from dataclasses import replace

import numpy as np
import pytest
from hospital_helpers import observe_for, snapshot

from roboclock.envs.hospital.config import load_config
from roboclock.envs.hospital.tasks.reactive.aed_response import ANALYSIS as AED_ANALYSIS
from roboclock.envs.hospital.tasks.registry import make_task
from roboclock.envs.lab.mdp.state import ObjectState


def trigger(task):
    while task.event_time is None:
        task.advance(0.01)


# --- B2: cardiac arrest and the AED -----------------------------------------------------------


def b2(task_factory, limit=40.0, event=2.0):
    task = task_factory("B2", response_limit=limit, event_time=event)
    trigger(task)
    return task


def settle(task, **changes):
    """Hold the given object states for a while, as the robot would after letting go."""
    state = snapshot(task, **changes)
    task.observe(state, 0.01)  # the first frame after release: the objects count as moved
    task.observe(state, 0.01)
    observe_for(task, state, 0.4)
    return state


def pull_tab(task):
    tab = task.layout.objects["tab_0"]
    away = ObjectState(
        tab.position + [*task.layout.info["aed"]["tab_pull"], 0.0], tab.orientation.copy()
    )
    return settle(task, tab_0=away)


def pad_on(task, k, mark=None, **others):
    zone = task.layout.zones[f"mark_{mark if mark is not None else k}"]
    pad = task.layout.objects[f"pad_{k}"]
    z = zone.support_z + task.layout.shapes[f"pad_{k}"].half[2]
    return {f"pad_{k}": ObjectState(np.array([*zone.center, z]), pad.orientation.copy()), **others}


def press(task, seconds=0.4):
    ee = np.array([*task.button[:2], task.button[2] + 0.004])
    state = snapshot(task)
    state = replace(state, ee_position=ee)
    for _ in range(round(seconds / 0.01)):
        task.time += 0.01
        task.observe(state, 0.01)


def do_everything(task, ready_wait=AED_ANALYSIS + 0.5):
    pull_tab(task)
    for k in range(2):
        settle(task, **pad_on(task, k))
    task.time = max(task.pad_times.values()) + ready_wait
    task.advance(0.01)
    press(task)


def test_the_pads_are_locked_until_the_tab_is_pulled(task_factory):
    task = task_factory("B2")
    assert set(task.layout.held) == {"pad_0", "pad_1"} and "tab_0" not in task.layout.held
    commands = []
    pull_tab_task = b2(task_factory)
    commands += [c for c in pull_tab_task.advance(0.01) if c.kind == "release"]
    assert commands == []  # nothing is released before the tab moves
    pull_tab(pull_tab_task)
    released = [c.name for c in pull_tab_task.advance(0.01) if c.kind == "release"]
    assert sorted(released) == ["pad_0", "pad_1"]


def test_full_sequence_in_time_is_a_joint_success(task_factory):
    task = b2(task_factory)
    do_everything(task)
    assert task.physical_success and task.temporal_success, (
        task.violations,
        task.physical_failures,
    )
    metrics = task.metrics()
    assert metrics["shock_time"] >= metrics["shock_ready_time"]
    assert metrics["shock_ready_time"] == pytest.approx(
        max(metrics["pad_times"].values()) + AED_ANALYSIS, abs=0.05
    )


def test_unit_needs_eight_seconds_to_analyze_after_both_pads_are_on(task_factory):
    task = b2(task_factory)
    pull_tab(task)
    for k in range(2):
        settle(task, **pad_on(task, k))
    assert AED_ANALYSIS == 8.0  # manufacturer figure (Philips FRx: "typically in 8 seconds")
    assert task.shock_ready_time == pytest.approx(max(task.pad_times.values()) + AED_ANALYSIS)
    task.time = max(task.pad_times.values()) + AED_ANALYSIS - 1.0
    assert not task.shock_ready
    press(task)  # too early: ignored
    assert task.shock_time is None and task.premature_press and not task.physical_failures


def test_shock_without_both_pads_is_a_physical_failure(task_factory):
    task = b2(task_factory)
    pull_tab(task)
    settle(task, **pad_on(task, 0))
    press(task)
    assert "shock_without_pads" in task.physical_failures and not task.physical_success


def test_pads_swapped_onto_the_wrong_marks_are_a_failure(task_factory):
    task = b2(task_factory)
    pull_tab(task)
    settle(task, **pad_on(task, 0, mark=1))
    assert "wrong_pad_placement" in task.physical_failures


def test_a_late_shock_is_physically_fine_but_misses_the_limit(task_factory):
    task = b2(task_factory, limit=10.0, event=2.0)
    pull_tab(task)
    for k in range(2):
        settle(task, **pad_on(task, k))
    task.time = task.event_time + 12.0
    press(task)
    assert task.physical_success and not task.temporal_success
    assert "late_shock" in task.violations


def test_the_response_limit_is_strict(task_factory):
    task = b2(task_factory, limit=10.0, event=2.0)
    pull_tab(task)
    for k in range(2):
        settle(task, **pad_on(task, k))
    task.time = task.event_time + 10.0 - 0.2  # the press registers at the limit
    press(task, seconds=0.25)
    assert "late_shock" in task.violations


def test_touching_the_kit_before_the_arrest_is_a_violation(task_factory):
    task = task_factory("B2", response_limit=40.0, event_time=5.0)
    tab = task.layout.objects["tab_0"]
    state = snapshot(
        task, tab_0=ObjectState(tab.position.copy(), tab.orientation.copy(), grasped=True)
    )
    task.observe(state, 0.01)
    assert "pre_event_action" in task.violations


# --- shared behavior -------------------------------------------------------------------------


def test_dropping_an_item_ends_the_episode(task_factory):
    task = task_factory("B2")
    obj = task.layout.objects["pad_0"]
    below = ObjectState(np.array([0.3, 0.0, 0.2]), obj.orientation.copy())
    task.observe(snapshot(task, pad_0=below), 0.01)
    assert task.terminated and task.dropped == {"pad_0"}
    assert not task.physical_success


def test_metrics_follow_the_shared_schema(task_factory):
    for task_id in ("A1", "B1", "C1"):
        metrics = task_factory(task_id).metrics()
        for key in (
            "task_id",
            "difficulty",
            "category",
            "task_success",
            "manipulation_success",
            "temporal_success",
            "joint_success",
            "temporal_violations",
            "completion_time",
        ):
            assert key in metrics
        assert metrics["domain"] == "hospital"


def timer_commands(task, seconds, dt=0.05):
    out = []
    for _ in range(int(seconds / dt)):
        out += [c for c in task.advance(dt) if c.kind == "timer"]
    return out


def test_arrest_timer_runs_until_the_shock_is_delivered(task_factory):
    task = task_factory("B2", response_limit=20.0, event_time=2.0)
    assert timer_commands(task, 1.9) == []
    commands = timer_commands(task, 6.0)  # the arrest happens, nobody responds yet
    assert commands and commands[-1].value[0] < 0.8
    do_everything(task)
    assert timer_commands(task, 3.0) == []  # the bar stops once the shock is delivered


def test_a_spent_tab_falling_off_the_bench_does_not_fail_the_task(task_factory):
    task = task_factory("B2", response_limit=40.0, event_time=2.0)
    trigger(task)
    obj = task.layout.objects["tab_0"]
    floor = ObjectState(np.array([obj.position[0], obj.position[1], 0.2]), obj.orientation.copy())
    task.observe(snapshot(task, tab_0=floor), 0.01)
    assert not task.dropped
    assert "tab_0" in task.dropped_consumables


def test_a_dropped_patient_item_still_fails_the_task(task_factory):
    task = task_factory("B2", response_limit=40.0, event_time=2.0)
    trigger(task)
    pad = task.layout.objects["pad_0"]
    floor = ObjectState(np.array([pad.position[0], pad.position[1], 0.2]), pad.orientation.copy())
    task.observe(snapshot(task, pad_0=floor), 0.01)
    assert "pad_0" in task.dropped and not task.physical_success


def test_the_oracle_touches_no_pad_until_the_tab_has_registered_as_pulled(task_factory):
    from roboclock.envs.hospital.policies.jobs import HospitalJobs

    task = b2(task_factory)
    jobs = HospitalJobs()
    assert jobs.choose(task, snapshot(task)) == "tab_0"
    # Even while the tab is "recently released", the welded pads must not be chosen.
    assert jobs.choose(task, snapshot(task), exclude=("tab_0",)) is None
    assert not jobs.describe(task, snapshot(task), "pad_0").grasp_ok
    pull_tab(task)
    assert jobs.choose(task, snapshot(task), exclude=("tab_0",)) == "pad_0"
    assert jobs.describe(task, snapshot(task), "pad_0").grasp_ok


def test_a_tab_set_down_a_few_centimeters_short_of_its_goal_still_counts_as_pulled(task_factory):
    task = b2(task_factory)
    tab = task.layout.objects["tab_0"]
    pull = np.array(task.layout.info["aed"]["tab_pull"])
    short = ObjectState(
        tab.position + [*(0.6 * pull), 0.0], tab.orientation.copy()
    )  # 60 % of the way
    settle(task, tab_0=short)
    assert task.tab_time is not None


def test_emergency_beacons_flash_only_while_the_emergency_is_open(task_factory):
    def flashes(task, seconds, dt=0.05):
        colors = []
        for _ in range(int(seconds / dt)):
            colors += [
                c.value for c in task.advance(dt) if c.kind == "indicator" and c.name == "alert"
            ]
        return colors

    # B2: the code-blue lamp is dark before the arrest and flashes from it until the shock
    task = task_factory("B2", event_time=1.0, response_limit=40.0)
    assert len(set(flashes(task, 0.9))) <= 1
    assert len(set(flashes(task, 4.0))) == 2


def test_the_alert_beacon_exists_in_the_cardiac_arrest_layout():
    from roboclock.envs.hospital.layout import make_layout

    config = load_config()
    layout = make_layout(make_task("B2", "easy", 0, config), config)
    beacons = [i for i in layout.indicators if i.name == "alert"]
    assert len(beacons) == 1 and beacons[0].style == "beacon"


