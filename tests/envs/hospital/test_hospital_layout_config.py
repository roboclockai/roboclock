from dataclasses import replace

import numpy as np
import pytest
import yaml

from roboclock.config import load_config
from roboclock.envs.hospital.layout import check_config, make_layout
from roboclock.envs.hospital.tasks.registry import TASKS, make_task
from roboclock.evaluation.evaluator import episode_plan


def test_suite_size_is_fourteen_tasks_three_levels_ten_seeds():
    plan = episode_plan(environment="hospital")
    assert len(plan) == 420
    assert {item["task_id"] for item in plan} == set(TASKS) and len(TASKS) == 14
    assert {item["environment"] for item in plan} == {"hospital"}


def test_every_layout_is_valid_across_levels_and_seeds():
    config = load_config(environment="hospital")
    for task_id in TASKS:
        for difficulty in ("easy", "medium", "hard"):
            for seed in range(10):
                task = make_task(task_id, difficulty, seed, config)
                task.bind(make_layout(task, config))
    check_config(config)


@pytest.mark.parametrize("task_id", TASKS)
def test_seed_is_reproducible_and_geometry_is_constant_across_difficulty(task_id):
    config = load_config(environment="hospital")
    a, b = make_task(task_id, "easy", 42, config), make_task(task_id, "easy", 42, config)
    assert a.spec == b.spec
    easy, hard = make_task(task_id, "easy", 11, config), make_task(task_id, "hard", 11, config)
    x, y = make_layout(easy, config), make_layout(hard, config)
    assert x.objects.keys() == y.objects.keys()
    for name in x.objects:
        np.testing.assert_array_equal(x.objects[name].position, y.objects[name].position)
        assert x.objects[name].mass == y.objects[name].mass
    if task_id == "A3":
        assert (easy.spec.num_items, hard.spec.num_items) == (2, 4)
    else:
        assert easy.spec.num_items == hard.spec.num_items
    assert make_task(task_id, "easy", 43, config).spec != a.spec


def test_temporal_pressure_tightens_with_difficulty():
    config = load_config(environment="hospital")

    def spec(task_id, level):
        return make_task(task_id, level, 5, config).spec

    for level_a, level_b in (("easy", "medium"), ("medium", "hard")):
        for task_id in ("A4", "B4", "B5", "B6"):
            assert spec(task_id, level_a).response_limit > spec(task_id, level_b).response_limit
            assert spec(task_id, level_a).event_time == spec(task_id, level_b).event_time
        for task_id in ("B1", "B2", "B3"):
            assert spec(task_id, level_a).response_limit > spec(task_id, level_b).response_limit
        # Ward C1-C4 keep the physical setup across levels.
        for task_id in ("C1", "C2", "C3", "C4"):
            a, b = spec(task_id, level_a), spec(task_id, level_b)
            assert replace(a, difficulty=b.difficulty, max_time=b.max_time) == b


def test_ward_c_horizon_is_five_oracle_times():
    from roboclock.evaluation import throughput

    for task_id in ("C1", "C2", "C3", "C4"):
        spec = make_task(task_id, "hard", 3).spec
        assert spec.cycle_time is None
        assert spec.max_time == pytest.approx(5 * throughput.oracle_time("hospital", task_id))


def test_sheet_quantities_are_present_for_each_task():
    config = load_config(environment="hospital")
    for task_id in ("A4", "B4", "B5", "B6"):
        task = make_task(task_id, seed=1, config=config)
        assert task.spec.num_items == 1
        if task_id in ("B4", "B5", "B6"):  # the circuit comes off / the patient reacts / the wound bleeds at a seeded time
            assert task.spec.event_time > 0
        else:  # the instruction is in the first observation, so it is issued at frame 0
            assert task.spec.event_time == 0
        assert task.spec.response_limit > 0
        assert task.spec.windows == () and task.spec.expiries == ()
        assert task.spec.transit_limit is None and task.spec.expiry_time is None
        assert task.category == ("temporal_window" if task_id == "A4" else "event_reactive")
    for task_id in ("B1", "B2", "B3"):
        spec = make_task(task_id, seed=1, config=config).spec
        assert spec.event_time > 0 and spec.response_limit > 0
    assert make_task("C1", seed=1, config=config).spec.required_accuracy == 0.95  # ward C1
    assert make_task("C2", seed=1, config=config).spec.required_accuracy == 0.95  # ward C2


@pytest.mark.parametrize(
    "key,value,match",
    [
        ("C1", [40, 44], "inclusive range"),
    ],
)
def test_impossible_throughput_configuration_is_rejected(tmp_path, key, value, match):
    config = load_config(environment="hospital")
    config["tasks"][key]["num_items_range"] = value
    path = tmp_path / "impossible.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match=match):
        load_config(path, environment="hospital")


@pytest.mark.parametrize(
    "change,match",
    [
        ({"easy": {"cycle_time": [30.0, 33.0]}}, "no per-level quantities"),
        ({"num_items_range": [10, 12]}, "fixed num_items_range"),
    ],
)
def test_ward_c_budgets_are_not_configurable(tmp_path, change, match):
    config = load_config(environment="hospital")
    config["tasks"]["C3"].update(change)
    path = tmp_path / "ward_c.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match=match):
        load_config(path, environment="hospital")


def test_pharmacy_orders_match_shelf_stock_exactly():
    config = load_config(environment="hospital")
    for seed in range(10):
        task = make_task("C1", "easy", seed, config)
        layout = make_layout(task, config)
        stock, demand = {}, {}
        for kind in layout.item_types.values():
            stock[kind] = stock.get(kind, 0) + 1
        for order in layout.orders.values():
            for kind, count in order.items():
                demand[kind] = demand.get(kind, 0) + count
        # Ward C1 keeps one spare vial per arm's stock riser: stock covers every order, plus two.
        assert all(stock.get(kind, 0) >= count for kind, count in demand.items())
        assert sum(stock.values()) == sum(demand.values()) + 2


def test_aed_pads_are_held_until_release_and_start_on_the_unit():
    config = load_config(environment="hospital")
    task = make_task("B2", "easy", 0, config)
    layout = make_layout(task, config)
    assert layout.held == {"pad_0", "pad_1"}
    aed = next(f for f in layout.fixtures if f.name == "aed")
    for name in ("pad_0", "pad_1", "tab_0"):
        position = layout.objects[name].position
        assert abs(position[0] - aed.position[0]) < aed.size[0] / 2
        assert abs(position[1] - aed.position[1]) < aed.size[1] / 2
        assert position[2] > aed.position[2] + aed.size[2] / 2  # resting on top of it


def test_aed_marks_and_button_are_within_the_robots_reach():
    from roboclock.envs.lab.robot import mount_positions

    config = load_config(environment="hospital")
    base = np.array(mount_positions(config, "B2")[0][:2])
    for seed in range(5):
        layout = make_layout(make_task("B2", "easy", seed, config), config)
        for zone in (layout.zones["mark_0"], layout.zones["mark_1"]):
            # Chest height makes the reach shorter than the flat distance suggests: the second pad stalled at 0.78 m.
            assert 0.2 < float(np.linalg.norm(zone.center[:2] - base)) < 0.72
        assert 0.2 < float(np.linalg.norm(layout.info["aed"]["button"][:2] - base)) < 0.72


# Measured on the oracle: a delivery takes ~4.5 s when idle over the vial, ~7.5 s back to back.
IDLE_DELIVERY, BACK_TO_BACK_DELIVERY = 4.5, 7.5


def test_aed_tab_lands_clear_of_the_unit_and_on_the_bench_for_every_seed():
    """The pulled tab must leave the AED (or it cannot be set down) without leaving the bench (or it falls)."""
    config = load_config(environment="hospital")
    center = np.array(config["scene"]["table_center"][:2])
    half = np.array(config["scene"]["table_size"][:2]) / 2
    for seed in range(40):
        layout = make_layout(make_task("B2", "easy", seed, config), config)
        aed = next(f for f in layout.fixtures if f.name == "aed")
        end = layout.objects["tab_0"].position[:2] + np.array(layout.info["aed"]["tab_pull"])
        assert np.all(np.abs(end - center) < half - 0.012), (seed, end)  # on the bench
        outside = np.any(np.abs(end - aed.position[:2]) > aed.size[:2] / 2 + 0.025)
        assert outside, (seed, end)  # fully off the unit, so it rests on the bench


def test_aed_tab_does_not_overlap_the_pads_the_gripper_straddles():
    """The fingers open 4 cm either side of the tab: they must not land on a pad (the pads then block the grasp)."""
    config = load_config(environment="hospital")
    layout = make_layout(make_task("B2", "easy", 0, config), config)
    tab = layout.objects["tab_0"].position
    opening = 0.04 + 0.004  # finger half-opening plus the finger thickness
    for name in ("pad_0", "pad_1"):
        pad = layout.objects[name].position
        half = layout.shapes[name].half
        x_overlap = abs(tab[0] - pad[0]) < layout.shapes["tab_0"].half[0] + half[0] - 0.01
        y_inside = (
            abs(tab[1] - pad[1]) - half[1] < opening
        )  # the finger would come down on this pad
        assert not (x_overlap and y_inside), name


@pytest.mark.parametrize(
    "task_id,limits",
    [
        ("B4", (30.0, 8.87, 3.93)),  # ventilator reconnection
        ("B5", (33.7, 17.05, 8.63)),  # anaphylaxis auto-injector
        ("A4", (45.0, 14.9, 8.33)),
        ("B6", (32.0, 11.43, 5.44)),  # haemorrhage tourniquet
    ],
)
def test_bedside_deadlines_and_single_operation_across_geometry_matrix(task_id, limits):
    """All 120 new bedside layouts preserve one focused response and prepared access."""
    config = load_config(environment="hospital")
    for level, limit in zip(("easy", "medium", "hard"), limits):
        for seed in range(10):
            task = make_task(task_id, level, seed, config)
            layout = make_layout(task, config)
            assert task.spec.response_limit == pytest.approx(limit)
            assert task.spec.num_items == 1 and task.category == ("temporal_window" if task_id == "A4" else "event_reactive")
            assert layout.info["bedside_task"]
            initial = np.asarray(layout.info["initial_ee_position"])
            assert initial.shape == (3,) and np.isfinite(initial).all()
            assert initial[2] > layout.table_height
            assert layout.objects and layout.indicators
            assert all(np.isfinite(obj.position).all() for obj in layout.objects.values())
            assert "fridge" not in layout.info and "dose_prep" not in layout.info


def test_bedside_tasks_are_a4_and_b4_to_b6():
    # The bedside tasks: the infusion start counts with the A class.
    bedside = {"A4": "temporal_window", "B4": "event_reactive", "B5": "event_reactive",
               "B6": "event_reactive"}
    for task_id, category in bedside.items():
        task = make_task(task_id)
        assert task.task_id == task_id and task.category == category
        assert make_task(task.name).task_id == task_id
    assert list(TASKS) == ["A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4", "B5", "B6",
                           "C1", "C2", "C3", "C4"]
    for task_id in ("A1", "A2", "A3", "A4"):
        assert make_task(task_id).category == "temporal_window"


