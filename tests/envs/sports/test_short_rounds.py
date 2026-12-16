"""Short Easy schedules, native verdicts and rescoring saved rows."""

from types import SimpleNamespace

import pytest

from roboclock import practice
from roboclock.envs.sports.arcade.tasks import MalletMoles, TaikoTask
from roboclock.envs.sports.arena.boxing import schedule
from roboclock.envs.sports.freeze.task import Task as PuckTask
from roboclock.envs.sports.tasks import make_task
from roboclock.evaluation.score import task_stages


def short(key, seed=0):
    with practice.session("sports", key):
        task = make_task(key, "easy", seed)
    assert task.spec.timing["short_round"]
    assert len(task.gen_instruction()) <= 512
    return task


@pytest.mark.parametrize("seed", range(10))
def test_sports_schedules(seed):
    chess = short("A1", seed)
    moves = chess.spec.timing["moves"]
    assert moves == make_task("A1", "easy", seed).spec.timing["moves"][:2]
    assert moves == chess.native_config["randomization"]["moves"]

    moles = short("B1", seed)
    game = MalletMoles("easy", seed, moles.native_config)
    assert sorted(e["valid"] for e in game.events) == [False, True]
    assert game.events[-1]["time"] + game.settings["rise_timeout"] + 6 <= moles.spec.max_time

    boxing = short("B2", seed)
    workflow = boxing.native_config["workflow"]
    commands = schedule(workflow, seed)
    assert len(commands) == boxing.spec.timing["strikes"] == 1
    assert len(commands[0]["cues"]) == len(commands[0]["hands"]) == 1
    assert workflow["cue_response"] == 6 and workflow["guard_deadline"] == 5
    assert commands[0]["cues"][0] + 6 + 5 < commands[0]["end"] < boxing.spec.max_time

    puck = short("B4", seed)
    f = puck.native_config["freeze"]
    assert len(f["red_windows"]) == f["required_stops"] == f["rounds"] == len(f["goals"]) == 1
    first = make_task("B4", "easy", seed).native_config["freeze"]["red_windows"][0]
    assert f["red_windows"][0] == first
    assert f["horizon"] - (first[1] - first[0]) == pytest.approx(48)

    drums = short("B5", seed)
    events = TaikoTask("easy", seed, drums.native_config).events
    assert [e["time"] for e in events] == [22, 28]
    assert {e["control"] for e in events} == {"pad_0", "pad_1"}
    assert all(e["kind"] == "beat" for e in events)


@pytest.mark.parametrize("key", ["A1", "B1", "B2", "B4", "B5"])
def test_only_easy_uses_the_short_format(key):
    for difficulty in ("easy", "medium", "hard"):
        assert bool(make_task(key, difficulty).spec.timing.get("short_round")) == (difficulty == "easy")
        if difficulty != "easy":
            with practice.session("sports", key):
                assert not make_task(key, difficulty).spec.timing.get("short_round")


def test_puck_goal_alone_is_insufficient_and_hold_is_still_required():
    t = PuckTask(SimpleNamespace(config=short("B4").native_config))
    t.round = 1
    assert not t.result()["success"]
    t.reactions.append(dict(within_deadline=True, hold_ok=True))
    assert t.result()["success"]
    t.reactions[0]["hold_ok"] = False
    assert not t.result()["success"]


def test_mole_game_needs_one_hit_and_respects_the_decoy():
    for hit_red in (False, True):
        t = MalletMoles("easy", 0, short("B1").native_config)
        for event in t.events:
            t.time = event["time"]
            name = event["control"]
            t.rises = {name} if event["valid"] or hit_red else set()
            t.presses[name] = t.time
            t.evaluate({"controls": {name: {"contact": bool(t.rises), "exposed": True}}}, .004)
        t.time += t.limits["deadline"] + .01
        t.rises = set()
        t.evaluate({"controls": {}}, .004)
        assert t.terminated and len(t.correct) == 1
        assert t.joint_success == (not hit_red)


@pytest.mark.parametrize("offset,passed", [(-2.501, False), (-2.5, True), (-2.124, True),
                                           (2.5, True), (2.501, False)])
def test_drum_practice_edges(offset, passed):
    t = TaikoTask("easy", 0, short("B5").native_config)
    for i, event in enumerate(t.events):
        t.time = event["time"] + (offset if i == 0 else 0)
        name = event["control"]
        t.presses[name] = t.time
        t.rises = {name}
        t.evaluate({"controls": {name: {"tool_force": 1.0}}}, .004)
    t.rises = set()
    t.time = 31.5
    t.evaluate({}, .004)
    assert t.terminated and t.joint_success == passed
    assert make_task("B5", "easy", 0).spec.timing["note_window"] == 2.5


def test_two_separate_notes_must_both_land():
    for hits in (1, 2):
        t = TaikoTask("easy", 0, short("B5").native_config)
        for event in t.events[:hits]:
            t.time = event["time"]
            name = event["control"]
            t.presses[name] = t.time
            t.rises = {name}
            t.evaluate({"controls": {name: {"tool_force": 1.0}}}, .004)
        t.rises = set()
        t.time = 31.5
        t.evaluate({}, .004)
        assert t.terminated and t.joint_success == (hits == 2)


@pytest.mark.parametrize("key,n,original", [("A1", 1, 3), ("B1", 1, 6), ("B4", 1, 3), ("B5", 2, 11)])
def test_saved_format_picks_stage_count_without_rewriting_history(key, n, original):
    with practice.session("sports", key):
        assert len(task_stages("sports", key, {"profile": "teleop_easy"})) == original
    assert len(task_stages("sports", key, {"sports_format": "short-v1"})) == n


@pytest.mark.parametrize("response,latency,passed", [
    (3.388, 3.62, True), (6, 5, True), (6.01, 1, False), (1, 5.01, False),
])
def test_single_punch_requires_timely_guard(response, latency, passed):
    from roboclock.envs.sports.arena.tasks import Task, guard, pad_center

    t = Task(SimpleNamespace(kind="B2", config=short("B2").native_config))
    cue, = t.commands
    hand, = cue["hands"]
    sides = ["left", "right"]
    hands = {side: dict(position=guard(side)) for side in sides}
    pads = {
        "pad_" + side: dict(position=pad_center(t.c, side), glove_forces=[0., 0.])
        for side in sides
    }
    hit_time = cue["time"] + response
    target = pads["pad_" + hand]
    target["position"][0] += .001
    target["glove_forces"][sides.index(hand)] = 1.
    hands[hand]["position"] = target["position"]
    t.update(dict(time=hit_time, hands=hands, objects=pads))
    assert len(t.hits) == 1 and not t.done
    hands[hand]["position"] = guard(hand)
    target["glove_forces"] = [0., 0.]
    t.update(dict(time=hit_time + latency, hands=hands, objects=pads))
    t.update(dict(time=cue["end"], hands=hands, objects=pads))
    assert t.done and t.result()["success"] == passed
