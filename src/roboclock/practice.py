"""Shared Easy rules and interactive session diagnostics."""
from contextlib import contextmanager
from contextvars import ContextVar

PROFILE = "teleop_easy"
REVISION = "2026-12-16.4"
_session = ContextVar("roboclock_practice", default=None)


def canonical_difficulty(value):
    """Accept the former interactive profile at input boundaries only."""
    return "easy" if value == PROFILE else value


@contextmanager
def session(domain, task, enabled=True):
    token = _session.set((domain, task) if enabled else None)
    try:
        yield
    finally:
        _session.reset(token)


def active(domain=None, task=None):
    key = _session.get()
    return key is not None and domain in (None, key[0]) and task in (None, key[1])


def rate():
    """Default to real time across domains. Operators can still override it explicitly."""
    return 1.0


FRACTION_GAP_S = 0.15  # cumulative per 9 s fraction, below the 2% volume margin


def household(spec):
    from dataclasses import replace
    task = spec.task_id
    if task == "A2":
        return replace(spec, interval_s=2.5 * spec.time_scale, max_time=55.)
    if task == "A4":
        return replace(spec, max_flow_ml_s=8.)
    if task == "B2":
        return replace(spec, max_time=20.)
    if task == "C2":
        from roboclock.evaluation import throughput
        key = ("household", task)
        return replace(spec, max_time=throughput.horizon(throughput.oracle_time(*key), easy_task=key))
    return spec


def sports(task, c):
    # Mark only abbreviated schedules. Saved full-length practice rows must
    # still use their original stage counts when rescored.
    if task in ("A1", "B1", "B2", "B4", "B5"):
        c["short_round"] = True
    if task == "A1":
        c["difficulties"]["easy"]["deadline"] = 40.
        moves = c["duel"]["moves"][:2]  # BLACK opens, WHITE replies.
        c["duel"].update(moves=moves, max_time=70.)
        c["randomization"].update(
            moves=moves.copy(),
            distribution="One setup ply and one legal BLACK/WHITE exchange",
        )
    elif task == "A2":
        c["workflow"]["shot_clock"] = 20.
    elif task == "B1":
        c["v2"]["preparation"] = 18.
        # The native two-signal schedule always draws one decoy.
        c["tasks"]["34"].update(rounds=2, interval=7., max_time=36.)
        c["difficulties"]["easy"]["deadline"] = 6.
    elif task == "B2":
        c["workflow"].update(cue_response=6., guard_deadline=5., single_punch=True)
    elif task == "B3":
        # Leave the same support, contact and rerack checks in place. A slower
        # descent keeps the bar above the torso throughout the longer response.
        c["workflow"].update(catch_deadline=12., fatigue_descent_speed=.009, descent_threshold=.005)
    elif task == "B4":
        f = c["freeze"]
        # Retain the full green-time budget and the first seeded stop/hold.
        # Later reds would interrupt the same one-way trip repeatedly.
        first, *later = f["red_windows"]
        f.update(
            rounds=1,
            goals=f["goals"][:1],
            required_stops=1,
            red_windows=[first],
            horizon=f["horizon"] - sum(end - start for start, end in later),
        )
    elif task == "B5":
        c["difficulties"]["easy"]["note_window"] = 2.5
        c["tasks"]["32"].update(
            rounds=2, first_note=22., interval=6., max_time=32., alternate_singles=True
        )
    elif task == "C3":
        c["service"].update(preparation=25., firing_interval=16., horizon=132.)


def instruction(task, original):
    """Scoring notes for the offline timing audit only."""
    if task is None or not active():
        return original
    from roboclock import practice_timing

    return practice_timing.instruction(*_session.get(), task, original)


def timer(task, now):
    """Diagnostic clock for offline audits. Never forward it to a player."""
    if task is None or not active():
        return ""
    from roboclock import practice_timing

    return practice_timing.timer(*_session.get(), task, now)
