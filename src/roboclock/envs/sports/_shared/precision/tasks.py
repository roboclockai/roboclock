"""Evaluator factory of B3 bench-press assistance."""


def Task(b):
    from roboclock.envs.sports.bench_press.task import BenchPress

    return BenchPress(b)
