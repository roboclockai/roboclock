"""Privileged feedback controller factory of B3 bench-press assistance."""


def Oracle(b, t):
    from roboclock.envs.sports.bench_press.oracle import BenchOracle

    return BenchOracle(b, t)
