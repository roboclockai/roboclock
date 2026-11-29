"""The B3 / C1 base configuration is the same at every difficulty."""
from roboclock.envs.sports._shared.precision.config import config


def test_temporal_difficulty_keeps_layout_and_round_program_constant():
    for name in ["B3", "C1"]:
        easy, hard = config(name), config(name, "hard")
        assert easy["scene"] == hard["scene"]
        assert easy["workflow"]["lift_heights"] == hard["workflow"]["lift_heights"]
        assert easy["workflow"]["pool_horizon"] == hard["workflow"]["pool_horizon"]
        assert easy["primary_temporal_category"] == hard["primary_temporal_category"]
