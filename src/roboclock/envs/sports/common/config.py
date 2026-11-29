"""Validated sports parameters with independently seeded physical sampling."""

import math
from pathlib import Path

import yaml

from roboclock.envs.rates import check_rates


def load_config(path=None):
    source = Path(path) if path else Path(__file__).parent / "configs/benchmark.yaml"
    config = yaml.safe_load(source.read_text())

    def check(value, path="config"):
        if isinstance(value, dict):
            for k, v in value.items():
                check(v, f"{path}.{k}")
        elif isinstance(value, list):
            for i, v in enumerate(value):
                check(v, f"{path}[{i}]")
        elif isinstance(value, (int, float)) and (not math.isfinite(value)):
            raise ValueError(f"{path} must be finite")

    check(config)
    if config["sim"]["physics_dt"] <= 0 or config["sim"]["control_decimation"] < 1:
        raise ValueError("Positive simulation time steps required")
    for key in ("control_decimation", "settle_steps"):
        if not isinstance(config["sim"][key], int) or config["sim"][key] < 1:
            raise ValueError(f"{key} must be integral")
    check_rates(config["sim"]["physics_dt"], config["sim"]["control_decimation"])
    for task_id, settings in config["tasks"].items():
        if settings["max_time"] <= 0:
            raise ValueError(f"Task {task_id} requires a positive episode budget")
    if config["scene"]["spatial_jitter"] < 0 or config["scene"]["spatial_jitter"] > 0.02:
        raise ValueError("Spatial jitter must be within validated 0–20 mm clearance")
    for level, limits in config["difficulties"].items():
        if any(v <= 0 for v in limits.values()):
            raise ValueError(f"Positive limits required: {level}")
    return config

