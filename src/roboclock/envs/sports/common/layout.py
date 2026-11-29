"""Seeded metric layouts; physical geometry is independent of timing difficulty."""

from dataclasses import dataclass, field

import numpy as np

COLORS = [
    [0.85, 0.12, 0.12],
    [0.10, 0.38, 0.90],
    [0.15, 0.70, 0.30],
    [0.95, 0.70, 0.08],
    [0.62, 0.18, 0.78],
]


@dataclass
class Body:
    name: str
    position: list[float]
    radius: float = 0.016
    height: float = 0.055
    mass: float = 0.045
    color: list[float] = field(default_factory=lambda: [0.8, 0.5, 0.1])
    shape: str = "cylinder"
    label: str = ""


@dataclass
class Control:
    name: str
    position: list[float]
    kind: str = "press"
    radius: float = 0.030
    height: float = 0.012
    travel: float = 0.008
    threshold: float = 0.003
    color: list[float] = field(default_factory=lambda: [0.2, 0.7, 0.3])


@dataclass
class Layout:
    bodies: dict = field(default_factory=dict)
    controls: dict = field(default_factory=dict)
    targets: dict = field(default_factory=dict)
    fixtures: list = field(default_factory=list)
    jitter: list = field(default_factory=list)
    friction: float = 0.8
    light_intensity: float = 700.0


def make_layout(task_id, seed, config):
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(task_id), 719]))
    scene = config["scene"]
    h = scene["table_height"]
    jitter = rng.uniform(-scene["spatial_jitter"], scene["spatial_jitter"], 2)
    layout = Layout(
        jitter=jitter.tolist(),
        friction=float(rng.uniform(*scene["friction_range"])),
        light_intensity=float(rng.uniform(600, 800)),
    )

    def pos(x, y, z):
        return [float(x + jitter[0]), float(y + jitter[1]), float(z)]

    def control(name, x, y, kind="press", radius=0.03, color=None):
        z = h + 0.050
        travel = 0.008 if kind == "press" else 0.055
        layout.controls[name] = Control(
            name,
            pos(x, y, z),
            kind,
            radius,
            0.012,
            travel,
            0.003,
            color or COLORS[0],
        )

    def fixture(name, x, y, z, size, color):
        layout.fixtures.append(
            {"name": name, "position": pos(x, y, z), "size": size, "color": color}
        )

    if task_id == "32":
        fixture("rhythm_console", 0.49, 0, h + 0.016, [0.22, 0.46, 0.032], [0.035, 0.045, 0.065])
        for i in range(3):
            control(f"pad_{i}", 0.46, (i - 1) * 0.14, radius=0.042, color=COLORS[i])
    elif task_id == "34":
        # A raised cabinet leaves room for fully retracted heads above the table.
        fixture("mole_floor", 0.52, 0, h + 0.004, [0.36, 0.36, 0.008], [0.045, 0.06, 0.08])
        for axis in range(2):
            for sign in (-1, 1):
                xy = [0.52, 0.0]
                xy[axis] += sign * 0.185
                size = [0.01, 0.38, 0.10] if axis == 0 else [0.36, 0.01, 0.10]
                fixture(f"mole_wall_{axis}_{sign}", *xy, h + 0.05, size, [0.08, 0.19, 0.23])
        for i in range(9):
            control(
                f"mole_{i}",
                0.40 + (i // 3) * 0.12,
                (i % 3 - 1) * 0.12,
                kind="mole",
                radius=0.025,
                color=COLORS[2],
            )
            mole = layout.controls[f"mole_{i}"]
            mole.position[2] = h + 0.115
            mole.height, mole.travel = 0.050, 0.080
    return layout
