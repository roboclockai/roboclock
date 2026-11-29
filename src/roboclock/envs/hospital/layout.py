"""Seeded hospital scenes shared by the physical backend and the task predicates.

Everything the backend must build (objects, containers, supports, indicators, zones) is declared
here, so the Isaac scene code contains no per-task branching. Layout sampling uses its own random
stream and never depends on difficulty, so a seed keeps its geometry across levels.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from roboclock.envs.hospital.mdp.geometry import Shape, Zone, object_extents
from roboclock.envs.lab.mdp.state import Target

CATALOG_PATH = Path(__file__).parent / "assets/catalog.yaml"
WALL = 0.006  # container wall thickness
FLOOR = 0.004  # container floor thickness


@dataclass(frozen=True)
class ObjectConfig:
    name: str
    asset: str
    position: np.ndarray
    orientation: np.ndarray
    color: np.ndarray
    mass: float
    friction: float
    label: str = ""


@dataclass(frozen=True)
class Fixture:
    """A static slab: raised pad, shelf, drape or post. Collides unless visual-only."""

    name: str
    position: np.ndarray
    size: np.ndarray
    material: str = "steel"
    label: str = ""
    collision: bool = True
    visible: bool = True  # False: a collision shape only, drawn by the scene dressing instead


@dataclass(frozen=True)
class Indicator:
    name: str
    position: np.ndarray
    label: str
    style: str = "dial"  # "dial" (clock face) or "beacon" (a flashing emergency lamp)


@dataclass
class HospitalLayout:
    objects: dict[str, ObjectConfig]
    targets: dict[str, Target]
    assignments: dict[str, str]  # object -> destination, where the task defines one
    zones: dict[str, Zone]
    fixtures: list[Fixture]
    indicators: list[Indicator]
    held: frozenset[str]  # objects fixed in place until a release event
    shapes: dict[str, Shape]
    dimensions: dict[str, tuple[float, float]]  # (grasp radius, longest dimension) per object
    labels: dict[str, str]  # visible text for containers
    table_height: float
    light_intensity: float
    camera_jitter: np.ndarray
    workspace_bounds: tuple[np.ndarray, np.ndarray]
    item_types: dict[str, str] = field(default_factory=dict)  # C1/C2 item -> type key
    type_labels: dict[str, str] = field(default_factory=dict)
    orders: dict[str, dict[str, int]] = field(default_factory=dict)  # C1 bin -> type -> count
    bin_types: dict[str, str] = field(default_factory=dict)  # C2 bin -> accepted type
    task_id: str = ""  # selects the per-task background dressing
    info: dict = field(default_factory=dict)  # task geometry the scene and the oracle need

    def keepouts(self, robot_xy):
        """XY envelopes (center, half extents) clutter must avoid."""
        regions = [(np.asarray(robot_xy, dtype=float), np.array([0.18, 0.18]))]
        for name, obj in self.objects.items():
            regions.append(
                (obj.position[:2], object_extents(self.shapes[name], obj.orientation)[:2])
            )
        for target in self.targets.values():
            regions.append((target.position[:2], target.half_extents[:2] + WALL))
        for fixture in self.fixtures:
            regions.append((fixture.position[:2], fixture.size[:2] / 2))
        for indicator in self.indicators:
            regions.append((indicator.position[:2], np.array([0.04, 0.045])))
        for zone in self.zones.values():
            # Cups moved out of a spill need room beyond the zone itself.
            half = zone.half_extents if zone.radius is None else np.full(2, zone.radius + 0.12)
            regions.append((zone.center, half))
        from roboclock.envs.hospital.appearance import DECOR_KEEPOUTS

        for center, half in DECOR_KEEPOUTS:
            regions.append((np.array(center), np.array(half)))
        return regions


def load_catalog(path=None) -> dict:
    with open(path or CATALOG_PATH, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def make_shape(spec: dict) -> Shape:
    if spec["proxy"] in ("box", "pouch"):
        half = tuple(v / 2 for v in spec["size"])
        return Shape(
            "box",
            half=half,
            grasp_radius=spec["grasp_radius"],
            grasp_height=spec.get("grasp_height", max(spec["size"])),
            grip_force=spec.get("grip_force"),
        )
    return Shape(
        "cylinder",
        radius=spec["radius"],
        height=spec["height"],
        grasp_radius=spec["grasp_radius"],
        grasp_height=spec["height"],
        grip_force=spec.get("grip_force"),
    )


def container(name, kind, xy, half, wall_height, z0):
    """Open container whose floor top is at z0 + FLOOR; walls are built by the backend."""
    support = z0 + FLOOR
    return Target(
        np.array([xy[0], xy[1], support + wall_height / 2]),
        np.array([half[0], half[1], wall_height / 2]),
        kind=kind,
        support_z=support,
        rim_z=support + wall_height,
    )


class _Builder:
    """Collects layout parts and applies the seed-dependent common shift."""

    def __init__(self, task, config, catalog, rng):
        self.task, self.config, self.catalog, self.rng = task, config, catalog, rng
        scene = config["scene"]
        self.z = scene["table_height"]
        jitter = (
            scene.get("bedside_spatial_jitter", scene["spatial_jitter"])
            if getattr(task, "bedside_module", None)
            else scene["spatial_jitter"]
        )
        self.shift = rng.uniform(-jitter, jitter, 2)
        self.objects, self.targets, self.assignments, self.zones = {}, {}, {}, {}
        self.fixtures, self.indicators, self.labels = [], [], {}
        self.held, self.shapes = set(), {}
        self.order_bins, self.types, self.kinds = {}, (), []
        self.info = {}

    def xy(self, x, y):
        return np.array([x, y]) + self.shift

    def fixture(
        self, name, xy, size, material="steel", label="", collision=True, z=None, visible=True
    ):
        z0 = self.z if z is None else z
        self.fixtures.append(
            Fixture(
                name,
                np.array([*self.xy(*xy), z0 + size[2] / 2]),
                np.array(size, dtype=float),
                material,
                label,
                collision,
                visible,
            )
        )

    def target(self, name, kind, xy, half, wall, z0=None, label=""):
        z0 = self.z if z0 is None else z0
        self.targets[name] = container(name, kind, self.xy(*xy), half, wall, z0)
        if label:
            self.labels[name] = label

    def indicator(self, name, xy, label, height=0.045, style="dial"):
        self.indicators.append(
            Indicator(name, np.array([*self.xy(*xy), self.z + height]), label, style)
        )

    def zone(self, name, xy, half=None, radius=None, support=None, margin=0.0):
        self.zones[name] = Zone(
            self.xy(*xy),
            None if half is None else np.array(half, dtype=float),
            radius,
            self.z if support is None else support,
            margin,
        )

    def item(self, name, asset, xy, support_z, *, color, label="", yaw=None, lift=0.0):
        spec = self.catalog[asset]
        shape = make_shape(spec)
        self.shapes[name] = shape
        yaw = float(self.rng.uniform(-0.15, 0.15)) if yaw is None else yaw
        quaternion = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        center = np.array(
            [*self.xy(*xy), support_z + shape.rest_height + 0.002 + lift], dtype=float
        )
        lo, hi = spec["mass_range"]
        self.objects[name] = ObjectConfig(
            name,
            asset,
            center,
            quaternion,
            np.array(color, dtype=float),
            float(self.rng.uniform(lo, hi)),
            max(
                float(self.rng.uniform(*self.config["scene"]["friction_range"])),
                spec.get("min_friction", 0.0),
            ),
            label,
        )


def _build(task, config, catalog, rng) -> _Builder:
    b = _Builder(task, config, catalog, rng)
    from roboclock.envs.hospital.bedside import module_for

    bedside = module_for(task)
    if bedside is not None:
        bedside.build_layout(b)
        return b
    z, tid = b.z, task.task_id
    if tid == "B2":
        # Cardiac arrest at the bedside. The patient lies along the bench with the chest in reach. The AED
        # stands on an over-bed table across the patient's near hip: pull its green tab to free the two
        # pads, put pad 1 and pad 2 on their marks on the chest, wait for the unit to analyze, then press
        # the orange SHOCK button. The head camera sits between the arms, so nothing the policy needs
        # may stand at the bench edge under it; the table puts the unit in front of the camera and
        # within arm 0's reach (B2_SCENE).
        b.shift = b.shift * np.array([0.5, 0.4])
        mattress = 0.06
        chest_top = z + mattress + 0.20
        b.fixture("chest", (0.62, 0.0), (0.40, 0.50, 0.20), "skin", z=z + mattress, visible=False)
        # The head is toward the back wall (-y): pad 1 goes on the upper right chest, pad 2 on the lower left side.
        marks = B2_SCENE["marks"]
        for k, mark in enumerate(marks):
            b.zone(f"mark_{k}", mark, radius=0.04, support=chest_top)
        table_top = B2_SCENE["table_top"]
        (tx, ty), (tsx, tsy) = B2_SCENE["table_xy"], B2_SCENE["table_size"]
        b.fixture("overbed_table", (tx, ty), (tsx, tsy, 0.025), "cabinet_white", z=table_top - 0.025, visible=False)
        aed_top = table_top + 0.075
        ax, ay = B2_SCENE["aed_xy"]
        side = B2_SCENE["aed_side"]  # +1: the lid stands on the unit's +y side, away from the chest

        def on_aed(dx, dy):  # offsets on the unit with its lid at -y, mirrored by `side`
            return (ax + dx, ay - side * dy)

        b.fixture("aed", (ax, ay), (0.20, 0.24, 0.075), "aed_blue", z=table_top)
        button = on_aed(0.065, 0.09)
        b.fixture("shock_button", button, (0.036, 0.036, 0.008), "shock_orange", z=aed_top)
        for k, dy in enumerate((-0.08, 0.025)):
            b.item(
                f"pad_{k}",
                "aed_pad",
                on_aed(-0.02, dy),
                aed_top,
                color=(0.95, 0.95, 0.92),
                label=str(k + 1),
                yaw=0.0,
            )
            b.held.add(f"pad_{k}")  # welded in the cartridge until the tab is pulled
        b.item("tab_0", "aed_tab", on_aed(-0.085, -0.03), aed_top, color=(0.10, 0.70, 0.30), yaw=0.0)
        # Response and shock-ready dials on pole stands beyond the bed's far side, side by side across
        # the head camera's line of sight and turned to it (face_dials).
        for name, xy, label in (("indicator", B2_SCENE["dial_xy"][0], "RESPONSE"),
                                ("shock", B2_SCENE["dial_xy"][1], "SHOCK READY")):
            b.indicator(name, xy, label, height=B2_SCENE["dial_base"] - z)
        b.info["dial_stands"] = True
        # Code-blue lamp on its own floor stand beside the dials, inside the head camera's view.
        b.indicator("alert", B2_SCENE["beacon_xy"], "", height=B2_SCENE["beacon_base"] - z, style="beacon")
        b.info["aed"] = {
            "button": [*b.xy(*button), aed_top + 0.008],
            "chest_top": float(chest_top),
            "tab_pull": [-0.055, 0.0],  # off the unit toward the robot, onto the table top
            "support_z": float(table_top),  # where the pulled tab is set down
            "table": {"center": [*map(float, b.xy(tx, ty))], "size": [tsx, tsy], "top": float(table_top)},
            "side": side,
        }
        b.info["face_dials"] = True
        # Carry pads and the tab over the AED (top 1.135 m) and the chest (1.01 m), not at bench + 0.30.
        b.info["clearance_z"] = float(aed_top + 0.06)
        # Before the arrest the hand waits beside its own base (to the robot's right), out of the head
        # camera's lines of sight to the AED, the chest marks and the dials.
        from roboclock.envs.lab.robot import mount_positions

        arm0 = np.asarray(mount_positions(config, tid)[0], dtype=float)
        b.info["aed"]["ready"] = [float(arm0[0] + 0.13), float(arm0[1] - 0.20), float(arm0[2] + 0.05)]
    elif tid == "B3":
        from roboclock.envs.hospital import spill_scene

        spill_scene.build_layout(b, config)
    else:
        raise ValueError(f"Unknown task: {tid}")
    return b


def make_layout(task, config: dict, catalog=None) -> HospitalLayout:
    rng = np.random.default_rng(np.random.SeedSequence([task.spec.seed, 101]))
    catalog = catalog or load_catalog()
    b = _build(task, config, catalog, rng)
    layout = HospitalLayout(
        b.objects,
        b.targets,
        b.assignments,
        b.zones,
        b.fixtures,
        b.indicators,
        frozenset(b.held),
        b.shapes,
        {name: (s.grasp_radius, s.grasp_height) for name, s in b.shapes.items()},
        b.labels,
        b.z,
        float(rng.uniform(*config["scene"]["light_intensity_range"])),
        rng.uniform(-0.03, 0.03, 3),
        _surface_bounds(b.info.get("work_surface"), config["scene"]),
        task_id=task.task_id,
        info=b.info,
    )
    if task.task_id in ("C1", "C2"):
        layout.item_types = {
            f"item_{i}": f"{b.types[k][0]}:{b.types[k][2]}" for i, k in enumerate(b.kinds)
        }
        layout.type_labels = {value: value.split(":")[1] for value in layout.item_types.values()}
        if task.task_id == "C1":
            for name, bin_name in b.order_bins.items():
                orders = layout.orders.setdefault(bin_name, {})
                orders[layout.item_types[name]] = orders.get(layout.item_types[name], 0) + 1
            for bin_name in layout.targets:
                layout.orders.setdefault(bin_name, {})
                kinds = ", ".join(
                    f"{count}x{key.split(':')[1]}" for key, count in layout.orders[bin_name].items()
                )
                layout.labels[bin_name] = f"RX {int(bin_name[-1]) + 1}: {kinds}"
        else:
            layout.bin_types = {f"bin_{j}": f"{b.types[j][0]}:{b.types[j][2]}" for j in range(3)}
    validate_layout(task, layout, config)
    return layout


def _aabb(center, half):
    return np.asarray(center[:2]) - half[:2], np.asarray(center[:2]) + half[:2]


def _overlap(a, b, gap=0.0):
    return bool(np.all(a[0] < b[1] + gap) and np.all(b[0] < a[1] + gap))


# B2 on the common rig (robot frame, before the seed shift). The head camera sits 0.04 m ahead of
# the arms' midpoint and sees the bench only from ~0.05 m ahead of itself, so the AED and the cue
# dials stand in front of it (and within arm 0's top-down reach of ~0.5 m).
B2_SCENE = {
    "marks": ((0.52, -0.10), (0.63, 0.10)),
    "table_top": 1.06,  # over-bed table top: clears the sheet's hip fold (1.02 m)
    "table_xy": (0.385, 0.40),
    "table_size": (0.33, 0.30),
    "aed_xy": (0.40, 0.40),
    "aed_side": 1.0,
    "dial_xy": ((1.10, 0.05), (1.10, 0.25)),  # beyond the bed's far edge (x 1.03)
    "dial_base": 1.05,  # housing bottom on its pole stand; the dial face centers at ~1.18 m
    "beacon_xy": (1.12, 0.47),  # code-blue lamp on a pole stand left of the dials (head view)
    "beacon_base": 1.02,
}
# Horizontal distance from an X5 mount: its tool reaches ~0.71 m at 0.1 m above the table.
REACH = (0.20, 0.72)


def validate_layout(task, layout: HospitalLayout, config: dict):
    """Reject scenes with initial overlaps or unreachable items before any simulation.

    On the common rig (`robot.rig`) reach is measured from the nearer of the two X5 mounts:
    single-arm tasks place everything around arm 0, two-arm tasks give each arm the items on its
    own side. A configuration without a rig is checked against arm 0 only.
    """
    from roboclock.envs.lab.robot import mount_positions

    low, high = layout.workspace_bounds
    mounts = mount_positions(config, task.task_id)
    if "rig" not in config.get("robot", {}):
        mounts = mounts[:1]
    bases = np.array([m[:2] for m in mounts], dtype=float)

    def nearest(xy):
        return float(np.min(np.hypot(*(np.asarray(xy[:2]) - bases).T)))

    boxes = {}
    for name, obj in layout.objects.items():
        extent = object_extents(layout.shapes[name], obj.orientation)
        boxes[name] = _aabb(obj.position, extent)
        reach = nearest(obj.position)
        if not REACH[0] <= reach <= REACH[1]:
            raise ValueError(f"{task.task_id}: {name} is {reach:.2f} m from the robot base")
        if np.any(obj.position[:2] - extent[:2] < low[:2]) or np.any(
            obj.position[:2] + extent[:2] > high[:2]
        ):
            raise ValueError(f"{task.task_id}: {name} lies outside the table")
    names = list(boxes)
    # Bodies of one jointed device (B5: the auto-injector's barrel and its sliding tip) overlap.
    attached = {frozenset(pair) for pair in layout.info.get("attached", ())}
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            if frozenset((first, second)) in attached:
                continue
            if _overlap(boxes[first], boxes[second], gap=0.003):
                raise ValueError(f"{task.task_id}: {first} overlaps {second}")
    walls = {name: _aabb(t.position, t.half_extents + WALL) for name, t in layout.targets.items()}
    for name, target in layout.targets.items():
        reach = nearest(target.position)
        if reach > REACH[1]:
            raise ValueError(f"{task.task_id}: {name} is {reach:.2f} m from the robot base")
        for other, box in walls.items():
            if other < name and _overlap(walls[name], box):
                raise ValueError(f"{task.task_id}: {name} overlaps {other}")
        for item, box in boxes.items():
            inside = bool(np.all(box[0] >= walls[name][0]) and np.all(box[1] <= walls[name][1]))
            if _overlap(walls[name], box) and not inside:
                raise ValueError(f"{task.task_id}: {item} overlaps container {name}")
    for indicator in layout.indicators:
        region = _aabb(indicator.position, np.array([0.04, 0.045]))
        for other, box in {**walls, **boxes}.items():
            if _overlap(region, box):
                raise ValueError(f"{task.task_id}: indicator {indicator.name} overlaps {other}")
    for name in layout.assignments:
        if layout.assignments[name] not in layout.targets:
            raise ValueError(f"{task.task_id}: {name} targets an unknown container")


def check_config(config):
    """Check every hospital layout without loading the simulation runtime."""
    from roboclock.envs.hospital.tasks.registry import TASKS, make_task

    for key in TASKS:
        for difficulty in ("easy", "hard"):
            for seed in range(3):
                task = make_task(key, difficulty, seed, config)
                task.bind(make_layout(task, config))


def _surface_bounds(surface, scene):
    """Bounds of the support surface: a ward task's own work_surface, else the generic bench."""
    surface = surface or {"center": scene["table_center"], "size": scene["table_size"]}
    center, size = np.array(surface["center"]), np.array(surface["size"])
    return center - size / 2, center + size / 2
