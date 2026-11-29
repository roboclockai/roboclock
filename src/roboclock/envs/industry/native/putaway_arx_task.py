"""C2 (48) two-arm carton clamp: the base episode resolver, the per-carton arm operation
and the serial controller that credits each carton released in its shelf slot.

``putaway_throughput`` adds the three-carton force regulation and ``putaway_rig`` the scene,
layout and empty return on the common rig.
"""

import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

from roboclock.envs import robodojo_rig
from roboclock.envs.rates import CONTROL_HZ

from .arx_cell_task import ArmMotion

# Seeded floor-plane offset of the carton source (layout stream); on the common rig (C2) it
# shifts the whole infeed stack, so every carton keeps its place in the stack.
CARTON_XY_JITTER_M = 0.010


def resolve_single_putaway(seed=0, *, layout=False, timing=False, physical=False):
    rs = [np.random.default_rng(x) for x in np.random.SeedSequence(seed).spawn(3)]
    d = dict(
        task_id=48,
        embodiment="dual_arx_x5",
        seed=seed,
        carton_xy_jitter_m=rs[0].uniform(-CARTON_XY_JITTER_M, CARTON_XY_JITTER_M, 2).tolist()
        if layout
        else [0.0, 0.0],
        start_s=float(rs[1].uniform(1, 2)) if timing else 1.0,
        mass_scale=float(rs[2].uniform(0.9, 1.1)) if physical else 1.0,
        bounds=dict(
            carton_xy_jitter_m=[-CARTON_XY_JITTER_M, CARTON_XY_JITTER_M],
            start_s=[1, 2],
            mass_scale=[0.9, 1.1],
        ),
        randomization=dict(layout=layout, timing=timing, physical=physical),
        required_shelved_boxes=3,
        physics_hz=robodojo_rig.PHYSICS_HZ,
        side_grasp_pitch_deg=30.0,
        side_tool_offset_x_m=0.15361589976775225,
        side_tool_offset_z_m=0.022076215482045622,
        minimum_grasp_hand_N=5.0,
        target_transport_hand_N=5.0,
        lift_height_m=0.145,
        transport_clearance_m=0.055,
        minimum_source_lift_m=0.125,
        grasp_geometry="Original source finger STL/URDF at2mm closed command:30degree pitch gives13.31590mm inward reach and-2.07622mm contact height. Camera housing stays33mm behind the actual contact plane. No gripper mesh change.",
        operating_mode="fixed_shelf_dock_component",
        destination_bay="B",
        destination_center_xy_m=[0.12, 1.66],
        destination_bounds_xy_m=[[-0.30, 1.49], [0.54, 2.01]],
        shelf_support_floor_m=50.596 / 301.00006103515625 * 1.8,
        budget_s=90.0,
        runtime_joint_velocity_limit_rad_s=0.73,
        runtime_finger_velocity_limit_m_s=0.030,
        hold_validation=dict(
            dwell_s=0.8,
            position_span_m=0.0005,
            orientation_from_first_deg=0.3,
            scope="Continuous native pose window with both hands retaining contact and no pallet support; raw constraint-step velocities remain logged separately",
        ),
        scope="Shelf dock operation: original filters carton on a declared dock load tray, two opposing complete X5 hands, native grasp/lift/transport into correct original Bay B/lower/release/retention. Initial pallet is explicitly staged within fixed-arm reach for this component; upstream mobile transfer is not represented. No three-box90s or full mobile benchmark pass.",
        assumptions="Proposed rigid0.3kg filters carton; no cardboard deformation. Friction/mass are candidate parameters, not measured manufacturer data.",
    )
    d["sha256"] = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
    return d


class PutawayArmOperation:
    def __init__(self, scene, mode):
        self.s, self.mode = scene, mode
        self.m = {side: ArmMotion(scene.dual, side) for side in ["left", "right"]}
        for m in self.m.values():
            m.position_gain = 1.2
            m.position_correction_limit_m = 0.030
            m.orientation_feedback = True
        # The clamp tools point at each other along world X. The recorded scene derived
        # that from the facing mount yaws (0/180 deg); the common rig (both arms facing
        # +Y) declares the tool yaw explicitly as clamp_tool_yaw_deg.
        yaw = scene.resolved.get("clamp_tool_yaw_deg")
        self.R = {
            side: (
                Rotation.from_euler("z", yaw[side], degrees=True).as_matrix()
                if yaw is not None
                else scene.dual.rotations[side]
            )
            @ Rotation.from_euler(
                "y", scene.resolved["side_grasp_pitch_deg"], degrees=True
            ).as_matrix()
            for side in ["left", "right"]
        }
        self.phase, self.failure, self.complete = "preposition", None, False
        self.entered, self.since, self.press = float(scene.world.current_time), None, 0.0
        self.lower_bias = 0.0
        self.hold_samples = []
        self.retention_press, self.lost_since = 0.0, None
        self.minimum_grasp_hand_N = scene.resolved["minimum_grasp_hand_N"]
        self.target_transport_hand_N = scene.resolved["target_transport_hand_N"]
        self.empty_points = dict(
            left=scene.initial + [-0.38, 0, 0.03], right=scene.initial + [0.38, 0, 0.03]
        )
        self.turn_R = {side: self.m[side].R.copy() for side in ["left", "right"]}
        self.prepose = {}
        self.grip = {}
        for side, sign in [("left", -1), ("right", 1)]:
            self.grip[side] = scene.initial + [
                sign * scene.resolved["side_tool_offset_x_m"],
                0,
                scene.resolved["side_tool_offset_z_m"],
            ]
            spread = scene.resolved.get("prepose_spread_m", 0.06)
            rise = scene.resolved.get("prepose_rise_m", 0.02)
            self.prepose[side] = self.grip[side] + [sign * spread, 0, rise]
            m = self.m[side]
            bp, bR = scene.dual.body_world(side, "base_link")
            profile = scene.dual.manifest["profile"]
            q, e = m.kin.solve(
                bR.T @ (self.prepose[side] - bp),
                bR.T @ self.R[side],
                dict(zip(scene.dual.names[side], scene.dual.commands[side])),
                profile["arm_lower_rad"],
                profile["arm_upper_rad"],
                restarts=8,
            )
            if e > 0.004:
                raise RuntimeError("Unreachable bimanual prepose: " + str((side, e)))

    def transition(self, phase):
        self.phase = phase
        self.entered = float(self.s.world.current_time)
        self.s.events[self.key(phase + "_s")] = self.entered
        print("PHASE", phase, self.entered, flush=True)

    def key(self, name):
        return f"{self.s.active_index}_{name}" if self.s.resolved.get("products") else name

    def move_pair(self, goals, speed):
        if self.phase in ["lift", "hold", "clear_source", "transfer_to_shelf", "lower"]:
            goals = {
                side: np.asarray(goal)
                + [self.retention_press if side == "left" else -self.retention_press, 0, 0]
                for side, goal in goals.items()
            }
        done = [self.m[side].move(goals[side], speed, self.R[side]) for side in ["left", "right"]]
        return all(done)

    def step(self, o):
        if self.complete or self.failure or self.mode in ["absent", "passive"]:
            return
        s, t = self.s, o["time_s"]
        if t < s.resolved["start_s"]:
            return
        try:
            if o["unexpected_contacts"]:
                raise RuntimeError("Unexpected native robot contact")
            if self.phase in ["lift", "hold", "clear_source", "transfer_to_shelf"]:
                if min(o["hand_forces_N"].values()) < self.target_transport_hand_N:
                    self.retention_press = min(0.003, self.retention_press + 0.002 / CONTROL_HZ)
                midpoint = np.mean(
                    [s.dual.tool_world(side)[0] for side in ["left", "right"]], axis=0
                )
                retained = (
                    min(o["hand_forces_N"].values()) > 0.2
                    and np.linalg.norm(midpoint - np.array(o["box_position"]) - self.held_offset)
                    < 0.012
                )
                self.lost_since = (
                    None if retained else (t if self.lost_since is None else self.lost_since)
                )
                if self.lost_since is not None and t - self.lost_since > 0.2:
                    raise RuntimeError("Actual two-hand carton grasp lost during transport")
            for side in ["left", "right"]:
                s.dual.jaw_travel(side, 0.002)
            if self.phase == "empty_approach":
                # First translate with the existing downward tools above the
                # pallet. Direct joint interpolation to a horizontal prepose
                # dipped a finger into the original pallet in nominal-v1.
                done = [
                    self.m[side].move(self.empty_points[side], 0.10) for side in ["left", "right"]
                ]
                if all(done):
                    self.transition("rotate_empty")
            elif self.phase == "rotate_empty":
                done = []
                for side in ["left", "right"]:
                    actual_R = s.dual.tool_world(side)[1]
                    delta = Rotation.from_matrix(self.R[side] @ self.turn_R[side].T).as_rotvec()
                    if Rotation.from_matrix(self.turn_R[side] @ actual_R.T).magnitude() < 0.05:
                        self.turn_R[side] = (
                            Rotation.from_rotvec(
                                delta * min(1, 0.35 / CONTROL_HZ / max(np.linalg.norm(delta), 1e-12))
                            ).as_matrix()
                            @ self.turn_R[side]
                        )
                    arrived = self.m[side].move(self.empty_points[side], 0.035, self.turn_R[side])
                    done.append(
                        arrived
                        and Rotation.from_matrix(self.R[side] @ actual_R.T).magnitude() < 0.03
                        and np.linalg.norm(delta) < 0.005
                    )
                if all(done):
                    self.transition("preposition")
            elif self.phase == "preposition":
                if self.move_pair(self.prepose, 0.075):
                    self.transition("approach")
            elif self.phase == "approach":
                if self.move_pair(self.grip, 0.045):
                    self.transition("close")
            elif self.phase == "close":
                both = min(o["hand_forces_N"].values()) > self.minimum_grasp_hand_N
                if not both:
                    self.press = min(0.006, self.press + 0.001 / CONTROL_HZ)
                goals = {
                    side: self.grip[side] + [self.press if side == "left" else -self.press, 0, 0]
                    for side in ["left", "right"]
                }
                self.move_pair(goals, 0.015)
                self.since = (self.since if self.since is not None else t) if both else None
                if self.since is not None and t - self.since > 0.15:
                    self.held_goals = {
                        side: s.dual.tool_world(side)[0].copy() for side in ["left", "right"]
                    }
                    self.held_offset = np.mean(list(self.held_goals.values()), axis=0) - np.array(
                        o["box_position"]
                    )
                    self.grasp_body_position = np.array(o["box_position"])
                    self.transition("lift")
            elif self.phase == "lift":
                if self.move_pair(
                    {side: p + [0, 0, s.lift_height] for side, p in self.held_goals.items()},
                    0.035,
                ):
                    self.since = None
                    self.transition("hold")
            elif self.phase == "hold":
                self.move_pair(
                    {side: p + [0, 0, s.lift_height] for side, p in self.held_goals.items()},
                    0.02,
                )
                valid = (
                    o["bounds_min_m"][2] > s.source_floor + s.minimum_source_lift
                    and min(o["hand_forces_N"].values()) > 1.8
                    and o["source_support_N"] < 0.01
                )
                self.hold_samples = (
                    self.hold_samples
                    + [(t, np.array(o["box_position"]), np.array(o["box_rotation"]))]
                    if valid
                    else []
                )
                limits = s.resolved["hold_validation"]
                while (
                    len(self.hold_samples) > 1 and self.hold_samples[1][0] <= t - limits["dwell_s"]
                ):
                    self.hold_samples.pop(0)
                if self.hold_samples:
                    positions = np.array([a[1] for a in self.hold_samples])
                    rotations = np.array([a[2] for a in self.hold_samples])
                    span = float(np.linalg.norm(np.ptp(positions, axis=0)))
                    angle = float(
                        Rotation.from_matrix(rotations @ rotations[0].T).magnitude().max()
                    )
                    valid = bool(
                        t - self.hold_samples[0][0] >= limits["dwell_s"] - 1e-6
                        and span <= limits["position_span_m"]
                        and angle <= np.deg2rad(limits["orientation_from_first_deg"])
                    )
                else:
                    valid = False
                if valid:
                    s.events[self.key("hold_pose_validation")] = dict(
                        time_s=t,
                        samples=len(self.hold_samples),
                        native_position_span_m=span,
                        native_orientation_from_first_rad=angle,
                        raw_velocity_gate=False,
                        scope=limits["scope"],
                    )
                    self.transition(
                        "clear_source" if s.resolved.get("products") else "transfer_to_shelf"
                    )
            elif self.phase == "clear_source":
                if self.move_pair(
                    {
                        side: p
                        + [
                            s.resolved["products"][s.active_index].get("source_clear_x_shift_m", 0),
                            s.resolved["products"][s.active_index].get(
                                "source_clear_y_m", s.resolved["source_clear_y_m"]
                            )
                            - s.initial[1],
                            s.lift_height,
                        ]
                        for side, p in self.held_goals.items()
                    },
                    0.08,
                ):
                    self.transition("transfer_to_shelf")
            elif self.phase == "transfer_to_shelf":
                offset = (
                    s.destination
                    - self.grasp_body_position
                    + [0, 0, s.resolved["transport_clearance_m"]]
                )
                if self.move_pair({side: p + offset for side, p in self.held_goals.items()}, 0.055):
                    if o["source_support_N"] > 0.01 or min(o["hand_forces_N"].values()) < 1.0:
                        raise RuntimeError(
                            "Shelf transport lacks two-hand support or still contacts source"
                        )
                    self.shelf_goals = {
                        side: p + s.destination - self.grasp_body_position
                        for side, p in self.held_goals.items()
                    }
                    s.events[self.key("actual_shelf_transport_arrived_s")] = t
                    s.cue_state = (
                        s.resolved["products"][s.active_index]["label"]
                        + " / PLACE INTO "
                        + s.resolved["products"][s.active_index]["slot"]
                        if s.resolved.get("products")
                        else "FILTERS / PLACE INTO BAY B"
                    )
                    self.transition("lower")
            elif self.phase == "lower":
                if o["shelf_support_N"] < 1.5:
                    if o["bounds_min_m"][2] < s.target_floor - 0.001:
                        raise RuntimeError(
                            "Original carton envelope below tray floor before native support"
                        )
                    self.lower_bias = max(-0.006, self.lower_bias - 0.002 / CONTROL_HZ)
                self.move_pair(
                    {side: p + [0, 0, self.lower_bias] for side, p in self.shelf_goals.items()},
                    0.025,
                )
                if o["shelf_support_N"] > 1.5:
                    self.release_origins = {
                        side: s.dual.tool_world(side)[0].copy() for side in ["left", "right"]
                    }
                    self.transition("release")
            elif self.phase == "release":
                goals = {
                    side: p + [(-0.045 if side == "left" else 0.045), 0, 0]
                    for side, p in self.release_origins.items()
                }
                if self.move_pair(goals, 0.04):
                    self.since = None
                    self.transition("settle")
            elif self.phase == "settle":
                valid = (
                    (o["shelf_support_N"] > 2.0 or o["shelf_touching"])
                    and abs(o["bounds_min_m"][2] - s.target_floor) < 0.001
                    and np.all(np.array(o["bounds_min_m"][:2]) >= s.destination_bounds[0])
                    and np.all(np.array(o["bounds_max_m"][:2]) <= s.destination_bounds[1])
                    and max(o["hand_forces_N"].values()) < 0.01
                    and np.linalg.norm(o["linear_velocity"]) < 0.012
                    and np.linalg.norm(o["angular_velocity"]) < 0.1
                )
                self.since = (self.since if self.since is not None else t) if valid else None
                if self.since is not None and t - self.since > 0.5:
                    self.complete = True
                    s.manipulation_success = s.physical_completed = True
                    s.events[self.key("released_correct_shelf_retention_s")] = t
                    s.cue_state = (
                        s.resolved["products"][s.active_index]["slot"]
                        if s.resolved.get("products")
                        else "BAY B"
                    ) + " PLACED / MOBILE TRANSFER PENDING"
                    self.transition("complete")
            if t - self.entered > 18:
                raise RuntimeError("Bimanual timeout " + self.phase)
        except RuntimeError as exc:
            self.failure = str(exc)
            print("FAILURE", self.failure, flush=True)


def resolve_putaway(seed=0, *, layout=False, timing=False, physical=False):
    d = resolve_single_putaway(seed, layout=layout, timing=timing, physical=physical)
    jitter = np.asarray(d["carton_xy_jitter_m"])
    floor = 0.21182544341264272
    slots = {
        "A": dict(
            label="BRAKE KITS / A",
            slot="A-01",
            size_m=[0.28, 0.28, 0.14],
            destination_center_xy_m=[-0.08, 1.64],
            destination_bounds_xy_m=[[-0.25, 1.49], [0.09, 2.01]],
        ),
        "B": dict(
            label="FILTERS / B",
            slot="B-01",
            source_clear_x_shift_m=0.0,
            source_clear_y_m=1.36,
            lift_height_m=0.32,
            minimum_source_lift_m=0.29,
            size_m=[0.28, 0.33, 0.32],
            destination_center_xy_m=[0.32, 1.66],
            destination_bounds_xy_m=[[0.15, 1.49], [0.49, 2.01]],
        ),
    }
    order = ["A", "B"]
    if layout:
        order = (
            np.random.default_rng(np.random.SeedSequence(seed).spawn(4)[3])
            .permutation(order)
            .tolist()
        )
    products = []
    for i, sku in enumerate(order):
        source_floor = floor + (slots[order[1]]["size_m"][2] + 0.002 if i == 0 else 0)
        products.append(
            dict(
                id=i,
                sku=sku,
                **slots[sku],
                source_floor_m=source_floor,
                source_center_m=[
                    0.12 + jitter[0],
                    0.985 + jitter[1],
                    source_floor + slots[sku]["size_m"][2] / 2 + 0.002,
                ],
            )
        )
    d.update(
        products=products,
        source_center_xy_m=[0.12, 0.985],
        source_floor_m=products[0]["source_floor_m"],
        source_label="MIXED A/B STOCK / LOCAL PICK DOCK",
        mounts_m=dict(left=[-0.46, 1.37, 0.52], right=[0.70, 1.37, 0.52]),
        destination_center_xy_m=products[0]["destination_center_xy_m"],
        destination_bounds_xy_m=products[0]["destination_bounds_xy_m"],
        lift_height_m=0.055,
        minimum_source_lift_m=0.04,
        source_clear_y_m=1.36,
        operation_required_boxes=2,
        runtime_joint_velocity_limit_rad_s=0.70,
        empty_initial_clearance_z_m=0.70,
        empty_joint_waypoints_rad=[1.57, 2.4, -1.5, 0.0, 0.0],
        empty_joint_speed_rad_s=0.60,
        operating_mode="two_sku_fixed_dock_component",
        sku_order_sampling="SeedSequence child3 permutation when layout randomization enabled; independent of timing/mass streams.",
        mounting_assumption="Complete original X5s on520mm fixed stands at1160mm spacing; same140x160mm feet. Existing pallet/tray staged under two actually stacked original cartons. No base motion.",
        scene_adaptation="Original central rack reused at1400mm width rather than900mm, with distinct A-01/B-01 locations; reserve racks shifted200mm outward. Existing carton asset reused as compact280x280x140mm A/brake-kit package and tall280x330x320mm B/filter package, with matching green/blue printed labels. Short A package leaves native wrist clearance beside tall B. No new product mesh, rack cuts or disabled contacts.",
        scope="Continuous two-SKU local pallet-to-correct-labelled-shelf operation, native grasp/support/release and visible0/2->2/2 count. Required full3boxes90s and upstream mobile delivery remain uncredited; no mobile base invented.",
    )
    d["bounds"]["sku_orders"] = [["A", "B"], ["B", "A"]]
    d.pop("sha256", None)
    d["sha256"] = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
    return d


class PutawayARXController:
    """Serial real carton operations with a collision-checked empty return corridor."""

    def __init__(self, scene, mode):
        self.s, self.mode = scene, mode
        self.operation = PutawayArmOperation(scene, mode)
        self.phase, self.failure, self.complete = "sku0:preposition", None, False
        self.return_phase = None
        self.return_entered = None
        self.return_origins = None

    def step(self, observation):
        if self.complete or self.failure or self.mode in ["absent", "passive"]:
            return
        s, t = self.s, observation["time_s"]
        if t > s.resolved["budget_s"]:
            self.failure = "Operation incomplete by original90s budget"
            return
        if observation["unexpected_contacts"]:
            self.failure = "Unexpected native robot contact"
            return
        if self.return_phase is not None:
            try:
                self.step_return(observation)
            except RuntimeError as exc:
                self.failure = str(exc)
            return
        self.operation.step(observation)
        self.phase = f"sku{s.active_index}:" + self.operation.phase
        if self.operation.failure:
            self.failure = self.operation.failure
            return
        if not self.operation.complete:
            return
        s.placed.add(s.active_index)
        if hasattr(s, "count_display"):
            s.count_display.set(str(len(s.placed)))
        s.events[f"{s.active_index}_correct_slot_credit_s"] = t
        if len(s.placed) == len(s.boxes):
            if s.resolved.get("products") and not all(s.valid_product(i) for i in s.placed):
                self.failure = "A credited carton is not actually retained in its correct slot"
                s.physical_completed = s.manipulation_success = False
                return
            self.complete = True
            s.physical_completed = s.manipulation_success = True
            s.cue_state = "A/B CORRECTLY SHELVED / MOBILE PENDING"
            s.events["all_operation_boxes_placed_s"] = t
            return
        s.physical_completed = s.manipulation_success = False
        self.return_origins = {
            side: s.dual.tool_world(side)[0].copy() for side in ["left", "right"]
        }
        self.return_phase, self.return_entered = "raise", t
        s.events["empty_return_started_s"] = t
