"""C2 (48) three-carton operation: resolver, squeeze-force regulation of the two-arm clamp
and the controller's empty-return waypoints. Products remain free bodies.
"""
import hashlib
import json

import numpy as np

from roboclock.envs.rates import CONTROL_HZ

from .putaway_arx_task import (
    PutawayArmOperation as ReviewedArmOperation,
)
from .putaway_arx_task import (
    PutawayARXController as ReviewedPutawayController,
)
from .putaway_arx_task import (
    resolve_putaway as resolve_reviewed_putaway,
)


def resolve_putaway_throughput(seed=0, *, layout=False, timing=False, physical=False, sku_order=False):
    """``sku_order`` permutes the SKU pick order (A, A, B) from its own SeedSequence child.
    It is off in every evaluation, because the scripted oracle is built for A, A, B."""
    d = resolve_reviewed_putaway(seed, layout=layout, timing=timing, physical=physical)
    d.pop('sha256', None)
    jitter = np.asarray(d['carton_xy_jitter_m'])
    # Two brake-kit packages share the A shelf in separate front/back positions.
    # Distinct filters package retains its blue SKU label and taller proportions.
    templates = {'A':dict(label='BRAKE KITS / A',slot='A-01',size_m=[.28,.10,.14],
                          destination_bounds_xy_m=[[-.25,1.49],[.09,2.01]]),
                 'B':dict(label='FILTERS / B',slot='B-01',size_m=[.28,.18,.26],
                          destination_center_xy_m=[.32,1.66],
                          destination_bounds_xy_m=[[.15,1.49],[.49,2.01]])}
    order = ['A','A','B']
    if sku_order:
        order = np.random.default_rng(np.random.SeedSequence(seed).spawn(4)[3]).permutation(order).tolist()
    products=[]
    seen_a=0
    source_y = [1.26, 1.08, .93]
    for index,sku in enumerate(order):
        row=dict(templates[sku])
        floor=.35182544341264272
        if sku=='A':
            row['destination_center_xy_m']=[-.08,1.75 if seen_a==0 else 1.61]
            seen_a+=1
        lift=.10
        products.append(dict(id=index,sku=sku,**row,source_floor_m=floor,
                             source_center_m=[.12+jitter[0],source_y[index]+jitter[1],floor+row['size_m'][2]/2+.002],
                             placement_tool_bias_xy_m=[0., .006] if sku=="B" else [0.,0.],
                             lift_height_m=lift, minimum_source_lift_m=max(.04,lift-.025),
                             source_clear_x_shift_m=0.,source_clear_y_m=1.36,
                             transport_clearance_m=.08 if index==0 else .35182544341264272+.10-d["shelf_support_floor_m"]))
    d.update(mounts_m=dict(left=[-.38,1.36,.36],right=[.62,1.36,.36]),
             transport_clearance_m=.35182544341264272 + .10 - d["shelf_support_floor_m"],
             placement_reference_bias_scope="B lower tool references compensate6mm measured gravity-seating drift in Y; scoring destination and free body pose remain unchanged.",
             transport_strategy="Constant source-lift altitude for front A and B; rear A uses80mm shelf clearance to remain within original reach, then vertical supported lowering.",
             carton_trajectory_speed_m_s=dict(lift=.055, clear_source=.10, transfer_to_shelf=.08, lower=.05),
             bimanual_command_tracking_gate_m=.010, minimum_grasp_hand_N=5.0, target_transport_hand_N=8.0,
             retention_force_upper_N=12.0, retention_outward_limit_m=.006, retention_outward_speed_m_s=.001,
             products=products,source_center_xy_m=[.12,source_y[0]], source_floor_m=products[0]['source_floor_m'],
             destination_center_xy_m=products[0]['destination_center_xy_m'],
             destination_bounds_xy_m=products[0]['destination_bounds_xy_m'],
             operation_required_boxes=3,required_shelved_boxes=3,mobile_base_required=False,
             operating_mode='three_carton_fixed_workcell', component_probe_index=1, component_probe_goal="shelf_arrival", component_preplaced_indices=[],
             grasp_force_profiles=[dict(minimum_N=15., target_N=25., upper_N=None),
                                   dict(minimum_N=5., target_N=8., upper_N=12., carry_target_N=20., carry_upper_N=28.),
                                   dict(minimum_N=8., target_N=12., upper_N=18., carry_target_N=20., carry_upper_N=28.)],
             source_support_raise_m=.14,
             source_support_adaptation='Reuse a second existing pallet underneath the original source pallet/tray; all three separated free cartons rest on the same native flat source floor. This avoids stock interlocking and keeps original ARX reach/caps unchanged.',
             scope='Three free cartons, mixed A/B SKU, native supported correct-shelf placement within90s. Fixed cell; no mobile delivery required per review, October22.',
             scene_adaptation='Same original NVIDIA carton mesh, UVs and native decomposition at declared280x100x140mm A and280x180x260mm B sizes; original shelf intact. A cartons occupy distinct back/front positions in A-01. The taller260mm B/filter package raises its side grasp40mm, providing the original wrist/camera envelope room to withdraw above the140mm A cartons; original product topology, rack and original robot geometry remain intact. Three separated free cartons, picked rear-to-front on the reused original pallet/tray; no source-box nesting or initial product contact.100mm native lift clears the original source tray without crossing unpicked cartons.',
             empty_return_speed_m_s=.16, empty_return_lower_speed_m_s=.12,
             empty_return_waypoint_blend_m=.006, empty_return_inward_shift_m=.05, empty_return_above_z_m=.53, empty_return_raise_z_m=.52,
             mounting_assumption='Original complete fixed X5 arms on360mm stands,1000mm apart atY1.36m; intact pallet/tray and rack; no mobile requirement.',
             return_path='Measured-pose Cartesian raise above original rack front beam, out of shelf, toward stock, then lower. Unchanged joint/effort/velocity caps.')
    d['bounds']['sku_orders']=[['A','B','A'],['A','A','B'],['B','A','A']] if sku_order else [['A','A','B']]
    d['sha256']=hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()
    return d


class ThroughputArmOperation(ReviewedArmOperation):
    def __init__(self, scene, mode):
        super().__init__(scene, mode)
        self.force_limits = scene.resolved["grasp_force_profiles"][scene.active_index]
        self.previous_retention_press = 0.0
        self.minimum_grasp_hand_N = self.force_limits["minimum_N"]
        self.target_transport_hand_N = self.force_limits["target_N"]
    def step(self, observation):
        # Regulate excessive squeeze as well as lost contact. Excessive opposing
        # pressure can saturate the original6Nm wrist drive; hardware caps and
        # native hold/release predicates remain unchanged.
        carrying = self.phase in ["clear_source", "transfer_to_shelf"]
        self.target_transport_hand_N = self.force_limits.get("carry_target_N", self.force_limits["target_N"]) if carrying else self.force_limits["target_N"]
        upper = self.force_limits.get("carry_upper_N", self.force_limits["upper_N"]) if carrying else self.force_limits["upper_N"]
        if self.phase in ["lift", "hold", "clear_source", "transfer_to_shelf"]:
            if upper is not None and min(observation["hand_forces_N"].values()) > upper:
                self.retention_press = max(-self.s.resolved["retention_outward_limit_m"],
                    self.retention_press - self.s.resolved["retention_outward_speed_m_s"] / CONTROL_HZ)
        super().step(observation)
        self.s.controller_debug = dict(phase=self.phase, force_limits=self.force_limits, retention_press_m=self.retention_press,
            arms={side: dict(command=m.command.tolist(), position_integral=m.correction.tolist(),
                             orientation_integral=m.orientation_correction.tolist()) for side,m in self.m.items()})
    def move_pair(self, goals, speed):
        speed = self.s.resolved["carton_trajectory_speed_m_s"].get(self.phase, speed)
        if self.phase == "transfer_to_shelf":
            clearance = self.s.resolved["products"][self.s.active_index]["transport_clearance_m"]
            dz = clearance - self.s.resolved["transport_clearance_m"]
            goals = {side: np.asarray(goal) + [0, 0, dz] for side, goal in goals.items()}
        if self.phase == "lower":
            bias = self.s.resolved["products"][self.s.active_index]["placement_tool_bias_xy_m"]
            goals = {side: np.asarray(goal) + [bias[0], bias[1], 0] for side, goal in goals.items()}
        loaded = self.phase in ["lift", "hold", "clear_source", "transfer_to_shelf", "lower"]
        if not loaded:
            return super().move_pair(goals, speed)
        # Apply the bounded squeeze increment independently of the long carry
        # path fraction. Otherwise a millimetre grip correction is diluted by
        # the remaining300mm translation and cannot recover real clamp force.
        delta_press = self.retention_press - self.previous_retention_press
        for side, sign in [("left", 1), ("right", -1)]:
            self.m[side].command = self.m[side].command + [sign*delta_press, 0, 0]
        self.previous_retention_press = self.retention_press
        goals = {side: np.asarray(goal) + [self.retention_press if side == "left" else -self.retention_press, 0, 0]
                 for side, goal in goals.items()}
        # One shared path fraction keeps the two clamp references together.
        # ArmMotion's independent native-following gates otherwise permit one
        # hand to lead the other during a loaded turn. These are joint-drive
        # references only; the carton and robot poses are never overwritten.
        lag = max(np.linalg.norm(self.s.dual.tool_world(side)[0] - self.m[side].command)
                  for side in ["left", "right"])
        remaining = {side: goals[side] - self.m[side].command for side in ["left", "right"]}
        fraction = min(1.0, speed / CONTROL_HZ / max(max(np.linalg.norm(v) for v in remaining.values()), 1e-12))
        if lag <= self.s.resolved["bimanual_command_tracking_gate_m"]:
            for side in ["left", "right"]:
                self.m[side].command = self.m[side].command + fraction * remaining[side]
        done = []
        for side in ["left", "right"]:
            m = self.m[side]
            m.move(m.command.copy(), 0.0, self.R[side])
            actual, rotation = self.s.dual.tool_world(side)
            from scipy.spatial.transform import Rotation
            done.append(np.linalg.norm(actual - goals[side]) < .003 and
                        np.linalg.norm(m.command - goals[side]) < 1e-5 and
                        Rotation.from_matrix(self.R[side] @ rotation.T).magnitude() < .03)
        return all(done)


class PutawayThroughputController(ReviewedPutawayController):
    def __init__(self, scene, mode):
        self.s, self.mode = scene, mode
        if mode == "grasp":
            scene.activate(scene.resolved["component_probe_index"])
        self.operation = ThroughputArmOperation(scene, mode)
        self.phase, self.failure, self.complete = "sku0:preposition", None, False
        self.return_phase = self.return_entered = self.return_origins = None
    def step(self, o):
        super().step(o)
        goal = self.s.resolved.get("component_probe_goal")
        suffix = {"shelf_arrival":"actual_shelf_transport_arrived_s", "placement":"released_correct_shelf_retention_s"}.get(goal,"hold_pose_validation")
        probe_key = f"{self.s.active_index}_{suffix}"
        if self.mode == "grasp" and probe_key in self.s.events and not self.failure:
            self.complete = True
            self.phase = "native_component_probe_complete"
            return
        if self.complete and not self.failure:
            self.s.success=self.s.final_valid(o)
            self.s.cue_state='SHELVED'
    def empty_waypoint(self, side, goal):
        op, s = self.operation, self.s
        done = op.m[side].move(goal, s.resolved["empty_return_speed_m_s"], op.R[side])
        actual, rotation = s.dual.tool_world(side)
        from scipy.spatial.transform import Rotation
        tolerance = s.resolved["empty_return_waypoint_blend_m"]
        return done or (np.linalg.norm(actual-goal) < tolerance and
            np.linalg.norm(op.m[side].command-goal) < tolerance and
            Rotation.from_matrix(op.R[side]@rotation.T).magnitude()<.03)
