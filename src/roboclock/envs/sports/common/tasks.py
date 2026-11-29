"""Physical and temporal scoring shared by the arcade tasks (B1 moles, B5 taiko)."""

from dataclasses import dataclass

import numpy as np

from roboclock.envs.sports.common.layout import make_layout
from roboclock.physics.geometry import rotation_matrix, upright_error


@dataclass(frozen=True)
class EpisodeSpec:
    task_id: str
    difficulty: str
    seed: int
    max_time: float
    limits: dict
    events: tuple


class SportsTask:
    discipline = "sports"
    category = "event_reactive"
    task_id = ""
    name = ""

    def __init__(self, difficulty, seed, config):
        self.config = config
        self.settings = config["tasks"][self.task_id]
        self.limits = config["difficulties"][difficulty].copy()
        self.layout = make_layout(self.task_id, seed, config)
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(self.task_id), 31]))
        self.events = self.schedule(rng)
        self.spec = EpisodeSpec(
            self.task_id,
            difficulty,
            seed,
            self.settings["max_time"],
            self.limits,
            tuple(self.events),
        )
        self.time = 0.0
        self.steps = self.action_count = self.collision_count = 0
        self.event_log = []
        self.violations = []
        self.physical_failures = []
        self.correct = set()
        self.attempted = set()
        self.dwell = {}
        self.grasped = set()
        self.touched = set()
        self.presses = {}
        self.rises = set()
        self._pressed = {}
        self._press_dwell = {}
        self._release_dwell = {}
        self._armed = {}
        self.goal_achieved = False
        self._terminated = False
        self.completion_time = None
        self.action_time = None
        self.event_time = None
        self.previous = None
        self.phase = "waiting"
        self.commands = []
        self.current_index = None
        self.mole_up_times = {}
        self.red_seen = False
        self.red_stopped = False
        self.red_start = None
        self.lift_time = self.down_time = self.lower_time = None
        self.hold_anchor = None
        self.card_index = 0
        self.bell_attempts = 0
        self.admitted = set()
        self.launched = set()
        self.exited = set()
        self.shots_due = 0
        self.residents = set()
        self.max_occupancy = 0
        self.occupancy = 0
        self.deadline_checked = False
        self._logged_events = set()
        self.hold_progress = {}
        self.trace_state = {}

    def schedule(self, rng):
        return []

    def event(self, name, **data):
        self.event_log.append({"time": self.time, "type": name, **data})

    def violation(self, name):
        if name not in self.violations:
            self.violations.append(name)
            self.event(name)

    def success(self, index):
        if index not in self.correct:
            self.correct.add(index)
            self.event("operation_complete", index=index)
            if self.action_time is None:
                self.action_time = self.time

    def stable(self, obj, name=None):
        p = self.config["physics"]
        pose_valid = (
            abs(rotation_matrix(obj["orientation"])[2, 1]) <= np.sin(p["max_tilt"])
            if name == "dumbbell"
            else upright_error(obj["orientation"]) <= p["max_tilt"]
        )
        return (
            obj["supported"]
            and not obj["robot_contact"]
            and np.linalg.norm(obj["velocity"]) <= p["max_linear_speed"]
            and np.linalg.norm(obj["angular_velocity"]) <= p["max_angular_speed"]
            and pose_valid
        )

    def placed(self, name, target, state, dt, tolerance=0.014):
        obj = state["objects"][name]
        valid = (
            name in self.grasped
            and self.stable(obj, name)
            and np.linalg.norm(obj["position"] - np.asarray(target)) <= tolerance
        )
        key = (name, tuple(target))
        self.dwell[key] = self.dwell.get(key, 0.0) + dt if valid else 0.0
        return self.dwell[key] + 1e-9 >= self.config["physics"]["placement_dwell"]

    def observe(self, state, dt):
        self.time += dt
        self.steps += 1
        self.rises = set()
        for name, obj in state["objects"].items():
            finite = np.all(
                np.isfinite(
                    np.r_[
                        obj["position"],
                        obj["orientation"],
                        obj["velocity"],
                        obj["angular_velocity"],
                    ]
                )
            )
            if not finite:
                if "nonfinite" not in self.physical_failures:
                    self.physical_failures.append("nonfinite")
                self._terminated = True
            if obj["grasped"]:
                self.grasped.add(name)
            if obj["robot_contact"]:
                self.touched.add(name)
            if (
                obj["position"][2] < self.config["scene"]["table_height"] - 0.08
                and name not in self.launched
            ):
                failure = f"drop:{name}"
                if failure not in self.physical_failures:
                    self.physical_failures.append(failure)
                    self.event("drop", object=name)
        for name, control in state["controls"].items():
            active = control["activated"]
            self._release_dwell[name] = 0.0 if active else self._release_dwell.get(name, 0.0) + dt
            if self._release_dwell[name] >= 0.10:
                self._armed[name] = True
            self._press_dwell[name] = self._press_dwell.get(name, 0.0) + dt if active else 0.0
            pressed = self._press_dwell[name] + 1e-9 >= self.config["physics"]["button_dwell"]
            if pressed and not self._pressed.get(name, False) and self._armed.get(name, True):
                self._armed[name] = False
                self.rises.add(name)
                self.presses[name] = self.time - self._press_dwell[name] + dt
                self.event("control_actuated", control=name, onset=self.presses[name])
            self._pressed[name] = pressed
        self.evaluate(state, dt)
        if self.physical_success and self.completion_time is None:
            self.completion_time = self.time
        self.previous = state

    def evaluate(self, state, dt):
        raise NotImplementedError

    @property
    def physical_success(self):
        return bool(self.goal_achieved and not self.physical_failures and self.collision_count == 0)

    @property
    def temporal_success(self):
        return bool(self.goal_achieved and not self.violations)

    @property
    def joint_success(self):
        return self.physical_success and self.temporal_success

    @property
    def terminated(self):
        if self.category == "throughput":
            return self._terminated
        return self._terminated or self.goal_achieved or bool(self.physical_failures)

    def gen_instruction(self):
        return self.name.replace("_", " ")

    def display(self):
        return self.phase.upper(), [0.15, 0.4, 0.9]

    def metrics(self):
        failures = self.physical_failures.copy()
        if self.collision_count > 0 and "arm_collision" not in failures:
            failures.append("arm_collision")
        count = len(self.correct)
        denominator = self.spec.max_time if self.category == "throughput" else max(self.time, 1e-9)
        return {
            "task_id": self.task_id,
            "task_name": self.name,
            "difficulty": self.spec.difficulty,
            "seed": self.spec.seed,
            "category": self.category,
            "task_success": self.physical_success,
            "manipulation_success": self.physical_success,
            "temporal_success": self.temporal_success,
            "joint_success": self.joint_success,
            "completion_time": self.completion_time,
            "temporal_violations": self.violations.copy(),
            "physical_failures": failures,
            "correct_operations": count,
            "attempted_operations": len(self.attempted),
            "operations_per_minute": 60 * count / denominator,
            "accuracy": count / max(1, count, len(self.attempted)),
            "elapsed_time": self.time,
            "number_of_actions": self.action_count,
            "collision_count": self.collision_count,
            "reaction_latency": None
            if self.action_time is None or self.event_time is None
            else self.action_time - self.event_time,
            "deadline_missed": any("late" in s or "miss" in s for s in self.violations),
            "phase": self.phase,
            "full_budget": self.time >= self.spec.max_time - 1e-8,
            "balls_admitted": len(self.admitted),
            "balls_fired": len(self.exited),
            "shots_due": self.shots_due,
            "max_hopper_occupancy": self.max_occupancy,
        }


class WhackMoles(SportsTask):
    task_id = "34"
    name = "whack_valid_moles_skip_decoys"

    def schedule(self, rng):
        # Shuffled bags cover all nine holes without a predictable spatial sweep.
        rounds = self.settings["rounds"]
        holes = []
        while len(holes) < rounds:
            holes.extend(rng.permutation(9).tolist())
        valid = np.ones(rounds, dtype=bool)
        valid[rng.choice(rounds, max(1, rounds // 3), replace=False)] = False
        # Avoid long stretches with no playable target while retaining random decoys.
        while any(not valid[i : i + 3].any() for i in range(rounds - 2)):
            rng.shuffle(valid)
        return [
            {
                "time": 2.0 + i * self.settings["interval"],
                "control": f"mole_{holes[i]}",
                "valid": bool(valid[i]),
            }
            for i in range(rounds)
        ]

    def mole_active(self, index, time=None):
        time = self.time if time is None else time
        event = self.events[index]
        end = (
            self.mole_up_times[index] + self.limits["deadline"]
            if index in self.mole_up_times
            else event["time"] + self.settings["rise_timeout"]
        )
        return event["time"] <= time < end

    def evaluate(self, state, dt):
        for i, e in enumerate(self.events):
            if i not in self.mole_up_times and self.mole_active(i):
                if state["controls"][e["control"]]["exposed"]:
                    self.mole_up_times[i] = self.time
                    self.event(
                        "mole_up",
                        index=i,
                        control=e["control"],
                        valid=e["valid"],
                        command_time=e["time"],
                    )
            if (
                i not in self.mole_up_times
                and self.time >= e["time"] + self.settings["rise_timeout"]
            ):
                failure = f"mole_failed_to_rise_{i}"
                if failure not in self.physical_failures:
                    self.physical_failures.append(failure)
                    self.event(failure)
        active = [i for i in range(len(self.events)) if self.mole_active(i)]
        self.current_index = active[-1] if active else None
        for name, control in state["controls"].items():
            if control["contact"] and any(
                self.events[i]["control"] == name and not self.events[i]["valid"] for i in active
            ):
                self.violation("decoy_hit")
        for name in self.rises:
            self.attempted.add((self.steps, name))
            i = self.current_index
            if i is None or self.events[i]["control"] != name or i not in self.mole_up_times:
                self.violation("inactive_mole_hit")
            elif not self.events[i]["valid"]:
                self.violation("decoy_hit")
            else:
                latency = self.presses[name] - self.mole_up_times[i]
                if latency >= self.limits["deadline"]:
                    self.violation(f"late_mole_{i}")
                self.success(i)
                self.event("mole_hit", index=i, latency=latency)
        for i, e in enumerate(self.events):
            if (
                e["valid"]
                and i in self.mole_up_times
                and self.time >= self.mole_up_times[i] + self.limits["deadline"]
                and i not in self.correct
            ):
                self.violation(f"missed_mole_{i}")
        last = len(self.events) - 1
        if (
            last in self.mole_up_times
            and self.time >= self.mole_up_times[last] + self.limits["deadline"]
        ):
            self.goal_achieved = len(self.correct) == sum(e["valid"] for e in self.events)
            self._terminated = True
        self.phase = (
            "wait"
            if self.current_index is None
            else "valid"
            if self.events[self.current_index]["valid"]
            else "decoy"
        )

    def gen_instruction(self):
        return f"Hit green moles while up, within {self.limits['deadline']:g} s. Never contact red decoy moles."

    def display(self):
        return self.phase.upper(), [0.9, 0.1, 0.1] if self.phase == "decoy" else [0.1, 0.8, 0.2]
