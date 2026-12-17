"""Legal alternating moves, released placement and physical clock handoffs."""

import numpy as np

from roboclock.envs.chess.rules import Operation, physical_plan
from roboclock.envs.sports.arcade.chess_backend import MeshChessTask

# The side the environment plays (the policy plays WHITE). It gets the turn only when
# WHITE's arm is back at its waiting pose, and that return has no time limit, so its
# deadline counts from the handoff: the time WHITE takes to hand over is not BLACK's
# lateness and is never booked as a missed deadline. WHITE's own deadline still counts
# from BLACK's press, as its instruction says.
ENVIRONMENT_ACTOR = "black"


class DuelTask(MeshChessTask):
    def __init__(self, difficulty, seed, config):
        super().__init__(difficulty, seed, config)
        self.sequence = config["duel"]["moves"]
        self.locations = {name: name[6:] for name in self.initial_symbols}
        self.turn_index = 0
        self.turn_results = []
        self.last_press = None
        self.turn_complete = False
        self.done = False
        self.begin_turn()

    batch_checks = False

    def begin_turn(self):
        self._placement_geometry = self._stationary_positions = None
        self.move = self.board.parse_uci(self.sequence[self.turn_index])
        self.san = self.board.san(self.move)
        operations, _ = physical_plan(self.board, self.move)
        by_square = {square: name for name, square in self.locations.items() if square != "capture"}
        self.operations = [
            Operation(by_square[op.piece[6:]], op.destination, op.kind) for op in operations
        ]
        moving = {op.piece for op in self.operations}
        self.stationary = {
            name: self.position(square) for name, square in self.locations.items() if name not in moving
        }
        # Test the moved pieces first so an unfinished move short-circuits quickly.
        self.placement_order = [op.piece for op in self.operations] + list(self.stationary)
        self.expected = dict(self.locations)
        for op in self.operations:
            self.expected[op.piece] = op.destination
        self.actor = "white" if self.board.turn else "black"
        self.opponent_time = self.last_press if self.last_press is not None else 0.0
        # When this turn's deadline starts counting (see ENVIRONMENT_ACTOR).
        self.clock_start = self.time if self.actor == ENVIRONMENT_ACTOR else self.opponent_time
        self.turn_complete = False
        self.placement_valid = False
        self.placement_time = None
        self._settled = self._press_dwell = 0.0
        self._previous_pressed = False
        self.grasped = set()
        self.turn_violations = []
        self.event(
            "turn_start",
            actor=self.actor,
            uci=self.move.uci(),
            deadline=self.clock_start + self.spec.deadline,
        )

    def violation(self, name):
        if name not in self.turn_violations:
            self.turn_violations.append(name)
            self.violations.append(f"{self.turn_index}:{name}")
            self.event(name, actor=self.actor)

    def pieces_placed(self, objects):
        if not self.batch_checks:
            return all(self.located(n, objects[n]) for n in self.placement_order)
        # Same cylinder, mesh and motion limits as MeshChessTask.located, for
        # all 32 pieces on every tick of the placement and handoff dwells.
        pieces = [objects[n] for n in self.placement_order]
        if not all(o["supported"] and not o["robot_contact"] for o in pieces):
            return False
        scene, physics = self.config["scene"], self.config["physics"]
        if self._placement_geometry is None:
            squares = [self.expected[n] for n in self.placement_order]
            targets = np.array([self.position(square) for square in squares])
            half = np.array(
                [0.0475 if s == "capture" else scene["square_size"] / 2 for s in squares]
            )[:, None]
            sizes = np.array([self.piece_envelopes[n]["size"] for n in self.placement_order])
            self._placement_geometry = targets, half, sizes
        targets, half, sizes = self._placement_geometry
        for key, limit in (
            ("velocity", "max_linear_speed"),
            ("angular_velocity", "max_angular_speed"),
        ):
            if not (np.linalg.norm([o[key] for o in pieces], axis=1) <= physics[limit]).all():
                return False
        pos = np.array([o["position"] for o in pieces])
        q = np.array([o["orientation"] for o in pieces])
        w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
        axis = np.column_stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)))
        if not (np.arccos(np.clip(axis[:, 2], -1, 1)) <= physics["max_tilt"]).all():
            return False
        height = scene["piece_height"]
        extents = scene["piece_radius"] * np.sqrt(np.maximum(0, 1 - axis**2)) + height / 2 * np.abs(
            axis
        )
        delta = pos - targets
        if not (
            (np.abs(delta[:, 2]) <= 0.004).all()
            and (np.abs(delta[:, :2]) <= half - extents[:, :2] - 0.001).all()
        ):
            return False
        # Project the oriented mesh bounding boxes onto the board.
        rx = np.column_stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z)))
        ry = np.column_stack((2 * (x * y - w * z), 1 - 2 * (x * x + z * z)))
        radii = (
            np.abs(rx) * sizes[:, :1]
            + np.abs(ry) * sizes[:, 1:2]
            + np.abs(axis[:, :2]) * sizes[:, 2:]
        ) / 2
        center = delta[:, :2] + axis[:, :2] * (sizes[:, 2:] - height) / 2
        return bool((np.abs(center) + radii <= half - 0.001).all())

    def observe_duel(self, states, dt):
        self.time += dt
        if self.done:
            return
        state = states[self.actor]
        objects = state["objects"]
        if self.batch_checks and objects.keys() == self.expected.keys():
            if self._stationary_positions is None:
                self._stationary_positions = np.array(list(self.stationary.values()))
            poses = [
                o[key]
                for o in objects.values()
                for key in ("position", "velocity", "orientation", "angular_velocity")
            ]
            if not np.isfinite(np.concatenate(poses)).all() or any(
                o["position"][2] < 0.72 for o in objects.values()
            ):
                self.violation("invalid_or_dropped_piece")
                self.done = True
                return
            self.grasped.update(name for name, o in objects.items() if o["grasped"])
            delta = (
                np.array([objects[n]["position"] for n in self.stationary])
                - self._stationary_positions
            )
            if np.any(np.linalg.norm(delta, axis=1) > 0.012):
                self.violation("unrelated_piece_moved")
        else:
            for name, obj in state["objects"].items():
                if (
                    not np.isfinite(
                        np.concatenate(
                            (
                                obj["position"],
                                obj["velocity"],
                                obj["orientation"],
                                obj["angular_velocity"],
                            )
                        )
                    ).all()
                    or obj["position"][2] < 0.72
                ):
                    self.violation("invalid_or_dropped_piece")
                    self.done = True
                    return
                if obj["grasped"]:
                    self.grasped.add(name)
                if (
                    name in self.stationary
                    and np.linalg.norm(obj["position"] - self.stationary[name]) > 0.012
                ):
                    self.violation("unrelated_piece_moved")
        if self.turn_complete:
            if set(state["objects"]) != set(self.expected) or not self.pieces_placed(
                state["objects"]
            ):
                self.violation("placement_lost_after_clock")
            return
        candidate = (
            set(state["objects"]) == set(self.expected)
            and all(op.piece in self.grasped for op in self.operations)
            and self.pieces_placed(state["objects"])
        )
        self._settled = self._settled + dt if candidate else 0
        self.placement_valid = self._settled >= self.config["physics"]["placement_dwell"]
        if self.placement_valid and self.placement_time is None:
            self.placement_time = self.time
            self.event("legal_move_placed", actor=self.actor, uci=self.move.uci())
        if state["opponent_robot_contact"]:
            self.violation("wrong_clock_button")
        pressed = state["robot_pressed"]
        if pressed and not self._previous_pressed:
            self._press_start = self.time
            if not self.placement_valid:
                self.violation("clock_before_placement")
        self._previous_pressed = pressed
        self._press_dwell = self._press_dwell + dt if pressed else 0
        if self._press_dwell >= self.config["physics"]["button_dwell"]:
            physical = bool(self.placement_valid and self.placement_time < self._press_start)
            latency = self._press_start - self.opponent_time
            # The first black turn establishes the first actual opponent clock event.
            timed = bool(
                self.last_press is None
                or self._press_start - self.clock_start <= self.spec.deadline + 1e-9
            )
            if not timed:
                self.violation("deadline_missed")
            result = dict(
                actor=self.actor,
                move=self.move.uci(),
                san=self.san,
                placement_time=self.placement_time,
                press_time=self._press_start,
                opponent_press_time=self.last_press,
                clock_start=self.clock_start,
                latency=latency,
                deadline=self.spec.deadline,
                physical_success=physical,
                temporal_success=timed,
                success=physical and timed and not self.turn_violations,
                violations=self.turn_violations.copy(),
            )
            self.turn_results.append(result)
            self.event("clock_handoff", **result)
            if not physical:
                self.done = True
                return
            self.board.push(self.move)
            self.locations = dict(self.expected)
            self.last_press = self._press_start
            self.turn_complete = True
        if self.time > self.config["duel"]["max_time"]:
            self.violation("episode_timeout")
            self.done = True

    def result(self):
        complete = len(self.turn_results) == len(self.sequence)
        return dict(
            task="A1",
            variant="duel",
            full_episode=self.done,
            sim_time=self.time,
            physical_success=complete and all(r["physical_success"] for r in self.turn_results),
            temporal_success=complete and all(r["temporal_success"] for r in self.turn_results),
            success=complete
            and all(r["success"] for r in self.turn_results)
            and not self.violations,
            turns=self.turn_results,
            events=self.event_log,
            failures=self.violations,
            final_fen=self.board.fen(),
        )
