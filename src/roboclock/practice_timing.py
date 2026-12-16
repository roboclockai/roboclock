"""Offline diagnostics for the Easy timing audit.

These calculations access evaluator state. They must stay out of observations,
teleoperation status messages and browser recordings.
"""

import math

from roboclock.evaluation import throughput


def golden_band(spec):
    """Total pan contact seconds at the two scored doneness thresholds."""
    return tuple(-spec.tau * math.log1p(-x) / spec.time_scale for x in spec.band)


def batch_limit(domain, key, spec):
    ref = throughput.oracle_time(domain, key, getattr(spec, "num_samples", None))
    return throughput.budgets(ref, easy_task=(domain, key))["easy"], getattr(spec, "timing", {}).get("time_origin", 0.0)


def instruction(domain, key, task, original):
    """Keep the scene's seed-specific targets, and state the scored timing rule."""
    spec = task.spec
    if (domain, key) in throughput.ORACLE_TIMES:
        budget, origin = batch_limit(domain, key, spec)
        start = f"after {origin:g} s of preparation" if origin else "from Start"
        if (domain, key) == ("household", "C2"):
            original = (
                f"Stop pouring and hold each level in range for {spec.settle_s:g} s. {original}"
            )
        return f"Finish the whole batch within {budget:g} s {start}. {original}"
    if domain == "lab":
        if key in ("A1", "A2", "A4"):
            return (
                f"Close at or above {task.minimum_volume:g} mL and below {task.maximum_volume:g} mL. "
                f"Keep closed for {task.completion_dwell:g} s. At full flow the target band lasts "
                f"{spec.valid_end - spec.valid_start:g} s. {original}"
            )
        if key == "A3":
            times = ", ".join(f"F{i} {a:g}–{b:g}" for i, (a, b) in enumerate(task.intervals, 1))
            return (f"Collection times in seconds from Start are {times}. "
                    f"Total gap allowed per fraction is {task.gap_limit:g} s. {original}")
        if key in ("A5", "A6"):
            event = "start the lift" if key == "A5" else "clear the first bath"
            goal = "the film reel by its spindle" if key == "A5" else "the capped tube"
            pools = ("STOP BATH", "FIXER") if key == "A5" else ("warm bath", "ice bucket")
            return (
                f"Grasp {goal} and fully immerse it in the {pools[0]} by {task.loading_limit:g} s. "
                f"The display counts down {task.duration:g} s. The accepted time to "
                f"{event} is {task.duration - task.early_tolerance:g}–{task.duration + task.tolerance:g} s "
                f"after immersion. From that action you have {task.transfer_limit:g} s to release it "
                f"on the support in the {pools[1]} and let it settle for 0.25 s."
            )
        if key == "B1":
            return (
                f"{task.instruction} Wait for the alarm before grasping or moving the beaker. "
                f"Complete a {task.isolation_dwell:g} s lift hold before {spec.max_latency:g} s "
                f"and finish placement by {spec.transfer_deadline:g} s, both from the alarm."
            )
        if key in ("B2", "B3"):
            cue = (
                "the round status LED turns red"
                if key == "B2"
                else "the wheel stops and the STATE lamp turns red"
            )
            return (
                f"Wait until {cue}. Do not grasp or disconnect early. Open the switch at least "
                f"35 degrees under contact for 0.025 s to isolate power before "
                f"{spec.max_latency:g} s have elapsed from the cue. Keep it isolated for 0.6 s."
            )
        if key == "B4":
            return (
                "You may hover beforehand. Do not touch the loose tube until STATE turns red at "
                f"32 degrees of tilt. Select the tube in a camera view to enable Grasp. Before "
                f"{spec.max_latency:g} s have elapsed from red, lift it free, with its base at least "
                f"2 cm above the rim and tilt below 0.30 rad (about 17 degrees), and hold for 0.15 s. "
                f"Losing {task.liquid.spill_limit_ml:g} mL ends the attempt immediately."
            )
        cues = {
            "B5": (
                "the freezer door springs open and its alarm LED flashes red",
                "grasp the top handle and latch the door",
            ),
            "B6": (
                "the pressure needle oscillates and the red lamp and amber beacon blink",
                "fully depress the large VENT plunger",
            ),
            "B7": ("LEVEL changes from green to red", "press the hose pinch clamp fully closed"),
        }
        if key in cues:
            cue, action = cues[key]
            if key == "B5":
                tip = "Use Set pivot on the hinge, then select the handle and use Swing."
                stop = "door angle below 2 degrees"
            else:
                tip = "Position the gripper above the button, then press on cue."
                stop = "at least 16 mm of travel"
            return (
                f"You may hover without touching. When {cue}, {action}. "
                f"Reach the stop ({stop}) and maintain contact there for 0.05 s before "
                f"{spec.max_latency:g} s have elapsed from the signal. Keep it secured for 0.20 s. {tip}"
            )
    elif domain == "hospital":
        if key == "A1":
            return f"Open by {spec.max_time:.2f} s. Opening starts the full process window. {original}"
        if key == "A2":
            return f"Scored from {task.scoring_start:.2f} to {task.scoring_end:.2f} s. {original}"
        if key == "A3":
            return f"One full press per green band. Release between presses. {original}"
        if key == "B3":
            return f"Both clocks start at the break, after the fall. {original}"
        if key in ("B4", "B6"):
            dwell = task.seat_dwell if key == "B4" else task.secure_dwell
            return f"Release by the deadline and keep stable for {dwell:g} s to confirm. {original}"
    elif domain == "household":
        if key == "A1":
            low, high = spec.band
            return (
                f"Pour {low:g}–{high:g} g from the sugar jar into the tea. The rate varies with tilt "
                f"and fill level. Spilling {spec.spill_limit_g:g} g or moving the glass over "
                f"{spec.max_glass_shift*100:g} cm fails. Set the jar down upright and release for "
                f"{spec.release_dwell:g} s before stirring. Stir two clockwise turns from above "
                f"with the spoon head submerged. Leave the spoon released in its basket for "
                f"{spec.release_dwell:g} s."
            )
        if key == "A2":
            return (
                f"After spin-up expect one cube every {spec.interval_s / spec.time_scale:g} s "
                f"with up to {100 * spec.jitter:g}% variation. Allow {spec.coast_s / spec.time_scale:g} s "
                f"of coasting after release. Let the released glass and ice settle for "
                f"{spec.settle_s:g} s. {original}"
            )
        if key == "A3":
            return (
                f"Only pan contact advances the cooking clock. Reach {spec.flip_angle_deg:g} degrees "
                f"of rotation while golden. "
                f"Leave the pancake settled for {spec.release_dwell:g} s. {original}"
            )
        if key == "A4":
            return (
                f"Flow can continue after tilting back. Allow for {spec.display_lag_s:g} s of scale lag. "
                f"The kettle must be released and flow must stop before settling begins. {original}"
            )
        if key == "B1":
            return f"Overflow can end the attempt before the episode clock expires. {original}"
        if key == "B2":
            return f"Stop for {spec.stop_hold_s:g} s before the edge. The episode limit includes the lift. {original}"
        if key == "B3":
            return (
                f"Leave time for the simulated flame to fade and stay out for "
                f"{spec.observe_out_s:g} s before the episode ends. {original}"
            )
        if key == "C1":
            return f"Late pickups lose timing credit even if served later. {original}"
    elif domain == "industry":
        r = spec.resolved
        if key == "A2":
            lo, hi = r["loading_sector_deg"]
            return (
                f"Begin stable released support at a carrier angle between {lo:g} and {hi:g} degrees. "
                f"{original}"
            )
        if key == "A3":
            return (
                f"Do not touch the housing with the cover before the window opens. "
                f"Begin a stable 0.5 s release inside the window. {original}"
            )
        if key in ("B1", "B2"):
            return f"The {r['confirmation_dwell_s']:g} s confirmation must finish inside the limit. {original}"
        if key == "B3":
            return (
                f"The clock starts when the leading edge enters the zone. Do not touch earlier. "
                f"Stop the whole bearing inside with fingertip contact for {r['arrest_dwell_s']:g} s. "
                f"After release leave it stable in the tray for {r['tray_retention_stability']['dwell_s']:g} s. "
                f"{original}"
            )
    elif domain == "sports":
        timing = spec.timing
        if key == "A1":
            moves = ", then ".join(f"{uci[:2]} to {uci[2:]}" for uci in timing["moves"][1::2])
            return f"WHITE moves {moves}. {original}"
        if key == "A2":
            return f"The flight must finish by {timing['flight_grace']:g} s after the shot clock ends. {original}"
        if key == "B1":
            settings = task.native_config["tasks"]["34"]
            return f"{settings['rounds']} signals, {settings['interval']:g} s apart. {original}"
        if key == "B3":
            w = task.native_config["workflow"]
            return (
                f"Keep the catch stable for {w['catch_dwell']:g} s within the response limit. "
                f"Finish the {w['rack_dwell']:g} s rack hold before {timing['timeout']:g} s from Start. {original}"
            )
        if key == "B4":
            f = task.native_config["freeze"]
            target = (
                "one goal and one red light" if timing.get("short_round")
                else "both goals and at least three red lights"
            )
            return (
                f"By {timing['horizon']:.2f} s complete {target}. "
                f"Stop on every red. The first {f['stable_dwell']:g} s confirms the stop. "
                f"Keep the puck in each goal at rest for {f['goal_dwell']:g} s. {original}"
            )
        if key == "B5":
            settings = task.native_config["tasks"]["32"]
            return (
                f"{settings['rounds']} beats from {settings['first_note']:g} s, "
                f"{settings['interval']:g} s apart. {original}"
            )
        if key == "C3":
            return f"All demands must be on time for timing credit. {original}"
    return original


def remaining(label, end, now, digits=1):
    return f"{label} · {max(0., end - now):.{digits}f}s"


def timer(domain, key, task, now):
    spec = task.spec
    if (domain, key) in throughput.ORACLE_TIMES:
        limit, origin = batch_limit(domain, key, spec)
        if now < origin:
            return remaining("Prepare", origin, now)
        return remaining("Batch", origin + limit, now, 2 if round(limit, 1) != limit else 1)
    if (domain, key) in (("household", "C1"), ("sports", "C3")):
        times = spec.pickups_s if domain == "household" else spec.timing["deadlines"]
        for i, deadline in enumerate(times, 1):
            if now <= deadline:
                return remaining(f"Due {i}/{len(times)}", deadline, now, 2)
        return "All deadlines passed"
    if domain == "lab":
        return lab_timer(key, task, now)
    if domain == "hospital":
        return hospital_timer(key, task, now)
    episode = remaining("Episode", spec.max_time, now)
    if domain == "household":
        if key == "A1":
            if "stirred" in task.events:
                return remaining("Return spoon", spec.max_time, now)
            if "jar_set_down" in task.events:
                return remaining("Stir", spec.max_time, now)
            return f"Sugar · {task.glass_g:.1f} g"
        if key == "A2":
            if "released" in task.events:
                return remaining("Set down", spec.max_time, now)
            if task.pressed:
                return f"Ice · {task.dispensed} dispensed"
        if key == "A3":
            if task.first_side is not None:
                return remaining("Withdraw", spec.max_time, now)
            start, end = golden_band(spec)
            if task.contact_time < start:
                return remaining("Heat", start, task.contact_time)
            if task.contact_time <= end:
                return remaining("Golden", end, task.contact_time)
            return "Past golden band"
        if key == "A4":
            down = task.events.get("kettle_down")
            if down is not None:
                return remaining("Settle", down + spec.settle_s, now)
            return remaining("Set down", spec.budget_s, now)
        if key in ("B1", "B3") and "event" not in task.events:
            return "Await signal"
        if key == "B1":
            return f"Overflow {1000 * task.overflow_l:.0f}/{1000 * spec.fail_overflow_l:g} mL"
        if key == "B2":
            if "released" not in task.events:
                return "Await roll"
            if "crossed_edge" in task.events:
                return "Edge crossed"
            if "stopped" not in task.events:
                return f"Edge · {task.signals['edge_distance'] * 100:.1f} cm"
            return remaining("Lift", spec.max_time, now)
        if key == "B3":
            if task.out_hold.seconds > 0:
                return remaining("Observe", spec.observe_out_s, task.out_hold.seconds)
            return remaining("Fade" if "heat_off" in task.events else "Episode", spec.max_time, now)
    if domain == "industry":
        return industry_timer(key, task, now, episode)
    if domain == "sports":
        return sports_timer(key, task, now, episode)
    return episode


def lab_timer(key, task, now):
    if key in ("A1", "A2", "A4"):
        if task.process_failure:
            return "Over limit"
        if task.stopped_at is not None:
            return "Closed" if task.valid_amount() else "Outside target"
        # Flow is controlled by the handle. Absolute times would become
        # misleading when it is partially open.
        if task.volume >= task.minimum_volume:
            return f"Close · {task.volume:.2f} mL"
        return f"Fill · {task.volume:.2f}/{task.minimum_volume:g} mL"
    if key == "A3":
        for i, (start, end) in enumerate(task.intervals, 1):
            if now < start:
                return remaining(f"Align F{i}", start, now)
            if now < end:
                return remaining(f"Hold F{i}", end, now)
        return remaining("Return", task.spec.max_time, now)
    if key in ("A5", "A6"):
        if task.source_entry_time is None:
            return remaining("Immerse", task.loading_limit, now)
        if task.action_time is not None:
            return remaining("Settle", task.transfer_start + task.transfer_limit, now)
        if now < task.spec.valid_start:
            return remaining("Wait", task.spec.valid_start, now)
        return remaining("Lift" if key == "A5" else "Exit", task.spec.valid_end, now)
    if task.event_time is None:
        return "Await signal"
    if task.action_time is None:
        return remaining("Respond", task.event_time + task.spec.max_latency, now, 2)
    if key == "B1":
        return remaining("Place", task.event_time + task.spec.transfer_deadline, now)
    return "Response registered"


def hospital_timer(key, task, now):
    if key in ("A1", "A2"):
        if task.action_time is not None:
            return "Action registered"
        if key == "A1" and task.open_time is None:
            return remaining("Open · episode", task.spec.max_time, now)
        if now < task.window_open:
            return "Await band" if key == "A1" else "Await END"
        return remaining(
            "Close" if key == "A1" else "Switch", min(task.scoring_end, task.spec.max_time), now, 2
        )
    if key == "A3":
        i = task.current_window(now)
        if i is None or i in task.served:
            return (
                f"Refill · {len(task.served)}/{len(task.windows)}" if task.served else "Await green"
            )
        return remaining(f"Press {i + 1}/{len(task.windows)}", task.windows[i][1], now, 2)
    # The scheduled bottle tip and actual break are separate events.
    if task.event_time is None:
        return (
            "Await signal" if key != "A4" else remaining("Respond", task.spec.response_limit, now)
        )
    if task.action_time is not None:
        return "Action registered"
    if key == "B3" and not task.contained:
        return remaining("Contain", task.event_time + task.containment_limit, now, 2)
    label = "Finish" if key == "B3" else "Respond"
    return remaining(label, task.event_time + task.spec.response_limit, now, 2)


def industry_timer(key, task, now, episode):
    r = task.spec.resolved
    events = task.outcome.get("scene_events", {})
    if key == "A1":
        if "whole_part_exit_s" in events:
            return remaining("Rinse", task.spec.max_time, now)
        start = events.get("plating_started_s")
        if start is None:
            return episode
        if now < start + r["process_min_s"]:
            return remaining("Immerse", start + r["process_min_s"], now, 2)
        return remaining("Exit", start + r["process_max_s"], now, 2)
    if key == "A2":
        angle = getattr(task, "carrier_angle_deg", None)
        if angle is None:
            return episode
        lo, hi = r["loading_sector_deg"]
        # Use measured carrier position. A jam can interrupt nominal rotation.
        return f"{'Release' if lo <= angle <= hi else 'Carrier'} · {angle:.1f}°"
    if key == "A3":
        start = events.get("glue_completed_s")
        if start is None:
            return "Await bead"
        if "seated_release_s" in events:
            return "Check seating"
        lo, hi = r["window_relative_s"]
        if now < start + lo:
            return remaining("Wait", start + lo, now, 2)
        return remaining("Seat", start + hi, now, 2)
    start = events.get({"B1": "leak_onset_s", "B2": "warning_onset_s", "B3": "zone_entry_s"}[key])
    if start is None:
        return "Await signal"
    if "arrest_confirmed_s" in task.outcome.get("measured_events", {}):
        return remaining("Recover", task.spec.max_time, now)
    if "response_s" in events:
        return "Response registered"
    label = "Respond"
    if key == "B3":
        label = "Stop" if getattr(task, "bearing_inside", True) else "Outside / partial"
    return remaining(label, start + r["response_deadline_s"], now, 2)


def sports_timer(key, task, now, episode):
    timing = task.spec.timing
    adapter = task.adapter
    native = getattr(adapter, "t", None)
    if key == "A1":
        if native is None or native.actor != "white":
            return "BLACK moving"
        if native.turn_complete:
            return remaining("Return home", task.spec.max_time, now)
        move = timing["moves"][native.turn_index]
        return remaining(
            f"WHITE {move}",
            min(native.clock_start + timing["clock_deadline"], task.spec.max_time),
            now,
            2,
        )
    if key == "A2":
        if now < timing["shot_start"]:
            return "Await READY"
        end = timing["shot_start"] + timing["shot_clock"]
        if native is not None and native.release is not None:
            return remaining("Flight", end + timing["flight_grace"], now)
        return remaining("Release", end, now, 2)
    if key == "B1":
        moles = getattr(adapter, "native", None)
        i = getattr(moles, "current_index", None)
        if i is None or i not in moles.mole_up_times or i in moles.correct:
            return "Await signal"
        if not moles.events[i]["valid"]:
            return "Skip red"
        return remaining("Hit", moles.mole_up_times[i] + timing["deadline"], now, 2)
    if key == "B2":
        if native is not None:
            from roboclock.envs.sports.arena.boxing import next_strike

            if native.pending_guard:
                return remaining(
                    "Guard", min(native.pending_guard.values()) + timing["guard_deadline"], now, 2
                )
            strike = next_strike(native, now)
            if strike is not None:
                return remaining("Hit", strike[3] + timing["cue_response"], now, 2)
        return "Await GO"
    if key == "B3":
        if native is None or native.event_time is None:
            return "Await descent"
        if native.catch_time is None:
            return remaining("Catch", native.event_time + timing["catch_deadline"], now, 2)
        return remaining("Rerack", timing["timeout"], now)
    if key == "B4":
        if native is not None and native.active_red is not None:
            last = native.reactions[-1]
            if last["stop_time"] is not None:
                return "Hold still"
            return remaining("Stop", last["event_time"] + timing["response_limit"], now, 2)
        return remaining("Play", timing["horizon"], now)
    if key == "B5":
        settings = task.native_config["tasks"]["32"]
        for i in range(settings["rounds"]):
            beat = timing["first_note"] + i * settings["interval"]
            if now < beat - timing["note_window"]:
                return remaining(f"Beat {i+1} opens", beat - timing["note_window"], now)
            if now <= beat + timing["note_window"]:
                return remaining(f"Beat {i+1} ends", beat + timing["note_window"], now)
        return "Notes finished"
    return episode
