"""Task selection for interactive sessions, independent of fixed evaluation plans."""

from roboclock import practice
from roboclock.envs.registry import get_environment
from roboclock.tasks.registry import task_registry

DOMAINS = {
    "lab": "Laboratory",
    "hospital": "Healthcare",
    "household": "Household",
    "industry": "Industry",
    "sports": "Sports & Games",
}


def observation_hint(selection):
    """Static camera advice only. No task object, measurements or event schedule."""
    hints = {
        ("lab", "A1"): "Read the beaker marks in the wrist view.",
        ("lab", "A2"): "Watch the blue and amber layers at the funnel tip.",
        ("lab", "A3"): "Check the tube opening under the outlet and watch the band color.",
        ("lab", "A4"): "Read the meniscus against the burette marks. Watch the flask for pale pink.",
        ("lab", "B4"): "Watch the STATE light and the tube tilt.",
        ("lab", "B6"): "Watch the needle and warning lights.",
        ("lab", "B7"): "Watch the LEVEL light.",
        ("hospital", "A1"): "Opening starts the fill. Close while the level is in the green band.",
        ("hospital", "A2"): "Find the black selector pointer. Watch BAG 1 for END, then turn to BAG 2.",
        ("hospital", "B4"): "Release the connector and check that it stays seated.",
        ("household", "A3"): "Check that the pancake stays flipped after pulling the turner clear.",
        ("household", "B1"): "Wait for the surge, then move the lever sideways and let go.",
        ("household", "B2"): "Watch which object rolls. Intercept it lower down the ramp and lift gently.",
        ("sports", "B2"): "Wait for GO. Hit the lit pad once, then return the glove to guard.",
        ("sports", "B3"): "Keep both grippers open. Watch for the bar to descend after the stall.",
        ("sports", "B5"): "Follow the drum cues. Lift each stick clear after a strike.",
        ("industry", "B1"): "Wait for the leak, close to the stop, then release the handle.",
        ("household", "A4"): "Read the scale display and watch the stream as you tilt back.",
        ("household", "C2"): "Compare the liquid surface with each glass's fill line.",
    }
    key = selection.get("domain"), selection.get("task")
    if key == ("household", "A1") and selection.get("difficulty") in ("easy", practice.PROFILE):
        return ("Check the mound in the wrist view. You can top up before stirring. "
                "Set the jar upright and release it again after each pour.")
    if key == ("hospital", "B1"):
        return ("Hover keeps the gripper clear. Move to can bump the knob. After LOW SpO2, "
                "use Turn in small steps and check the ball in the wrist view after each turn.")
    if key == ("hospital", "B5"):
        if selection.get("difficulty") == "easy":
            return "Hover with the jaws open. Wait for LOW BP before grasping the trainer."
        return "Wait for LOW BP before touching the injector. Check clearance in the wrist view."
    if key == ("hospital", "A3"):
        return "Hover above the bag during WAIT. Click Press once when SQUEEZE appears. Let the bag refill."
    cue = hints.get(key, "Keep the gripper clear of nearby objects.")
    return f"Move the arm in small steps for a closer wrist view. {cue}"


def hospital_feedback(row):
    """Post-attempt explanations from the evaluator, without live sensor readings."""
    if row.get("joint_success"):
        return ""
    task = row.get("task_id")
    timing = row.get("temporal_violations") or []
    failures = row.get("physical_failures") or []
    reasons = []
    if task == "B1":
        if "early_action" in timing:
            reasons.append("The knob turned before LOW SpO2. Even Move to can bump it.")
        if "flow_overshoot" in failures:
            reasons.append("The float went above the allowed maximum.")
        if "flow_reduced" in failures:
            reasons.append("The float went below the allowed minimum.")
        if row.get("drops"):
            reasons.append("An object was dropped.")
        if "late_response" in timing:
            reasons.append("The response deadline passed before the ball settled.")
        if not row.get("task_success") and not failures and not row.get("drops"):
            if row.get("knob_moved_time") is None:
                reasons.append("No turn registered after the alarm. Follow Hover with Turn.")
            elif row.get("band_entry_time") is None:
                reasons.append("The ball did not reach the green band.")
            else:
                reasons.append("The ball entered the green band but did not stay long enough.")
    elif task == "B5" and "early_action" in timing:
        reasons.append("The trainer was handled too early. Wait for LOW BP before grasping it.")
    elif task == "A2":
        if "early_action" in timing:
            reasons.append("The selector reached BAG 2 too early. Watch for END.")
        if "late_action" in timing:
            reasons.append("The selector reached BAG 2 too late.")
        elif "missed_window" in timing:
            reasons.append("The selector did not reach BAG 2 in time. Check the pointer after turning.")
    elif task == "B4":
        if "early_action" in timing:
            reasons.append("The circuit was touched or moved before DISCONNECT.")
        if "late_response" in timing:
            reasons.append("The connector was not seated, released and stable in time.")
        if "circuit_came_off_again" in failures:
            reasons.append("The connector came off again.")
    elif task == "A4" and row.get("drops"):
        reasons.append("The bag fell. Check the wrist view and the hook before releasing it.")
    elif task == "A3":
        if "early_breath" in timing:
            reasons.append("A squeeze came too early. Wait for SQUEEZE before pressing.")
        if "missed_window" in timing:
            missed = ", ".join(str(i + 1) for i in row.get("windows_missed", ()))
            reasons.append(f"Missed beat(s) {missed}." if missed else "A beat passed without a breath.")
        if "extra_breath" in timing:
            reasons.append("A green band had an extra squeeze.")
    return " ".join(reasons)


class SwitchTask(Exception):
    """Leave an unstarted episode without scoring it."""


def catalog():
    return {
        key: {
            "label": label,
            "difficulties": list(get_environment(key).difficulties),
            "tasks": {k: t.name.replace("_", " ") for k, t in task_registry(key).items()},
        }
        for key, label in DOMAINS.items()
    }


def selection(options, data):
    if not isinstance(data, dict):
        raise ValueError("Choose a task.")
    domain, task = data.get("domain"), data.get("task")
    difficulty, seed = practice.canonical_difficulty(data.get("difficulty")), data.get("seed")
    if not isinstance(domain, str) or domain not in options:
        raise ValueError("Unknown domain.")
    if not isinstance(task, str) or task not in options[domain]["tasks"]:
        raise ValueError("Unknown task.")
    if difficulty not in options[domain]["difficulties"]:
        raise ValueError("Unknown difficulty.")
    if type(seed) is not int or not 0 <= seed <= 2147483647:
        raise ValueError("Seed must be an integer between 0 and 2147483647.")
    return dict(domain=domain, task=task, difficulty=difficulty, seed=seed)
