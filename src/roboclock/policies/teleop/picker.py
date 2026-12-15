"""Task selection for interactive sessions, independent of fixed evaluation plans."""

from roboclock.envs.registry import get_environment
from roboclock.tasks.registry import task_registry

DOMAINS = {
    "lab": "Laboratory",
    "hospital": "Healthcare",
    "household": "Household",
    "industry": "Industry",
    "sports": "Sports & Games",
}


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
    difficulty, seed = data.get("difficulty"), data.get("seed")
    if not isinstance(domain, str) or domain not in options:
        raise ValueError("Unknown domain.")
    if not isinstance(task, str) or task not in options[domain]["tasks"]:
        raise ValueError("Unknown task.")
    if difficulty not in options[domain]["difficulties"]:
        raise ValueError("Unknown difficulty.")
    if type(seed) is not int or not 0 <= seed <= 2147483647:
        raise ValueError("Seed must be an integer between 0 and 2147483647.")
    return dict(domain=domain, task=task, difficulty=difficulty, seed=seed)
