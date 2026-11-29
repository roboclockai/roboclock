"""Normalize recorded hospital result rows: each row gets its registered task's ID as
``benchmark_id`` (the data folders use the env task IDs)."""

from roboclock.envs.hospital.tasks.registry import TASKS


def normalize(document: dict) -> dict | None:
    row = document.get("metrics", document)
    if not isinstance(row, dict) or not {"task_id", "task_success"} <= row.keys():
        return None
    row = dict(row)
    task_id, name = str(row["task_id"]), row.get("task_name")
    if task_id in TASKS and name in (None, TASKS[task_id].name):
        row["benchmark_id"] = task_id
    else:
        raise ValueError(f"hospital result {task_id}/{name} matches no registered task")
    return row
