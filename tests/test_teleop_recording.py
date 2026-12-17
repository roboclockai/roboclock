"""Browser recording archive layout and video completion order."""

import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from roboclock.policies.base import load_policy
from roboclock.policies.teleop import server
from roboclock.policies.teleop.recording import Recording

WEBM = b"\x1a\x45\xdf\xa3"


@pytest.mark.parametrize("result", [
    {"task_success": True, "temporal_success": False, "joint_success": False},
    {"task_success": True, "score": 100},
    None,
])
def test_only_joint_success_passes(tmp_path, result):
    status = dict(episode=1, selection={"domain": "household", "task": "C2"})
    recording = Recording(tmp_path, status)
    recording.finish(dict(status, state="finished", sim_time=30, result=result))
    folder = recording.folder
    assert folder.parent == tmp_path / "household" / "C2" / "failure" / recording.date
    assert json.loads((folder / "result.json").read_text())["result"] == result
    assert (folder / "actions.jsonl").is_file()


def test_utc_start_date_and_distinct_attempts(tmp_path, monkeypatch):
    before = time.strptime("2026-12-16 23:59:59", "%Y-%m-%d %H:%M:%S")
    after = time.strptime("2026-12-17 00:00:01", "%Y-%m-%d %H:%M:%S")
    monkeypatch.setattr(time, "gmtime", lambda: before)
    status = dict(episode=1, selection={"domain": "sports", "task": "A1"})
    first, second = Recording(tmp_path, status), Recording(tmp_path, status)
    status["selection"]["domain"] = "lab"
    monkeypatch.setattr(time, "gmtime", lambda: after)
    first.append(WEBM)
    assert first.close_video(complete=True)
    for recording in (first, second):
        recording.finish(dict(status, state="finished", sim_time=2, result={"joint_success": True}))
        assert recording.folder.parent == tmp_path / "sports" / "A1" / "success" / "2026-12-16"
        assert recording.folder.name.startswith("20261216-235959-ep001-")
    assert first.folder != second.folder
    second.append(WEBM + b"late")
    assert second.close_video(complete=True)
    assert (first.folder / "page.webm").read_bytes() == WEBM
    assert (second.folder / "page.webm").read_bytes() == WEBM + b"late"


def test_fixed_plan_give_up_keeps_partial_video(tmp_path, monkeypatch):
    offline = server.TeleopServer(offline=True)
    monkeypatch.setattr(server, "_SERVER", offline)
    env = SimpleNamespace(environment_id="industry", task=SimpleNamespace(task_id="B1"),
                          action_space=Mock(), observation_space=Mock())
    monkeypatch.setattr("roboclock.policies.teleop.TeleopPolicy.set_spaces", Mock())
    load_policy("roboclock.policies.teleop:make", env)
    assert not offline.catalog and "selection" not in offline.status
    recording = Recording(tmp_path, {"episode": 2}, offline.fixed_task)
    recording.append(WEBM)
    assert not recording.close_video()
    recording.finish(dict(episode=2, state="restarting", sim_time=10, result=None))
    folder = recording.folder
    assert folder.parent == tmp_path / "industry" / "B1" / "failure" / recording.date
    assert (folder / "page.partial.webm").read_bytes() == WEBM
    assert not (folder / "page.webm").exists()
    assert json.loads((folder / "result.json").read_text())["outcome"] == "gave_up"


def test_invalid_path_components_never_escape_archive(tmp_path):
    status = dict(episode=1, selection={"domain": "..", "task": "/A2"})
    recording = Recording(tmp_path, status)
    recording.finish(dict(status, state="restarting", sim_time=1))
    assert recording.folder.parent == tmp_path / "unknown" / "unknown" / "failure" / recording.date
