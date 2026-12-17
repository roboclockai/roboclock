"""One browser-initiated attempt. Only its initiating socket can append video."""

import json
import re
import threading
import time
import uuid
from pathlib import Path


def _component(value):
    return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]+", value) else "unknown"


class Recording:
    def __init__(self, root, status, fixed_task=None):
        started = time.gmtime()
        stamp = time.strftime("%Y%m%d-%H%M%S", started)
        self.date = time.strftime("%Y-%m-%d", started)
        self.root = Path(root)
        self.selection = dict(status.get("selection") or fixed_task or {})
        self.folder = self.root / ".pending" / f"{stamp}-ep{status['episode']:03d}-{uuid.uuid4().hex[:8]}"
        self.folder.mkdir(parents=True, exist_ok=False)
        self.log = (self.folder / "actions.jsonl").open("x", encoding="utf-8")
        self.video = None
        self._video_lock = threading.Lock()
        self.write(event="start", status=status)

    @property
    def relative_path(self):
        return self.folder.relative_to(self.root).as_posix()

    def write(self, **row):
        self.log.write(json.dumps(dict(wall_time=time.time(), **row), ensure_ascii=False) + "\n")
        self.log.flush()

    def finish(self, status):
        outcome = "gave_up" if status["state"] == "restarting" else "finished"
        summary = dict(outcome=outcome, episode=status["episode"], sim_time=status["sim_time"],
                       result=status.get("result"), instruction=status.get("instruction"))
        if self.selection:
            summary["selection"] = self.selection
        try:
            self.write(event=outcome, **summary)
            (self.folder / "result.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        finally:
            self.log.close()

        result = summary["result"] or {}
        domain = _component(self.selection.get("domain") or result.get("environment"))
        task = _component(self.selection.get("task") or result.get("task_id"))
        passed = outcome == "finished" and result.get("joint_success") is True
        parent = self.root / domain / task / ("success" if passed else "failure") / self.date
        parent.mkdir(parents=True, exist_ok=True)
        # The browser can still be sending its last WebM chunks on the socket thread.
        # Move the entire attempt together and resolve subsequent files in its new folder.
        with self._video_lock:
            self.folder = self.folder.rename(parent / self.folder.name)

    def append(self, chunk):
        with self._video_lock:
            if self.video is None:
                if not chunk.startswith(b"\x1a\x45\xdf\xa3"):
                    raise ValueError("Expected a WebM header")
                self.video = (self.folder / "page.partial.webm").open("xb")
            if self.video.tell() + len(chunk) > 1024**3:
                raise ValueError("Video exceeds 1 GiB")
            self.video.write(chunk)
            self.video.flush()

    def close_video(self, complete=False):
        with self._video_lock:
            if self.video is None:
                return False
            self.video.close()
            self.video = None
            if complete:
                (self.folder / "page.partial.webm").rename(self.folder / "page.webm")
            return complete
