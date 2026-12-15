"""One browser-initiated attempt. Only its initiating socket can append video."""

import json
import time
import uuid
from pathlib import Path


class Recording:
    def __init__(self, root, status):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.folder = Path(root) / f"{stamp}-ep{status['episode']:03d}-{uuid.uuid4().hex[:8]}"
        self.folder.mkdir(parents=True, exist_ok=False)
        self.log = (self.folder / "actions.jsonl").open("x", encoding="utf-8")
        self.video = None
        self.partial = self.folder / "page.partial.webm"
        self.write(event="start", status=status)

    def write(self, **row):
        self.log.write(json.dumps(dict(wall_time=time.time(), **row), ensure_ascii=False) + "\n")
        self.log.flush()

    def finish(self, status):
        outcome = "gave_up" if status["state"] == "restarting" else "finished"
        summary = dict(outcome=outcome, episode=status["episode"], sim_time=status["sim_time"],
                       result=status.get("result"), instruction=status.get("instruction"))
        if "selection" in status:
            summary["selection"] = status["selection"]
        try:
            self.write(event=outcome, **summary)
            (self.folder / "result.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        finally:
            self.log.close()

    def append(self, chunk):
        if self.video is None:
            if not chunk.startswith(b"\x1a\x45\xdf\xa3"):
                raise ValueError("Expected a WebM header")
            self.video = self.partial.open("xb")
        if self.video.tell() + len(chunk) > 1024**3:
            raise ValueError("Video exceeds 1 GiB")
        self.video.write(chunk)
        self.video.flush()

    def close_video(self, complete=False):
        if self.video is None:
            return False
        self.video.close()
        self.video = None
        if complete:
            self.partial.rename(self.folder / "page.webm")
        return complete
