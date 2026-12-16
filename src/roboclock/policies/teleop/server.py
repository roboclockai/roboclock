"""The browser side of teleoperation: one aiohttp server per process, on its own thread.

The page and its websocket use relative URLs, so the server works behind a path-prefix proxy
such as code-server's ``/proxy/<port>/``. The simulation thread publishes camera frames and a
status dict; the browser sends the set of held keys (repeated as a heartbeat) and one-shot
commands. Held keys that stop arriving are dropped (a dead-man), so a closed tab or a lost
connection stops the arms.
"""

import asyncio
import io
import json
import logging
import os
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from .picker import selection
from .recording import Recording

LOGGER = logging.getLogger(__name__)
PAGE = Path(__file__).with_name("index.html")
DEFAULT_PORT = 8784
KEY_TIMEOUT = 0.3  # s without a key-state message after which held keys are dropped
JPEG_QUALITY = 80


def encode_jpeg(image, quality=JPEG_QUALITY):
    from PIL import Image

    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 3 and array.shape[2] == 4:
        array = array[..., :3]
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


class TeleopServer:
    def __init__(self, host="0.0.0.0", port=DEFAULT_PORT, *, offline=False):
        self.host, self.port = host, port
        self.lock = threading.Lock()
        self.keys = frozenset()
        self.keys_time = 0.0
        self.commands = []
        self.frames = {}  # camera name -> JPEG bytes, the newest frame
        self.geometry = None
        self.frame_id = 0
        self.picks = deque(maxlen=4)
        self.pick_id = 0
        self.views = deque(maxlen=12)  # RGB frame id and matching depth + camera poses
        self.grip_review = None
        self.rim_radius = None
        self.status = {}
        self.catalog = None
        self.fixed_task = None
        self.pending_task = None
        self.clients = 0
        self.recording = None
        self.record_dir = Path(os.environ.get("TELEOP_WEB_RESULT", "web_result"))
        self.loop = None
        self.error = None
        self.ready = threading.Event()
        if offline:  # Measure publishing and JPEG encoding without starting a listener.
            return
        self.thread = threading.Thread(target=self._run, name="roboclock-teleop", daemon=True)
        self.thread.start()
        if not self.ready.wait(10):
            raise RuntimeError(f"Teleop server did not start on {host}:{port}")
        if self.error is not None:
            raise self.error

    # ------------------------------------------------------------- simulation side
    def begin_loading(self, current):
        with self.lock:
            self.pending_task = None
            self.keys = frozenset()
            self.commands.clear()
            self.frames = {}
            self.geometry = None
            self.views.clear()
            self.picks.clear()
            self.grip_review = None
            self.frame_id += 1
            self.status = dict(state="loading", selection=current, instruction="Loading scene…",
                               result=None, primitive=None, history=[], sim_time=0, observation_hint="")

    def request_task(self, data):
        # A finished row must reach the evaluator before the next environment is created.
        if not self.catalog:
            raise ValueError("This session has a fixed evaluation plan.")
        choice = selection(self.catalog, data)
        with self.lock:
            state = self.status.get("state")
            if (state not in ("waiting", "finished", "load_error") or self.pending_task
                    or self.recording or any(c["command"] == "start" for c in self.commands)):
                raise ValueError("Finish the current attempt before switching tasks.")
            self.pending_task = choice
            self.status["state"] = "loading"
            if state != "load_error":
                self.commands = [{"command": "continue" if state == "finished" else "_switch"}]

    def held_keys(self):
        with self.lock:
            if time.monotonic() - self.keys_time > KEY_TIMEOUT:
                return frozenset()
            return self.keys

    def pop_commands(self):
        with self.lock:
            commands, self.commands = self.commands, []
        return commands

    def publish_frames(self, images, views=None, geometry=None):
        """`images`: camera name -> HxWx3 array. Encoded here, on the caller's thread."""
        encoded = {name: encode_jpeg(image) for name, image in images.items() if image is not None}
        with self.lock:
            self.frames = encoded
            self.geometry = geometry
            self.frame_id += 1
            self.views.append((self.frame_id, views or {}, encoded))

    def grasp_frame(self, pick):
        with self.lock:
            return next((v for k, v in self.picks if k == pick), None)

    def locate(self, data):
        """Resolve a click against the displayed image, even if a wrist has since moved."""
        from roboclock.policies.vision_llm import pixel_to_world
        from roboclock.policies.vision_llm_primitives.perception import opening_under
        from .targeting import upper_surface

        name, frame = data.get("camera"), data.get("frame")
        if not isinstance(name, str) or not isinstance(frame, int):
            return {"error": "No frame yet"}
        with self.lock:
            views, images = next(((v, rgb) for k, v, rgb in reversed(self.views) if k == frame), (None, None))
        if views is None:
            return {"error": "Frame expired · click again"}
        if name not in views:
            return {"error": "Point selection unavailable in this view"}
        depth, camera = views[name]
        u, v = data.get("u"), data.get("v")
        if not all(isinstance(x, int) and 0 <= x < 1000 for x in (u, v)):
            return {"error": "Invalid pixel"}
        if data.get("contact") is True:
            from .two_point import contact_pixel
            point = contact_pixel(depth, camera, u, v)
        else:
            point, _ = pixel_to_world({"depth": depth}, camera, u, v, (1000, 1000))
        if point is None or not np.isfinite(point).all():
            return {"error": "No surface · click again"}
        result = {"xyz": point.tolist()}
        if name in images:
            with self.lock:
                self.pick_id += 1
                self.picks.append((self.pick_id, (images[name], depth, camera, u, v, point)))
                result["pick"] = self.pick_id
        if name == "head" and data.get("smart") is True:
            suggested = upper_surface(depth, camera, u, v, point)
            if suggested is not None:
                result["upper"] = suggested
        # Place/into needs the rim of the opening in this same frame. Resolve it now
        # so the stored target remains usable even after the frame buffer wraps.
        if name == "head" and self.rim_radius is not None:
            rim = opening_under({"depth": depth}, camera, data, point, self.rim_radius)
            if rim is not None:
                crossing = rim[1]
                result["into"] = [float(crossing[0]), float(crossing[1]), float(point[2])]
        return result

    def publish_grip_review(self, review):
        with self.lock:
            self.grip_review = review

    def record_action(self, **row):
        with self.lock:
            if self.recording is not None:
                try:
                    self.recording.write(**row)
                except OSError:
                    LOGGER.exception("Cannot write web action log")
                    self.status["record_error"] = True

    def publish_status(self, **status):
        with self.lock:
            self.status = {**self.status, **status}
            if status.get("state") == "waiting":
                self.status.pop("record_error", None)
            if self.recording and status.get("state") in ("finished", "restarting"):
                try:
                    self.recording.finish(self.status)
                except OSError:
                    LOGGER.exception("Cannot save web result")
                    self.status["record_error"] = True
                self.recording = None

    # ------------------------------------------------------------------ server side
    def _run(self):
        try:
            from aiohttp import web

            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)
            app = web.Application()
            app.router.add_get("/", self._page)
            app.router.add_get("/index.html", self._page)
            app.router.add_get("/ws", self._socket)
            app.router.add_get("/hints/{domain:[a-z]+}-{task:[ABC][1-7]}.webp", self._hint)
            runner = web.AppRunner(app, access_log=None)
            self.loop.run_until_complete(runner.setup())
            self.loop.run_until_complete(web.TCPSite(runner, self.host, self.port).start())
        except Exception as error:  # reported to the constructor
            self.error = error
            self.ready.set()
            return
        self.ready.set()
        self.loop.run_forever()

    async def _hint(self, request):
        from aiohttp import web

        domain, task = request.match_info["domain"], request.match_info["task"]
        path = PAGE.parent / "hints" / f"{domain}-{task}.webp"
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def _page(self, request):
        from aiohttp import web

        return web.Response(
            text=PAGE.read_text(encoding="utf-8"),
            content_type="text/html",
            headers={"Cache-Control": "no-store"},
        )

    async def _socket(self, request):
        from aiohttp import WSMsgType, web

        socket = web.WebSocketResponse(heartbeat=10, max_msg_size=1 << 20)
        await socket.prepare(request)
        with self.lock:
            self.clients += 1
        if self.catalog:
            await socket.send_json({"catalog": self.catalog})
        upload = None
        sender = asyncio.ensure_future(self._send(socket))
        try:
            async for message in socket:
                if message.type == WSMsgType.BINARY and upload is not None:
                    try:
                        upload.append(message.data)
                    except (OSError, ValueError):
                        LOGGER.exception("Cannot store teleop video")
                        upload.close_video()
                        upload = None
                        await socket.send_json({"video_saved": False})
                    continue
                if message.type != WSMsgType.TEXT:
                    continue
                try:
                    data = json.loads(message.data)
                except ValueError:
                    continue
                if not isinstance(data, dict):
                    continue
                if data.get("command") == "locate":
                    await socket.send_json({"located": data.get("request"), **self.locate(data)})
                    continue
                if data.get("command") == "load_task":
                    try:
                        self.request_task(data.get("value"))
                    except ValueError as exc:
                        await socket.send_json({"selection_error": str(exc)})
                    continue
                if data.get("command") == "_switch":
                    continue
                if data.get("ui") == "click":
                    if upload is not None and self.recording is upload:
                        self.record_action(event="click", t=self.status.get("sim_time"),
                                           **{k: data.get(k) for k in ("control", "x", "y", "width", "height")})
                    continue
                if "video_end" in data:
                    if upload is not None:
                        try:
                            saved = upload.close_video(complete=data["video_end"] is True)
                        except OSError:
                            LOGGER.exception("Cannot finalize teleop video")
                            saved = False
                        await socket.send_json({"video_saved": saved, "folder": upload.relative_path})
                        upload = None
                    continue
                with self.lock:
                    if self.status.get("state") in ("loading", "load_error"):
                        continue
                    if (data.get("command") == "start" and data.get("record") is True
                            and self.status.get("state") == "waiting" and self.recording is None
                            and upload is None):
                        try:
                            upload = Recording(self.record_dir, self.status, self.fixed_task)
                            self.recording = upload
                            socket["capture"] = upload.folder.name
                        except OSError:
                            LOGGER.exception("Cannot create recording")
                            self.status["record_error"] = True
                    if "keys" in data:
                        self.keys = frozenset(str(key) for key in data["keys"])
                        self.keys_time = time.monotonic()
                    if "command" in data:
                        data["received"] = time.time()  # wall clock, for latency logs
                        self.commands.append(data)
        finally:
            sender.cancel()
            if upload is not None:
                upload.close_video()
            with self.lock:
                self.clients -= 1
                self.keys = frozenset()
        return socket

    async def _send(self, socket):
        """Push the newest frames (binary: name length, name, JPEG) and status (text)."""
        sent_frame, sent_status, sent_review = -1, None, None
        while not socket.closed:
            with self.lock:
                frame_id, frames, geometry = self.frame_id, self.frames, self.geometry
                review = self.grip_review
                status = dict(self.status, clients=self.clients, web_recording=True, assist_version=1)
                if self.recording and socket.get("capture") == self.recording.folder.name:
                    status["capture"] = self.recording.folder.name
            try:
                if frame_id != sent_frame:
                    await socket.send_json({"frame": frame_id, "geometry": geometry})
                    for name, jpeg in frames.items():
                        label = name.encode()
                        await socket.send_bytes(bytes([len(label)]) + label + jpeg)
                    sent_frame = frame_id
                if status != sent_status:
                    await socket.send_str(json.dumps(status))
                    sent_status = status
                # Send once after the episode status, including on a tab reconnect.
                if review is not sent_review:
                    await socket.send_json({"grip_review": review})
                    sent_review = review
            except (ConnectionError, RuntimeError):
                return
            await asyncio.sleep(0.01)


_SERVER = None


def get_server(port=None, host="0.0.0.0"):
    """The process's server; the evaluator builds a new policy per episode, the server lives on."""
    global _SERVER
    if _SERVER is None:
        if port is None:
            port = int(os.getenv("TELEOP_PORT", str(DEFAULT_PORT)))
        _SERVER = TeleopServer(host, port)
    return _SERVER
