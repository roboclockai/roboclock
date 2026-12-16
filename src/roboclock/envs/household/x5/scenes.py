"""Scene files for the Dual-X5 environment: initial scenes built in code, per-env work folders.

The initial scene is built with ``x5/build.py`` (kitchen, island, X5 visual pose and the task's
``<id>_x5/scene.py``). Asset paths in the layer are relative to it, so only those paths depend
on where the work folder is. Requires ``pxr`` (Isaac Sim's, or a standalone OpenUSD).
"""

import hashlib
import os
import tempfile
from pathlib import Path

HOUSEHOLD = Path(__file__).resolve().parents[1]
REPO = HOUSEHOLD.parents[3]


def make_workdir(scene_dir=None):
    """A fresh per-environment folder; by default under ``<repo>/results/household``."""
    if scene_dir is not None:
        base = Path(scene_dir)
        prefix = "x5-scenes-"
    elif (REPO / "pyproject.toml").exists():
        base = REPO / "results/household"  # git-ignored
        prefix = ".x5-scenes-"
    else:
        base = Path(tempfile.gettempdir())
        prefix = "roboclock-household-x5-"
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{prefix}{os.getpid()}-", dir=base))


def build_initial_scene(task_id, root, *, realtime=False):
    """Write ``root/<task_id>/initial_scene.usda`` and ``initial_state.json``; return the scene."""
    from roboclock.envs.household.x5 import build
    from roboclock.envs.household.x5 import scene_lib as L

    saved = L.OUTPUT, L.SCENE_DIR
    try:
        L.OUTPUT = Path(root)  # build() writes L.OUTPUT/<task>/
        build.build(task_id, realtime=realtime)
    finally:
        # build() leaves SCENE_DIR at its folder; the physics overlay (another folder) must
        # write absolute asset paths.
        L.OUTPUT, L.SCENE_DIR = saved
    return Path(root) / task_id / "initial_scene.usda"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
