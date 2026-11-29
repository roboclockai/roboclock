"""Locate the converted Dual ARX X5 asset (part of the roboclock-assets download)."""

import json
from pathlib import Path

CATALOG = json.loads(Path(__file__).with_name("assets.json").read_text())
DUAL_ARX_X5 = Path(__file__).resolve().parents[3] / "envs/sports/common/assets/dual_arx_x5"
MISSING = "download the roboclock-assets dataset as described in README.md"


def asset_path(model):
    if model != "dual_arx_x5":
        raise ValueError(f"Unsupported robot {model!r}: roboclock uses only dual_arx_x5")
    manifest = DUAL_ARX_X5 / "manifest.json"
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} is missing: {MISSING}")
    entry = Path(json.loads(manifest.read_text())["usd"])
    entry = entry if entry.is_absolute() else DUAL_ARX_X5 / entry
    if not entry.exists():
        raise FileNotFoundError(f"{entry} is missing: {MISSING}")
    return entry.resolve()
