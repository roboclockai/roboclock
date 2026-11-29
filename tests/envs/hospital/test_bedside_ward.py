"""The ward scene file is required."""

import pytest


def test_missing_requested_ward_fails_with_download_instruction(tmp_path):
    pytest.importorskip("pxr")
    from types import SimpleNamespace

    from roboclock.envs.hospital.bedside.ward import build_ward

    look = SimpleNamespace(config={"scene": {"bedside_ward_usd": str(tmp_path / "missing.usdc")}})
    with pytest.raises(FileNotFoundError, match="roboclock-assets"):
        build_ward(look, None)
