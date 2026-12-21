"""The boxing coach changes messages without reusing the last visible surface."""

from pathlib import Path

import pytest


def test_changed_coach_line_swaps_surfaces(tmp_path, monkeypatch):
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom

    from roboclock.envs.sports.arena import coach_display, cues
    from roboclock.simulators.isaac.rig_view import RigView

    monkeypatch.chdir(tmp_path)
    b = RigView()
    b.stage = Usd.Stage.CreateInMemory()
    root = coach_display.frame(b)
    path = root + "/WorkflowStatus"

    def display(text):
        cues._coach_label(b, path, text, 1.565, 0.068)
        visible = []
        for prim in b.stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            pos = UsdGeom.Xformable(prim).GetOrderedXformOps()[0].Get()
            if coach_display.to_world(pos)[0, 2] < 0:
                continue
            assert tuple(pos) == pytest.approx((0.65, 0.573, 1.565))
            texture = b.stage.GetPrimAtPath(str(prim.GetPath()) + "/Material/Texture")
            filename = texture.GetAttribute("inputs:file").Get().path
            assert Path(filename).is_file()
            visible.append((str(prim.GetPath()), filename))
        assert len(visible) == 1
        return visible[0]

    wait = display("GUARD / WAIT")
    right = display("GO RIGHT / 1")
    assert wait[0] != right[0] and wait[1] != right[1]
    assert display("GO RIGHT / 1") == right
    assert display("GUARD / WAIT") == wait
    left = display("GO LEFT / 1")
    assert left[0] == right[0] and left[1] != right[1]
    assert sum(p.IsA(UsdGeom.Mesh) for p in b.stage.Traverse()) == 2
