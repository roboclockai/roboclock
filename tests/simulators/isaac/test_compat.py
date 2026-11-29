"""Isaac Sim workarounds, checked against stand-ins for the patched Kit modules."""

import sys
import types

import pytest

from roboclock.simulators.isaac import compat

ROOT = "/Render/OmniverseKit/HydraTextures/"


class _SyntheticData:
    instance = None

    def __init__(self):
        self._nodeGraphs = {}
        self.reset = []

    @classmethod
    def Get(cls):
        return cls.instance

    def _reset_node_graph(self, graph):
        self.reset.append(graph)


class _BuggyHydraTexture:
    """Replicator 1.12 (Isaac Sim 5.1): plain prefix match."""

    def __init__(self, name):
        self.name = name

    @property
    def path(self):
        return ROOT + self.name

    def destroy(self):
        sd = _SyntheticData.Get()
        for node_path in [p for p in sd._nodeGraphs if p.startswith(self.path)]:
            sd._reset_node_graph(sd._nodeGraphs.pop(node_path))


class _FixedHydraTexture(_BuggyHydraTexture):
    """Replicator 1.13 (Isaac Sim 6.0): prefix match on path + '/'."""

    def destroy(self):
        sd = _SyntheticData.Get()
        path = self.path.rstrip("/") + "/"
        for node_path in [p for p in sd._nodeGraphs if p.startswith(path)]:
            sd._reset_node_graph(sd._nodeGraphs.pop(node_path))


def _install(monkeypatch, texture_cls):
    cls = type("HydraTexture", (texture_cls,), {"destroy": texture_cls.destroy})
    vm = types.ModuleType("omni.replicator.core.scripts.utils.viewport_manager")
    vm.HydraTexture = cls
    sdmod = types.ModuleType("omni.syntheticdata")
    sdmod.SyntheticData = _SyntheticData
    for name in ("omni", "omni.replicator", "omni.replicator.core", "omni.replicator.core.scripts",
                 "omni.replicator.core.scripts.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, vm.__name__, vm)
    monkeypatch.setitem(sys.modules, "omni.syntheticdata", sdmod)
    sd = _SyntheticData()
    _SyntheticData.instance = sd
    for name in ("Replicator", "Replicator_01", "Replicator_02"):
        sd._nodeGraphs[f"{ROOT}{name}/PostRender/SDGPipeline"] = name
    return cls, sd


def test_buggy_destroy_resets_sibling_render_products(monkeypatch):
    cls, sd = _install(monkeypatch, _BuggyHydraTexture)
    cls("Replicator").destroy()
    assert sd.reset == ["Replicator", "Replicator_01", "Replicator_02"]  # the 5.1 bug


def test_patch_keeps_sibling_render_products(monkeypatch):
    cls, sd = _install(monkeypatch, _BuggyHydraTexture)
    assert compat.apply() == ["render_product_destroy_prefix"]
    assert compat.apply() == []  # idempotent
    cls("Replicator").destroy()
    assert sd.reset == ["Replicator"]
    assert sorted(sd._nodeGraphs.values()) == ["Replicator_01", "Replicator_02"]
    cls("Replicator_02").destroy()
    cls("Replicator_01").destroy()
    assert sd.reset == ["Replicator", "Replicator_02", "Replicator_01"]
    assert sd._nodeGraphs == {}


def test_fixed_release_is_left_alone(monkeypatch):
    cls, _ = _install(monkeypatch, _FixedHydraTexture)
    original = cls.destroy
    assert compat.apply() == []
    assert cls.destroy is original


def test_without_replicator_nothing_is_patched(monkeypatch):
    monkeypatch.setitem(sys.modules, "omni", None)
    assert compat.apply() == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
