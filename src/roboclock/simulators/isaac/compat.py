"""Workarounds for Isaac Sim bugs, applied once after SimulationApp starts.

Every patch checks for the faulty code and leaves fixed releases untouched.
"""

import functools
import inspect

_PATCHED = "_roboclock_render_product_prefix_fix"


def apply():
    """Apply all workarounds; returns the names of the patches applied."""
    applied = []
    if patch_render_product_destroy():
        applied.append("render_product_destroy_prefix")
    return applied


def patch_render_product_destroy():
    """Make destroying one render product leave its siblings intact (Isaac Sim 5.1).

    Replicator 1.12 (Isaac Sim 5.1) resets every SyntheticData graph whose path
    ``startswith`` the render product path, so destroying ``.../HydraTextures/Replicator``
    also resets the graphs of ``Replicator_01``, ``Replicator_02``, ... The next
    ``Camera.destroy()`` on one of those then fails in ``annotator.detach()`` with
    ``TypeError: Invalid NodeObj object in Py_Node in getAttributes``. Replicator 1.13
    (Isaac Sim 6.0) matches ``path + "/"``; this patch gives 1.12 the same behaviour by
    hiding sibling graphs from the original ``destroy``.
    """
    try:
        from omni.replicator.core.scripts.utils.viewport_manager import HydraTexture
    except ImportError:
        return False
    original = HydraTexture.destroy
    if getattr(original, _PATCHED, False):
        return False
    try:
        source = inspect.getsource(original)
    except (OSError, TypeError):
        return False
    if "startswith(self.path)" not in source:
        return False  # fixed upstream

    @functools.wraps(original)
    def destroy(self):
        from omni.syntheticdata import SyntheticData

        graphs = SyntheticData.Get()._nodeGraphs
        path = self.path.rstrip("/")
        siblings = {
            key: graphs.pop(key)
            for key in list(graphs)
            if key.startswith(path) and key != path and not key.startswith(path + "/")
        }
        try:
            return original(self)
        finally:
            graphs.update(siblings)

    setattr(destroy, _PATCHED, True)
    HydraTexture.destroy = destroy
    return True
