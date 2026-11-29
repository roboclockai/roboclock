"""Kinematic support bodies of the B4 and C3 tables."""


def supported(b, path):
    from pxr import UsdGeom, UsdPhysics

    prim = UsdGeom.Xform.Define(b.stage, path)
    UsdPhysics.RigidBodyAPI.Apply(prim.GetPrim()).CreateKinematicEnabledAttr(True)
