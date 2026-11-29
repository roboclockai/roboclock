"""Task-specific rooms with sourced furniture and explicit authored fixtures."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent / "assets"


def imported(stage, asset, path, position, size=None, yaw=0):
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Gf, UsdGeom

    item = json.loads((ROOT / "props.json").read_text())[asset]
    prim = add_reference_to_stage(str((ROOT / item["file"]).resolve()), path)
    low, high = np.array(item["min"]), np.array(item["max"])
    scale = np.ones(3) if size is None else np.asarray(size) / (high - low)
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    xf.AddRotateZOp().Set(yaw)
    xf.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))
    xf.AddTranslateOp(opSuffix="center").Set(
        Gf.Vec3d(*map(float, -np.r_[(low[:2] + high[:2]) / 2, low[2]]))
    )
    bind_isaac_materials(stage, prim)
    return prim


def vertical_label(b, path, text, position, size):
    from pxr import Gf, UsdGeom

    b.label(path, text, [0, 0, 0], size, False)
    xf = UsdGeom.Xformable(b.stage.GetPrimAtPath(path))
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    xf.AddRotateXOp().Set(90)


def build_room(b, theme):
    from roboclock.envs.sports.arcade.classic import build_room_classic

    return build_room_classic(b, "chess" if theme == "chess" else "arcade")


def bind_isaac_materials(stage, root):
    """Translate source PreviewSurface maps to explicit Isaac-compatible MDL.

    Preserve mesh UVs and the original PBR texture files. MaterialX graphs in
    these Blender-exported USDs are not rendered correctly by this Kit build.
    """
    from isaacsim.core.api.materials import OmniPBR
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    cache = {}
    for prim in list(Usd.PrimRange(root)):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        original, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not original:
            continue
        key = str(original.GetPath())
        if key not in cache:
            preview = next(
                (
                    UsdShade.Shader(p)
                    for p in Usd.PrimRange(original.GetPrim())
                    if p.IsA(UsdShade.Shader)
                    and UsdShade.Shader(p).GetIdAttr().Get() == "UsdPreviewSurface"
                ),
                None,
            )
            if preview is None:
                continue
            material = OmniPBR(
                str(root.GetPath()) + "/IsaacMaterials/" + original.GetPrim().GetName(),
                color=np.ones(3),
            )
            material.set_project_uvw(False)
            material.set_reflection_roughness(0.45)
            material.set_metallic_constant(0)
            shader = material.shaders_list[0]
            for source, target, space in [
                ("diffuseColor", "diffuse_texture", "sRGB"),
                ("roughness", "reflectionroughness_texture", "raw"),
                ("normal", "normalmap_texture", "raw"),
            ]:
                connections = preview.GetInput(source).GetAttr().GetConnections()
                if not connections:
                    continue
                tex = UsdShade.Shader(stage.GetPrimAtPath(connections[0].GetPrimPath()))
                asset = tex.GetInput("file").Get()
                if asset:
                    path = asset.resolvedPath or asset.path
                    if not Path(path).is_file():
                        # Some source USD PreviewSurface graphs request EXR while
                        # the publisher's USD manifest supplies the same map as JPG.
                        matches = list(ROOT.rglob(Path(path).stem + ".*"))
                        if len(matches) != 1:
                            raise FileNotFoundError(path)
                        path = str(matches[0].resolve())
                    param = shader.CreateInput(target, Sdf.ValueTypeNames.Asset)
                    param.Set(Sdf.AssetPath(path))
                    param.GetAttr().SetMetadata("colorSpace", space)
            shader.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 1, 1))
            shader.CreateInput(
                "reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float
            ).Set(1)
            shader.CreateInput("bump_factor", Sdf.ValueTypeNames.Float).Set(0.25)
            shader.CreateInput("flip_tangent_v", Sdf.ValueTypeNames.Bool).Set(False)
            cache[key] = material
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(cache[key].material)
