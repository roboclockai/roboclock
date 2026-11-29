"""The bedside bay at the prep trolley, used by A3 (window_bvm).

Placement (scene-02 preview left bay, assets/hospital/ward_02_preview_left.usdc): the ward's own
stainless two-tier trolley stands beside the bed. The robot is a wheeled dual-arm base parked on its
aisle side, facing the bed across the trolley. This module holds that ward pose and visual helpers:
text label quads, plain materials, the wheeled robot base and the countdown dial's housing turned
to the camera.
"""

import math

import numpy as np

WARD_USD = "assets/hospital/ward_02_preview_left.usdc"
# The robot origin in the ward file (meters, yaw 0: robot +x is ward +x, toward the bed). The seed
# shift moves the whole ward with the apparatus, so the trolley keeps its place under it.
ROBOT_WARD = (-0.02, -1.20)
WARD_Z = 0.002  # lifts the ward 2 mm above the physics ground plane (no z-fighting)
# The trolley's top tray (ward x 0.261-0.667, y -1.539..-0.912, surface z 0.689; its push-handle
# rails rise to 0.80), in the robot frame.
TROLLEY_TOP = 0.689 + WARD_Z
TROLLEY_X = (0.261 - ROBOT_WARD[0], 0.667 - ROBOT_WARD[0])
TROLLEY_Y = (-1.539 - ROBOT_WARD[1], -0.912 - ROBOT_WARD[1])


def _ward_translate(shift):
    return [-ROBOT_WARD[0] + float(shift[0]), -ROBOT_WARD[1] + float(shift[1]), WARD_Z]


# --- dressing (visual only) -----------------------------------------------------------------------


def _text_texture(text, fg, bg, size=(512, 192)):
    """A cached label image: bold lines of text ("\n"), `bg` None for a transparent background."""
    import hashlib
    import os
    from pathlib import Path

    from PIL import Image, ImageDraw

    cache = Path(os.environ.get("ROBOCLOCK_ASSET_CACHE", Path.home() / ".cache/roboclock")) / "labels"
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(repr(("a3w", text, fg, bg, size)).encode()).hexdigest()[:20]
    path = cache / f"a3w_{key}.png"
    if path.exists():
        return path
    color = (0, 0, 0, 0) if bg is None else tuple(round(255 * c) for c in bg) + (255,)
    image = Image.new("RGBA", size, color)
    draw = ImageDraw.Draw(image)
    lines = text.split("\n")
    font_size = int(size[1] / len(lines) * 0.72)
    while (
        max(_font(font_size).getlength(line) for line in lines) > size[0] * 0.92 and font_size > 10
    ):
        font_size -= 4
    for i, line in enumerate(lines):
        draw.text(
            (size[0] / 2, size[1] * (i + 0.5) / len(lines)),
            line,
            fill=tuple(round(255 * c) for c in fg) + (255,),
            font=_font(font_size),
            anchor="mm",
        )
    image.save(path)
    return path


def _font(size):
    from PIL import ImageFont

    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _quad(stage, path, texture, center, size, rotations=(), emissive=False, cutout=False):
    """A textured card in its local XZ plane, read from local +y; `rotations` are (axis, deg)."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    material = UsdShade.Material.Define(stage, path + "_material")
    shader = UsdShade.Shader.Define(stage, path + "_material/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    tex = UsdShade.Shader.Define(stage, path + "_material/Texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    reader = UsdShade.Shader.Define(stage, path + "_material/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb"
    )
    if emissive:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.ConnectableAPI(), "rgb"
        )
    if cutout:
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(
            tex.ConnectableAPI(), "a"
        )
        shader.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    mesh = UsdGeom.Mesh.Define(stage, path)
    w, h = size
    mesh.CreatePointsAttr(
        [
            Gf.Vec3f(-w / 2, 0, -h / 2),
            Gf.Vec3f(-w / 2, 0, h / 2),
            Gf.Vec3f(w / 2, 0, h / 2),
            Gf.Vec3f(w / 2, 0, -h / 2),
        ]
    )
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr("none")
    # Image right edge at local -x: the card reads left to right from its +y side.
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    ).Set([(1, 0), (1, 1), (0, 1), (0, 0)])
    xform = UsdGeom.Xformable(mesh)
    xform.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in center]))
    for axis, degrees in rotations:
        {"x": xform.AddRotateXOp, "y": xform.AddRotateYOp, "z": xform.AddRotateZOp}[axis]().Set(
            float(degrees)
        )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def _material(look, name, color, roughness=0.4, emissive=0.0, opacity=None):
    """An OmniPBR material, optionally glowing a little or see-through (clear plastic)."""
    from pxr import Gf, Sdf

    first = name not in look.materials
    material = look.material(name, color=color, roughness=roughness)
    if first:
        shader = material.shaders_list[0]
        if emissive:
            shader.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(True)
            shader.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            shader.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(float(emissive))
        if opacity is not None:
            shader.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
            shader.CreateInput("opacity_constant", Sdf.ValueTypeNames.Float).Set(float(opacity))
    return material


FAR = 1.0  # a switched-off readout part drops this far, out of sight below the floor


def _robot_base(backend):
    """Both X5 columns stand on one wheeled base parked in the aisle (the columns above the
    table height are the physics mounts)."""
    from roboclock.envs.lab.robot import mount_positions

    look, top = backend.appearance, backend.layout.table_height
    mounts = np.array(mount_positions(backend.config, backend.task.task_id))[:, :2]
    lo, hi = mounts.min(0) - 0.07, mounts.max(0) + 0.07
    lo[0] -= 0.10  # the base extends behind the columns
    center, size = (lo + hi) / 2, hi - lo
    shell = look.material("a3w_base_shell", color=(0.88, 0.90, 0.91), roughness=0.45)
    dark = look.material("a3w_base_dark", color=(0.24, 0.26, 0.28), roughness=0.5)
    look.rounded("/World/A3W/RobotBase", [*center, 0.10], [*size, 0.14], shell, 0.02)
    look.rounded("/World/A3W/RobotBumper", [*center, 0.035], [*(size + 0.012), 0.03], dark, 0.01)
    for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        wheel = [center[0] + sx * (size[0] / 2 - 0.05), center[1] + sy * (size[1] / 2 - 0.05), 0.03]
        look.cylinder(f"/World/A3W/RobotWheel_{i}", wheel, 0.03, 0.025, dark, axis="Y")
    for i, m in enumerate(mounts):
        look.rounded(
            f"/World/A3W/RobotColumn_{i}",
            [*m, (0.17 + top) / 2],
            [0.12, 0.12, top - 0.17],
            dark,
            0.004,
        )
        look.rounded(f"/World/A3W/RobotCollar_{i}", [*m, top], [0.136, 0.136, 0.03], shell, 0.006)


def _face_dial(backend, toward):
    """The shared dial faces +x: turn it, its housing and label toward the camera."""
    from pxr import Gf, UsdGeom

    from roboclock.envs.hospital.backend import INDICATOR_SIZE

    stage, look = backend.stage, backend.appearance
    indicator = next((i for i in backend.layout.indicators if i.name == "indicator"), None)
    dials = stage.GetPrimAtPath("/World/Dials")
    if indicator is None or not dials.IsValid():
        return
    x, y, z = (float(v) for v in indicator.position)
    yaw = math.degrees(math.atan2(toward[1] - y, toward[0] - x))
    xform = UsdGeom.Xformable(dials)
    xform.AddTranslateOp(opSuffix="pivot").Set(Gf.Vec3d(x, y, 0.0))
    xform.AddRotateZOp().Set(yaw)
    xform.AddTranslateOp(opSuffix="unpivot").Set(Gf.Vec3d(-x, -y, 0.0))
    for path in ("/World/Equipment/indicator_Housing_Visual", "/World/Labels/indicator_indicator"):
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            UsdGeom.Imageable(prim).MakeInvisible()
    group = look.group("/World/A3W/DialHousing", (x, y, z + 0.005), rz=yaw)
    look.rounded(group + "/Body", (0.0, 0.0, 0.0), INDICATOR_SIZE, "cabinet_white", 0.004)
    # No label card on this housing.
