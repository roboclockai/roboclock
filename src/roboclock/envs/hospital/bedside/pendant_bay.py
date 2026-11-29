"""The bedside bay at the ceiling equipment pendant, shared by B1 (oxygen_flow) and B5
(autoinjector).

Placement (scene-02 preview left bay, assets/hospital/ward_02_preview_left.usdc): the robot is a
wheeled dual-arm base parked beside the bed in the bay's instrument-trolley spot (the trolley is
hidden), facing the window with the bed on its left. This module holds that ward pose and the
visual helpers both tasks use: text label quads, clear tubing, the wheeled robot base and the
countdown dial's housing with its order card, turned to the camera.
"""

import math

import numpy as np

from roboclock.envs.hospital.bedside.ward import furniture

WARD_USD = "assets/hospital/ward_02_preview_left.usdc"
# Robot origin in the ward file (meters) and the ward yaw that turns the robot toward the window:
# yaw 90 maps ward (x, y) to robot-frame (ROBOT_Y - y, x - ROBOT_X); the seed shift moves the whole
# ward with the apparatus, so the devices keep their place at the pendant.
# WARD_Z lifts the ward's floor slab 2 mm above the physics ground plane (no z-fighting).
ROBOT_X, ROBOT_Y, WARD_Z = 0.31, -0.95, 0.002
WARD_YAW = 90.0
# The common rig (hospital/rig.py) stands the idle arm 0.60 m to +y of the driving arm, over the
# bed's near side (robot y 0.46..1.46): the bed is pushed 0.35 m further from the robot (+y), and the
# ultrasound cart behind it 0.33 m toward the wall counter so the two still stand apart.
WARD_MOVE = {
    **{name: (0.0, 0.35, 0.0) for name in furniture("bed")},
    **{name: (0.0, 0.33, 0.0) for name in furniture("ultrasound_cart")},
}
# The bay's stainless 2-tier instrument trolley (ward x 0.26-0.70, y -1.56..-0.91) stands where the
# robot parks; it is scenery, so it is hidden.
TROLLEY = [
    f"Obj24of_591669_{token}"
    for token in (
        "100_899 101_471 102_620 103_848 104_456 21_459 22_190 23_738 24_278 25_900 32_038 33_963 "
        "34_199 35_846 36_354 37_314 38_097 39_878 40_299 41_971 48_789 49_845 50_990 51_414 "
        "52_284 53_709 54_797 55_325 56_270 57_350 58_548 59_216 60_220 61_647 62_186 63_318 "
        "64_417 65_380 66_113 67_847 68_291 69_865 70_879 71_927 72_086 73_101 74_406 75_085 "
        "76_686 83_813 84_369 85_452 86_672 87_529 88_491 89_707 90_978 91_012 92_779 93_184 "
        "94_955 95_015 96_433 97_930 98_439 99_636"
    ).split()
]


# --- bedside dressing (visual only) --------------------------------------------------------------


def _text_texture(text, fg, bg, size=(512, 192)):
    """A cached label image: bold lines of text ("\n"), `bg` None for a transparent background."""
    import hashlib
    import os
    from pathlib import Path

    from PIL import Image, ImageDraw, ImageFont

    cache = Path(os.environ.get("ROBOCLOCK_ASSET_CACHE", Path.home() / ".cache/roboclock")) / "labels"
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(repr(("a4", text, fg, bg, size)).encode()).hexdigest()[:20]
    path = cache / f"a4_{key}.png"
    if path.exists():
        return path
    color = (0, 0, 0, 0) if bg is None else tuple(round(255 * c) for c in bg) + (255,)
    image = Image.new("RGBA", size, color)
    draw = ImageDraw.Draw(image)
    bold = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    lines = text.split("\n")
    font_size = int(size[1] / len(lines) * 0.72)

    def font(n):
        try:
            return ImageFont.truetype(bold, n)
        except OSError:
            return ImageFont.load_default(size=n)

    while max(font(font_size).getlength(line) for line in lines) > size[0] * 0.92 and font_size > 10:
        font_size -= 4
    for i, line in enumerate(lines):
        draw.text(
            (size[0] / 2, size[1] * (i + 0.5) / len(lines)), line,
            fill=tuple(round(255 * c) for c in fg) + (255,), font=font(font_size), anchor="mm",
        )
    image.save(path)
    return path


def _texture_material(stage, path, texture, emissive=False, cutout=False):
    """A UsdPreviewSurface material showing `texture` through the mesh's "st" coordinates."""
    from pxr import Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    tex = UsdShade.Shader.Define(stage, path + "/Texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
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
    return material


def _quad(stage, path, texture, center, size, rotations=(), emissive=False, cutout=False):
    """A textured card in its local XZ plane, read from local +y; `rotations` are (axis, deg)."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    material = _texture_material(stage, path + "_material", texture, emissive, cutout)
    mesh = UsdGeom.Mesh.Define(stage, path)
    w, h = size
    mesh.CreatePointsAttr(
        [Gf.Vec3f(-w / 2, 0, -h / 2), Gf.Vec3f(-w / 2, 0, h / 2),
         Gf.Vec3f(w / 2, 0, h / 2), Gf.Vec3f(w / 2, 0, -h / 2)]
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


def _tube(look, path, control, material):
    from pxr import UsdShade

    from roboclock.envs.hospital.scene_meshes import tube_arrays
    from roboclock.simulators.isaac.visual_geometry import author_mesh

    points, uv, indices, normals = tube_arrays(control, 0.002, sides=8)
    mesh = author_mesh(look.stage, path, (points, uv, indices), (0, 0, 0), normals)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material.material)
    return mesh


def _robot_base(backend):
    """Both X5 columns stand on one wheeled base parked beside the bed (the columns above the
    table height are the physics mounts)."""
    from roboclock.envs.lab.robot import mount_positions

    look, top = backend.appearance, backend.layout.table_height
    mounts = np.array(mount_positions(backend.config, backend.task.task_id))[:, :2]
    lo, hi = mounts.min(0) - 0.07, mounts.max(0) + 0.07
    lo[0] -= 0.10  # the base extends behind the columns
    center, size = (lo + hi) / 2, hi - lo
    # One mobile robot: matte light grey plastic shells (the columns match the textured arm
    # mounts above them), a powder-coated skirt and column plinths, brushed aluminum collars and
    # hubs, rubber casters.
    shell = look.textured("b7_base_shell", "plastic_matte", color=(0.84, 0.86, 0.88), roughness=0.5)
    coat = look.textured("robot_mount_coat", "plastic_matte", color=(0.86, 0.88, 0.90))
    dark = look.textured("b7_base_skirt", "powder_coat_dark", repeats=8.0)
    trim = look.textured("b7_base_trim", "aluminum_brushed", repeats=12.0)
    look.rounded("/World/Bedside/RobotBase", [*center, 0.10], [*size, 0.14], shell, 0.02)
    look.rounded("/World/Bedside/RobotBumper", [*center, 0.035], [*(size + 0.012), 0.03], dark, 0.01)
    look.rounded("/World/Bedside/RobotDeckTrim", [*center, 0.1705], [*(size - 0.03), 0.003], trim, 0.001)
    for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        wheel = [center[0] + sx * (size[0] / 2 - 0.05), center[1] + sy * (size[1] / 2 - 0.05), 0.03]
        look.cylinder(f"/World/Bedside/RobotWheel_{i}", wheel, 0.03, 0.025, "rubber", axis="Y")
        hub = [wheel[0], wheel[1] + sy * 0.0135, wheel[2]]
        look.cylinder(f"/World/Bedside/RobotHub_{i}", hub, 0.014, 0.003, trim, axis="Y")
    for i, m in enumerate(mounts):
        look.rounded(f"/World/Bedside/RobotColumn_{i}", [*m, (0.17 + top) / 2], [0.12, 0.12, top - 0.17], coat, 0.004)
        look.rounded(f"/World/Bedside/RobotPlinth_{i}", [*m, 0.19], [0.15, 0.15, 0.04], dark, 0.006)
        # A collar where the physics mount column (above the table height) continues the column.
        look.rounded(f"/World/Bedside/RobotCollar_{i}", [*m, top], [0.136, 0.136, 0.03], trim, 0.006)


def _face_dial(backend, toward):
    """The shared dial faces +x (the window here): turn it, its housing and label to the camera."""
    from pxr import Gf, UsdGeom

    from roboclock.envs.hospital.backend import INDICATOR_SIZE

    stage, look = backend.stage, backend.appearance
    indicator = next((i for i in backend.layout.indicators if i.name == "indicator"), None)
    dials = stage.GetPrimAtPath("/World/Dials")
    if indicator is None or not dials.IsValid():
        return
    x, y, z = (float(v) for v in indicator.position)
    yaw = math.degrees(math.atan2(toward[1] - y, toward[0] - x))
    # Only this task's dial lives under /World/Dials: pivot the whole group about its axis.
    xform = UsdGeom.Xformable(dials)
    xform.AddTranslateOp(opSuffix="pivot").Set(Gf.Vec3d(x, y, 0.0))
    xform.AddRotateZOp().Set(yaw)
    xform.AddTranslateOp(opSuffix="unpivot").Set(Gf.Vec3d(-x, -y, 0.0))
    for path in ("/World/Equipment/indicator_Housing_Visual", "/World/Labels/indicator_indicator"):
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            UsdGeom.Imageable(prim).MakeInvisible()
    group = look.group("/World/Bedside/DialHousing", (x, y, z + 0.005), rz=yaw)
    look.rounded(group + "/Body", (0.0, 0.0, 0.0), INDICATOR_SIZE, "cabinet_white", 0.004)
    if backend.config["visuals"]["labels"]:
        # The order card clipped to the housing's lower face: the instruction, split at its colon.
        # It sits ORDER_CARD["shift"] along its reading line (group +y), clear of the IV line.
        text = indicator.label.replace(": ", ":\n")
        texture = _text_texture(text, *ALERT, ORDER_CARD["pixels"])
        front, dy, dz = INDICATOR_SIZE[0] / 2, ORDER_CARD["shift"], ORDER_CARD["z"]
        w, h = ORDER_CARD["size"]
        # A paper card stock behind the printed face, held by an aluminum spring clip on top.
        look.rounded(group + "/CardStock", (front + 0.0008, dy, dz), (0.0012, w + 0.006, h + 0.006),
                     look.textured("b7_order_card", "paper", repeats=24.0), 0.0004)
        look.rounded(group + "/CardClip", (front + 0.0016, dy, dz + h / 2 + 0.001), (0.004, 0.034, 0.010),
                     look.textured("b7_card_clip", "aluminum_brushed", repeats=20.0), 0.0012)
        # The card reads from its +y; turned to the dial's facing (+x of the group).
        _quad(stage, group + "/Label", texture, (front + 0.0018, dy, dz), (w, h), rotations=[("z", -90.0)])


# The order card on the dial housing's face (housing 0.05 x 0.07 x 0.10 m): its center height from
# the housing's center, its size (m) and its texture (px).
ORDER_CARD = {"z": -0.022, "size": (0.150, 0.054), "pixels": (900, 324), "shift": 0.045}
ALERT = ((1.0, 1.0, 1.0), (0.78, 0.06, 0.05))  # white on red
