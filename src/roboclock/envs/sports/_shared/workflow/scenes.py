"""Room, materials and cue display of B3 and C1 (helpers also used by B4 and C3)."""

import numpy as np

from roboclock.envs.sports.arcade.refinement import bind, panel, pbr
from roboclock.envs.sports.arcade.scenes import vertical_label

from .geometry import rod


def solid(b, path, center, size, material, radius=0.008, collision=False):
    b.appearance.rounded(path, center, size, material, radius)
    if collision:
        from pxr import UsdGeom

        shape, _ = b.collider(path + "Collider", "cube", center, size, [1, 1, 1])
        UsdGeom.Imageable(shape).MakeInvisible()


def rigid(b, name, position, mass):
    from isaacsim.core.prims import SingleRigidPrim
    from pxr import PhysxSchema

    obj = b.world.scene.add(
        SingleRigidPrim("/World/Objects/" + name, name=name, position=np.array(position), mass=mass)
    )
    api = PhysxSchema.PhysxRigidBodyAPI.Apply(obj.prim)
    api.CreateEnableCCDAttr(True)
    api.CreateSolverPositionIterationCountAttr(16)
    api.CreateSolverVelocityIterationCountAttr(8)
    b.objects[name] = obj
    return obj


def room(b):
    from pxr import Gf, UsdGeom, UsdLux

    from roboclock.envs.sports.arcade.classic import build_room_classic
    from roboclock.resources import resolve_asset

    a = b.appearance = build_room_classic(b, "arcade")
    # Reuse the room's material library and architecture, not its arcade machines.
    for p in list(b.stage.Traverse()):
        path = str(p.GetPath())
        if any(
            path.startswith("/World/" + x)
            for x in (
                "Room/Cabinet",
                "Room/Screen",
                "Room/GameTitle",
                "Room/Marquee",
                "Room/ControlShelf",
                "Room/Edge",
                "Room/Worktop",
                "Room/Sign",
                "Refined/Pedestal",
                "Refined/TableEdge",
                "Refined/Vent",
                "Refined/Arcade",
                "Room/Chair",
            )
        ):
            UsdGeom.Imageable(p).MakeInvisible()
    for path in ["/World/defaultGroundPlane", "/World/Table"]:
        if b.stage.GetPrimAtPath(path):
            UsdGeom.Imageable(b.stage.GetPrimAtPath(path)).MakeInvisible()
    pbr(a, "studio_wall", [0.43, 0.49, 0.48], roughness=0.84)
    bind(b, "/World/Room/BackWall", a.material("studio_wall"))
    bind(b, "/World/Room/SideWall", a.material("studio_wall"))
    pbr(a, "rubber", [0.075, 0.085, 0.09], roughness=0.85)
    pbr(a, "plate_red", [0.56, 0.065, 0.04], roughness=0.38)
    pbr(a, "plate_blue", [0.025, 0.21, 0.45], roughness=0.38)
    pbr(a, "court_green", [0.13, 0.32, 0.27], roughness=0.92)
    pbr(a, "pool_cloth", [0.04, 0.30, 0.25], roughness=0.96, texture="leather_white", uv=(5, 5))
    dome = UsdLux.DomeLight.Define(b.stage, "/World/Lights/Dome")
    dome.CreateTextureFileAttr(str(resolve_asset(b.config["visuals"]["hdr"])))
    dome.CreateIntensityAttr(800)
    for i, pos in enumerate(([0.8, -1.2, 2.8], [-1.2, -0.5, 2.8], [2.2, 0.2, 2.8])):
        light = UsdLux.RectLight.Define(b.stage, f"/World/Lights/Studio{i}")
        light.AddTranslateOp().Set(Gf.Vec3d(*pos))
        light.CreateWidthAttr(1.5)
        light.CreateHeightAttr(1.0)
        light.CreateIntensityAttr(900)
    # Properly proportioned benches and complete sourced chairs.
    for x in [-1.25, 1.55]:
        tag = "Left" if x < 0 else "Right"
        bench_y = 1.48 if b.kind == "C3" else 1.25
        solid(
            b, "/World/Dressing/Bench" + tag, [x, bench_y, 0.46], [0.85, 0.34, 0.07], "clean_wood"
        )
        for dx in [-0.32, 0.32]:
            rod(
                b,
                "/World/Dressing/Leg" + tag + str(int(dx * 100) + 100),
                [x + dx, bench_y, 0.04],
                [x + dx, bench_y, 0.44],
                0.022,
                "steel",
            )
    title = {
        "B3": "STRENGTH / CONTROL",
        "B4": "STOP / GO ARENA",
        "C1": "THE POOL ROOM",
        "C3": "TENNIS TRAINING CLUB",
    }[b.kind]
    panel(
        b,
        a,
        "/World/Studio/Brand",
        [0.3, 1.67, 2.10],
        [2.2, 0.45],
        title,
        "PRECISION IN MOTION",
        style="title",
        accent=(222, 177, 102),
    )


def display(b, center, width=0.85):
    b.display_center = np.array(center)
    b.display_width = width
    solid(b, "/World/Display/Case", center, [width + 0.06, 0.06, 0.29], "ink", 0.015)
    vertical_label(
        b,
        "/World/Display/Title",
        b.config["task_id"]
        + " / "
        + {"B3": "LIFT", "B4": "FREEZE", "C1": "POOL", "C3": "BALL SERVICE"}[b.kind],
        np.array(center) + [0, -0.033, 0.087],
        [width, 0.046],
    )


def build_scene(b):
    from isaacsim.core.api.objects import FixedCuboid
    from isaacsim.core.utils.rotations import gf_quat_to_np_array
    from isaacsim.sensors.camera import Camera
    from pxr import Gf

    datum = [0, 0, 0.10]
    b.world.scene.add(
        FixedCuboid(
            "/World/Table", name="table", position=np.array(datum), scale=np.array([0.3, 0.4, 0.2])
        )
    )
    room(b)
    if b.kind == "B3":
        from roboclock.envs.sports.bench_press.scene import build
    else:
        from roboclock.envs.sports.pool_rack.scene import build
    build(b)
    cp, target = (np.array(x, float) for x in b.view)
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*cp), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    cq = gf_quat_to_np_array(view.GetInverse().ExtractRotationQuat())
    b.camera_position, b.camera_orientation = cp, cq
    b.camera = Camera(
        "/World/Camera",
        position=cp,
        orientation=cq,
        resolution=tuple(
            int(n * b.config["visuals"].get("render_scale", 1))
            for n in b.config["sim"]["camera_resolution"]
        ),
    )


def update_cues(b, task):
    if b.kind == "B4":
        red = task.red() is not None
        if red != getattr(b, "signal_red", None):
            b.signal_red = red
            for name, active in [("Red", red), ("Green", not red)]:
                bind(
                    b,
                    "/World/Signal/" + name,
                    b.appearance.material("signal_" + name + ("_on" if active else "_off")),
                )
    label = task.display()
    if label == getattr(b, "cue_label", None):
        return
    b.cue_label = label
    for i, text in enumerate(label):
        vertical_label(
            b,
            f"/World/Display/Line{i}",
            text,
            b.display_center + [0, -0.034, 0.014 - i * 0.069],
            [b.display_width, 0.050],
        )
