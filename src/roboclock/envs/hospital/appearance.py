"""Hospital room, props and lighting. Visual geometry only: nothing here collides.

Replaces the laboratory room (plaster wall, outlet strip, lab sign, analyzer) with a clinical bay:
pale walls, a light bench, a wall monitor, medical gas outlets, a hand-sanitizer dispenser, a sharps
bin, an infusion pump, a privacy curtain and an IV pole. Labels carry no hidden event schedule.
This room is the scene of the bench tasks B2 and B3; the other tasks stand in the ward
(bedside/ward.py).
"""

from pathlib import Path

from roboclock.envs.hospital.emergency_scenes import EmergencyScenes
from roboclock.envs.lab.appearance import LabAppearance

# name -> (color, roughness, metallic)
HOSPITAL_PALETTE = {
    "bench_top": ([0.58, 0.61, 0.62], 0.40, 0.0),
    "hosp_wall": ([0.80, 0.83, 0.85], 0.85, 0.0),
    "hosp_floor": ([0.66, 0.70, 0.70], 0.22, 0.0),
    "hosp_base": ([0.74, 0.77, 0.79], 0.45, 0.0),
    "cabinet_white": ([0.90, 0.92, 0.92], 0.50, 0.0),
    "rail": ([0.30, 0.62, 0.66], 0.50, 0.0),
    "curtain": ([0.36, 0.62, 0.68], 0.90, 0.0),
    "curtain_dark": ([0.22, 0.45, 0.52], 0.90, 0.0),
    "sterile_blue": ([0.20, 0.46, 0.72], 0.70, 0.0),
    "stainless": ([0.80, 0.82, 0.84], 0.28, 0.85),
    "sharps_red": ([0.78, 0.08, 0.06], 0.45, 0.0),
    "sharps_lid": ([0.95, 0.78, 0.10], 0.45, 0.0),
    "screen_dark": ([0.02, 0.03, 0.04], 0.15, 0.0),
    "iv_bag": ([0.86, 0.93, 0.96], 0.12, 0.0),
    "liquid": ([0.93, 0.96, 0.98], 0.90, 0.0),  # matte, so it cannot mirror dark surroundings
    "pill_orange": ([0.95, 0.55, 0.20], 0.40, 0.0),
    "pill_red": ([0.80, 0.18, 0.15], 0.40, 0.0),
    "clock_face": ([0.96, 0.96, 0.94], 0.50, 0.0),
    "label_paper": ([0.96, 0.96, 0.94], 0.60, 0.0),
    "label_blue": ([0.69, 0.82, 0.90], 0.60, 0.0),
    "tissue_white": ([0.97, 0.97, 0.96], 0.90, 0.0),
    "mug_white": ([0.95, 0.95, 0.93], 0.25, 0.0),
    "pen_blue": ([0.10, 0.22, 0.80], 0.40, 0.0),
    "pen_black": ([0.05, 0.05, 0.06], 0.40, 0.0),
    "pen_red": ([0.80, 0.10, 0.10], 0.40, 0.0),
    "bottle_white": ([0.93, 0.94, 0.95], 0.40, 0.0),
    "or_wall": ([0.80, 0.89, 0.87], 0.80, 0.0),
    "drape_green": ([0.10, 0.42, 0.38], 0.85, 0.0),
    "skin": ([0.88, 0.68, 0.58], 0.60, 0.0),
    "lamp_white": ([0.95, 0.96, 0.96], 0.30, 0.0),
    "screen_green": ([0.15, 0.85, 0.40], 0.30, 0.0),
    "gas_yellow": ([0.95, 0.80, 0.10], 0.35, 0.0),
    "gas_green": ([0.15, 0.70, 0.30], 0.35, 0.0),
    "aed_blue": ([0.10, 0.25, 0.55], 0.40, 0.0),
    "fire_red": ([0.78, 0.06, 0.05], 0.45, 0.0),
    "shock_orange": ([1.00, 0.45, 0.05], 0.35, 0.0),
    "betadine": ([0.72, 0.38, 0.10], 0.45, 0.0),
    "blood_red": ([0.55, 0.02, 0.05], 0.18, 0.0),
    "cap_white": ([0.93, 0.94, 0.95], 0.45, 0.0),
    "cap_blue": ([0.10, 0.35, 0.70], 0.45, 0.0),
    "pill_yellow": ([0.96, 0.88, 0.45], 0.40, 0.0),
    "pill_white": ([0.95, 0.95, 0.93], 0.40, 0.0),
    "glove_blue": ([0.15, 0.42, 0.78], 0.55, 0.0),
    "glove_purple": ([0.48, 0.28, 0.66], 0.55, 0.0),
    "glove_white": ([0.90, 0.92, 0.93], 0.55, 0.0),
    "shelf_white": ([0.88, 0.90, 0.91], 0.40, 0.0),
    "clip_board": ([0.55, 0.38, 0.22], 0.60, 0.0),
}
# Palette names drawn with a texture set instead of a flat color: name -> (set, tint or None).
PALETTE_TEXTURES = {
    "stainless": ("stainless_brushed", None),
    "steel": ("stainless_brushed", None),
    "aluminum": ("aluminum_brushed", None),
    "rubber": ("rubber", None),
    "polymer": ("plastic_matte", (0.74, 0.77, 0.79)),
    "cabinet_white": ("plastic_matte", (0.98, 0.98, 0.98)),
    "shelf_white": ("plastic_matte", (0.96, 0.97, 0.97)),
    "bottle_white": ("plastic_white", (0.97, 0.97, 0.98)),
    "cap_white": ("plastic_white", (0.97, 0.97, 0.98)),
    "cap_blue": ("plastic_white", (0.16, 0.42, 0.80)),
    "sterile_blue": ("fabric_wrap", (0.34, 0.60, 0.92)),
    "drape_green": ("fabric_wrap", (0.18, 0.62, 0.55)),
    "label_paper": ("paper", None),
    "tissue_white": ("paper", None),
}
GAS_OUTLETS = (("O2", [0.15, 0.70, 0.30]), ("AIR", [0.92, 0.92, 0.90]), ("VAC", [0.95, 0.80, 0.15]))
# Fixed bench equipment the clutter sampler must keep clear: (center xy, half extents xy).
DECOR_KEEPOUTS = (((0.86, -0.32), (0.10, 0.13)),)


def blood_label_texture(group):
    """Blood unit label: red header, big ABO/Rh group, unit number."""
    import hashlib
    import os

    from PIL import Image, ImageDraw, ImageFont

    cache = Path(os.environ.get("ROBOCLOCK_ASSET_CACHE", Path.home() / ".cache/roboclock")) / "labels"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"blood_{hashlib.sha256(group.encode()).hexdigest()[:12]}.png"
    if path.exists():
        return path

    def font(size):
        file = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
        return (
            ImageFont.truetype(str(file), size)
            if file.exists()
            else ImageFont.load_default(size=size)
        )

    image = Image.new("RGB", (384, 368), (250, 250, 248))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 384, 86), fill=(176, 28, 36))
    draw.text((192, 44), "BLOOD", fill=(255, 255, 255), font=font(54), anchor="mm")
    draw.text((192, 190), group, fill=(150, 20, 28), font=font(92), anchor="mm")
    draw.text((192, 290), "UNIT 4471  RBC", fill=(40, 40, 40), font=font(34), anchor="mm")
    draw.rectangle((0, 330, 384, 368), fill=(215, 215, 210))
    image.save(path)
    return path


# NVIDIA Isaac hospital props (CC BY 4.0) per task: (asset, floor xy of its center, yaw in radians).
_BIN = ("SM_TrashCan", (1.62, 0.05), 0.0)
HOSPITAL_PROPS = {
    "B2": (("SM_GasCart_01b", (1.45, 0.62), 0.0), _BIN),
    "B3": (("SM_FirstAidKit_01a", (1.40, 0.45), 1.5708), _BIN),
}

# Converted Sketchfab models (CC BY; see assets/models/credits.json) on the floor: (model, xy, yaw).
HOSPITAL_MODELS = {
    "B2": (("aed", (1.00, -0.68), 3.1416, 0.7675),),  # a second, wall-side AED on the counter
    "B3": (("fire_extinguisher", (1.40, 0.62), 0.0),),
}


class HospitalAppearance(EmergencyScenes, LabAppearance):
    serial_pattern = False  # the barcode strip read as black residue through the glass

    def __init__(self, stage, world, config):
        super().__init__(stage, world, config)
        # Shared palette names that stand for a real surface get its CC0 texture set, so every
        # part built with them (bezels, trays, poles, casters, wraps, cards) is textured.
        for name, (texture_set, tint) in PALETTE_TEXTURES.items():
            self.textured(name, texture_set, color=tint)
        for name, (color, roughness, metallic) in HOSPITAL_PALETTE.items():
            self.material(name, color=color, roughness=roughness, metallic=metallic)
        self.material("monitor_green", color=[0.10, 0.90, 0.40], roughness=0.3, emissive=True)
        self.material("monitor_amber", color=[0.95, 0.70, 0.10], roughness=0.3, emissive=True)

    def label_image(self, text, color):
        if text.startswith("BLOOD|"):
            return blood_label_texture(text.split("|")[1])
        return super().label_image(text, color)

    # --- per-task background dressing ------------------------------------------------------

    def dress_task(self, layout):
        if layout.task_id == "B2":
            self.dress_cardiac_arrest(layout)
        elif layout.task_id == "B3":
            from roboclock.envs.hospital import spill_scene

            spill_scene.dress(self, layout)

    def dress_hospital_props(self, layout):
        """Real NVIDIA hospital models on the floor beside the bench, where the camera sees them.

        Low pieces only: they must not hide the bench from the camera at the front right, and they
        stay clear of the arm's reach. Visual only (no colliders).
        """
        from roboclock.envs.hospital.props import add_prop

        for index, (name, xy, yaw) in enumerate(HOSPITAL_PROPS.get(layout.task_id, ())):
            add_prop(self.stage, name, f"/World/HospitalProps/prop_{index}_{name}", xy, yaw)
        from roboclock.envs.hospital.props import add_model, model_size

        for index, (name, xy, yaw, *height) in enumerate(HOSPITAL_MODELS.get(layout.task_id, ())):
            if model_size(name) is not None:
                add_model(
                    self.stage,
                    name,
                    f"/World/HospitalModels/model_{index}_{name}",
                    (*xy, height[0] if height else 0.0),
                    yaw=yaw,
                )

    # --- lighting ------------------------------------------------------------------------

    def lights(self, layout):
        super().lights(layout)
        from pxr import Gf, UsdGeom, UsdLux

        # Even, bright overhead panel like a ward ceiling light.
        panel = UsdLux.RectLight.Define(self.stage, "/World/Lighting/CeilingPanel")
        panel.CreateIntensityAttr(self.config["visuals"].get("ceiling_intensity", 260.0))
        panel.CreateWidthAttr(1.4)
        panel.CreateHeightAttr(0.9)
        panel.CreateEnableColorTemperatureAttr(True)
        panel.CreateColorTemperatureAttr(5600.0)
        UsdGeom.Xformable(panel).AddTranslateOp().Set(Gf.Vec3d(0.45, -0.05, 2.3))

    def glass(self):
        """Clearer glass than the lab's: the thick absorption depth made vials look black."""
        from pxr import Gf, Sdf

        first = "glass" not in self.materials
        material = super().glass()
        if first:
            shader = material.shaders_list[0]
            shader.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(True)
            shader.CreateInput("depth", Sdf.ValueTypeNames.Float).Set(0.004)
            shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(0.97, 0.99, 1.0)
            )
        return material

    def vial(self, path, radius, height, cap_material):
        """Opaque white plastic bottle with a colored cap, in place of the lab's glass vial."""
        body_height = height - 0.018
        self.cylinder(
            f"{path}/PlasticBody",
            [0, 0, -height / 2 + body_height / 2],
            radius,
            body_height,
            "bottle_white",
        )
        self.cylinder(
            f"{path}/PlasticShoulder",
            [0, 0, height / 2 - 0.022],
            radius * 0.82,
            0.008,
            "bottle_white",
        )
        self.cylinder(
            f"{path}/PlasticCap", [0, 0, height / 2 - 0.008], radius * 0.86, 0.016, cap_material
        )

    def label(self, path, text, center, size, color=(0.1, 0.35, 0.5), *, cylindrical_radius=None):
        """No label on the small curved vial: it rendered as a black patch in front of the liquid."""
        if cylindrical_radius is not None and path.endswith("/Label"):
            return None
        return super().label(path, text, center, size, color, cylindrical_radius=cylindrical_radius)

    # --- room ----------------------------------------------------------------------------

    def cylinder(self, path, center, radius, height, material, axis="Z"):
        from pxr import Gf, UsdGeom, UsdShade

        shape = UsdGeom.Cylinder.Define(self.stage, path)
        shape.CreateRadiusAttr(float(radius))
        shape.CreateHeightAttr(float(height))
        shape.CreateAxisAttr(axis)
        shape.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in center]))
        visual = self.material(material) if isinstance(material, str) else material
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(visual.material)
        return shape

    def workbench(self, layout):
        from pxr import Usd, UsdGeom, UsdShade

        z = layout.table_height
        if not layout.info.get("hide_bench"):
            for i, (x, y) in enumerate(((-0.005, -0.48), (0.90, -0.48), (-0.005, 0.48), (0.90, 0.48))):
                self.cube(f"/World/Bench/Leg_{i}", [x, y, 0.34], [0.045, 0.045, 0.68], "stainless")
            self.cube("/World/Bench/Apron", [0.45, 0.0, 0.66], [0.94, 1.02, 0.06], "stainless")
            self.cube("/World/Bench/Mount", [0.0, 0.0, z + 0.003], [0.14, 0.16, 0.006], "aluminum")
        if layout.info.get("bedside_task"):
            from roboclock.envs.hospital.bedside.ward import build_ward

            build_ward(self, layout)
        else:
            self.room(z)
            self.wall_fixtures()
            self.wall_extras()
            self.everyday_objects()
            self.equipment(z, sharps_x=0.10, pump=layout.task_id != "B2")
            self.props(layout)
            self.dress_task(layout)
            self.dress_hospital_props(layout)
        ground = self.stage.GetPrimAtPath("/World/defaultGroundPlane")
        if ground.IsValid():
            for child in Usd.PrimRange(ground):
                if child.IsA(UsdGeom.Gprim):
                    UsdShade.MaterialBindingAPI.Apply(child).Bind(self.floor_material().material)

    # CC0 PBR sets in assets/textures (sources.json): name -> (repeats per meter, metallic,
    # roughness, normal strength). Tintable sets are near-white and take the part's color.
    TEXTURE_SETS = {
        "stainless_brushed": (6.0, 0.9, 0.32, 0.25),
        "aluminum_brushed": (8.0, 0.85, 0.28, 0.2),
        "powder_coat_dark": (5.0, 0.35, 0.55, 0.3),
        "plastic_white": (5.0, 0.0, 0.35, 0.15),
        "plastic_matte": (5.0, 0.0, 0.6, 0.2),
        "silicone": (8.0, 0.0, 0.55, 0.2),
        "foam": (6.0, 0.0, 0.9, 0.5),
        "fabric_wrap": (10.0, 0.0, 0.85, 0.5),
        "paper": (4.0, 0.0, 0.8, 0.1),
        "rubber": (12.0, 0.0, 0.85, 0.35),
    }

    def textured(self, name, texture_set, *, color=None, roughness=None, metallic=None,
                 repeats=None, normal_strength=None):
        """A textured PBR material for any visual part (mesh, cube or cylinder).

        The maps are projected in the part's own space (meters for authored meshes), so the grain
        keeps one density on every part and follows it when it moves. ``color`` tints the map:
        use it with the tintable white sets (plastic_*, silicone, fabric_wrap, paper).
        """
        if name in self.materials:
            return self.materials[name]
        from pxr import Gf, Sdf

        from roboclock.resources import resolve_asset

        per_meter, metal, rough, bump = self.TEXTURE_SETS[texture_set]
        root = resolve_asset("env://textures", environment="hospital")
        files = {s: root / f"{texture_set}_{s}_1k.png" for s in ("diff", "rough", "nor_gl")}
        missing = [str(f) for f in files.values() if not f.exists()]
        if missing:
            raise FileNotFoundError(f"Missing texture maps: {missing}")
        material = self.material(
            name,
            color=[1.0, 1.0, 1.0],
            roughness=rough if roughness is None else roughness,
            metallic=metal if metallic is None else metallic,
        )
        shaders = getattr(material, "shaders_list", None)
        if not shaders:  # a test stub without a shader network keeps its plain material
            return material
        shader = shaders[0]
        for suffix, parameter, space in (
            ("diff", "diffuse_texture", "sRGB"),
            ("rough", "reflectionroughness_texture", "raw"),
            ("nor_gl", "normalmap_texture", "raw"),
        ):
            texture = shader.CreateInput(parameter, Sdf.ValueTypeNames.Asset)
            texture.Set(Sdf.AssetPath(str(files[suffix])))
            texture.GetAttr().SetMetadata("colorSpace", space)
        inputs = (
            ("diffuse_tint", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*(color or (1.0, 1.0, 1.0)))),
            ("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float, 0.6),
            ("bump_factor", Sdf.ValueTypeNames.Float, bump if normal_strength is None else normal_strength),
            ("flip_tangent_v", Sdf.ValueTypeNames.Bool, False),
            ("project_uvw", Sdf.ValueTypeNames.Bool, True),
            ("world_or_object", Sdf.ValueTypeNames.Bool, False),
            ("texture_scale", Sdf.ValueTypeNames.Float2,
             Gf.Vec2f(*(2 * [per_meter if repeats is None else repeats]))),
        )
        for parameter, kind, value in inputs:
            shader.CreateInput(parameter, kind).Set(value)
        return material

    def texture_robot_mounts(self):
        """Light grey matte shells on the arm mounting columns, matching the white X5 arms."""
        from pxr import UsdShade

        coat = self.textured("robot_mount_coat", "plastic_matte", color=(0.86, 0.88, 0.90))
        for side in (0, 1):
            prim = self.stage.GetPrimAtPath(f"/World/ARXMount{side}")
            if prim.IsValid():
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    coat.material, UsdShade.Tokens.strongerThanDescendants
                )

    def floor_material(self):
        """Speckled terrazzo (procedural maps); falls back to plain vinyl if they are missing."""
        if "terrazzo" in self.materials:
            return self.materials["terrazzo"]
        import numpy as np
        from isaacsim.core.api.materials import OmniPBR
        from pxr import Sdf

        from roboclock.resources import resolve_asset

        root = resolve_asset("env://textures", environment="hospital")
        files = {s: root / f"terrazzo_{s}_1k.png" for s in ("diff", "rough", "nor_gl")}
        if not all(f.exists() for f in files.values()):
            return self.material("hosp_floor")
        material = OmniPBR("/World/Materials/TerrazzoFloor", color=np.array([0.80, 0.82, 0.83]))
        shader = material.shaders_list[0]
        for suffix, parameter, space in (
            ("diff", "diffuse_texture", "sRGB"),
            ("rough", "reflectionroughness_texture", "raw"),
            ("nor_gl", "normalmap_texture", "raw"),
        ):
            texture = shader.CreateInput(parameter, Sdf.ValueTypeNames.Asset)
            texture.Set(Sdf.AssetPath(str(files[suffix])))
            texture.GetAttr().SetMetadata("colorSpace", space)
        shader.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(
            0.7
        )
        shader.CreateInput("bump_factor", Sdf.ValueTypeNames.Float).Set(0.2)
        shader.CreateInput("flip_tangent_v", Sdf.ValueTypeNames.Bool).Set(False)
        shader.CreateInput("world_or_object", Sdf.ValueTypeNames.Bool).Set(True)
        material.set_texture_scale(1.2, 1.2)
        material.set_reflection_roughness(0.3)
        self.materials["terrazzo"] = material
        return material

    def room(self, z):
        self.cube("/World/Room/BackWall", [0.4, -0.84, 1.4], [7.0, 0.06, 2.8], "hosp_wall")
        self.cube(
            "/World/Room/SideWall", [-1.45, 0.9, 1.4], [0.06, 3.5, 2.8], "hosp_wall"
        )  # closes the room behind the curtain
        self.cube("/World/Room/Baseboard", [0.4, -0.797, 0.07], [7.0, 0.02, 0.10], "hosp_base")
        # Upper wall cabinets at the two ends; the middle of the wall carries the equipment.
        upper = [-0.30, 0.96]
        for i, x in enumerate(upper):
            self.cube(
                f"/World/Room/Cabinet_{i}", [x, -0.91, 1.62], [0.40, 0.18, 0.46], "cabinet_white"
            )
            self.cube(
                f"/World/Room/CabinetDoor_{i}",
                [x, -0.81, 1.62],
                [0.386, 0.016, 0.44],
                "cabinet_white",
            )
            self.cube(
                f"/World/Room/CabinetHandle_{i}",
                [x + 0.12, -0.792, 1.58],
                [0.012, 0.018, 0.10],
                "steel",
            )
        # Protective wall rail with brackets.
        self.cube("/World/Room/WallRail", [0.4, -0.785, 0.95], [7.0, 0.035, 0.12], "rail")
        self.cube(
            "/World/Room/WallRailTrim", [0.4, -0.7655, 0.95], [7.0, 0.004, 0.125], "cabinet_white"
        )
        for i, x in enumerate((-0.80, 1.60)):  # end caps
            self.cube(f"/World/Room/RailCap_{i}", [x, -0.785, 0.95], [0.02, 0.04, 0.125], "rail")
        for i, x in enumerate([-0.30, 0.40, 1.10]):
            self.cube(
                f"/World/Room/RailBracket_{i}", [x, -0.805, 0.95], [0.03, 0.02, 0.05], "steel"
            )
        # Back counter and lower cabinets: light top, white cabinets.
        self.cube("/World/Room/BackCounter", [0.40, -0.66, 0.74], [1.8, 0.25, 0.055], "bench_top")
        for i, x in enumerate([-0.16, 0.28, 0.72, 1.16]):
            self.cube(
                f"/World/Room/LowerCabinet_{i}",
                [x, -0.72, 0.38],
                [0.425, 0.26, 0.66],
                "cabinet_white",
            )
            for row in range(3):
                self.cube(
                    f"/World/Room/Drawer_{i}_{row}",
                    [x, -0.58, 0.18 + row * 0.20],
                    [0.407, 0.015, 0.185],
                    "paper",
                )
                self.cube(
                    f"/World/Room/DrawerHandle_{i}_{row}",
                    [x, -0.561, 0.19 + row * 0.20],
                    [0.12, 0.020, 0.010],
                    "steel",
                )

    def wall_fixtures(self):
        # Patient monitor on the wall: dark screen with simple green and amber traces.
        self.cube("/World/Room/MonitorBezel", [0.33, -0.775, 1.50], [0.48, 0.03, 0.31], "rubber")
        self.cube(
            "/World/Room/MonitorScreen", [0.33, -0.758, 1.50], [0.45, 0.004, 0.28], "screen_dark"
        )
        for i, (dz, width, material) in enumerate(
            (
                (0.07, 0.36, "monitor_green"),
                (0.0, 0.36, "monitor_amber"),
                (-0.07, 0.30, "monitor_green"),
            )
        ):
            self.cube(
                f"/World/Room/MonitorTrace_{i}",
                [0.30, -0.755, 1.50 + dz],
                [width, 0.002, 0.008],
                material,
            )
        self.label(
            "/World/Room/MonitorReadout", "HR 72  SpO2 98", [0.33, -0.753, 1.405], [0.30, 0.040]
        )
        # Medical gas outlet panel.
        self.cube("/World/Room/GasPanel", [0.82, -0.785, 1.12], [0.34, 0.025, 0.14], "aluminum")
        for i, (text, color) in enumerate(GAS_OUTLETS):
            x = 0.82 + (i - 1) * 0.10
            self.cube(
                f"/World/Room/GasOutlet_{i}",
                [x, -0.770, 1.12],
                [0.060, 0.012, 0.060],
                self.material(f"Gas_{text}", color=color, roughness=0.4),
            )
            self.label(f"/World/Room/GasLabel_{i}", text, [x, -0.763, 1.065], [0.055, 0.022])
        # Hand-sanitizer dispenser.
        self.cube(
            "/World/Room/Sanitizer", [0.05, -0.77, 1.22], [0.075, 0.06, 0.20], "cabinet_white"
        )
        self.cube("/World/Room/SanitizerLever", [0.05, -0.735, 1.17], [0.020, 0.040, 0.012], "rail")
        self.label("/World/Room/SanitizerLabel", "SANITIZER", [0.05, -0.739, 1.27], [0.065, 0.026])

    def wall_extras(self):
        """Clock, soap dispenser, hygiene poster and a records computer, as in a clinic bay."""
        # Wall clock (disc facing into the room).
        self.cylinder(
            "/World/Room/ClockRim", [0.66, -0.797, 1.80], 0.112, 0.016, "rubber", axis="Y"
        )
        self.cylinder(
            "/World/Room/ClockFace", [0.66, -0.788, 1.80], 0.104, 0.014, "clock_face", axis="Y"
        )
        self.cube(
            "/World/Room/ClockMinute", [0.66, -0.7795, 1.832], [0.006, 0.002, 0.070], "rubber"
        )
        self.cube("/World/Room/ClockHour", [0.688, -0.7795, 1.80], [0.052, 0.002, 0.007], "rubber")
        self.cylinder(
            "/World/Room/ClockHub", [0.66, -0.7785, 1.80], 0.007, 0.004, "rubber", axis="Y"
        )
        # Blue soap dispenser beside the sanitizer, and a hand-hygiene poster above both.
        self.cube(
            "/World/Room/SoapDispenser", [-0.07, -0.77, 1.22], [0.07, 0.06, 0.20], "sterile_blue"
        )
        self.cube(
            "/World/Room/SoapLever", [-0.07, -0.735, 1.17], [0.020, 0.040, 0.012], "cabinet_white"
        )
        self.label("/World/Room/SoapLabel", "SOAP", [-0.07, -0.739, 1.27], [0.055, 0.026])
        self.cube("/World/Room/PosterFrame", [-0.01, -0.792, 1.60], [0.20, 0.008, 0.27], "steel")
        self.cube("/World/Room/Poster", [-0.01, -0.786, 1.60], [0.18, 0.004, 0.25], "paper")
        self.label(
            "/World/Room/PosterText",
            "HAND HYGIENE",
            [-0.01, -0.783, 1.60],
            [0.16, 0.05],
            [0.10, 0.45, 0.50],
        )
        # Records computer on the back counter.
        top = 0.7675
        self.cube(
            "/World/Equipment/PcBase", [-0.16, -0.70, top + 0.006], [0.14, 0.10, 0.012], "stainless"
        )
        self.cube(
            "/World/Equipment/PcNeck", [-0.16, -0.72, top + 0.075], [0.035, 0.03, 0.13], "stainless"
        )
        self.cube(
            "/World/Equipment/PcBezel", [-0.16, -0.735, top + 0.20], [0.30, 0.020, 0.19], "rubber"
        )
        self.cube(
            "/World/Equipment/PcScreen",
            [-0.16, -0.724, top + 0.20],
            [0.28, 0.003, 0.17],
            "screen_dark",
        )
        self.label(
            "/World/Equipment/PcText",
            "PATIENT RECORD",
            [-0.16, -0.7215, top + 0.20],
            [0.24, 0.12],
            [0.15, 0.45, 0.60],
        )
        self.cube(
            "/World/Equipment/Keyboard",
            [-0.16, -0.62, top + 0.008],
            [0.26, 0.09, 0.016],
            "cabinet_white",
        )

    def group(self, path, center, rx=0.0, ry=0.0, rz=0.0):
        """A posed parent prim: children use local coordinates and tilt with it."""
        from pxr import Gf, UsdGeom

        xform = UsdGeom.Xform.Define(self.stage, path)
        xform.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in center]))
        for angle, op in (
            (rx, xform.AddRotateXOp),
            (ry, xform.AddRotateYOp),
            (rz, xform.AddRotateZOp),
        ):
            if angle:
                op().Set(float(angle))
        return path

    def sphere(self, path, center, radius, material):
        from pxr import Gf, UsdGeom, UsdShade

        shape = UsdGeom.Sphere.Define(self.stage, path)
        shape.CreateRadiusAttr(float(radius))
        shape.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in center]))
        visual = self.material(material) if isinstance(material, str) else material
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(visual.material)
        return shape

    def gloves(self, path, x, y, z, material):
        """Two disposable gloves pulled up out of a dispenser slot, with cuffs and fingers."""
        poses = ((-0.011, 0.000, 0.000, -7, 4), (0.012, -0.004, 0.006, 6, -5))
        for g, (dx, dy, dz, tilt, spin) in enumerate(poses):
            base = self.group(f"{path}/Glove_{g}", [x + dx, y + dy, z + dz], ry=tilt, rz=spin)
            self.cube(f"{base}/Cuff", [0, 0, 0.004], [0.050, 0.006, 0.014], material)
            self.cube(f"{base}/Palm", [0, 0, 0.034], [0.046, 0.004, 0.050], material)
            fingers = (
                (-0.0165, -9, 0.040),
                (-0.0055, -3, 0.047),
                (0.0055, 3, 0.045),
                (0.0165, 9, 0.036),
            )
            for f, (fx, splay, length) in enumerate(fingers):
                finger = self.group(
                    f"{base}/Finger_{f}", [fx, 0, 0.056 + length / 2 - 0.006], ry=splay
                )
                self.cube(f"{finger}/Body", [0, 0, 0], [0.0092, 0.0042, length], material)
            thumb = self.group(f"{base}/Thumb", [0.027, 0, 0.040], ry=-48)
            self.cube(f"{thumb}/Body", [0, 0, 0.012], [0.012, 0.0042, 0.034], material)

    def everyday_objects(self):
        """Ordinary things found around a nursing counter, as in a lived-in clinic bay."""
        import numpy as np

        top = 0.7675
        self.cylinder("/World/Everyday/PenCup", [0.21, -0.690, top + 0.043], 0.033, 0.086, "rubber")
        pens = (
            (-0.010, 0.004, -8, 6, "pen_blue", 0.150),
            (0.008, -0.006, 5, -9, "pen_black", 0.140),
            (0.004, 0.010, -12, 3, "pen_red", 0.145),
            (-0.004, -0.010, 7, 11, "pen_blue", 0.135),
        )
        for k, (dx, dy, rx, ry, material, h) in enumerate(pens):
            pen = self.group(
                f"/World/Everyday/Pen_{k}", [0.21 + dx, -0.690 + dy, top + 0.040], rx=rx, ry=ry
            )
            self.cylinder(f"{pen}/Barrel", [0, 0, h / 2], 0.0045, h, material)
            self.cylinder(f"{pen}/Tip", [0, 0, 0.003], 0.0025, 0.006, "steel")
        self.cylinder(
            "/World/Everyday/CreamBottle",
            [0.575, -0.640, top + 0.060],
            0.028,
            0.120,
            "cabinet_white",
        )
        self.cylinder(
            "/World/Everyday/CreamCap", [0.575, -0.640, top + 0.125], 0.012, 0.012, "sterile_blue"
        )
        self.cube(
            "/World/Everyday/CreamPump",
            [0.585, -0.640, top + 0.145],
            [0.030, 0.010, 0.012],
            "sterile_blue",
        )
        self.cylinder(
            "/World/Everyday/Mug", [0.670, -0.655, top + 0.045], 0.036, 0.090, "mug_white"
        )
        self.cube(
            "/World/Everyday/MugHandle",
            [0.714, -0.655, top + 0.048],
            [0.012, 0.010, 0.050],
            "mug_white",
        )
        self.cube(
            "/World/Everyday/MugHandleTop",
            [0.710, -0.655, top + 0.070],
            [0.020, 0.010, 0.010],
            "mug_white",
        )
        self.cylinder(
            "/World/Everyday/MugCoffee", [0.670, -0.655, top + 0.089], 0.032, 0.002, "clip_board"
        )
        cx, cy = 0.96, -0.592
        for i in range(30):
            angle = 2 * np.pi * i / 30
            self.sphere(
                f"/World/Everyday/Stethoscope/Tube_{i}",
                [cx + 0.050 * np.cos(angle), cy + 0.050 * np.sin(angle), top + 0.0048],
                0.0048,
                "rubber",
            )
        self.cylinder(
            "/World/Everyday/Stethoscope/Chest",
            [cx + 0.050, cy, top + 0.006],
            0.022,
            0.012,
            "stainless",
        )
        self.cylinder(
            "/World/Everyday/Stethoscope/ChestFace",
            [cx + 0.050, cy, top + 0.0125],
            0.016,
            0.002,
            "rubber",
        )
        for side in (-1, 1):
            for i in range(7):
                self.sphere(
                    f"/World/Everyday/Stethoscope/Ear{'L' if side < 0 else 'R'}_{i}",
                    [cx - 0.050 + 0.004 * i, cy + side * (0.004 + 0.004 * i), top + 0.0048],
                    0.0042,
                    "rubber",
                )
            self.sphere(
                f"/World/Everyday/Stethoscope/EarTip{'L' if side < 0 else 'R'}",
                [cx - 0.020, cy + side * 0.034, top + 0.0048],
                0.0065,
                "stainless",
            )
        self.cylinder(
            "/World/Everyday/SprayBottle",
            [1.080, -0.690, top + 0.075],
            0.030,
            0.150,
            "cabinet_white",
        )
        self.cylinder(
            "/World/Everyday/SprayNeck", [1.080, -0.690, top + 0.160], 0.013, 0.025, "sterile_blue"
        )
        self.cube(
            "/World/Everyday/SprayHead",
            [1.080, -0.676, top + 0.180],
            [0.030, 0.052, 0.026],
            "sterile_blue",
        )
        self.cube(
            "/World/Everyday/SprayTrigger",
            [1.080, -0.652, top + 0.160],
            [0.016, 0.006, 0.034],
            "sterile_blue",
        )
        self.label(
            "/World/Everyday/SprayLabel",
            "ALCOHOL",
            [1.080, -0.7195, top + 0.085],
            [0.040, 0.050],
            [0.1, 0.4, 0.6],
        )
        self.cube(
            "/World/Everyday/TowelDispenser",
            [1.12, -0.755, 1.14],
            [0.22, 0.085, 0.30],
            "cabinet_white",
        )
        self.cube(
            "/World/Everyday/TowelSlot", [1.12, -0.7125, 1.015], [0.17, 0.004, 0.012], "rubber"
        )
        self.cube(
            "/World/Everyday/TowelSheet",
            [1.12, -0.7135, 0.975],
            [0.15, 0.003, 0.075],
            "tissue_white",
        )
        self.label("/World/Everyday/TowelLabel", "TOWELS", [1.12, -0.7115, 1.16], [0.12, 0.040])

    def ring(self, path, center, width, height, thickness, material, depth=0.006):
        """A flat loop (finger ring or hanging eyelet) in the x-z plane, built from four bars."""
        cx, cy, cz = center
        bar = thickness
        for k, (dx, dz, w, h) in enumerate(
            (
                (0, height / 2 - bar / 2, width, bar),
                (0, -height / 2 + bar / 2, width, bar),
                (-width / 2 + bar / 2, 0, bar, height - 2 * bar),
                (width / 2 - bar / 2, 0, bar, height - 2 * bar),
            )
        ):
            self.cube(
                f"{path}_{k}",
                [cx + dx, cy, cz + dz],
                [w, depth, h],
                material,
            )

    def surgical_tool(self, path, kind, size):
        """Recognizable instrument silhouettes inside the (box) collision envelope; long axis is x."""
        sx, sy, sz = size
        if kind == "scalpel":
            self.cube(
                f"{path}/Handle", [-sx * 0.12, 0, 0], [sx * 0.74, sy * 0.70, sz * 0.72], "stainless"
            )
            for k in range(6):
                self.cube(
                    f"{path}/Groove_{k}",
                    [-sx * 0.42 + 0.008 * k, 0, 0],
                    [0.0016, sy * 0.78, sz * 0.78],
                    "rubber",
                )
            self.cube(
                f"{path}/Blade", [sx * 0.40, 0, 0], [sx * 0.22, 0.0018, sz * 0.56], "stainless"
            )
            self.cube(
                f"{path}/Tip",
                [sx * 0.505, 0, -sz * 0.08],
                [sx * 0.04, 0.0018, sz * 0.30],
                "stainless",
            )
        elif kind == "forceps":
            for side in (-1, 1):
                prong = self.group(
                    f"{path}/Prong_{'L' if side < 0 else 'R'}",
                    [0, side * sy * 0.20, 0],
                    rz=-side * 1.2,
                )
                self.cube(f"{prong}/Arm", [0, 0, 0], [sx * 0.96, sy * 0.30, sz * 0.60], "stainless")
                self.cube(
                    f"{prong}/Tip",
                    [sx * 0.46, -side * sy * 0.03, 0],
                    [sx * 0.05, sy * 0.22, sz * 0.36],
                    "stainless",
                )
            for k in range(5):
                self.cube(
                    f"{path}/Serration_{k}",
                    [-sx * 0.30 + 0.012 * k, 0, 0],
                    [0.0016, sy * 0.95, sz * 0.7],
                    "rubber",
                )
        elif kind in ("scissors", "clamp"):
            jaw = sx * (0.52 if kind == "scissors" else 0.38)
            for side in (-1, 1):
                tag = "L" if side < 0 else "R"
                blade = self.group(
                    f"{path}/Blade_{tag}", [sx * 0.10, side * sy * 0.10, 0], rz=-side * 4
                )
                self.cube(f"{blade}/Body", [jaw * 0.5, 0, 0], [jaw, 0.004, sz * 0.60], "stainless")
                shank = self.group(
                    f"{path}/Shank_{tag}", [-sx * 0.15, side * sy * 0.10, 0], rz=side * 3
                )
                self.cube(f"{shank}/Body", [0, 0, 0], [sx * 0.34, 0.004, sz * 0.55], "stainless")
                self.ring(
                    f"{path}/Ring_{tag}",
                    [-sx * 0.39, side * sy * 0.30, 0],
                    sx * 0.20,
                    sz * 1.5,
                    0.0045,
                    "rubber",
                )
            self.cylinder(f"{path}/Pivot", [sx * 0.10, 0, 0], 0.0045, 0.0045, "steel", axis="Y")
            if kind == "clamp":
                for k in range(4):
                    self.cube(
                        f"{path}/Ratchet_{k}",
                        [-sx * 0.20 + 0.007 * k, 0, 0.005],
                        [0.003, sy * 0.30, 0.004],
                        "stainless",
                    )
        elif kind == "retractor":
            self.cube(
                f"{path}/Handle", [-sx * 0.12, 0, 0], [sx * 0.62, sy * 0.60, sz * 0.74], "stainless"
            )
            self.cube(
                f"{path}/Neck", [sx * 0.27, 0, 0], [sx * 0.16, sy * 0.40, sz * 0.40], "stainless"
            )
            self.cube(
                f"{path}/Blade", [sx * 0.455, 0, 0], [0.004, sy * 1.55, sz * 0.62], "stainless"
            )

    def model_visual(self, path, name, size, mode="length"):
        """Mount a converted model on an object's collision box (centered; box size in meters).

        "length": uniform scale so the model's length matches the box's x extent (tools, syringes).
        "fit": stretch to the box (blood bag, with the hanging loop above it: size is the overall extent).
        Returns False when the model is not installed, so the caller can fall back to the built shapes.
        """
        from roboclock.envs.hospital.props import add_model, model_size

        native = model_size(name)
        if native is None:
            return False
        sx, sy, sz = size
        if mode == "fit":
            scale = (sx / native[0], sy / native[1], sz / native[2])
        else:
            uniform = min(max(sx / native[0], 0.8), 1.6 if name.startswith("tool_") else 1.25)
            scale = (uniform, uniform, uniform)
        add_model(
            self.stage,
            name,
            f"{path}/Model",
            (0.0, 0.0, -size[2] / 2 if mode == "length" else 0.0),
            scale,
        )
        return True

    def model_visual_at(self, path, name, size, z_bottom):
        """Stretch a converted model to `size` with its bottom at z_bottom (relative to the object's center)."""
        from roboclock.envs.hospital.props import add_model, model_size

        native = model_size(name)
        if native is None:
            return False
        scale = tuple(a / b for a, b in zip(size, native))
        add_model(self.stage, name, f"{path}/Model", (0.0, 0.0, z_bottom), scale)
        return True

    def blood_bag_visual(self, path, size, eyelet):
        """A blood unit: red pouch with weld seams, ports, a hanging eyelet and a group label."""
        bx, by, bz = size
        # The real bag (maroon, taped label, hanging hole) over body + loop; the colliders stay as built.
        total = bz + eyelet["height"]
        if self.model_visual_at(path, "blood_bag", (bx, by, total), z_bottom=-bz / 2):
            return
        self.rounded(
            f"{path}/Pouch", [0, 0, 0], [bx - 0.002, by - 0.004, bz - 0.004], "blood_red", 0.016
        )
        self.cube(
            f"{path}/WeldTop", [0, 0, bz / 2 - 0.005], [bx, by * 0.92, 0.010], "cabinet_white"
        )
        self.cube(
            f"{path}/WeldBottom", [0, 0, -bz / 2 + 0.005], [bx, by * 0.92, 0.010], "cabinet_white"
        )
        for k, dx in enumerate((-0.014, 0.014)):
            self.cylinder(
                f"{path}/Port_{k}", [dx, 0, -bz / 2 + 0.006], 0.006, 0.014, "cabinet_white"
            )
        self.ring(
            f"{path}/Eyelet",
            [0, 0, bz / 2 + eyelet["height"] / 2],
            eyelet["width"],
            eyelet["height"],
            eyelet["bar"],
            "cabinet_white",
            depth=eyelet["thickness"],
        )
        if self.config["visuals"]["labels"]:
            self.label(
                f"{path}/BagLabel", "BLOOD|O NEG", [0, by / 2 + 0.0008, 0.004], [0.072, 0.070]
            )

    def equipment(self, z, sharps_x=0.10, pump=True):
        # Sharps container on the back counter.
        self.cube(
            "/World/Equipment/SharpsBin",
            [sharps_x, -0.66, 0.7675 + 0.10],
            [0.12, 0.10, 0.20],
            "sharps_red",
        )
        self.cube(
            "/World/Equipment/SharpsLid",
            [sharps_x, -0.66, 0.7675 + 0.205],
            [0.125, 0.105, 0.020],
            "sharps_lid",
        )
        self.label(
            "/World/Equipment/SharpsLabel",
            "SHARPS",
            [sharps_x, -0.608, 0.7675 + 0.10],
            [0.10, 0.04],
        )
        if not pump:
            return
        # Infusion pump on the bench (decor; clutter keeps clear of DECOR_KEEPOUTS).
        self.cube(
            "/World/Equipment/Pump", [0.86, -0.32, z + 0.085], [0.15, 0.21, 0.17], "cabinet_white"
        )
        self.cube(
            "/World/Equipment/PumpTop",
            [0.86, -0.32, z + 0.177],
            [0.155, 0.21, 0.014],
            "sterile_blue",
        )
        self.cube(
            "/World/Equipment/PumpBezel", [0.86, -0.214, z + 0.115], [0.102, 0.010, 0.053], "rubber"
        )
        self.cube(
            "/World/Equipment/PumpScreen",
            [0.86, -0.208, z + 0.115],
            [0.085, 0.002, 0.036],
            "screen_dark",
        )
        self.label(
            "/World/Equipment/PumpReadout",
            "RATE 125",
            [0.86, -0.2065, z + 0.115],
            [0.076, 0.026],
            [0.05, 0.45, 0.45],
        )
        self.label(
            "/World/Equipment/PumpName", "INFUSION", [0.86, -0.208, z + 0.055], [0.08, 0.028]
        )
        for i, x in enumerate([0.802, 0.918]):
            for j, y in enumerate([-0.39, -0.25]):
                self.cube(
                    f"/World/Equipment/PumpFoot_{i}_{j}",
                    [x, y, z + 0.007],
                    [0.017, 0.025, 0.014],
                    "rubber",
                )

    def props(self, layout=None):
        """Privacy curtain behind the robot and an IV pole, both outside the work area."""
        for i in range(8):
            y = -0.78 + i * 0.14
            self.cube(
                f"/World/Room/Curtain_{i}",
                [-0.55 + (0.035 if i % 2 else -0.035), y, 1.12],
                [0.03, 0.15, 1.76],
                "curtain_dark" if i % 2 else "curtain",
            )
        self.cube("/World/Room/CurtainTrack", [-0.55, -0.22, 2.02], [0.04, 1.16, 0.03], "steel")
        # IV stand: the real model when installed, otherwise a pole with a hanging bag. On the common
        # rig (hospital/rig.py) the idle arm stands at robot y ~0.6, so the stand moves along the
        # curtain line to 0.40 m beyond the rig's +y column.
        from roboclock.envs.hospital.props import add_model, model_size

        sy = 0.62
        if layout is not None and "rig" in self.config.get("robot", {}):
            from roboclock.envs.lab.robot import mount_positions

            mounts = mount_positions(self.config, layout.task_id)
            sy = max(sy, max(float(m[1]) for m in mounts) + 0.40)
        if model_size("iv_stand") is not None:
            add_model(self.stage, "iv_stand", "/World/Props/IVStand", (-0.22, sy, 0.0))
            return
        self.cylinder("/World/Props/IVPole", [-0.22, sy, 0.90], 0.010, 1.80, "stainless")
        self.cylinder("/World/Props/IVBase", [-0.22, sy, 0.015], 0.17, 0.03, "stainless")
        self.cube("/World/Props/IVArm", [-0.22, sy, 1.78], [0.20, 0.014, 0.014], "stainless")
        self.cube("/World/Props/IVBag", [-0.30, sy, 1.64], [0.10, 0.03, 0.19], "iv_bag")
        self.label("/World/Props/IVLabel", "NS 0.9%", [-0.30, sy - 0.017, 1.64], [0.085, 0.04])
