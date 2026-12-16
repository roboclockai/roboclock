"""Easy only. Keep C2 contacts and scoring, approximate the liquid."""
import numpy as np
from pxr import Gf, UsdGeom, UsdShade, Vt

from roboclock.envs.household.x5 import scene_lib as L

from . import sim
from .flow import FULL_ML, KG_PER_ML, ColaFlow
from .geometry import BODY_TOP, BOTTLE_R, GLASS_FLOOR, LIQUID_R, ML_PER_M, MOUTH_Z, NECK_R_IN

# The shared pose and contact probe uses these same per-episode objects.
G, CONTROL, FIXED_HORIZON = sim.G, sim.CONTROL, sim.FIXED_HORIZON


def build(stage, mat):
    # With no interior particles, only the bottle's outer contact surface
    # needs solving. Keep the mouths of the glasses open for contact.
    for path in sim.BOTTLES:
        sim._disc(stage, path+'/BodyCol', BOTTLE_R, 0., BODY_TOP+.003, mat)
        sim._disc(stage, path+'/NeckCol', NECK_R_IN+.0025, BODY_TOP, MOUTH_Z, mat)
        sim.P.body(stage.GetPrimAtPath(path), sim.BOTTLE_KG + FULL_ML*KG_PER_ML, com=(0., 0., .13))
    sim.build_glasses(stage, mat, sides=12)
    return dict(cola='Easy approximate ballistic flow, no particle solver',
                bottles=f'two-cylinder bottle colliders with {FULL_ML:.2f} ml each at reset',
                glasses='12-sided hollow tumblers with fill-dependent mass',
                measurement='volume transferred at downward rim crossings, misses and overflow count as spills')


class Oracle(sim.Oracle):
    def setup(self, world, stage):
        self.setup_containers(world, stage)
        self.liquid = ColaFlow(L.H)
        self.vol = self.liquid.volumes()
        self.shown = self.liquid.glass.copy()
        color = [.115, .027, .006]
        material = L.material(stage, 'PracticeCola', color, .18)
        self.levels = []
        for path in sim.GLASSES:
            level = UsdGeom.Cylinder.Define(stage, path+'/ColaLevel')
            level.CreateRadiusAttr(float(LIQUID_R))
            level.CreateHeightAttr(.001)
            level.MakeInvisible()
            UsdShade.MaterialBindingAPI.Apply(level.GetPrim()).Bind(material)
            self.levels.append((level, level.AddTranslateOp()))
        self.stream = UsdGeom.Points.Define(stage, '/World/PracticeStream')
        self.stream.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        self.stream.CreateWidthsAttr([.007])
        self.stream.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        self.stream.MakeInvisible()
        self.visible = False

    def _count(self, t):
        axes = self.br.as_matrix()[:, :, 2]
        mouths = self.bp + axes*MOUTH_Z
        dt = t-self.counts_t if self.counts_t >= 0 else 0.
        self.flow = self.liquid.step(dt, mouths, axes, self.gp, self.gr.as_matrix()[:, :, 2]).tolist()
        volumes = self.liquid.volumes()
        # Leave sleeping bodies alone between pours.
        if volumes['bottle_ml'] != self.vol['bottle_ml']:
            self.bottles.set_masses(sim.BOTTLE_KG + self.liquid.bottle*KG_PER_ML)
        if volumes['glass_ml'] != self.vol['glass_ml']:
            self.glasses.set_masses(sim.GLASS_KG + self.liquid.glass*KG_PER_ML)
        self.vol = volumes

    def update_cues(self):
        """Update render geometry once per camera sample, independent of physics."""
        for j in np.flatnonzero(self.shown != self.liquid.glass):
            level, position = self.levels[j]
            h = float(self.liquid.glass[j]/ML_PER_M)
            level.GetHeightAttr().Set(h)
            position.Set(Gf.Vec3d(0, 0, GLASS_FLOOR + h/2))
            level.MakeVisible()
            self.shown[j] = self.liquid.glass[j]
        segments = self.liquid.segments
        if segments:
            # Draw short contiguous segments along the actual flight paths.
            pts = np.concatenate([np.linspace(a, b, max(2, int(np.linalg.norm(b-a)/.003)+1)) for a, b in segments])
            self.stream.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
            if not self.visible:
                self.stream.MakeVisible()
        elif self.visible:
            self.stream.MakeInvisible()
        self.visible = bool(segments)
