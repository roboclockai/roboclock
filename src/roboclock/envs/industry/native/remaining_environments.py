"""Static workcell fixtures of B2 (45, motor test bench) and C4 (50, palette assembly bench),
and the shared asset paths (rack, carton, table, tray) the other cells import.

Products are imported assets; nests, guards and signs are authored fixtures.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .industrial_workcell import IndustrialCell
from .paths import asset_path, portable_json_loads

ROOT = Path(asset_path('/opt/industry/assets/v2'))
SHARED = ROOT / 'shared'
RACK = SHARED / 'nvidia-industrial-10012-v1/Assets/ArchVis/Industrial/Shelves/RackSmallEmpty_A1.usd'
BOX = SHARED / 'nvidia-industrial-10012-v1/Assets/ArchVis/Industrial/Containers/Cardboard/Cardbox_A1.usd'
TABLE = SHARED / 'factory-v1/industrial_table.usd'
TRAY = ROOT / 'task46/prepared/tray.usd'

def build_remaining_environment(task, output, resolution=(1600, 1000)):
    c = IndustrialCell(output, resolution)
    category = 'B' if task <= 46 else 'C'
    requirements = {45: 'Trigger stop button within3s after motor-test warning', 50: 'Assemble and deliver at least2 four-color palettes in90s'}
    titles = {45: 'MOTOR END-OF-LINE / EMERGENCY STOP', 50: 'COSMETICS / FOUR-COLOR PALETTE ASSEMBLY'}
    c.sign('Cell', f'CELL {task} / ' + titles[task], [0, 3.72, 2.6], [4.5, 0.23])

    def table(name, x=0, y=0.55, width=1.65, depth=0.85):
        c.asset(name, TABLE, [x, y, 0.43], [width, depth, 0.86])
        c.box(name + 'Top', [x, y, 0.875], [width, depth, 0.025], 'steel')

    def tray(name, xy, size=(0.28, 0.22, 0.04), label=None):
        c.asset(name, TRAY, [*xy, 0.8875 + size[2] / 2], list(size), material='steel')
        if label:
            c.sign(name.replace('/', '_') + 'Label', label, [xy[0], xy[1] - size[1] / 2 - 0.008, 0.87], [size[0], 0.045])

    def rack(name, x, y):
        c.asset(name, RACK, [x, y, 1.05], [1.1, 0.55, 2.1])

    def cabinet(name, x, y):
        c.box(name, [x, y, 0.65], [0.56, 0.48, 1.3], 'white')
        c.box(name + 'Door', [x, y - 0.247, 0.68], [0.49, 0.015, 1.12], 'steel')
        c.pipe(name + 'Handle', [x + 0.18, y - 0.27, 0.6], [x + 0.18, y - 0.27, 0.8], 0.009, 'black')
    if task == 45:
        table('TestBench')
        rack('InstrumentRack', 1.6, 2.2)
        cabinet('DriveCabinet', -0.95, 1.6)
        manifest = portable_json_loads((ROOT / 'task45/asset-manifest.json').read_text())
        bounds = np.asarray(manifest['prepared']['housing']['bounds_m'])
        offset = np.array([0, 0.62, 0.94 - bounds[0, 2]])
        c.box('Rig/MotorMount', [0, 0.62, 0.915], [0.42, 0.34, 0.055], 'frame')
        for name in ['housing', 'rotor']:
            b = np.asarray(manifest['prepared'][name]['bounds_m'])
            c.asset('Rig/' + name, ROOT / 'task45/prepared-v4' / (name + '.usd'), offset + b.mean(0) * [-1, -1, 1], yaw=np.pi)
        from pxr import Usd, UsdGeom
        for name in ['housing', 'cap']:
            file = ROOT / 'task45/button-prepared-v2' / (name + '.usd')
            st = Usd.Stage.Open(str(file))
            box = UsdGeom.BBoxCache(0, ['default', 'render']).ComputeWorldBound(st.GetDefaultPrim()).ComputeAlignedBox()
            mid = (np.asarray(box.GetMin()) + np.asarray(box.GetMax())) / 2
            c.asset('Stop/Stop_' + name, file, np.array([-0.48, 0.3, 1.04]) + [-mid[1], mid[0], mid[2]], yaw=np.pi / 2)
        c.box('Stop/Mount', [-0.48, 0.437, 1.04], [0.2, 0.08, 0.16], 'yellow')
        c.sign('StopText', 'EMERGENCY STOP <=3 s', [-0.48, 0.273, 0.91], [0.42, 0.055])
        # The HMI (and the fault panel MinimalContext puts on it) stands behind the stop
        # button so the rig head camera sees it; recorded at x=0.55, outside that view.
        # robodojo_rig head view (60 deg down): the HMI sits on the bench top behind the
        # stop button, its fault panel centred at 0.985 m (was 1.19 m, above the head image).
        c.box('HMI', [-0.55, 0.80, 1.03], [0.42, 0.1, 0.29], 'frame')
        c.sign('HMI', 'MOTOR TEST / NORMAL', [-0.55, 0.743, 0.98], [0.39, 0.17])
        from pxr import Gf, UsdGeom, UsdShade
        for i, (p, size) in enumerate([([-0.26, 0.62, 1.13], [0.004, 0.32, 0.35]), ([0, 0.46, 1.13], [0.52, 0.004, 0.35]), ([0, 0.62, 1.31], [0.52, 0.32, 0.004])]):
            pane = UsdGeom.Cube.Define(c.stage, f'/World/Guard/Pane{i}')
            pane.CreateSizeAttr(1)
            pane.AddTranslateOp().Set(Gf.Vec3d(*p))
            pane.AddScaleOp().Set(Gf.Vec3f(*size))
            UsdShade.MaterialBindingAPI.Apply(pane.GetPrim()).Bind(c.appearance.glass().material)
        views = [('01_test_bay', [2.3, -2.8, 2.25], [0, 0.9, 1.03]), ('02_motor_and_stop', [-1.3, -1.3, 1.8], [0, 0.55, 1.05]), ('03_control_station', [-0.95, -0.7, 1.5], [-0.13, 0.43, 1.03])]
    elif task == 50:
        table('AssemblyBench', 0, 0.65, 1.85, 0.9)
        cabinet('MaterialCabinet', -1.45, 2.0)
        m = portable_json_loads((ROOT / 'task50/asset-manifest.json').read_text())
        p = ROOT / 'task50/prepared-v2'
        for i, shade in enumerate(['CHAMPAGNE', 'ROSE', 'COPPER', 'PLUM']):
            x = -0.66 + i * 0.44
            tray(f'Feed/Color{i}', [x, 0.86], (0.35, 0.22, 0.025), shade)
            for j in range(6):
                c.asset(f'Feed/Pan{i}_{j}', p / f'pan_{i}.usd', [x + (j % 3 - 1) * 0.072, 0.82 + j // 3 * 0.075, 0.89617])
        tray('Empty/Cases', [-0.62, 0.32], (0.4, 0.29, 0.025), 'EMPTY CASES')
        case_bounds = np.asarray(m['case_bounds_m'])
        h = case_bounds[1, 2] - case_bounds[0, 2]
        for i, x in enumerate([-0.73, -0.53]):
            c.asset(f'Cases/Empty{i}', p / 'case.usd', [x, 0.32, 0.8949 + h / 2])
        c.box('Nest/Base', [0, 0.35, 0.916], [0.17, 0.24, 0.035], 'frame')
        c.asset('Assembly/Case', p / 'case.usd', [0, 0.35, 0.9335 + h / 2])
        tray('Output/Tray', [0.6, 0.33], (0.38, 0.3, 0.025), 'FINISHED PALETTES')
        c.sign('Recipe', 'RECIPE  1:CHAMPAGNE  2:ROSE  3:COPPER  4:PLUM', [0, 1.16, 1.29], [1.75, 0.11])
        views = [('01_cosmetics_cell', [2.4, -2.6, 2.3], [0, 0.85, 1.05]), ('02_four_feed_assembly', [1.1, -1.15, 1.78], [0, 0.61, 1.02]), ('03_palette_and_recipe', [0.4, -0.35, 1.48], [0, 0.48, 0.97])]
    else:
        raise ValueError(task)
    return SimpleNamespace(**vars(c), cell=c, views=views, metadata=dict(task_id=task, temporal_category=category, time_requirement=requirements[task], scene=titles[task], scope='Actual static RGB review only; collisions disabled. No robot, fluid/process, control, native contact or timing success validation.', mobile_requirement='Retained. Mobile base undecided; aisle and delivery/shelf destinations are layout proposals, not validated travel.' if task in [47, 48] else None, authored_fixtures='Support nests, signs, piping/guards and camera enclosure only; products reuse existing imported assets.', approval='Pending reviewer environment review before robot integration', randomization='Preview seed0 fixed layout. Planned independent bounded seeded product-pose, temporal and physical-property streams; not validated by a static preview.'))
