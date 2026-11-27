"""Evaluation-only static floor subdivision before simulation.

Native analytic-cylinder contact was unstable on the 50–100m thin floor
boxes. Retain the exact supported area, height, thickness and materials,
but partition the four static rectangles into boxes no larger than 2m.
The original four static boxes also remain enabled for articulated bodies.
The companion prestartup filter selects these equivalent small boxes only
for the two bottles; moving slip surface remains shared and untouched.
"""
from pathlib import Path
import hashlib
import math
import numpy as np
from pxr import UsdGeom, UsdPhysics, Sdf, Gf

ROOT = '/Office/SlipTestFloor'


def install(stage):
    from visual_room import physics_signature
    before = physics_signature(stage)
    flat = stage.Flatten()
    cache = UsdGeom.XformCache()
    rows = []
    if stage.GetPrimAtPath(ROOT + '/LocalCells'):
        raise ValueError('Floor partition already installed')
    UsdGeom.Xform.Define(stage, ROOT + '/LocalCells')
    for name in ('West', 'East', 'South', 'North'):
        old = stage.GetPrimAtPath(ROOT + '/' + name)
        cube = UsdGeom.Cube(old)
        if not cube or old.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError('Expected original static floor box')
        matrix = np.asarray(cache.GetLocalToWorldTransform(old)).T
        size = np.diag(matrix[:3, :3]) * cube.GetSizeAttr().Get()
        if not np.allclose(matrix[:3, :3], np.diag(np.diag(matrix[:3, :3]))):
            raise ValueError('Axis-aligned floor required')
        center = matrix[:3, 3]
        lo, hi = center - size / 2, center + size / 2
        assert abs(hi[2]) < 1e-9 and abs(size[2] - .05) < 1e-9
        nx, ny = math.ceil(size[0] / 2.), math.ceil(size[1] / 2.)
        # Even divisions produce exactly shared boundaries without overlaps.
        xs, ys = np.linspace(lo[0], hi[0], nx + 1), np.linspace(lo[1], hi[1], ny + 1)
        total_area = 0.
        for ix in range(nx):
            for iy in range(ny):
                path = f'{ROOT}/LocalCells/{name}_{ix:03d}_{iy:03d}'
                Sdf.CreatePrimInLayer(stage.GetEditTarget().GetLayer(), path)
                Sdf.CopySpec(flat, old.GetPath(), stage.GetEditTarget().GetLayer(), path)
                new = UsdGeom.Cube(stage.GetPrimAtPath(path))
                new.ClearXformOpOrder()
                a, b, c, d = xs[ix], xs[ix+1], ys[iy], ys[iy+1]
                new.CreateSizeAttr(1.)
                new.AddTranslateOp().Set(Gf.Vec3d(float((a+b)/2), float((c+d)/2), -.025))
                new.AddScaleOp().Set(Gf.Vec3d(float(b-a), float(d-c), .05))
                total_area += (b-a) * (d-c)
        assert abs(total_area - size[0]*size[1]) < 1e-6
        # Keep original contact geometry for robot/person/chair.
        rows.append({'source': str(old.GetPath()), 'bounds': [lo.tolist(), hi.tolist()],
                     'count': nx*ny, 'max_cell_size_xy_m': [float(np.diff(xs).max()), float(np.diff(ys).max())],
                     'area_before_m2': float(size[0]*size[1]), 'area_after_m2': float(total_area)})
    after = physics_signature(stage)
    new_colliders = [p for p in stage.Traverse() if str(p.GetPath()).startswith(ROOT+'/LocalCells/') and p.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(new_colliders) == sum(r['count'] for r in rows)
    assert all(p.IsDefined() and p.IsActive() and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() for p in new_colliders)
    changed = {ROOT+'/'+name for name in ('West', 'East', 'South', 'North')}
    for path, original in before.items():
        if path not in changed:
            assert after[path] == original, path
        else:
            assert after[path] == original, path
    for path, actual in after.items():
        if not path.startswith(ROOT+'/LocalCells/'):
            continue
        source_name = path.rsplit('/', 1)[-1].split('_')[0]
        original = before[ROOT+'/'+source_name]
        assert actual['schemas'] == original['schemas']
        assert actual['relationships'] == original['relationships']
        assert actual['resolved_physics_material'] == original['resolved_physics_material']
        for key, value in original['attrs'].items():
            if not key.startswith('xformOp') and key != 'size':
                assert actual['attrs'][key] == value, (path, key)
    return {'scope': 'Pre-spawn duplicate equivalent static floor representation; must pair with bottle-only prestartup filters',
            'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'rectangles': rows, 'static_cells': sum(r['count'] for r in rows),
            'surface_top_z_m': 0., 'thickness_m': .05,
            'slip_surface_and_all_other_physics_exactly_unchanged': True,
            'coverage_material_rest_contact_offsets_preserved': True}
