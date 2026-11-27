"""Select equivalent floor shapes before first physics initialization, CPU1 only.

All original mass/drive/material attributes and existing filters stay intact.
Rigid links use the original floor; bottles use small coplanar floor boxes.
The shared slipping tile is neither filtered nor replaced. No runtime setter.
"""
import json
import hashlib
from pathlib import Path
from pxr import Usd, UsdPhysics, Sdf


def author(stage):
    from visual_room import physics_signature
    prefix = '/World/envs/env_0'
    floor = prefix + '/Office/SlipTestFloor'
    cells = [p.GetPath() for p in stage.Traverse()
             if str(p.GetPath()).startswith(floor+'/LocalCells/')
             and p.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(cells) == 2550
    originals = [Sdf.Path(floor+'/'+n) for n in ('West', 'East', 'South', 'North')]
    assert all(UsdPhysics.CollisionAPI(stage.GetPrimAtPath(p)).GetCollisionEnabledAttr().Get() for p in originals)
    bottles = {prefix+'/BottleRight', prefix+'/BottleLeft'}
    bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    assert bottles <= {str(p.GetPath()) for p in bodies}
    before = physics_signature(stage)
    edited = []
    for prim in bodies:
        path = str(prim.GetPath())
        if path == floor+'/Surface':
            continue  # Shared controlled-contact tile, exactly unchanged.
        if not path.startswith(prefix+'/'):
            raise ValueError('Only a single native environment is supported')
        extra = originals if path in bottles else cells
        api = UsdPhysics.FilteredPairsAPI.Apply(prim)
        rel = api.CreateFilteredPairsRel()
        previous = list(rel.GetTargets())
        new = previous + [p for p in extra if p not in previous]
        rel.SetTargets(new)
        assert set(rel.GetTargets()) == set(previous) | set(extra)
        edited.append({'body': path, 'original_targets': list(map(str, previous)),
                       'added_target_count': len(new)-len(previous),
                       'floor_representation': 'small_boxes' if path in bottles else 'original_boxes'})
    after = physics_signature(stage)
    names = {row['body'] for row in edited}
    for path, old in before.items():
        current = after[path]
        if path not in names:
            assert current == old, path
            continue
        assert current['attrs'] == old['attrs'] and current['world_matrix'] == old['world_matrix']
        assert set(current['schemas']) == set(old['schemas']) | {'PhysicsFilteredPairsAPI'}
        for key, value in old['relationships'].items():
            if key == 'physics:filteredPairs':
                assert set(value) <= set(current['relationships'][key])
            else:
                assert current['relationships'][key] == value
    result = {'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'Before physics, collider-pair selection of equivalent floor representations only',
              'original_floor_paths': list(map(str, originals)), 'small_floor_paths': list(map(str, cells)),
              'bodies': edited, 'native_physics_not_started': None,
              'old_filters_preserved': True, 'all_physical_attributes_and_poses_unchanged': True,
              'slip_surface_exactly_unchanged': True, 'no_state_force_or_runtime_edits': True}
    return result


def install_before_physics(env, env_ids, output_file):
    assert env.scene.num_envs == 1
    assert not env.sim.is_playing(), 'Must run before first physics initialization'
    report = author(env.scene.stage)
    report['native_physics_not_started'] = True
    Path(output_file).write_text(json.dumps(report, indent=2)+'\n')
