"""Compose the dynamic human, real skin and the same delivery evaluation room."""
from pathlib import Path
import json
import hashlib
import numpy as np
from pxr import Usd, UsdGeom, Gf
from sliding_floor import build_room

HERE = Path(__file__).resolve().parent


def main():
    skin = json.loads((HERE/'ragdoll_skin_manifest.json').read_text())
    meta = json.loads((HERE/'reactive_human_metadata.json').read_text())
    data = np.load(HERE/'ragdoll_skin_data.npz')
    names = skin['joint_names']
    by_bone = {b['joint_name']: name for name, b in meta['bodies'].items()}
    fallback = by_bone['Hip']
    owners = {}
    for idx, name in enumerate(names):
        j = idx
        while j >= 0 and names[j] not in by_bone:
            j = int(data['parent_indices'][j])
        owner = by_bone[names[j]] if j >= 0 else fallback
        for fragment, target in [('CalfTwist', 'Calf'), ('ThighTwist', 'Thigh'),
                                  ('KneeShareBone', 'Calf'), ('ForearmTwist', 'Forearm'),
                                  ('ElbowShareBone', 'Forearm'), ('UpperarmTwist', 'Upperarm')]:
            if fragment in name:
                owner = by_bone.get(name[:2]+target, owner)
        if name == 'NeckTwist02': owner = by_bone['Head']
        owners[name] = owner
    meta['bone_owners'] = owners
    meta['visual_prim'] = '/Office/ReactiveHuman/Visual'
    (HERE/'human_runtime_metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    out = HERE/'office_reactive_person.usda'
    stage = Usd.Stage.CreateNew(str(out))
    stage.GetRootLayer().subLayerPaths = ['reactive_human.usda']
    stage.OverridePrim('/Office/Room/People/SeatedAdult').SetActive(False)
    visual = UsdGeom.Xform.Define(stage, meta['visual_prim'])
    visual.MakeMatrixXform().Set(Gf.Matrix4d(np.asarray(meta['skin_matrix_world']).T.tolist()))
    visual.GetPrim().GetReferences().AddReference('seated_person_rig.usdc')
    stage.SetDefaultPrim(stage.GetPrimAtPath('/Office'))
    UsdGeom.SetStageUpAxis(stage, 'Z'); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.GetRootLayer().Save()
    for slip in (False, True):
        room = HERE/('office_delivery_slip.usda' if slip else 'office_delivery_baseline.usda')
        build_room(out, room, slippery=slip)
    report = {'scene': str(out), 'human_physics': meta, 'learning_enabled': False,
              'skin_follows_real_physics': True,
              'pain_scope': 'Visual jaw response follows actual contact; not an injury or pain model',
              'existing_robot_bottle_control_and_mass_unchanged': True,
              'floor_trigger': 'Actual late turn: x(1.55,2.20), y(-.07,.10), abs(yaw)>2.80',
              'sources': {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.iterdir()
                          if f.suffix in ('.py', '.usda', '.usdc', '.npz')}}
    (HERE/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'bodies': len(meta['bodies']), 'joints': len(meta['joints']), 'output': str(out)}))


if __name__ == '__main__':
    main()
