"""CPU-only composition/filter contract; no Kit/physics/train startup."""
from pathlib import Path
import json
from pxr import Usd,UsdGeom,UsdPhysics
from build_training_scene import ROOT,author_bottle_floor_filters,collision_geometry


def test():
    stage=Usd.Stage.CreateInMemory();room=Path(__file__).parent/'assets/room_training_collision_validated.usdc'
    robot=ROOT/'scene_variants/seated_delivery_v4_continuous/runs/continuous41_larger_water_contact_fall_hd/capture/robot_sole_frozen.usdc'
    for env in ('env_0','env_1'):
        prefix='/World/envs/'+env
        stage.DefinePrim(prefix+'/Office').GetReferences().AddReference(str(room))
        stage.DefinePrim(prefix+'/Robot').GetReferences().AddReference(str(robot))
        for name in ('BottleLeft','BottleRight'):
            bottle=UsdGeom.Cylinder.Define(stage,prefix+'/'+name);bottle.CreateRadiusAttr(.032);bottle.CreateHeightAttr(.215);UsdPhysics.RigidBodyAPI.Apply(bottle.GetPrim());UsdPhysics.CollisionAPI.Apply(bottle.GetPrim())
    before=collision_geometry(stage);rows=[]
    for env in ('env_0','env_1'):
        prefix='/World/envs/'+env;rows.append(author_bottle_floor_filters(stage,prefix))
        for name in ('BottleLeft','BottleRight'):
            targets=stage.GetPrimAtPath(prefix+'/'+name).GetRelationship('physics:filteredPairs').GetTargets()
            assert len(targets)==4 and all(str(t).startswith(prefix+'/Office/SlipTestFloor/') for t in targets)
        foot=stage.GetPrimAtPath(prefix+'/Robot/left_ankle_roll_link');targets=list(map(str,foot.GetRelationship('physics:filteredPairs').GetTargets()))
        assert sum('/LocalCells/' in t for t in targets)==8
        assert all(not t.startswith('/World/envs/'+('env_1' if env=='env_0' else 'env_0')) for t in targets)
        for name in ('West','East','South','North','Surface'):
            assert UsdPhysics.CollisionAPI(stage.GetPrimAtPath(prefix+'/Office/SlipTestFloor/'+name)).GetCollisionEnabledAttr().Get()
    assert collision_geometry(stage)==before
    result={'CPU_contract':'passed','environments_composed':2,'rows':rows,'collision_geometry_unchanged':True,'cross_environment_filter_targets':False,'Kit_started':False}
    print(json.dumps(result,indent=2));return result
if __name__=='__main__':test()
