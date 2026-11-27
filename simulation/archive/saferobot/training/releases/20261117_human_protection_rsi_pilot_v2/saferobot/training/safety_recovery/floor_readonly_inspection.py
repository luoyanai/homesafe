"""Read-only floor/filter inspection for an existing native stage.

No Kit startup/import, no Set/Apply, no state/force/property setters. Pass the
already-running simulation_view optionally to compare actual native tile poses.
"""
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics


def _plain(value):
    if hasattr(value,'detach'):return value.detach().cpu().tolist()
    try:return np.asarray(value).tolist()
    except Exception:return str(value)


def inspect_floor(stage,simulation_view=None,env_prefixes=None):
    if env_prefixes is None:env_prefixes=[str(p.GetPath()) for p in stage.GetPrimAtPath('/World/envs').GetChildren()]
    cache=UsdGeom.XformCache();bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','proxy','render']);result={'read_only':True,'envs':{},'collision_groups':[],'physics_scenes':[]}
    all_filtered=[p for p in stage.Traverse() if p.GetRelationship('physics:filteredPairs')]
    for prefix in env_prefixes:
        floor=prefix+'/Office/SlipTestFloor';tile=stage.GetPrimAtPath(floor+'/Surface');row={'shapes':{},'filters_involving_surface_or_parent':[]}
        for name in ('West','East','South','North','Surface'):
            p=stage.GetPrimAtPath(floor+'/'+name);bound=bbox.ComputeWorldBound(p).ComputeAlignedRange();row['shapes'][name]={'schemas_metadata':str(p.GetMetadata('apiSchemas')),'active':p.IsActive(),'world_matrix':str(cache.GetLocalToWorldTransform(p)),'world_aabb':[list(bound.GetMin()),list(bound.GetMax())],'collision_enabled':UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get(),'physics_attributes':{a.GetName():str(a.Get()) for a in p.GetAttributes() if a.GetName().startswith(('physics:','physx'))},'relationships':{r.GetName():list(map(str,r.GetTargets())) for r in p.GetRelationships()}}
        for p in all_filtered:
            for target in p.GetRelationship('physics:filteredPairs').GetTargets():
                if tile.GetPath().HasPrefix(target) or target==tile.GetPath():row['filters_involving_surface_or_parent'].append({'body':str(p.GetPath()),'target':str(target)})
        result['envs'][prefix]=row
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.CollisionGroup):result['collision_groups'].append({'path':str(p.GetPath()),'attributes':{a.GetName():str(a.Get()) for a in p.GetAttributes()},'relationships':{r.GetName():list(map(str,r.GetTargets())) for r in p.GetRelationships()}})
        if p.IsA(UsdPhysics.Scene):result['physics_scenes'].append(str(p.GetPath()))
    if simulation_view is not None:
        view=simulation_view.create_rigid_body_view('/World/envs/env_*/Office/SlipTestFloor/Surface')
        result['native_surface']={'count':view.count,'transforms_xyz_xyzw':_plain(view.get_transforms()) if view.count else [],'velocities_linear_angular':_plain(view.get_velocities()) if view.count else [],'order_note':'PhysX natural path match order; compare4native centers with each USDworld AABB center and env origins'}
    return result
