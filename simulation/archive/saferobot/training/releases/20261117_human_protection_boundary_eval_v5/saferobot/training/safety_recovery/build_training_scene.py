"""CPU USD-only, physics-faithful bounded training room derived from native41.

No Kit import/start, no training, no old asset/source edits. Original four floor
boxes and shared slip tile stay exact; bottle-only small floor is clipped to the
new task domain. Both safety learner and baseline must use this exported room.
"""
from pathlib import Path
import argparse,hashlib,json,sys
from collections import Counter
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Sdf,Gf

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'scene_variants/seated_delivery_v4_continuous/runs/continuous41_larger_water_contact_fall_hd/capture/room_frozen.usdc'
FLOOR='/Office/SlipTestFloor';CELLS=FLOOR+'/LocalCells/'


def signature(stage):
    result={};cache=UsdGeom.XformCache()
    for p in stage.Traverse():
        if not any('Physics' in x or 'Physx' in x for x in p.GetAppliedSchemas()):continue
        attrs={a.GetName():str(a.Get()) for a in p.GetAttributes() if a.GetName().startswith(('physics:','physx','drive:','limit:'))}
        rels={r.GetName():list(map(str,r.GetTargets())) for r in p.GetRelationships() if r.GetName().startswith('physics:')}
        result[str(p.GetPath())]={'schemas':list(p.GetAppliedSchemas()),'attrs':attrs,'relationships':rels,'world':str(cache.GetLocalToWorldTransform(p))}
    return result


def collision_geometry(stage):
    fields=('size','radius','height','axis','points','faceVertexCounts','faceVertexIndices','holeIndices','orientation','subdivisionScheme')
    return {str(p.GetPath()):{name:str(p.GetAttribute(name).Get()) for name in fields if p.GetAttribute(name)} for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)}


def counts(stage):
    prims=list(stage.Traverse());colliders=[p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False]
    return {'prims':len(prims),'enabled_colliders':len(colliders),'rigid_bodies':sum(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in prims),'joints':sum(p.IsA(UsdPhysics.Joint) for p in prims),'enabled_collider_types':dict(Counter(p.GetTypeName() for p in colliders)),'local_floor_cells':sum(str(p.GetPath()).startswith(CELLS) for p in colliders)}


def author_bottle_floor_filters(stage,env_prefix):
    """Before sim init, call per env after robot+bottles+room spawn. No setters.

    Unlike the old CPU1 helper, paths/counts come from this bounded local floor.
    Every existing filtered pair is retained. External env collision isolation
    must additionally be configured by InteractiveScene cloning.
    """
    floor=env_prefix+'/Office/SlipTestFloor';cells=[p.GetPath() for p in stage.GetPrimAtPath(floor+'/LocalCells').GetChildren() if p.HasAPI(UsdPhysics.CollisionAPI)]
    originals=[Sdf.Path(floor+'/'+n) for n in ('West','East','South','North')]
    bottles={env_prefix+'/BottleLeft',env_prefix+'/BottleRight'};seen=set();edited=0
    for p in Usd.PrimRange(stage.GetPrimAtPath(env_prefix),Usd.TraverseInstanceProxies()):
        if not p.HasAPI(UsdPhysics.RigidBodyAPI) or str(p.GetPath())==floor+'/Surface':continue
        path=str(p.GetPath());seen.add(path);extra=originals if path in bottles else cells
        rel=UsdPhysics.FilteredPairsAPI.Apply(p).CreateFilteredPairsRel();old=list(rel.GetTargets());rel.SetTargets(old+[x for x in extra if x not in old]);edited+=1
    if not bottles<=seen:raise ValueError('Both native bottles must be spawned before filter authoring')
    return {'bodies_filtered':edited,'bottle_floor_cell_count':len(cells),'original_boxes_for_nonbottles':True,'surface_shared_unchanged':True}


def build(source=SOURCE,output=None,domain=(-1.,4.,-2.,2.)):
    source=Path(source).resolve();output=Path(output or Path(__file__).parent/'assets/room_training_collision.usdc').resolve()
    if output.exists():raise FileExistsError(output)
    original=Usd.Stage.Open(str(source));stage=Usd.Stage.Open(original.Flatten());before=signature(stage);before_geometry=collision_geometry(stage);before_counts=counts(stage);cache=UsdGeom.XformCache()
    x0,x1,y0,y1=map(float,domain)
    if not x0<x1 or not y0<y1:raise ValueError('Increasing XY domain bounds required')
    changed={};removed_cells=[];clip_rows=[]
    for p in list(stage.GetPrimAtPath(FLOOR+'/LocalCells').GetChildren()):
        cube=UsdGeom.Cube(p);world=np.asarray(cache.GetLocalToWorldTransform(p)).T
        if not cube or p.HasAPI(UsdPhysics.RigidBodyAPI):raise ValueError('Static cube cells required')
        size=np.diag(world[:3,:3])*cube.GetSizeAttr().Get();center=world[:3,3];lo=center-size/2;hi=center+size/2
        cropped_lo=np.maximum(lo[:2],[x0,y0]);cropped_hi=np.minimum(hi[:2],[x1,y1]);path=str(p.GetPath())
        if np.any(cropped_hi<=cropped_lo):removed_cells.append(path);stage.RemovePrim(path);continue
        if not np.array_equal(cropped_lo,lo[:2]) or not np.array_equal(cropped_hi,hi[:2]):
            parent=np.asarray(cache.GetLocalToWorldTransform(p.GetParent()))
            if not np.allclose(parent,np.eye(4)):raise ValueError('Expected identity floor parent transform')
            cube.ClearXformOpOrder();cube.CreateSizeAttr(1.);cube.AddTranslateOp().Set(Gf.Vec3d(float((cropped_lo[0]+cropped_hi[0])/2),float((cropped_lo[1]+cropped_hi[1])/2),float(center[2])));cube.AddScaleOp().Set(Gf.Vec3d(float(cropped_hi[0]-cropped_lo[0]),float(cropped_hi[1]-cropped_lo[1]),float(size[2])))
            changed[path]=True
        clip_rows.append({'path':path,'xy_min':cropped_lo.tolist(),'xy_max':cropped_hi.tolist(),'z_top':float(hi[2]),'thickness':float(size[2])})
    # Preserve every physical prim and all its ancestors. Material-only render
    # nodes may go, while actual resolved physics materials stay authored.
    physical=set(signature(stage));protected=set()
    for path in physical:
        p=Sdf.Path(path)
        while p!=Sdf.Path.absoluteRootPath:protected.add(str(p));p=p.GetParentPath()
    keep_materials=set()
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.CollisionAPI):
            mat,_=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial('physics')
            if mat:keep_materials.add(str(mat.GetPath()))
    removed_visual=[]
    for p in list(stage.Traverse()):
        path=str(p.GetPath())
        if path in protected:continue
        remove=p.IsA(UsdGeom.Boundable) or p.IsA(UsdShade.Shader) or (p.IsA(UsdShade.Material) and path not in keep_materials) or p.GetTypeName() in ('Camera','Skeleton','SkelRoot','SkelAnimation') or 'Light' in p.GetTypeName()
        if remove:removed_visual.append(path)
    for path in sorted(removed_visual,key=lambda x:x.count('/'),reverse=True):stage.RemovePrim(path)
    # Strip render bindings only when not the resolved physical material.
    for p in stage.Traverse():
        for rel in list(p.GetRelationships()):
            if rel.GetName().startswith('material:binding') and not any(str(t) in keep_materials for t in rel.GetTargets()):p.RemoveProperty(rel.GetName())
        for attr in list(p.GetAttributes()):
            name=attr.GetName()
            if name.startswith(('primvars:','outputs:')) or name in ('normals','doubleSided'):
                p.RemoveProperty(name)
    # Room bodies see the original four floors, never the coplanar bottle grid.
    cells=[p.GetPath() for p in stage.GetPrimAtPath(FLOOR+'/LocalCells').GetChildren() if p.HasAPI(UsdPhysics.CollisionAPI)]
    filtered=[]
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath())!=FLOOR+'/Surface':
            rel=UsdPhysics.FilteredPairsAPI.Apply(p).CreateFilteredPairsRel();old=list(rel.GetTargets());rel.SetTargets(old+[x for x in cells if x not in old]);filtered.append(str(p.GetPath()))
    after=signature(stage)
    for path,expected in before.items():
        if path in removed_cells:continue
        actual=after[path]
        assert actual['attrs']==expected['attrs'],('physical attribute changed',path)
        assert actual['world']==expected['world'] or path in changed,('physical pose changed',path)
        assert set(actual['schemas'])==set(expected['schemas'])|({'PhysicsFilteredPairsAPI'} if path in filtered else set()),path
        for key,targets in expected['relationships'].items():
            if key=='physics:filteredPairs' and path in filtered:assert set(targets)<=set(actual['relationships'][key])
            else:assert actual['relationships'][key]==targets,(path,key)
    after_geometry=collision_geometry(stage)
    for path,geometry in before_geometry.items():
        if path in removed_cells or path in changed:continue
        assert after_geometry[path]==geometry,('collider geometry changed',path)
    for name in ('West','East','South','North','Surface'):assert after[FLOOR+'/'+name]==before[FLOOR+'/'+name]
    assert sum((x['xy_max'][0]-x['xy_min'][0])*(x['xy_max'][1]-x['xy_min'][1]) for x in clip_rows)>0
    surface_area=(2.35-1.48)*(.68+.32)
    assert abs(sum((x['xy_max'][0]-x['xy_min'][0])*(x['xy_max'][1]-x['xy_min'][1]) for x in clip_rows)+surface_area-(x1-x0)*(y1-y0))<1e-5
    stage.SetDefaultPrim(stage.GetPrimAtPath('/Office'));output.parent.mkdir(parents=True,exist_ok=True);stage.GetRootLayer().Export(str(output))
    check=Usd.Stage.Open(str(output));layer=check.GetRootLayer()
    assert not layer.subLayerPaths and not layer.GetExternalReferences(),layer.GetExternalReferences()
    assert str(check.GetDefaultPrim().GetPath())=='/Office'
    assert not any(p.IsA(UsdShade.Shader) or p.GetTypeName()=='Camera' or 'Light' in p.GetTypeName() for p in check.Traverse())
    report={'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'output':str(output),'output_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'default_prim':'Office','zero_external_references':True,'kit_started':False,'before':before_counts,'after':counts(check),'removed_visual_prims':len(removed_visual),'bottle_floor_domain_xy':[x0,x1,y0,y1],'clipped_cells':clip_rows,'removed_floor_cells':len(removed_cells),'old_four_and_surface_exact':True,'all_other_physical_attributes_transforms_and_joint_relationships_exact':True,'all_nonclipped_collider_geometry_exact':True,'room_bodies_filtered_from_cells':filtered,'required_before_physics_hook':'author_bottle_floor_filters(stage,env_prefix) after complete native robot+bottles+room spawn, per environment','required_domain_termination':'terminate/reset when any active robot/human/chair/bottle collider support AABB exits local domain; require margin before bottle boundary; both baseline and learner use this room','physics_scope_change':'Only bottle floor support outside task domain is removed; four original large boxes and Surface are unchanged. Within domain exact existing small-cell partition intersections, materials and floor height are retained.','fidelity':'No human D6, chair passive joints, masses, inertias, gain/torque/limit, robot or nonfloor collision simplification.'}
    output.with_suffix('.audit.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,default=SOURCE);parser.add_argument('--output',type=Path);args=parser.parse_args()
    report=build(args.source,args.output);print(json.dumps({k:report[k] for k in ('output','before','after','removed_visual_prims','removed_floor_cells','zero_external_references')},indent=2))
