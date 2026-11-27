"""Restore approved room visuals under an EXACT frozen training physics layer.

CPU/USD-only. Training/source assets are read-only. Export is rejected unless
physics signature, collider geometry and resolved physics materials all match.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,json
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade

ROOT=Path('/home/ly/saferobot')
FROZEN=ROOT/'training/releases/20261116_safety_parallel_contact_continuity_v1/saferobot/training/safety_recovery'
FULL=ROOT/'scene_variants/seated_delivery_v4_continuous/runs/continuous41_larger_water_contact_fall_hd/capture/room_frozen.usdc'
OUT=Path(__file__).parent/'assets/room_eval_visual.usdc'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def physics_materials(stage):
    result={}
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
        mat,rel=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial('physics')
        if mat:
            result[str(prim.GetPath())]={'path':str(mat.GetPath()),'schemas':list(mat.GetPrim().GetAppliedSchemas()),
                'physical_attrs':{a.GetName():str(a.Get()) for a in mat.GetPrim().GetAttributes() if a.GetName().startswith(('physics:','physx'))}}
        else:result[str(prim.GetPath())]=None
    return result


def compare(expected,actual,label):
    missing=sorted(set(expected)-set(actual));extra=sorted(set(actual)-set(expected))
    changed=sorted(k for k in set(expected)&set(actual) if expected[k]!=actual[k])
    if missing or extra or changed:raise ValueError(f'{label} mismatch: missing={missing[:10]} extra={extra[:10]} changed={changed[:10]}')


def build(training=FROZEN/'assets/room_training_collision.usdc',full=FULL,output=OUT):
    training,full,output=map(lambda p:Path(p).resolve(),(training,full,output))
    if output.exists():raise FileExistsError(output)
    checker=FROZEN/'build_training_scene.py';spec=importlib.util.spec_from_file_location('_frozen_training_scene_check',checker);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    before_hash={str(p):sha(p) for p in (training,full,checker)}
    reference=Usd.Stage.Open(str(training));expected=mod.signature(reference);geometry=mod.collision_geometry(reference);materials=physics_materials(reference)
    # All authored training opinions are stronger, while omitted visual/skin
    # children, shaders and texture bindings resolve from the approved room.
    strong=reference.Flatten();strong.subLayerPaths=[str(full)]
    composed=Usd.Stage.Open(strong);stage=Usd.Stage.Open(composed.Flatten())
    # Removed full-room cells would otherwise be restored by the visual layer.
    # Remove them physically, rather than leaving hidden/inactive colliders.
    removed=[]
    for prim in list(stage.GetPrimAtPath('/Office/SlipTestFloor/LocalCells').GetChildren()):
        path=str(prim.GetPath())
        if path not in expected:
            removed.append(path);stage.RemovePrim(path)
    compare(expected,mod.signature(stage),'physics signature')
    compare(geometry,mod.collision_geometry(stage),'collision geometry')
    compare(materials,physics_materials(stage),'physics material bindings/values')
    stage.SetDefaultPrim(stage.GetPrimAtPath('/Office'))
    output.parent.mkdir(parents=True,exist_ok=True);temporary=output.with_name(output.stem+'.unverified.usdc')
    if temporary.exists():raise FileExistsError(temporary)
    stage.GetRootLayer().Export(str(temporary));check=Usd.Stage.Open(str(temporary))
    try:
        compare(expected,mod.signature(check),'serialized physics signature')
        compare(geometry,mod.collision_geometry(check),'serialized collision geometry')
        compare(materials,physics_materials(check),'serialized physics materials')
        if check.GetRootLayer().subLayerPaths or check.GetRootLayer().GetExternalReferences():raise ValueError('Output must be self-contained in prim composition')
        for path,digest in before_hash.items():
            if sha(path)!=digest:raise ValueError('Input source changed: '+path)
        prims=list(check.Traverse());visual={'meshes':sum(p.IsA(UsdGeom.Mesh) and not p.HasAPI(UsdPhysics.CollisionAPI) for p in prims),'materials':sum(p.IsA(UsdShade.Material) for p in prims),'shaders':sum(p.IsA(UsdShade.Shader) for p in prims),'skel_roots':sum(p.GetTypeName()=='SkelRoot' for p in prims),'skeletons':sum(p.GetTypeName()=='Skeleton' for p in prims),'skel_animations':sum(p.GetTypeName()=='SkelAnimation' for p in prims)}
        if not visual['meshes'] or not visual['shaders'] or not visual['skeletons']:raise ValueError('Expected approved visual meshes/shaders/skin missing')
        check=None;temporary.rename(output)
    except BaseException:
        check=None;temporary.unlink(missing_ok=True);raise
    report={'status':'PASS_EXACT_PHYSICS','CPU_USD_only':True,'Kit_started':False,'training_room':str(training),'approved_visual_source':str(full),'input_sha256':before_hash,'implementation_sha256':sha(__file__),'output':str(output),'output_sha256':sha(output),'checks':{'training_physics_signature_exact':True,'collision_geometry_exact':True,'resolved_physics_material_paths_schemas_values_exact':True,'serialized_export_reverified':True,'original_inputs_unchanged':True,'zero_external_prim_references':True},'physics_counts':mod.counts(reference),'evaluation_counts':mod.counts(Usd.Stage.Open(str(output))),'restored_visual_counts':visual,'removed_out_of_training_domain_cells':len(removed),'scope':'Approved full-room visuals/materials/skin only; frozen training collider partition/filteredPairs/poses/masses/drives/materials remain authoritative. Runtime skinning/lighting/bottle PBR are separate evaluation-render concerns.'}
    output.with_suffix('.audit.json').write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--training',type=Path,default=FROZEN/'assets/room_training_collision.usdc');parser.add_argument('--full',type=Path,default=FULL);parser.add_argument('--output',type=Path,default=OUT);args=parser.parse_args();print(json.dumps(build(args.training,args.full,args.output),indent=2))
