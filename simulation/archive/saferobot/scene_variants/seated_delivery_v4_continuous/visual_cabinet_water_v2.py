"""More readable wet wood + a sub-mm clear water film, with no physics changes.

Static visual cue only: the slip controller remains an explicit analytic surface
velocity perturbation. This is not fluid flow, wet-friction calibration or a spill.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from pxr import Usd,UsdGeom,UsdShade,UsdPhysics,Sdf,Gf,Vt
HERE=Path(__file__).resolve().parent


def _copy_material(stage,source_path,target_path):
    flat=stage.Flatten();Sdf.CopySpec(flat,source_path,stage.GetEditTarget().GetLayer(),target_path)
    root=stage.GetPrimAtPath(target_path)
    for p in Usd.PrimRange(root):
        for a in p.GetAttributes():
            if a.GetConnections():a.SetConnections([q.ReplacePrefix(Sdf.Path(source_path),Sdf.Path(target_path)) for q in a.GetConnections()])
    return UsdShade.Material(root)


def _floor_uv_transform(stage,floor):
    """Fit existing planar floor UVs, retaining exact grain phase under the stain."""
    m=UsdGeom.Mesh(floor);points=np.asarray(m.GetPointsAttr().Get());world=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(floor)).T;points=(np.c_[points,np.ones(len(points))]@world.T)[:,:3]
    counts=list(m.GetFaceVertexCountsAttr().Get());indices=np.asarray(m.GetFaceVertexIndicesAttr().Get());st=np.asarray(UsdGeom.PrimvarsAPI(floor).GetPrimvar('st').ComputeFlattened());interpolation=UsdGeom.PrimvarsAPI(floor).GetPrimvar('st').GetInterpolation()
    xy,uv=[],[];offset=0;top=float(points[:,2].max())
    for count in counts:
        face=indices[offset:offset+count];positions=points[face]
        if np.max(np.abs(positions[:,2]-top))<1.e-5:
            xy.extend(positions[:,:2]);uv.extend(st[offset:offset+count] if interpolation=='faceVarying' else st[face])
        offset+=count
    A=np.c_[np.asarray(xy),np.ones(len(xy))];uv=np.asarray(uv);transform=np.linalg.lstsq(A,uv,rcond=None)[0];error=float(np.abs(A@transform-uv).max())
    if error>1.e-5:raise ValueError('Floor UVs are not a consistent planar mapping; refuse a mismatched wet overlay')
    return transform,top,error


def _wet_patch(stage,path,source_mesh,material,uv_transform,floor_z):
    # Reuse the water's exact irregular footprint, only its upper five radial rings.
    source=np.asarray(UsdGeom.Mesh(source_mesh).GetPointsAttr().Get());n=96;points=source[:5*n].copy();points[:,2]=floor_z+.000035
    uv=np.c_[points[:,:2],np.ones(len(points))]@uv_transform;indices=[]
    for ring in range(4):
        for i in range(n):indices.extend([ring*n+i,(ring+1)*n+i,(ring+1)*n+(i+1)%n,ring*n+(i+1)%n])
    mesh=UsdGeom.Mesh.Define(stage,path);mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)));mesh.CreateFaceVertexCountsAttr([4]*(4*n));mesh.CreateFaceVertexIndicesAttr(indices);mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0,0,1)]*len(points)));mesh.SetNormalsInterpolation('vertex');mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(False)
    pv=UsdGeom.PrimvarsAPI(mesh);pv.CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)));pv.CreatePrimvar('wetOpacity',Sdf.ValueTypeNames.FloatArray,'vertex').Set([1.]*(4*n)+[0.]*n);UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return points


def audit_bottle_visual_envelope():
    asset=HERE/'visual_assets/pet_water_bottle.usda';stage=Usd.Stage.Open(str(asset));cache=UsdGeom.XformCache();result=[];r=.032;half=.215/2
    for p in stage.Traverse():
        if not p.IsA(UsdGeom.Mesh):continue
        points=np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get());world=np.asarray(cache.GetLocalToWorldTransform(p)).T;points=(np.c_[points,np.ones(len(points))]@world.T)[:,:3];radius=float(np.linalg.norm(points[:,:2],axis=1).max());lo,hi=float(points[:,2].min()),float(points[:,2].max())
        result.append({'mesh':str(p.GetPath()),'radius_m':radius,'z_min_m':lo,'z_max_m':hi,'radial_clearance_to_collider_mm':(r-radius)*1000,'bottom_clearance_mm':(lo+half)*1000,'top_clearance_mm':(half-hi)*1000})
    return {'asset':str(asset),'asset_sha256':hashlib.sha256(asset.read_bytes()).hexdigest(),'collider_radius_m':r,'collider_height_m':2*half,'mesh_envelopes':result,'visual_outside_ideal_cylinder':any(m['radial_clearance_to_collider_mm'] < -1.e-3 or m['bottom_clearance_mm'] < -1.e-3 or m['top_clearance_mm'] < -1.e-3 for m in result),'scope':'Asset-local geometric envelope only. Does not establish real simulator contact gap or repair solver penetration/jitter.'}


def optional_bottle_visual_inset(raw,enabled=False,radial_inset_mm=.5,axial_inset_mm=.4):
    """OFF by default. A small render-only margin, never a physics repair."""
    from visual_room import physics_signature
    audit={'enabled':bool(enabled),'body_or_collision_writes':False,'visual_scale_changed':False}
    if not enabled:return audit  # Absolutely no stage writes on the default path.
    if not 0.<=radial_inset_mm<=.75 or not 0.<=axial_inset_mm<=.5:raise ValueError('Visual inset must remain a submillimeter margin')
    before=physics_signature(raw.scene.stage);paths=[]
    scale=Gf.Vec3f(1-radial_inset_mm/32.,1-radial_inset_mm/32.,1-2*axial_inset_mm/215.)
    for p in raw.scene.stage.Traverse():
        if p.GetName()=='VisualPET' and p.GetParent().GetName() in ('BottleLeft','BottleRight'):
            xf=UsdGeom.Xformable(p)
            if xf.GetOrderedXformOps():raise ValueError('Unexpected pre-existing visual bottle transform')
            xf.AddScaleOp().Set(scale);paths.append(str(p.GetPath()))
    if len(paths)!=2:raise ValueError('Both independent bottle visual roots required')
    if before!=physics_signature(raw.scene.stage):raise RuntimeError('Visual bottle inset changed physics')
    return dict(audit,visual_scale_changed=True,visual_roots=paths,scale=list(scale),radial_inset_mm=radial_inset_mm,axial_inset_mm=axial_inset_mm,scope='Render margin only; cannot cure rigid-body/contact instability')


def install_visual_cabinet_water(raw,puddle_center_xy=(1.92,.08)):
    """Drop-in replacement for v1 installer; call after restored table material."""
    from visual_cabinet_water_v1 import install_visual_cabinet_water as install_v1
    from visual_room import physics_signature,shader_of
    stage=raw.scene.stage;before=physics_signature(stage);base=install_v1(raw)
    requested=np.asarray(puddle_center_xy,dtype=float)
    if requested.shape!=(2,) or not np.isfinite(requested).all():raise ValueError('Finite two-coordinate puddle center required')
    translation=requested-np.asarray(base['water_stain_center_local_xy'],dtype=float)
    waterroot=base['material'].split('/Room/Looks/')[0]+'/VisualWaterStain';root=stage.GetPrimAtPath(waterroot)
    room=base['material'].split('/Looks/')[0];floor=stage.GetPrimAtPath(room+'/Architecture/Floor');uv_transform,floor_z,uv_error=_floor_uv_transform(stage,floor)
    source_material=room+'/Looks/Floor';wetpath=waterroot+'/Materials/WetWood';material=_copy_material(stage,source_material,wetpath);surface=shader_of(material)
    surface.CreateInput('roughness',Sdf.ValueTypeNames.Float).DisconnectSource();surface.GetInput('roughness').Set(.16)
    color=UsdShade.Shader(stage.GetPrimAtPath(wetpath+'/RoomTexture_diffuseColor'))
    if not color:raise ValueError('Existing full wood PBR texture network is required')
    original=color.GetInput('scale').Get();original=np.ones(4) if original is None else np.asarray(original);original[:3]*=.80;color.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*original))
    opacity=UsdShade.Shader.Define(stage,wetpath+'/WetEdgeOpacity');opacity.CreateIdAttr('UsdPrimvarReader_float');opacity.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('wetOpacity');opacity.CreateOutput('result',Sdf.ValueTypeNames.Float);surface.CreateInput('opacity',Sdf.ValueTypeNames.Float).ConnectToSource(opacity.ConnectableAPI(),'result')
    old_meshes=[p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh)];wetpoints=[]
    # Shift only freshly installed nonphysical water vertices, before matching
    # the wet overlay to the floor's unchanged world-coordinate wood grain.
    from sliding_floor_v2 import TILE_BOUNDS
    shifted=[]
    for p in old_meshes:
        points=np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get()).copy();points[:,:2]+=translation
        shifted.append((p,points))
    origin=np.zeros(3)
    if getattr(raw.scene,'env_origins',None) is not None:
        origin_value=raw.scene.env_origins[0];origin=np.asarray(origin_value.detach().cpu() if hasattr(origin_value,'detach') else origin_value,dtype=float)
    all_points=np.concatenate([points for _,points in shifted]);local=all_points-origin;x0,x1,y0,y1=TILE_BOUNDS
    if not (np.all(local[:,0]>=x0) and np.all(local[:,0]<=x1) and np.all(local[:,1]>=y0) and np.all(local[:,1]<=y1)):raise ValueError('Requested water center places visual water outside the physical slip tile')
    for p,points in shifted:UsdGeom.Mesh(p).GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    for p in old_meshes:
        m=UsdGeom.Mesh(p);points=np.asarray(m.GetPointsAttr().Get()).copy();maximum=.00055 if p.GetName()=='ThinStain' else .0004;points[:,2]=floor_z+(points[:,2]-floor_z)*maximum/(.00085 if p.GetName()=='ThinStain' else .00065);m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
        wetpoints.append(_wet_patch(stage,waterroot+'/WetWood_'+p.GetName(),p,material,uv_transform,floor_z))
    all_points=np.concatenate([np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get()) for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh)])
    if before!=physics_signature(stage):raise RuntimeError('Wet visual update changed original physics')
    for p in Usd.PrimRange(root):
        if any('Physics' in s or 'Physx' in s for s in p.GetAppliedSchemas()):raise RuntimeError('Wet display geometry must have no physics APIs')
    base.update(implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),visual_version=2,water_stain_center_local_xy=requested.tolist(),water_xy_translation_m=translation.tolist(),water_visual_bounds_world_m=[all_points.min(0).tolist(),all_points.max(0).tolist()],all_water_bounds_inside_physical_tile=True,v1_visual_installer_sha256=hashlib.sha256((HERE/'visual_cabinet_water_v1.py').read_bytes()).hexdigest(),wet_wood_diffuse_linear_multiplier=.80,wet_wood_roughness=.16,wet_wood_edge_opacity='vertex feather over outer 4% radius',wet_floor_uv_fit_max_error=uv_error,wet_overlay_height_m=.000035,water_max_thickness_m=.00055,wet_wood_mesh_count=len(wetpoints),new_visual_body_inset_enabled=False,bottle_visual_envelope=audit_bottle_visual_envelope(),intersection_limitations='Layers separated above static floor; film capped 0.55mm. No claimed guarantee against objects already physically penetrating the floor; no physical-state or collision correction performed.')
    return base


def self_test():
    from types import SimpleNamespace
    from visual_room import install_visual_room,physics_signature
    from visual_room_details_v2 import install_extra_details
    from restore_table_material import restore_table_material
    base=Usd.Stage.Open(str(HERE/'office_delivery_slip.usda'));session=Sdf.Layer.CreateAnonymous();stage=Usd.Stage.Open(base.GetRootLayer(),session);stage.SetEditTarget(session);raw=SimpleNamespace(scene=SimpleNamespace(stage=stage,env_origins=np.zeros((1,3))))
    install_visual_room(raw);install_extra_details(raw);restore_table_material(raw);before=physics_signature(stage);audit=install_visual_cabinet_water(raw)
    assert before==physics_signature(stage) and audit['wet_floor_uv_fit_max_error']<1.e-5
    marker=session.ExportToString();assert optional_bottle_visual_inset(raw)['enabled'] is False and marker==session.ExportToString()
    assert not audit['bottle_visual_envelope']['visual_outside_ideal_cylinder'];audit['CPU_only']=True
    print(json.dumps(audit,indent=2))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test:self_test()
