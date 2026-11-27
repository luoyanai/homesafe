"""Light-wood cabinet render bindings and a restrained nonphysical water stain.

The water is a static visual cue for the disclosed surface-velocity floor test,
not a fluid simulation, measured wet-floor friction, or simulated bottle spill.
No collision, mass, joint, physical material, body state or force is changed.
"""
from pathlib import Path
import hashlib,json,math
import numpy as np
from pxr import Usd,UsdGeom,UsdShade,UsdPhysics,Sdf,Gf,Vt
HERE=Path(__file__).resolve().parent
REFERENCE=HERE/'office_delivery_slip.usda'
CABINETS=('Storage1','Storage0','Drawer')  # Drawer is the small Storage0's separate movable drawer.
PUDDLE_CENTER=(1.92,.08)


def water_material(stage,path):
    material=UsdShade.Material.Define(stage,path)
    preview=UsdShade.Shader.Define(stage,path+'/Preview');preview.CreateIdAttr('UsdPreviewSurface')
    for name,kind,value in [('diffuseColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(.96,.98,.99)),('roughness',Sdf.ValueTypeNames.Float,.07),('metallic',Sdf.ValueTypeNames.Float,0.),('opacity',Sdf.ValueTypeNames.Float,.065),('ior',Sdf.ValueTypeNames.Float,1.333),('emissiveColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(0.))]:preview.CreateInput(name,kind).Set(value)
    material.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(),'surface')
    mdlfile=HERE/'visual_assets/mdl/OmniGlass.mdl'
    if not mdlfile.is_file():raise FileNotFoundError('Expected already validated local water MDL: '+str(mdlfile))
    mdl=UsdShade.Shader.Define(stage,path+'/OmniGlass');mdl.CreateImplementationSourceAttr('sourceAsset');mdl.SetSourceAsset(Sdf.AssetPath(str(mdlfile.resolve())),'mdl');mdl.SetSourceAssetSubIdentifier('OmniGlass','mdl');mdl.CreateOutput('out',Sdf.ValueTypeNames.Token).GetAttr().SetMetadata('renderType','material')
    for name,kind,value in [('glass_ior',Sdf.ValueTypeNames.Float,1.333),('glass_color',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(.995,.998,1.)),('thin_walled',Sdf.ValueTypeNames.Bool,False),('frosting_roughness',Sdf.ValueTypeNames.Float,.055),('depth',Sdf.ValueTypeNames.Float,.0005)]:mdl.CreateInput(name,kind).Set(value)
    for channel in ('surface','volume','displacement'):getattr(material,'Create'+channel.title()+'Output')('mdl').ConnectToSource(mdl.ConnectableAPI(),'out')
    return material,mdlfile


def stain_mesh(stage,path,center,rx,ry,angle,thickness,seed,material,origin):
    """Closed sub-millimeter lens with a softly scalloped, irregular footprint."""
    rng=np.random.default_rng(seed);phase=float(rng.uniform(0,math.pi*2));segments=96
    rings=[(.0,thickness),(.4,thickness*.97),(.8,thickness*.75),(.96,thickness*.35),(1.,.00016),(1.,.00010),(.55,.00010),(.0,.00010)]
    points=[];counts=[];indices=[];c,s=math.cos(angle),math.sin(angle)
    for radius,z in rings:
        for i in range(segments):
            theta=2*math.pi*i/segments;wave=1.+.055*math.sin(3*theta+phase)+.035*math.sin(7*theta-phase)
            x=rx*radius*wave*math.cos(theta);y=ry*radius*wave*math.sin(theta)
            points.append([origin[0]+center[0]+c*x-s*y,origin[1]+center[1]+s*x+c*y,origin[2]+z])
    for j in range(len(rings)-1):
        for i in range(segments):indices.extend([j*segments+i,(j+1)*segments+i,(j+1)*segments+(i+1)%segments,j*segments+(i+1)%segments]);counts.append(4)
    mesh=UsdGeom.Mesh.Define(stage,path);mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points,np.float32)));mesh.CreateFaceVertexCountsAttr(counts);mesh.CreateFaceVertexIndicesAttr(indices);mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(False)
    # Normals from area-weighted surface triangles. Degenerate center-ring faces
    # are harmless; the smooth neighboring rings supply the center pole normal.
    p=np.asarray(points);normals=np.zeros_like(p)
    for face in np.asarray(indices).reshape(-1,4):
        a,b,c1,d=p[face];n=np.cross(b-a,c1-a)+np.cross(c1-a,d-a);normals[face]+=n
    size=np.linalg.norm(normals,axis=1);normals/=np.maximum(size[:,None],1.e-12)
    if np.any(size<1.e-12):normals[size<1.e-12]=[0.,0.,1.]
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)));mesh.SetNormalsInterpolation('vertex');UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return np.asarray(points)


def install_visual_cabinet_water(raw):
    from visual_room import physics_signature
    from sliding_floor_v2 import TILE_BOUNDS,TILE_PATH
    stage=raw.scene.stage;rooms=[p for p in stage.Traverse() if str(p.GetPath()).endswith('/Office/Room')]
    if len(rooms)!=1:raise ValueError('Exactly one room required')
    room=str(rooms[0].GetPath());env=room.removesuffix('/Office/Room');target=UsdShade.Material(stage.GetPrimAtPath(room+'/Looks/OriginalTableOak'))
    if not target:raise ValueError('Call restore_table_material(raw) before cabinet/water visuals')
    waterroot=env+'/Office/VisualWaterStain'
    if stage.GetPrimAtPath(waterroot):raise ValueError('Water visual layer already installed')
    if not stage.GetPrimAtPath(env+TILE_PATH):raise ValueError('Original explicit slip floor patch missing')
    original=Usd.Stage.Open(str(REFERENCE));before=physics_signature(stage);bindings=[]
    # Select via pristine original Oak assignments; preserve glass, metal and books.
    for name in CABINETS:
        source=original.GetPrimAtPath('/Office/Room/Furniture/'+name)
        if not source:raise ValueError('Cabinet assembly absent: '+name)
        for p in Usd.PrimRange(source):
            if not p.IsA(UsdGeom.Gprim):continue
            material,_=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
            if not material or str(material.GetPath())!='/Office/Room/Looks/Oak':continue
            path=room+str(p.GetPath()).removeprefix('/Office/Room');prim=stage.GetPrimAtPath(path)
            if not prim or any('Physics' in s or 'Physx' in s for s in prim.GetAppliedSchemas()):raise ValueError('Cabinet render selector must resolve a nonphysical visual: '+path)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(target);bindings.append(path)
    if len(bindings)!=26:raise ValueError('Unexpected original wood cabinet surfaces: '+str(len(bindings)))
    # Environment-local patch coordinates, offset only by the actual env origin.
    origins=getattr(raw.scene,'env_origins',None)
    if origins is not None:
        value=origins[0];origin=np.asarray(value.detach().cpu() if hasattr(value,'detach') else value,dtype=float)
    else:origin=np.zeros(3)
    UsdGeom.Xform.Define(stage,waterroot);water,mdlfile=water_material(stage,waterroot+'/Materials/ClearWater')
    arrays=[stain_mesh(stage,waterroot+'/ThinStain',PUDDLE_CENTER,.26,.18,.14,.00085,922,water,origin)]
    drops=[(1.63,.045,.008),(1.66,-.135,.011),(2.205,.22,.009),(2.20,-.14,.005),(2.14,.335,.012),(1.89,.315,.007),(1.74,-.16,.005),(2.23,.07,.004)]
    for i,(x,y,r) in enumerate(drops):arrays.append(stain_mesh(stage,waterroot+'/Droplet'+str(i),(x,y),r,r*.72,i*.7,.00065,923+i,water,origin))
    vertices=np.concatenate(arrays);bounds=[vertices.min(0).tolist(),vertices.max(0).tolist()];local=vertices-origin;x0,x1,y0,y1=TILE_BOUNDS
    if not (np.all(local[:,0]>=x0) and np.all(local[:,0]<=x1) and np.all(local[:,1]>=y0) and np.all(local[:,1]<=y1)):raise RuntimeError('Water visual extends beyond the real slip patch')
    for p in Usd.PrimRange(stage.GetPrimAtPath(waterroot)):
        if any('Physics' in s or 'Physx' in s for s in p.GetAppliedSchemas()):raise RuntimeError('Water must remain noncollision visual only')
    if before!=physics_signature(stage):raise RuntimeError('Cabinet/water visual installer changed original physics')
    return {'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cabinet_assemblies':list(CABINETS),'small_cabinet_identity':'Storage0 plus its separate movable Drawer','wood_visuals_rebound':bindings,'material':str(target.GetPath()),'glass_metal_books_untouched':True,'original_physical_prims_verified_unchanged':len(before),'slip_patch_bounds_local_xy':list(TILE_BOUNDS),'water_visual_bounds_world_m':bounds,'water_stain_center_local_xy':list(PUDDLE_CENTER),'water_max_thickness_m':.00085,'water_droplet_count':len(drops),'water_physics_apis':[],'local_MDL':str(mdlfile),'local_MDL_sha256':hashlib.sha256(mdlfile.read_bytes()).hexdigest(),'source_floor_controller_sha256':hashlib.sha256((HERE/'sliding_floor_v2.py').read_bytes()).hexdigest(),'placement_reference':'continuous07 actual final-turn trigger root XY approximately [1.92414,.05432], t64.04; static layout cue, not a trajectory input','water_scope':'Static clear visual stain only. Floor remains the explicit analytic contact surface-velocity perturbation, not fluid dynamics or calibrated wet-floor friction. No simulated spill is claimed.','body_state_or_external_force_writes':False,'lights_camera_changed':False,'Kit_started':False}


def self_test():
    from types import SimpleNamespace
    from visual_room import install_visual_room
    from visual_room_details_v2 import install_extra_details
    from restore_table_material import restore_table_material
    base=Usd.Stage.Open(str(REFERENCE));layer=Sdf.Layer.CreateAnonymous();stage=Usd.Stage.Open(base.GetRootLayer(),layer);stage.SetEditTarget(layer);raw=SimpleNamespace(scene=SimpleNamespace(stage=stage,env_origins=np.zeros((1,3))))
    install_visual_room(raw);install_extra_details(raw);restore_table_material(raw)
    protected={str(p.GetPath()):{a.GetName():str(a.Get()) for a in p.GetAttributes()} for p in stage.Traverse() if p.IsA(UsdGeom.Gprim) and ('/Furniture/Storage' in str(p.GetPath()) or '/Furniture/Drawer' in str(p.GetPath()))}
    audit=install_visual_cabinet_water(raw)
    # Cabinet geometry/all attributes remain exact; only render binding changes.
    assert all({a.GetName():str(a.Get()) for a in stage.GetPrimAtPath(p).GetAttributes()}==v for p,v in protected.items())
    for p in stage.Traverse():
        if '/VisualWaterStain/' in str(p.GetPath()) and p.IsA(UsdGeom.Mesh):
            normals=np.asarray(UsdGeom.Mesh(p).GetNormalsAttr().Get());assert np.isfinite(normals).all() and normals[:96,2].mean()>.99 and normals[-96:,2].mean()<-.99
    audit['CPU_only']=True
    print(json.dumps(audit,indent=2))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test:self_test()
