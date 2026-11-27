"""Curved noncollision plant foliage; existing pot/soil/physics are retained.

Uses explicit surface geometry, not flat rectangular leaf blocks. Materials and
organic detail are authored approximations, not a botanical/photogrammetry scan.
"""
from pathlib import Path
import json,hashlib,math
import numpy as np
from pxr import Usd,UsdGeom,UsdShade,UsdPhysics,Sdf,Gf,Vt
HERE=Path(__file__).resolve().parent
ASSETS=HERE/'visual_room_detail_assets_v2'


def mesh(stage,path,points,counts,indices,material,normals=None,uv=None):
    m=UsdGeom.Mesh.Define(stage,path);m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points,np.float32)));m.CreateFaceVertexCountsAttr(counts);m.CreateFaceVertexIndicesAttr(indices);m.CreateSubdivisionSchemeAttr('none');m.CreateDoubleSidedAttr(True)
    if normals is not None:m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(normals,np.float32)));m.SetNormalsInterpolation('vertex')
    if uv is not None:UsdGeom.PrimvarsAPI(m).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv,np.float32)))
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material)
    return m


def tube(stage,path,centers,radius,material,closed=False,sides=8):
    centers=np.asarray(centers,float);points=[];normals=[];faces=[]
    for i,p in enumerate(centers):
        tangent=(centers[(i+1)%len(centers)]-centers[i-1]) if closed else centers[min(i+1,len(centers)-1)]-centers[max(i-1,0)]
        tangent/=np.linalg.norm(tangent);helper=np.array([0.,0.,1.]) if abs(tangent[2])<.9 else np.array([1.,0.,0.]);a=np.cross(tangent,helper);a/=np.linalg.norm(a);b=np.cross(tangent,a)
        for j in range(sides):
            n=a*math.cos(2*math.pi*j/sides)+b*math.sin(2*math.pi*j/sides);points.append(p+n*radius);normals.append(n)
    for i in range(len(centers) if closed else len(centers)-1):
        k=(i+1)%len(centers)
        for j in range(sides):faces.extend([i*sides+j,k*sides+j,k*sides+(j+1)%sides,i*sides+(j+1)%sides])
    return mesh(stage,path,points,[4]*(len(faces)//4),faces,material,normals)


def leaf(stage,path,base,angle,length,width,pitch,curl,material):
    nu,nv=24,12;points=[];uv=[]
    along=np.array([math.cos(angle),math.sin(angle),0.]);across=np.array([-math.sin(angle),math.cos(angle),0.])
    for i in range(nu+1):
        u=i/nu;profile=max(.002,math.sin(math.pi*u)**.82)
        for j in range(nv+1):
            v=j/nv*2-1;asym=1.+.07*math.sin(u*math.pi*2+v)
            p=np.array(base)+along*(length*u)+across*(width*.5*profile*v*asym)
            p[2]+=pitch*length*u-curl*u*u+.005*math.sin(math.pi*u)*(1.-v*v)+.0012*math.sin(u*math.pi*5)*v*v
            points.append(p);uv.append([j/nv,u])
    grid=np.array(points).reshape(nu+1,nv+1,3);du,dv=np.gradient(grid,axis=(0,1));normal=np.cross(du,dv);normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1.e-12);faces=[]
    for i in range(nu):
        for j in range(nv):
            a=i*(nv+1)+j;faces.extend([a,a+nv+1,a+nv+2,a+1])
    return mesh(stage,path,points,[4]*(nu*nv),faces,material,normal.reshape(-1,3),uv)


def leaf_material(stage,path):
    mat=UsdShade.Material.Define(stage,path);s=UsdShade.Shader.Define(stage,path+'/Surface');s.CreateIdAttr('UsdPreviewSurface');s.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.035,.10,.025));s.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.4);s.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(0.);s.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.45);mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface')
    uv=UsdShade.Shader.Define(stage,path+'/UV');uv.CreateIdAttr('UsdPrimvarReader_float2');uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st');uv.CreateOutput('result',Sdf.ValueTypeNames.Float2)
    for inp,file in [('diffuseColor','leaf_color.png'),('normal','leaf_normal.png'),('roughness','leaf_roughness.png')]:
        t=UsdShade.Shader.Define(stage,path+'/Texture_'+inp);t.CreateIdAttr('UsdUVTexture');t.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str((ASSETS/file).resolve())));t.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result');t.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB' if inp=='diffuseColor' else 'raw')
        if inp=='normal':t.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2,2,2,1));t.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1,-1,-1,0))
        output='r' if inp=='roughness' else 'rgb';t.CreateOutput(output,Sdf.ValueTypeNames.Float if output=='r' else Sdf.ValueTypeNames.Float3);s.CreateInput(inp,Sdf.ValueTypeNames.Float if output=='r' else Sdf.ValueTypeNames.Normal3f if inp=='normal' else Sdf.ValueTypeNames.Color3f).ConnectToSource(t.ConnectableAPI(),output)
    return mat


def install_extra_details(raw):
    # The prior frozen helper's signature is used read-only; it includes collision
    # materials and collider geometry, not just matching RigidBodyAPI counts.
    from visual_room import physics_signature,pbr_material
    stage=raw.scene.stage;plants=[p for p in stage.Traverse() if str(p.GetPath()).endswith('/Office/Room/Props/Plant')]
    if len(plants)!=1:raise ValueError('Exactly one existing room plant is required')
    plant=plants[0];root=str(plant.GetPath());detail=root+'/_VisualFoliageV2';before=physics_signature(stage)
    if stage.GetPrimAtPath(detail):raise ValueError('Visual foliage already installed')
    original={str(p.GetPath()):p.GetAppliedSchemas() for p in stage.Traverse()};hidden=[]
    # Only the original noncollision leaf visuals and noncollision stem cylinders.
    for p in list(Usd.PrimRange(plant)):
        isleaf=p.IsA(UsdGeom.Mesh) and p.GetName()=='Visual' and p.GetParent().GetName().startswith('Leaf')
        isstem=p.IsA(UsdGeom.Cylinder) and p.GetName().startswith('Stem')
        if isleaf or isstem:
            if p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI):raise RuntimeError('Cannot hide physical plant geometry')
            UsdGeom.Imageable(p).CreateVisibilityAttr('invisible');hidden.append(str(p.GetPath()))
    UsdGeom.Xform.Define(stage,detail);mat=leaf_material(stage,detail+'/Materials/Leaf')
    stem,sh=pbr_material(stage,detail+'/Materials/Stem',(.042,.095,.018),.68)
    rootroom=root.rsplit('/Props/',1)[0];ceramic=UsdShade.Material(stage.GetPrimAtPath(rootroom+'/Looks/Ceramic'))
    if not ceramic:raise ValueError('Existing pot ceramic material missing')
    points=[]
    for t in np.linspace(0,1,20):points.append([.008*math.sin(t*1.3),.006*t,.153+.215*t])
    tube(stage,detail+'/MainStem',points,.0018,stem)
    rng=np.random.default_rng(519);leaves=[]
    for i in range(12):
        angle=i*2.399963;z=.195+i*.0135;rad=.024+.018*(i%3)/2;start=np.array([.004,.003,z-.024]);base=np.array([math.cos(angle)*rad,math.sin(angle)*rad,z])
        control=(start+base)/2+np.array([0.,0.,.012]);branch=[(1-t)**2*start+2*(1-t)*t*control+t*t*base for t in np.linspace(0,1,10)]
        tube(stage,detail+'/Petiole'+str(i),branch,.0010,stem)
        length=float(rng.uniform(.090,.128));width=float(rng.uniform(.039,.059));pitch=float(rng.uniform(.05,.30));curl=float(rng.uniform(.014,.030))
        m=leaf(stage,detail+'/Leaf'+str(i),base,angle,length,width,pitch,curl,mat);leaves.append(str(m.GetPath()))
    ring=[[.0615*math.cos(a),.0615*math.sin(a),.149] for a in np.linspace(0,2*math.pi,64,endpoint=False)]
    tube(stage,detail+'/PotLip',ring,.0025,ceramic,closed=True,sides=10)
    # Refinement of the frozen v1 material layer, based on its native preview:
    # narrower wood planks and lighter tabletop, without modifying image files.
    display_adjustments={}
    floor_uv=stage.GetPrimAtPath(rootroom+'/Looks/Floor/RoomUVTransform')
    if floor_uv:
        UsdShade.Shader(floor_uv).GetInput('scale').Set(Gf.Vec2f(1.1,1.1));display_adjustments['floor_uv_scale']=[1.1,1.1]
    oak_color=stage.GetPrimAtPath(rootroom+'/Looks/Oak/RoomTexture_diffuseColor')
    if oak_color:
        UsdShade.Shader(oak_color).CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(1.4,1.4,1.4,1.));display_adjustments['oak_linear_color_multiplier']=1.4
    after=physics_signature(stage)
    if before!=after:raise RuntimeError('Visual foliage changed original physical schemas/geometry/materials')
    assert all(stage.GetPrimAtPath(p).GetAppliedSchemas()==v for p,v in original.items())
    for p in Usd.PrimRange(stage.GetPrimAtPath(detail)):
        if any('Physics' in a or 'Physx' in a for a in p.GetAppliedSchemas()):raise RuntimeError('Foliage must have no physics API')
    return {'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Noncollision curved leaf surfaces, stems/petioles and pot rim only','hidden_original_noncollision_prims':hidden,'new_leaf_meshes':leaves,'wood_display_adjustments':display_adjustments,'leaf_mesh_topology':'24x12 curved UV surface quads; no rectangular block leaves','original_physical_prims_verified_unchanged':len(before),'original_applied_schemas_unchanged':True,'original_pot_collision_geometry_untouched':True,'millimeter_bevels_added':False,'bevel_reason':'Most existing room Visual meshes already use rounded_geometry; no redundant replacements applied','scanned_or_botanically_calibrated_asset':False,'runtime_body_state_or_force_writes':False,'Kit_started_by_helper':False}


def self_test():
    from types import SimpleNamespace
    from visual_room import install_visual_room
    source=HERE.parent/'seated_delivery_v3_reactive/office_delivery_slip.usda';base=Usd.Stage.Open(str(source));session=Sdf.Layer.CreateAnonymous();stage=Usd.Stage.Open(base.GetRootLayer(),session);stage.SetEditTarget(session)
    raw=SimpleNamespace(scene=SimpleNamespace(stage=stage));install_visual_room(raw);audit=install_extra_details(raw)
    for leafpath in audit['new_leaf_meshes']:
        m=UsdGeom.Mesh(stage.GetPrimAtPath(leafpath));p=np.asarray(m.GetPointsAttr().Get());n=np.asarray(m.GetNormalsAttr().Get());assert np.isfinite(p).all() and np.isfinite(n).all() and np.min(np.linalg.norm(n,axis=1))>.99
    assets={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ASSETS.iterdir() if p.is_file() and p.suffix=='.png'};audit['asset_sha256']=assets;audit['CPU_only']=True;(ASSETS/'validation.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit,indent=2))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test:self_test()
