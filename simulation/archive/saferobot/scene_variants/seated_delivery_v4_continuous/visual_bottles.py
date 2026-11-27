#!/usr/bin/env python3
"""Local PET/water render replacement; original cylinder physics stays intact.

Run ``python3 visual_bottles.py --build --self-test`` using ordinary CPU USD.
In an initialized native scene call ``install_visual_bottles(raw)`` once. No
physics state, collision, mass, material or drive is written by the installer.
Water is a rigid visual volume, not a fluid/sloshing simulation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ASSETS = HERE / 'visual_assets'
ASSET = ASSETS / 'pet_water_bottle.usda'
RADIUS, HEIGHT = .032, .215


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _physics_snapshot(stage, paths):
    """All existing bottle properties except deliberately render-only fields."""
    from pxr import Usd
    result = {}
    for path in paths:
        root = stage.GetPrimAtPath(path)
        for prim in Usd.PrimRange(root):
            if '/VisualPET' in str(prim.GetPath()):
                continue
            properties = {}
            for prop in prim.GetProperties():
                name = prop.GetName()
                if name == 'visibility':
                    continue
                if isinstance(prop, Usd.Attribute):
                    properties[name] = repr(prop.Get())
                else:
                    properties[name] = [str(x) for x in prop.GetTargets()]
            result[str(prim.GetPath())] = {'type': prim.GetTypeName(),
                'active': prim.IsActive(), 'schemas': list(prim.GetAppliedSchemas()),
                'properties': properties}
    return result


def install_visual_bottles(raw):
    """Replace only render geometry below each original Bottle rigid body.

    Fails closed on an unexpected schema/dimension; returns serializable audit.
    Call before the render warm-up, after native scene creation.
    """
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = raw.scene.stage
    if not ASSET.is_file():
        raise FileNotFoundError('Build the pinned local bottle assets first: '+str(ASSET))
    paths = [str(p.GetPath()) for p in stage.Traverse()
             if p.GetName() in ('BottleLeft', 'BottleRight') and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if not paths or not any(p.endswith('/BottleLeft') for p in paths) or not any(p.endswith('/BottleRight') for p in paths):
        raise ValueError('Expected both original dynamic BottleLeft and BottleRight')
    # Validate everything before authoring even a render-only opinion.
    for path in paths:
        root = stage.GetPrimAtPath(path)
        if root.IsInstance() or stage.GetPrimAtPath(path+'/VisualPET'):
            raise ValueError('Expected an unmodified, non-instance bottle: '+path)
        mesh = stage.GetPrimAtPath(path+'/geometry/mesh')
        cylinder = UsdGeom.Cylinder(mesh)
        if not cylinder or not mesh.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError('Original shared render/collision cylinder is missing: '+path)
        if abs(cylinder.GetRadiusAttr().Get()-RADIUS)>1e-8 or abs(cylinder.GetHeightAttr().Get()-HEIGHT)>1e-8 or cylinder.GetAxisAttr().Get()!='Z':
            raise ValueError('Unexpected original physical bottle envelope: '+path)
        if UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Get() is False:
            raise ValueError('Original bottle collision is disabled: '+path)
    before = _physics_snapshot(stage, paths)
    for path in paths:
        # The hidden cylinder remains an enabled, unchanged collision shape.
        UsdGeom.Imageable(stage.GetPrimAtPath(path+'/geometry/mesh')).MakeInvisible()
        visual = UsdGeom.Xform.Define(stage, path+'/VisualPET')
        visual.GetPrim().GetReferences().AddReference(str(ASSET), '/PETBottle')
        for prim in Usd.PrimRange(visual.GetPrim()):
            if prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.MassAPI):
                raise AssertionError('Render asset unexpectedly contains physical APIs')
    after = _physics_snapshot(stage, paths)
    if before != after:
        raise AssertionError('Bottle physics/property schema changed')
    digest = hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest()
    return {'schema':'visual_pet_bottles_v1', 'bottle_paths':paths,
        'original_physics_properties_exactly_equal':True,
        'original_property_snapshot_sha256_before':digest,
        'original_property_snapshot_sha256_after':digest,
        'physics_schema_signature':{'before':digest,'after':digest,'equal':True,
            'exclusions':['visibility','new render-only VisualPET subtree'],
            'retained':'Every original prim type/API/active flag/attribute/relationship, including physics material binding targets and cylinder geometry'},
        'hidden_original_collider_still_enabled':True,
        'new_visual_physics_apis':[], 'relative_to_original_rigid_body':True,
        'body_root_or_bottle_state_writes':False,
        'asset_path':str(ASSET), 'asset_sha256':sha(ASSET),
        'installer_path':str(Path(__file__).resolve()), 'installer_sha256':sha(__file__),
        'asset_manifest':json.loads((ASSETS/'manifest.json').read_text()),
        'water_scope':'Rigid render volume/meniscus. No new fluid or collision simulation.'}


def _lathe(stage, path, profile, material, segments=128, modulation=None):
    """Closed radial section with smooth normals and face-varying cylindrical UV."""
    import numpy as np
    from pxr import Gf, UsdGeom, Sdf, Vt
    points, rings, uv_vertex = [], [], []
    for j,(radius,z) in enumerate(profile):
        ring=[]
        for i in range(segments):
            a=2*math.pi*i/segments
            r=radius+(modulation(a,z) if modulation and radius>1e-8 else 0.)
            ring.append(len(points));points.append((r*math.cos(a),r*math.sin(a),z))
            uv_vertex.append((i/segments,j/max(1,len(profile)-1)))
        rings.append(ring)
    faces=[];uv=[]
    for j in range(len(profile)-1):
        for i in range(segments):
            ni=(i+1)%segments
            faces.append([rings[j][i],rings[j][ni],rings[j+1][ni],rings[j+1][i]])
            uv.extend([(i/segments,j/(len(profile)-1)),((i+1)/segments,j/(len(profile)-1)),
                       ((i+1)/segments,(j+1)/(len(profile)-1)),(i/segments,(j+1)/(len(profile)-1))])
    p=np.asarray(points);normals=np.zeros_like(p)
    for face in faces:
        a,b,c,d=p[face];n=np.cross(b-a,c-a)+np.cross(c-a,d-a)
        normals[face]+=n
    norm=np.linalg.norm(normals,axis=1);normals/=np.maximum(norm[:,None],1e-12)
    mesh=UsdGeom.Mesh.Define(stage,path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*x) for x in p]))
    mesh.CreateFaceVertexCountsAttr([4]*len(faces));mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*x) for x in normals]));mesh.SetNormalsInterpolation('vertex')
    mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(False)
    mesh.CreateExtentAttr([Gf.Vec3f(*p.min(0)),Gf.Vec3f(*p.max(0))])
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'faceVarying').Set(uv)
    from pxr import UsdShade
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def _preview(stage, path, color, roughness, texture=None):
    from pxr import UsdShade, Sdf, Gf
    mat=UsdShade.Material.Define(stage,path);shader=UsdShade.Shader.Define(stage,path+'/Preview')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput('specularColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.45))
    shader.CreateInput('useSpecularWorkflow',Sdf.ValueTypeNames.Int).Set(1)
    if texture:
        uv=UsdShade.Shader.Define(stage,path+'/UV');uv.CreateIdAttr('UsdPrimvarReader_float2')
        uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
        tex=UsdShade.Shader.Define(stage,path+'/Albedo');tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(texture)
        tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
        tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
        shader.GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(),'rgb')
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    return mat


def _glass(stage,path,ior,roughness,tint,depth):
    from pxr import UsdShade,Sdf,Gf
    mat=_preview(stage,path,tint,roughness)
    fallback=UsdShade.Shader.Get(stage,path+'/Preview')
    fallback.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(.10 if ior>1.4 else .07)
    fallback.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(ior)
    mdl=UsdShade.Shader.Define(stage,path+'/OmniGlass')
    mdl.CreateImplementationSourceAttr('sourceAsset')
    mdl.SetSourceAsset(Sdf.AssetPath('mdl/OmniGlass.mdl'),'mdl');mdl.SetSourceAssetSubIdentifier('OmniGlass','mdl')
    mdl.CreateOutput('out',Sdf.ValueTypeNames.Token).GetAttr().SetMetadata('renderType','material')
    for n,t,v in [('glass_ior',Sdf.ValueTypeNames.Float,ior),('frosting_roughness',Sdf.ValueTypeNames.Float,roughness),
                  ('thin_walled',Sdf.ValueTypeNames.Bool,False),('depth',Sdf.ValueTypeNames.Float,depth),
                  ('glass_color',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(*tint))]:
        mdl.CreateInput(n,t).Set(v)
    for output in ['surface','volume','displacement']:
        getattr(mat,'Create'+output.title()+'Output')('mdl').ConnectToSource(mdl.ConnectableAPI(),'out')
    return mat


def _label_texture(path):
    from PIL import Image,ImageDraw,ImageFont
    import numpy as np
    rng=np.random.default_rng(7291);a=np.clip(244+rng.normal(0,.8,(512,2048,1)),0,255)
    image=Image.fromarray(np.repeat(a.astype('uint8'),3,2),'RGB');d=ImageDraw.Draw(image)
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    for offset in [0,1024]:
        d.line([(offset,22),(offset+1023,22)],fill=(183,200,204),width=3)
        d.line([(offset,488),(offset+1023,488)],fill=(183,200,204),width=3)
        d.line([(offset+180,174),(offset+254,120),(offset+290,145),(offset+335,95),(offset+402,174)],fill=(82,124,139),width=5)
        d.text((offset+454,95),'SPRING',font=ImageFont.truetype(bold,68),fill=(54,89,105))
        d.text((offset+184,245),'NATURAL MINERAL WATER',font=ImageFont.truetype(font,28),fill=(95,119,126))
        d.text((offset+184,310),'PURE  /  STILL  /  450 mL',font=ImageFont.truetype(font,24),fill=(122,139,140))
        d.text((offset+184,369),'PET 1     PLEASE RECYCLE',font=ImageFont.truetype(font,20),fill=(126,143,142))
        for i in range(65):
            x=offset+780+i*2
            if (i*37)%7<4:d.rectangle([x,319,x+(1 if i%3 else 2),404],fill=(68,85,88))
    image.save(path)


def build_assets():
    from pxr import Usd,UsdGeom,UsdPhysics
    ASSETS.mkdir(exist_ok=True);(ASSETS/'mdl').mkdir(exist_ok=True)
    local=Path('/home/ly/Isaac/isaac-sim/kit/mdl/core/Base')
    mdl_sources={}
    for name in ['OmniGlass.mdl','OmniGlass_Opacity.mdl','OmniPBRBase.mdl']:
        source=local/name
        if not source.is_file():raise FileNotFoundError(source)
        shutil.copy2(source,ASSETS/'mdl'/name)
        mdl_sources[name]={'original_local_path':str(source),'sha256':sha(source),'license':'NVIDIA notices retained verbatim in file'}
    _label_texture(ASSETS/'spring_label.png')
    if ASSET.exists():ASSET.unlink()
    stage=Usd.Stage.CreateNew(str(ASSET));root=UsdGeom.Xform.Define(stage,'/PETBottle');stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1.)
    UsdGeom.Scope.Define(stage,'/PETBottle/Looks')
    pet=_glass(stage,'/PETBottle/Looks/PET',1.57,.065,(.975,.995,1.),.01)
    water=_glass(stage,'/PETBottle/Looks/Water',1.333,.012,(.985,.998,1.),1.)
    cap=_preview(stage,'/PETBottle/Looks/Cap',(.63,.76,.79),.28)
    label=_preview(stage,'/PETBottle/Looks/Label',(.95,.95,.92),.48,'spring_label.png')
    # 0.45mm shell and closed shaped heel; whole bottle stays inside r32mm/h215mm.
    outer=[(.00001,-.1058),(.011,-.1058),(.020,-.1068),(.026,-.105),(.0295,-.101),(.0307,-.095),(.0304,-.086)]
    for z in [-.079,-.073,-.067,-.061,-.055,-.049,-.043,-.037]:
        outer.extend([(.0304,z-.001),(.0311,z),(.0304,z+.001)])
    outer.extend([(.0305,-.031),(.0305,.016),(.0304,.024)])
    for z in [.030,.038,.046,.054]:outer.extend([(.0304,z-.001),(.0311,z),(.0304,z+.001)])
    outer.extend([(.0303,.060),(.0296,.065),(.0276,.070),(.0244,.075),(.020,.080),(.015,.084),(.012,.087),(.0118,.098)])
    inner=[(max(.00001,r-.00045),z+.00045 if z<-.101 else z) for r,z in outer]
    section=outer+list(reversed(inner))+[outer[0]]
    _lathe(stage,'/PETBottle/PETShell',section,pet)
    # Thread and security band are real render geometry, never colliders.
    for i,z in enumerate([.088,.091,.094]):
        p=[(.0118,z-.0007),(.0130,z-.0002),(.0130,z+.0002),(.0118,z+.0007),(.0118,z-.0007)]
        _lathe(stage,f'/PETBottle/NeckThread{i}',p,pet,96)
    p=[(.00001,.097),(.0137,.097),(.0137,.1065),(.0129,.1074),(.00001,.1074),(.00001,.097)]
    _lathe(stage,'/PETBottle/SealedCap',p,cap,192,lambda a,z:.00022*(.5+.5*math.cos(64*a)))
    p=[(.012,.0927),(.0139,.0927),(.0139,.0957),(.012,.0957),(.012,.0927)]
    _lathe(stage,'/PETBottle/TamperRing',p,cap,128)
    # Label U coordinate follows circumference; narrowly covers only centre body.
    _lathe(stage,'/PETBottle/PaperLabel',[(.03125,-.029),(.03125,.013)],label,192)
    p=[(.00001,-.1035),(.019,-.1035),(.028,-.100),(.0298,-.094),(.0298,.051),(.0294,.052),(.0285,.0514),(.00001,.0514),(.00001,-.1035)]
    _lathe(stage,'/PETBottle/WaterVolumeAndMeniscus',p,water,128)
    assert not any(p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI) for p in stage.Traverse())
    stage.GetRootLayer().Save()
    manifest={'schema':'local_render_only_pet_v1','asset':ASSET.name,'asset_sha256':sha(ASSET),
        'envelope_radius_m':RADIUS,'envelope_height_m':HEIGHT,'shell_thickness_m':.00045,
        'PET_ior':1.57,'water_ior':1.333,'water_surface_local_z_m':.0514,
        'water_is_rigid_visual_not_fluid':True,'new_physics_apis':[],
        'render_context':'Local NVIDIA OmniGlass MDL surface/volume with universal UsdPreviewSurface fallback; native rendering still must be inspected.',
        'mdl_sources':mdl_sources,
        'files':{str(p.relative_to(ASSETS)):sha(p) for p in sorted(ASSETS.rglob('*')) if p.is_file() and p.name not in ['manifest.json','cpu_audit.json']}}
    (ASSETS/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def self_test():
    from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Sdf
    from types import SimpleNamespace
    stage=Usd.Stage.CreateInMemory()
    for side in ('Left','Right'):
        p='/World/envs/env_0/Bottle'+side
        body=UsdGeom.Xform.Define(stage,p)
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim());UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(.45)
        mesh=UsdGeom.Cylinder.Define(stage,p+'/geometry/mesh');mesh.CreateRadiusAttr(RADIUS);mesh.CreateHeightAttr(HEIGHT);mesh.CreateAxisAttr('Z')
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
        mat=UsdShade.Material.Define(stage,p+'/geometry/physicsMaterial')
        phys=UsdPhysics.MaterialAPI.Apply(mat.GetPrim());phys.CreateStaticFrictionAttr(.9);phys.CreateDynamicFrictionAttr(.8);phys.CreateRestitutionAttr(.02)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat,materialPurpose='physics')
    audit=install_visual_bottles(SimpleNamespace(scene=SimpleNamespace(stage=stage)))
    asset=Usd.Stage.Open(str(ASSET));cache=UsdGeom.BBoxCache(0,['default'])
    bound=cache.ComputeWorldBound(asset.GetDefaultPrim()).ComputeAlignedRange()
    for prim in asset.Traverse():
        assert not any('Physics' in s or 'Physx' in s for s in prim.GetAppliedSchemas())
        if prim.IsA(UsdGeom.Mesh):
            points=UsdGeom.Mesh(prim).GetPointsAttr().Get()
            assert all(math.hypot(float(p[0]),float(p[1]))<=RADIUS+1e-7 and abs(float(p[2]))<=HEIGHT/2+1e-7 for p in points)
    assert all(UsdGeom.Imageable(stage.GetPrimAtPath(p+'/geometry/mesh')).GetVisibilityAttr().Get()=='invisible' for p in audit['bottle_paths'])
    for p in audit['bottle_paths']:
        assert UsdPhysics.CollisionAPI(stage.GetPrimAtPath(p+'/geometry/mesh')).GetCollisionEnabledAttr().Get()
        assert UsdGeom.Imageable(stage.GetPrimAtPath(p+'/VisualPET/PETShell')).ComputeVisibility()=='inherited'
    audit.update({'CPU_only':True,'Kit_started':False,'mesh_envelope_verified':True,'bounds_min_m':list(bound.GetMin()),'bounds_max_m':list(bound.GetMax()),
        'native_render_quality_verified':False,'test_scope':'Actual USD reference/material composition + representative native Cylinder spawn schema. No physical step or renderer started.'})
    (ASSETS/'cpu_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--build',action='store_true');parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.build:build_assets()
    if args.self_test:
        result=self_test();print(json.dumps({k:result[k] for k in ['original_physics_properties_exactly_equal','mesh_envelope_verified','asset_sha256','native_render_quality_verified']},indent=2))
