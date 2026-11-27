"""Render-only material and small surface-detail refinement of the measured room.

Never edits human/robot/bottle materials, rigid state, collision geometry, lights
or camera. Room geometry remains an inferred reconstruction, not a new scan.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from pxr import Usd,UsdGeom,UsdShade,UsdPhysics,Sdf,Gf,Vt
HERE=Path(__file__).resolve().parent
ASSETS=HERE/'visual_room_assets'


def physics_signature(stage):
    """Include collider geometry/ancestors and resolved physical material values."""
    result={};cache=UsdGeom.XformCache()
    for p in stage.Traverse():
        schemas=p.GetAppliedSchemas()
        if not (any('Physics' in x or 'Physx' in x for x in schemas) or p.IsA(UsdPhysics.Joint)):
            continue
        attrs={a.GetName():str(a.Get()) for a in p.GetAttributes() if a.GetName().startswith(('physics:','physx','state:','xformOp')) or a.GetName() in ('points','faceVertexCounts','faceVertexIndices','size','radius','height','axis','width','length')}
        entry={'type':p.GetTypeName(),'schemas':schemas,'attrs':attrs,
               'relationships':{r.GetName():list(map(str,r.GetTargets())) for r in p.GetRelationships()}}
        if p.IsA(UsdGeom.Xformable):entry['world_matrix']=str(cache.GetLocalToWorldTransform(p))
        if p.HasAPI(UsdPhysics.CollisionAPI):
            material,_=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial('physics')
            entry['resolved_physics_material']=str(material.GetPath()) if material else None
        result[str(p.GetPath())]=entry
    return result


def shader_of(material):
    return next(UsdShade.Shader(p) for p in material.GetPrim().GetChildren()
                if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetIdAttr().Get()=='UsdPreviewSurface')


def pbr_material(stage,path,color,roughness=.6,metallic=0.):
    mat=UsdShade.Material.Define(stage,path);shader=UsdShade.Shader.Define(stage,path+'/Surface')
    shader.CreateIdAttr('UsdPreviewSurface');shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color));shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(roughness);shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metallic);mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    return mat,shader


def texture(stage,mat,shader,input_name,filename,scale=(1.,1.),normal_strength=None,emission=False):
    path=str(mat.GetPath());uv=UsdShade.Shader.Define(stage,path+'/RoomUV');uv.CreateIdAttr('UsdPrimvarReader_float2');uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st');uv.CreateOutput('result',Sdf.ValueTypeNames.Float2)
    transform=UsdShade.Shader.Define(stage,path+'/RoomUVTransform');transform.CreateIdAttr('UsdTransform2d');transform.CreateInput('in',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result');transform.CreateInput('scale',Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*scale));transform.CreateOutput('result',Sdf.ValueTypeNames.Float2)
    tex=UsdShade.Shader.Define(stage,path+'/RoomTexture_'+input_name);tex.CreateIdAttr('UsdUVTexture');tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str((ASSETS/filename).resolve())));tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(transform.ConnectableAPI(),'result');tex.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat');tex.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
    tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB' if input_name in ('diffuseColor','emissiveColor') else 'raw')
    channel='rgb';kind=Sdf.ValueTypeNames.Color3f
    if input_name=='normal':
        strength=1. if normal_strength is None else normal_strength;tex.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2*strength,2*strength,2,1));tex.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-strength,-strength,-1,0));kind=Sdf.ValueTypeNames.Normal3f
    elif input_name=='roughness':channel='r';kind=Sdf.ValueTypeNames.Float
    if emission:tex.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(.25,.25,.25,1))
    tex.CreateOutput(channel,Sdf.ValueTypeNames.Float if channel=='r' else Sdf.ValueTypeNames.Float3)
    shader.CreateInput(input_name,kind).ConnectToSource(tex.ConnectableAPI(),channel)


def quad(stage,path,points,mat,uv=((0,0),(1,0),(1,1),(0,1))):
    mesh=UsdGeom.Mesh.Define(stage,path);mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points,np.float32)));mesh.CreateFaceVertexCountsAttr([4]);mesh.CreateFaceVertexIndicesAttr([0,1,2,3]);mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv,np.float32)));UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return mesh


def install_visual_room(raw,include_books=True,include_laptop=True,include_page_edges=True):
    stage=raw.scene.stage
    roots=[p for p in stage.Traverse() if str(p.GetPath()).endswith('/Office/Room')]
    if len(roots)!=1:raise ValueError('Render refinement requires exactly one Office/Room')
    root=str(roots[0].GetPath());looks=root+'/Looks';detail=root+'/VisualRoomMaterials'
    if stage.GetPrimAtPath(detail):raise ValueError('Room visual layer already installed')
    before=physics_signature(stage);original_paths={str(p.GetPath()) for p in stage.Traverse()};changed=[];details=[]
    def material(name,color,roughness,metallic=0.,maps=None,uvscale=(1.,1.)):
        mat=UsdShade.Material(stage.GetPrimAtPath(looks+'/'+name))
        if not mat:raise ValueError('Expected room material absent: '+name)
        sh=shader_of(mat)
        sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).DisconnectSource();sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color));sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).DisconnectSource();sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(roughness);sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metallic)
        for target,file in (maps or {}).items():texture(stage,mat,sh,target,file,uvscale,normal_strength=.45 if name in ('Oak','Floor') else .65)
        changed.append({'material':str(mat.GetPath()),'roughness':roughness,'metallic':metallic,'maps':maps or {},'uv_scale_on_meter_coordinates':list(uvscale)})
    material('Oak',(.34,.24,.14),.48,maps={'diffuseColor':'wood_table_001_Diffuse.jpg','roughness':'wood_table_001_Rough.jpg','normal':'wood_table_001_nor_gl.jpg'},uvscale=(.65,.65))
    material('Floor',(.27,.18,.11),.52,maps={'diffuseColor':'wood_floor_Diffuse.jpg','roughness':'wood_floor_Rough.jpg','normal':'wood_floor_nor_gl.jpg'},uvscale=(.55,.55))
    material('Leather',(.035,.032,.029),.64,maps={'diffuseColor':'leather_color.png','roughness':'leather_rough.png','normal':'leather_normal.png'})
    material('Wall',(.62,.61,.58),.92,maps={'roughness':'paint_rough.png','normal':'paint_normal.png'})
    material('Ceiling',(.70,.70,.68),.95,maps={'normal':'paint_normal.png'})
    material('DoorWhite',(.66,.67,.65),.58)
    material('Black',(.019,.021,.023),.57,0.)
    material('Chrome',(.61,.63,.65),.27,1.)
    material('Silver',(.54,.56,.58),.32,1.)
    material('WindowFrame',(.038,.042,.045),.39,.8)
    material('Key',(.028,.031,.034),.62)
    material('Paper',(.74,.71,.64),.88)
    material('Fabric',(.32,.34,.31),.89,maps={'normal':'fabric_normal.png','roughness':'fabric_rough.png'})
    material('Ceramic',(.68,.67,.62),.32)
    material('Soil',(.025,.017,.010),.99)
    material('Leaf',(.035,.12,.025),.59)
    # All small added meshes are strictly visual and have no physics APIs.
    if include_books:
        books=[]
        for p in stage.Traverse():
            if '/Furniture/Storage1/Book' in str(p.GetPath()) and p.GetTypeName()=='Xform' and p.GetName().startswith('Book'):books.append(p)
        spine_mats=[]
        for i in range(6):
            mat,sh=pbr_material(stage,detail+'/Spine'+str(i),(.3,.2,.1),.72);texture(stage,mat,sh,'diffuseColor',f'book_spine_{i}.png');spine_mats.append(mat)
        for i,p in enumerate(books):
            visual=UsdGeom.Mesh(stage.GetPrimAtPath(str(p.GetPath())+'/Visual'));pts=np.asarray(visual.GetPointsAttr().Get());lo,hi=pts.min(0),pts.max(0);x=.46*(hi[0]-lo[0]);y=lo[1]-.00025;z0,z1=lo[2]+.002,hi[2]-.002
            mesh=quad(stage,str(p.GetPath())+'/_VisualRoomSpine',[[-x,y,z0],[x,y,z0],[x,y,z1],[-x,y,z1]],spine_mats[i%6]);details.append(str(mesh.GetPath()))
    if include_page_edges:
        mat,sh=pbr_material(stage,detail+'/PageEdges',(.74,.71,.64),.9);texture(stage,mat,sh,'diffuseColor','page_edges.png')
        pages=root+'/Props/Notebook/Pages'
        if stage.GetPrimAtPath(pages):
            for sign in (-1,1):
                mesh=quad(stage,pages+'/_VisualRoomPageEdge'+('Front' if sign<0 else 'Back'),[[-.105,sign*.1453,-.009],[.105,sign*.1453,-.009],[.105,sign*.1453,.009],[-.105,sign*.1453,.009]],mat);details.append(str(mesh.GetPath()))
    if include_laptop:
        mat,sh=pbr_material(stage,detail+'/KeyLegends',(.028,.031,.034),.62);texture(stage,mat,sh,'diffuseColor','key_legends.png')
        for r in range(4):
            for c in range(11):
                parent=root+f'/Props/Laptop/Key{r}_{c}'
                if stage.GetPrimAtPath(parent):
                    u0,u1=c/11.,(c+1)/11.;v0,v1=1-(r+1)/4.,1-r/4.
                    mesh=quad(stage,parent+'/_VisualRoomLegend',[[-.009,-.009,.0017],[.009,-.009,.0017],[.009,.009,.0017],[-.009,.009,.0017]],mat,[(u0,v0),(u1,v0),(u1,v1),(u0,v1)]);details.append(str(mesh.GetPath()))
        display=root+'/Props/Laptop/ScreenPivot/Display'
        if stage.GetPrimAtPath(display):
            mat,sh=pbr_material(stage,detail+'/LaptopDisplay',(.008,.012,.018),.26);texture(stage,mat,sh,'emissiveColor','laptop_display.png',emission=True)
            mesh=quad(stage,display+'/_VisualRoomDesktop',[[-.156,-.0013,-.097],[.156,-.0013,-.097],[.156,-.0013,.097],[-.156,-.0013,.097]],mat);details.append(str(mesh.GetPath()))
    after=physics_signature(stage)
    if before!=after:raise RuntimeError('Room render layer changed physical schema/geometry/material semantics')
    new_physics=[str(p.GetPath()) for p in stage.Traverse() if str(p.GetPath()) not in original_paths and any('Physics' in x or 'Physx' in x for x in p.GetAppliedSchemas())]
    if new_physics:raise RuntimeError('Added room detail has physics APIs: '+str(new_physics))
    manifest={'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'render-only material and noncollision surface details; existing measured/inferred geometry retained','modified_materials':changed,'added_noncollision_meshes':details,'original_physical_prims_verified_unchanged':len(before),'physics_signature_sha256':hashlib.sha256(json.dumps(before,sort_keys=True).encode()).hexdigest(),'human_robot_bottles_untouched':True,'lights_camera_unchanged':True,'photoreal_scan_claim':False,'asset_credit':'Powered by Poly Haven; wood PBR assets CC0, procedural microdetail and generic in-world decals authored locally'}
    return manifest


def self_test():
    from types import SimpleNamespace
    source=HERE.parent/'seated_delivery_v3_reactive/office_delivery_slip.usda';sourcehash=hashlib.sha256(source.read_bytes()).hexdigest();layer=Sdf.Layer.CreateAnonymous();base=Usd.Stage.Open(str(source));stage=Usd.Stage.Open(base.GetRootLayer(),layer);stage.SetEditTarget(layer)
    original={str(p.GetPath()):list(p.GetAppliedSchemas()) for p in stage.Traverse()};protected={str(p.GetPath()):{a.GetName():str(a.Get()) for a in p.GetAttributes()} for p in stage.Traverse() if '/ReactiveHuman/' in str(p.GetPath())}
    audit=install_visual_room(SimpleNamespace(scene=SimpleNamespace(stage=stage)))
    assert all(list(stage.GetPrimAtPath(p).GetAppliedSchemas())==v for p,v in original.items())
    assert all({a.GetName():str(a.Get()) for a in stage.GetPrimAtPath(p).GetAttributes()}==v for p,v in protected.items())
    missing=[]
    for p in stage.Traverse():
        for a in p.GetAttributes():
            if a.GetTypeName()==Sdf.ValueTypeNames.Asset:
                value=a.Get()
                if value and value.path and 'visual_room_assets' in value.path and not value.resolvedPath:missing.append(value.path)
    assert not missing and hashlib.sha256(source.read_bytes()).hexdigest()==sourcehash
    audit.update(CPU_only=True,source_file_unchanged=True,all_original_applied_schemas_unchanged=True,reactive_human_attributes_unchanged=True,missing_visual_assets=missing,Kit_started=False)
    (ASSETS/'validation.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps({'physical_prims_unchanged':audit['original_physical_prims_verified_unchanged'],'materials_refined':len(audit['modified_materials']),'noncollision_detail_meshes':len(audit['added_noncollision_meshes']),'missing_assets':missing,'CPU_only':True},indent=2))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--self-test',action='store_true');options=parser.parse_args()
    if options.self_test:self_test()
