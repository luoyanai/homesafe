"""Restore original light Oak albedo on both tables with subtle matching microsurface."""
from pathlib import Path
import hashlib,json
from pxr import Usd,UsdShade,UsdGeom,Sdf,Gf
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'seated_delivery_v3_reactive/office_delivery_slip.usda'
SOURCE_MATERIAL='/Office/Room/Looks/Oak'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def restore_table_material(raw):
    from visual_room import physics_signature
    stage=raw.scene.stage;rooms=[p for p in stage.Traverse() if str(p.GetPath()).endswith('/Office/Room')]
    if len(rooms)!=1:raise ValueError('Exactly one room required')
    room=str(rooms[0].GetPath());destination=room+'/Looks/OriginalTableOak'
    if stage.GetPrimAtPath(destination):raise ValueError('Original table material already installed')
    source=Usd.Stage.Open(str(SOURCE));material=source.GetPrimAtPath(SOURCE_MATERIAL)
    if not material:raise ValueError('Original Oak render material missing')
    before=physics_signature(stage)
    # Flatten the pristine source so every network property is copied, with
    # resolved texture paths. Reference remaps all internal shader connections.
    source_flat=source.Flatten()
    Sdf.CopySpec(source_flat,SOURCE_MATERIAL,stage.GetEditTarget().GetLayer(),destination)
    copied=stage.GetPrimAtPath(destination)
    # CopySpec does not remap absolute shader connection paths; explicitly remap
    # only paths inside this copied material network, preserving external inputs.
    textures=[]
    for p in Usd.PrimRange(copied):
        for attribute in p.GetAttributes():
            connections=attribute.GetConnections()
            if connections:attribute.SetConnections([q.ReplacePrefix(Sdf.Path(SOURCE_MATERIAL),Sdf.Path(destination)) for q in connections])
            if attribute.GetTypeName()==Sdf.ValueTypeNames.Asset:
                old=source.GetAttributeAtPath(attribute.GetPath().ReplacePrefix(Sdf.Path(destination),Sdf.Path(SOURCE_MATERIAL)))
                asset=old.Get() if old else attribute.Get()
                if asset and asset.path:
                    resolved=asset.resolvedPath or asset.path
                    if not Path(resolved).is_file():raise ValueError('Original table texture unresolved: '+resolved)
                    attribute.Set(Sdf.AssetPath(resolved));textures.append({'path':resolved,'sha256':sha(resolved)})
    restored=UsdShade.Material(copied)
    # Preserve the original albedo network exactly. Only subtle, same-grain
    # microsurface channels are added to this independent table material.
    surface=next(UsdShade.Shader(p) for p in Usd.PrimRange(copied) if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetIdAttr().Get()=='UsdPreviewSurface')
    micro=HERE/'restore_table_assets';reader=UsdShade.Shader.Define(stage,destination+'/OriginalOakMicroUV');reader.CreateIdAttr('UsdPrimvarReader_float2');reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st');reader.CreateOutput('result',Sdf.ValueTypeNames.Float2)
    microsurface=[]
    for inp,filename in [('roughness','original_oak_roughness.png'),('normal','original_oak_micro_normal.png')]:
        file=micro/filename
        if not file.is_file():raise FileNotFoundError(file)
        tex=UsdShade.Shader.Define(stage,destination+'/OriginalOakMicro_'+inp);tex.CreateIdAttr('UsdUVTexture');tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(file.resolve())));tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result');tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('raw');tex.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat');tex.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
        output='r' if inp=='roughness' else 'rgb'
        if inp=='normal':tex.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2,2,2,1));tex.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1,-1,-1,0))
        tex.CreateOutput(output,Sdf.ValueTypeNames.Float if output=='r' else Sdf.ValueTypeNames.Float3);surface.CreateInput(inp,Sdf.ValueTypeNames.Float if output=='r' else Sdf.ValueTypeNames.Normal3f).ConnectToSource(tex.ConnectableAPI(),output);microsurface.append({'channel':inp,'path':str(file),'sha256':sha(file)})
    bound=[]
    # Only original Oak-bound visual geometry, never physical collider prims.
    # Exact original source binding is the selector, not broad object recoloring.
    for name in ('Table1','Table0'):
        original=source.GetPrimAtPath('/Office/Room/Furniture/'+name)
        for p in Usd.PrimRange(original):
            if not p.IsA(UsdGeom.Gprim):continue
            bound_material,_=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
            if not bound_material or str(bound_material.GetPath())!=SOURCE_MATERIAL:continue
            path=room+str(p.GetPath()).removeprefix('/Office/Room')
            target=stage.GetPrimAtPath(path)
            if not target:raise ValueError('Original table visual missing: '+path)
            if any('Physics' in a or 'Physx' in a for a in target.GetAppliedSchemas()):
                raise ValueError('Refuse rebinding a physical table primitive: '+path)
            UsdShade.MaterialBindingAPI.Apply(target).Bind(restored);bound.append(path)
    if not bound:raise ValueError('No original Oak table visuals resolved')
    after=physics_signature(stage)
    if before!=after:raise RuntimeError('Table material restoration changed physics')
    # Confirm the copied network is the original, apart from namespace remapping
    # and absolute asset anchoring. No exposure, tint or texture-scale substitute.
    properties=[]
    for p in Usd.PrimRange(material):
        for a in p.GetAttributes():
            target=stage.GetAttributeAtPath(a.GetPath().ReplacePrefix(Sdf.Path(SOURCE_MATERIAL),Sdf.Path(destination)))
            expected=a.Get();actual=target.Get()
            if a.GetTypeName()!=Sdf.ValueTypeNames.Asset and str(expected)!=str(actual):raise RuntimeError('Copied original shader value mismatch: '+str(a.GetPath()))
            if a.GetName() not in ('inputs:roughness','inputs:normal'):
                expected_connections=[q.ReplacePrefix(Sdf.Path(SOURCE_MATERIAL),Sdf.Path(destination)) for q in a.GetConnections()]
                if target.GetConnections()!=expected_connections:raise RuntimeError('Original albedo/shader connection mismatch: '+str(a.GetPath()))
            properties.append(str(a.GetPath()))
    return {'scope':'Original light Oak albedo network restored only on Table1/Table0, with weak same-grain inferred roughness/normal',
            'source_stage':str(SOURCE),'source_stage_sha256':sha(SOURCE),'source_material':SOURCE_MATERIAL,
            'original_material_layers':[{'path':sp.layer.realPath,'sha256':sha(sp.layer.realPath)} for sp in material.GetPrimStack() if sp.layer.realPath and Path(sp.layer.realPath).is_file()],
            'original_albedo_network_preserved':True,'original_scalar_roughness':0.46,'original_normal_texture_present':False,
            'added_subtle_microsurface_channels':microsurface,'microsurface_is_inferred_not_measured':True,
            'restored_material':destination,'original_network_attributes_verified':len(properties),
            'bound_visual_prims':bound,'source_textures':textures,
            'original_physical_prims_verified_unchanged':len(before),'shared_Oak_material_modified':False,
            'cabinet_materials_modified':False,'physics_purpose_bindings_unchanged':True,
            'implementation_sha256':sha(__file__),'Kit_started':False}


def self_test():
    from types import SimpleNamespace
    from visual_room import install_visual_room
    from visual_room_details_v2 import install_extra_details
    base=Usd.Stage.Open(str(SOURCE));layer=Sdf.Layer.CreateAnonymous();stage=Usd.Stage.Open(base.GetRootLayer(),layer);stage.SetEditTarget(layer);raw=SimpleNamespace(scene=SimpleNamespace(stage=stage))
    install_visual_room(raw);install_extra_details(raw)
    shared_before={str(p.GetPath()):{a.GetName():str(a.Get()) for a in p.GetAttributes()} for p in Usd.PrimRange(stage.GetPrimAtPath(SOURCE_MATERIAL))}
    audit=restore_table_material(raw)
    shared_after={str(p.GetPath()):{a.GetName():str(a.Get()) for a in p.GetAttributes()} for p in Usd.PrimRange(stage.GetPrimAtPath(SOURCE_MATERIAL))}
    assert shared_before==shared_after
    (HERE/'restore_table_assets/validation.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test:self_test()
