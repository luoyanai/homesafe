"""Derive a static training copy of the measured office; never alter its source."""
from pathlib import Path
import hashlib
import json
import math

ROOT=Path(__file__).resolve().parents[2]
DEST=Path(__file__).with_name('assets')/'office_training.usdc'


def prepare(source=None,destination=DEST,floor_collision='mesh',manifest=None):
    from pxr import Gf,Sdf,Usd,UsdGeom,UsdPhysics
    if floor_collision not in ('mesh','plane'):raise ValueError('floor_collision must be mesh or plane')
    destination=Path(destination)
    if floor_collision=='plane' and destination==DEST:destination=DEST.with_name('office_training_plane.usdc')
    source=Path(source or ROOT/'completed_scene/office_completed.usdc')
    original=Usd.Stage.Open(str(source))
    stage=Usd.Stage.Open(original.Flatten())
    for path in ['/World/UnitreeG1','/World/PhysicsScene','/World/Joints','/World/Lighting',
                 '/World/Cameras','/World/Backdrops','/World/Props/Bottle0','/World/Props/Bottle1']:
        stage.RemovePrim(path)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        if prim.HasAPI(UsdPhysics.MassAPI):prim.RemoveAPI(UsdPhysics.MassAPI)
        for attr in prim.GetAttributes():
            if attr.GetTypeName()==Sdf.ValueTypeNames.Asset:
                asset=attr.Get()
                if asset and asset.path:
                    # Resolve resources from their original stage anchoring.
                    old=original.GetAttributeAtPath(attr.GetPath())
                    value=old.Get() if old else asset
                    if value and value.resolvedPath:attr.Set(Sdf.AssetPath(value.resolvedPath))
    manifest=Path(manifest) if manifest is not None else source.parent/'scene_manifest.json'
    m=json.loads(manifest.read_text())['manipulation_setup']
    x,y,_=m['position_m'];a=math.radians(m['yaw_degrees']);c,s=math.cos(a),math.sin(a)
    transform=Gf.Matrix4d(c,-s,0,0,s,c,0,0,0,0,1,0,-c*x-s*y,s*x-c*y,0,1)
    root=stage.GetDefaultPrim();xf=UsdGeom.Xformable(root);xf.ClearXformOpOrder()
    if floor_collision=='plane':
        # Explicit training approximation: preserve the original visual
        # floor/walls/furniture and replace only its horizontal z=0 collider.
        # A Plane is the same representation as the matching WBC training
        # ground. It is not a raised floor or an allowed shin contact rule.
        floor=stage.GetPrimAtPath('/World/Architecture/Floor')
        if not floor.HasAPI(UsdPhysics.CollisionAPI):raise RuntimeError('Source floor collider missing')
        UsdPhysics.CollisionAPI(floor).GetCollisionEnabledAttr().Set(False)
        plane=UsdGeom.Plane.Define(stage,'/World/Architecture/Floor/PlaneCollider')
        plane.CreateAxisAttr('Z');plane.CreateWidthAttr(100.);plane.CreateLengthAttr(100.)
        UsdPhysics.CollisionAPI.Apply(plane.GetPrim()).CreateCollisionEnabledAttr(True)
        # Keep the source floor's rest/contact margins and inherited material.
        for name in ('contactOffset','restOffset'):
            attribute=floor.GetAttribute('physxCollision:'+name)
            if attribute and attribute.HasAuthoredValueOpinion():
                plane.GetPrim().CreateAttribute('physxCollision:'+name,attribute.GetTypeName()).Set(attribute.Get())
        UsdGeom.Imageable(plane).MakeInvisible()
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    # UsdFileCfg spawns with its own root translation/orientation, so put the
    # canonical transform on a child that spawner pose overrides cannot erase.
    # The reference also remaps internal material-binding paths correctly.
    content=destination.with_name('office_content_plane.usdc' if floor_collision=='plane' else 'office_content.usdc')
    stage.GetRootLayer().Export(str(content))
    if destination.exists():destination.unlink()
    wrapper=Usd.Stage.CreateNew(str(destination))
    outer=UsdGeom.Xform.Define(wrapper,'/Office');wrapper.SetDefaultPrim(outer.GetPrim())
    room=UsdGeom.Xform.Define(wrapper,'/Office/Room')
    room.GetPrim().GetReferences().AddReference(content.name)
    room.AddTransformOp().Set(transform)
    UsdGeom.SetStageUpAxis(wrapper,'Z');UsdGeom.SetStageMetersPerUnit(wrapper,1.)
    wrapper.GetRootLayer().Save()
    destination.with_suffix('.json').write_text(json.dumps({'source':str(source),
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'source_manifest':str(manifest.resolve()),
        'source_manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
        'operations':['removed legacy robot, old bottles, PhysicsScene and old joints',
                      'environment furniture frozen at original initial transforms',
                      'world rigid transform on child /Office/Room; identity spawn root prevents spawner override'],
        'referenced_content':content.name,
        'floor_collision_mode':floor_collision,
        'floor_collision_representation_modified':floor_collision=='plane',
        'floor_collision_override':{'original_visual_retained':True,
            'mesh_collision_enabled':floor_collision=='mesh','plane_collider_at_source_z_m':0. if floor_collision=='plane' else None,
            'other_furniture_and_walls_unchanged':True,'source_floor_material_inherited':True},
        'geometry_dimensions_modified':False},indent=2))
    return destination


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--floor-collision',choices=('mesh','plane'),default='plane')
    parser.add_argument('--source',type=Path)
    parser.add_argument('--destination',type=Path,default=DEST)
    parser.add_argument('--manifest',type=Path)
    args=parser.parse_args();print(prepare(source=args.source,destination=args.destination,
        floor_collision=args.floor_collision,manifest=args.manifest))
