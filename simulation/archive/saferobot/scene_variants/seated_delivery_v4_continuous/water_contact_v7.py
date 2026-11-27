"""Slightly enlarged visual wet area; native slip tile and all physics unchanged."""
import hashlib
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,Vt,Gf
from visual_cabinet_water_v2 import _floor_uv_transform
from water_contact_v6 import WaterContactVisual as V6
import water_contact_v6


class WaterContactVisual(V6):
    def __init__(self,raw,water_audit):
        stage=raw.scene.stage;root=water_audit['material'].split('/Room/Looks/')[0]+'/VisualWaterStain'
        center=np.asarray(water_audit['water_stain_center_local_xy'],float)
        # Audit coordinates are world vertices; recover the native environment offset.
        origin=np.zeros(3)
        if getattr(raw.scene,'env_origins',None) is not None:
            value=raw.scene.env_origins[0];origin=np.asarray(value.detach().cpu() if hasattr(value,'detach') else value,float)
        center_world=center+origin[:2];tile=np.array([[1.48,-.32],[2.35,.68]])+origin[:2]
        meshes=[UsdGeom.Mesh(p) for p in stage.GetPrimAtPath(root).GetChildren() if p.IsA(UsdGeom.Mesh)]
        if not meshes:raise ValueError('Existing v2 water meshes required')
        for mesh in meshes:
            if mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI):raise ValueError('Visual wet-area resize must not edit collision geometry')
        source=[np.asarray(m.GetPointsAttr().Get(),float) for m in meshes];xy=np.concatenate(source)[:,:2];delta=xy-center_world;scale=1.20
        # Prefer full requested enlargement, then minimally translate the whole
        # footprint into the unchanged tile inset. Only infeasible spans limit scale.
        span=delta.max(0)-delta.min(0);available=tile[1]-tile[0]-.010
        for axis in (0,1):
            if span[axis]>1e-12:scale=min(scale,float(available[axis]/span[axis]))
        if not 1.<=scale<=1.20:raise ValueError('Original water cannot fit requested5mm physical-tile margin')
        scaled_lo=center_world+delta.min(0)*scale;scaled_hi=center_world+delta.max(0)*scale
        translation_lo=tile[0]+.005-scaled_lo;translation_hi=tile[1]-.005-scaled_hi
        translation=np.maximum(translation_lo,np.minimum(np.zeros(2),translation_hi))
        self.visual_water_translation=translation.tolist()
        floor_path=water_audit['material'].split('/Looks/')[0]+'/Architecture/Floor'
        uv,_,_= _floor_uv_transform(stage,stage.GetPrimAtPath(floor_path))
        for mesh,points in zip(meshes,source):
            points[:,:2]=center_world+(points[:,:2]-center_world)*scale+translation
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
            st=UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st')
            if st:st.Set(Vt.Vec2fArray.FromNumpy((np.c_[points[:,:2],np.ones(len(points))]@uv).astype(np.float32)))
        self.visual_water_scale=float(scale)
        updated=dict(water_audit)
        updated['water_stain_center_local_xy']=(center+translation).tolist()
        super().__init__(raw,updated)
        all_points=np.concatenate([np.asarray(m.GetPointsAttr().Get()) for m,_,_ in self.film_layers])
        self.enlarged_water_bounds=[all_points.min(0).tolist(),all_points.max(0).tolist()]
        updated.update(water_visual_bounds_world_m=self.enlarged_water_bounds,visual_water_xy_scale=self.visual_water_scale,visual_water_area_multiplier=self.visual_water_scale**2,physical_tile_margin_m=.005,visual_water_xy_translation_m=self.visual_water_translation)
        self.audit=updated
        water_audit.update(updated)

    def status(self):
        result=super().status()
        result.update(version=7,v6_implementation_sha256=hashlib.sha256(Path(water_contact_v6.__file__).read_bytes()).hexdigest(),implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),visual_water_xy_scale=getattr(self,'visual_water_scale',1.),visual_water_area_multiplier=getattr(self,'visual_water_scale',1.)**2,water_visual_bounds_world_m=getattr(self,'enlarged_water_bounds',None),physical_tile_margin_m=.005,visual_water_xy_translation_m=getattr(self,'visual_water_translation',[0.,0.]),world_floor_uv_preserved=True,physical_slip_tile_unchanged=True)
        return result
