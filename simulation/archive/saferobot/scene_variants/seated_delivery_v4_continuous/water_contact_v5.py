"""Reversible visual-only opaque wet-wood / diffuse rubber-foot diagnostics.

No geometry, collider, instanceability, state, force or particle logic changes.
"""
import hashlib
from pathlib import Path
from pxr import UsdGeom,UsdShade,Sdf,Gf
from water_contact_v4 import WaterContactVisual as V4
import water_contact_v4


class WaterContactVisual(V4):
    def __init__(self,raw,water_audit):
        super().__init__(raw,water_audit)
        self.opacity_original={}
        for path in self.wet_shaders:
            shader=UsdShade.Shader(self.stage.GetPrimAtPath(path));inp=shader.GetInput('opacity')
            self.opacity_original[path]={'exists':bool(inp),'value':inp.Get() if inp else None,'connections':list(inp.GetAttr().GetConnections()) if inp else []}
        self.rubber_material=UsdShade.Material.Define(self.stage,self.root+'/Materials/DiagnosticRubberFeet')
        shader=UsdShade.Shader.Define(self.stage,str(self.rubber_material.GetPath())+'/Surface');shader.CreateIdAttr('UsdPreviewSurface')
        for name,kind,value in [('diffuseColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(.25,.27,.28)),('roughness',Sdf.ValueTypeNames.Float,.65),('metallic',Sdf.ValueTypeNames.Float,0.),('opacity',Sdf.ValueTypeNames.Float,1.)]:shader.CreateInput(name,kind).Set(value)
        self.rubber_material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        self.foot_bindings=[]
        for side in ('left','right'):
            links=[p for p in self.stage.Traverse() if p.GetName()==side+'_ankle_roll_link' and p.GetChild('visuals')]
            if len(links)!=1:raise ValueError('Exactly one native foot visuals root required')
            prim=links[0].GetChild('visuals');rel=prim.GetRelationship('material:binding')
            self.foot_bindings.append((prim,bool(rel),list(rel.GetTargets()) if rel else [],rel.GetMetadata('bindMaterialAs') if rel else None))
        self.set_wetwood_opaque(True);self.set_rubber_feet(True)
        self.all_water_surfaces_visible=True

    def set_wetwood_opaque(self,enabled):
        self.wetwood_opaque=bool(enabled)
        for path,original in self.opacity_original.items():
            shader=UsdShade.Shader(self.stage.GetPrimAtPath(path))
            if enabled:
                inp=shader.CreateInput('opacity',Sdf.ValueTypeNames.Float);inp.DisconnectSource();inp.GetAttr().SetConnections([]);inp.Set(1.)
            elif original['exists']:
                inp=shader.CreateInput('opacity',Sdf.ValueTypeNames.Float);inp.GetAttr().SetConnections(original['connections'])
                if original['value'] is None:inp.GetAttr().Clear()
                else:inp.Set(original['value'])
            else:shader.GetPrim().RemoveProperty('inputs:opacity')

    def set_rubber_feet(self,enabled):
        self.rubber_feet=bool(enabled)
        for prim,existed,targets,strength in self.foot_bindings:
            if enabled:UsdShade.MaterialBindingAPI.Apply(prim).Bind(self.rubber_material,UsdShade.Tokens.strongerThanDescendants)
            elif existed:
                rel=prim.GetRelationship('material:binding');rel.SetTargets(targets)
                if strength is None:rel.ClearMetadata('bindMaterialAs')
                else:rel.SetMetadata('bindMaterialAs',strength)
            else:prim.RemoveProperty('material:binding')

    def set_all_water_surfaces_visible(self,visible):
        """Affects static film layers only, never independent splash particles."""
        self.all_water_surfaces_visible=bool(visible)
        for mesh,_,_ in self.film_layers:
            show=bool(visible) and (mesh.GetPrim().GetName().startswith('WetWood_') or self.refractive_film_visible)
            UsdGeom.Imageable(mesh).GetVisibilityAttr().Set('inherited' if show else 'invisible')

    def status(self):
        result=super().status()
        result.update(version=5,v4_implementation_sha256=hashlib.sha256(Path(water_contact_v4.__file__).read_bytes()).hexdigest(),implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),visual_material_diagnostics_only=True,geometry_or_instanceability_changes=False,wetwood_force_opaque=getattr(self,'wetwood_opaque',False),rubber_feet_enabled=getattr(self,'rubber_feet',False),all_water_surfaces_visible=getattr(self,'all_water_surfaces_visible',True),rubber_feet_material={'diffuseColor':[.25,.27,.28],'roughness':.65,'metallic':0.,'opacity':1.},diagnostic_scope='Reversible shading and static-water visibility only; does not repair or hide native geometry penetration')
        return result
