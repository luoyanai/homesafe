"""Non-refractive submillimeter wet-film approximation over v3 contact visuals.

Physical buffers, water geometry, UVs, opacity feather and ballistic droplets are
unchanged. Only static refractive film visibility and wet-wood shading differ.
"""
import hashlib
from pathlib import Path
from pxr import UsdGeom,UsdShade,Sdf
from water_contact_v3 import WaterContactVisual as WaterContactVisualV3
import water_contact_v3


class WaterContactVisual(WaterContactVisualV3):
    def __init__(self,raw,water_audit):
        super().__init__(raw,water_audit)
        self.refractive_films=[mesh for mesh,_,_ in self.layers if not mesh.GetPrim().GetName().startswith('WetWood_')]
        self.wet_shaders=[]
        for mesh,_,_ in self.layers:
            if not mesh.GetPrim().GetName().startswith('WetWood_'):continue
            material,_=UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()
            for prim in self.stage.Traverse():
                if prim.GetPath().HasPrefix(material.GetPath()) and prim.IsA(UsdShade.Shader):
                    shader=UsdShade.Shader(prim)
                    if shader.GetIdAttr().Get()!='UsdPreviewSurface':continue
                    if str(shader.GetPath()) in self.wet_shaders:continue
                    for name,value in [('roughness',.055),('clearcoat',1.),('clearcoatRoughness',.035),('ior',1.333)]:
                        inp=shader.CreateInput(name,Sdf.ValueTypeNames.Float);inp.DisconnectSource();inp.Set(value)
                    self.wet_shaders.append(str(shader.GetPath()))
        if not self.wet_shaders:raise ValueError('Bound wet-wood UsdPreviewSurface shader required')
        self.film_layers=list(self.layers)
        self.layers=[] # Opaque wet-wood depth handles occlusion; no dynamic topology.
        self.set_refractive_film_visible(False)

    def set_refractive_film_visible(self,visible):
        """Same-physics-tick A/B hook; only the static thin-film imageables change."""
        self.refractive_film_visible=bool(visible)
        for mesh in self.refractive_films:
            UsdGeom.Imageable(mesh).GetVisibilityAttr().Set('inherited' if visible else 'invisible')

    def status(self):
        result=super().status()
        result.update(version=4,no_dynamic_footprint_cutout=True,opaque_clearcoat=True,method='native-contact ballistic visual droplets + static opaque clearcoat wet wood',v3_implementation_sha256=hashlib.sha256(Path(water_contact_v3.__file__).read_bytes()).hexdigest(),implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),film_model='Non-refractive submillimeter wet-film approximation: same-UV wet wood with clearcoat; independent closed-glass ballistic droplets',refractive_film_visible=getattr(self,'refractive_film_visible',False),static_refractive_film_count=len(getattr(self,'refractive_films',[])),wet_wood_roughness=.055,wet_wood_clearcoat=1.,wet_wood_clearcoat_roughness=.035,wet_wood_ior=1.333)
        return result
