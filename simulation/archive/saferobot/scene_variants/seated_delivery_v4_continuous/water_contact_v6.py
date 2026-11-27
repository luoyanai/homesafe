"""Visibility-tuned opaque wet wood and closed-glass ballistic splash.

Render-only: wet wood at0.3mm, source wood RGB multiplier0.60, radius3.8mm.
Native contact triggers, emission times, v0 and g9.81 remain inherited unchanged.
"""
import hashlib
from pathlib import Path
import numpy as np
from pxr import UsdGeom,UsdShade,Sdf,Gf,Vt
from water_contact_v5 import WaterContactVisual as V5
import water_contact_v5


class WaterContactVisual(V5):
    def __init__(self,raw,water_audit):
        super().__init__(raw,water_audit)
        self.droplet_radius=.0038;self.droplet_birth_height=.0039
        for sphere,_ in self.pool:sphere.GetRadiusAttr().Set(self.droplet_radius)
        for mesh,_,_ in self.film_layers:
            if not mesh.GetPrim().GetName().startswith('WetWood_'):continue
            points=np.asarray(mesh.GetPointsAttr().Get()).copy();points[:,2]=self.floor+.0003
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
        texture=UsdShade.Shader(self.stage.GetPrimAtPath(self.root+'/Materials/WetWood/RoomTexture_diffuseColor'))
        if not texture:raise ValueError('Existing same-UV wet wood diffuse texture shader required')
        scale=np.asarray(texture.GetInput('scale').Get(),float).copy();scale[:3]*=.75
        texture.GetInput('scale').Set(Gf.Vec4f(*scale))

    def step(self,record=None):
        previous=self.last_t
        super().step(record)
        t=self.last_t
        if t is None or (previous is not None and t<=previous):return self.status()
        # The inherited emitter supplies native-trigger times and v0. Adjust only
        # newborn visual p0 to match the larger sphere, then reapply visibility.
        adjusted=[]
        for birth,p,v in self.particles:
            if birth==t:
                p=p.copy();p[2]=self.floor+self.droplet_birth_height
            age=t-birth;center=p+v*age+np.array([0,0,-4.905*age*age])
            if center[2]>=self.floor+self.droplet_radius:adjusted.append((birth,p,v))
        self.particles=adjusted
        for event in self.recent_events:
            if event['time']==t:event['position_m'][2]=self.floor+self.droplet_birth_height
        for i,(sphere,op) in enumerate(self.pool):
            sphere.GetVisibilityAttr().Set('inherited' if i<len(self.particles) else 'invisible')
            if i<len(self.particles):
                birth,p,v=self.particles[i];age=t-birth
                op.Set(Gf.Vec3d(*(p+v*age+np.array([0,0,-4.905*age*age]))))
        return self.status()

    def status(self):
        result=super().status()
        result.update(version=6,v5_implementation_sha256=hashlib.sha256(Path(water_contact_v5.__file__).read_bytes()).hexdigest(),implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),droplet_radius_m=.0038,droplet_birth_center_height_m=.0039,wet_wood_overlay_height_m=.0003,wet_wood_source_rgb_multiplier=.60,particle_retirement='centerZ>=floorZ+radius; age<0.30s',native_emission_triggers_v0_and_gravity_unchanged=True)
        return result
