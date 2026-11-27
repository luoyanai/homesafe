"""Explicit contact-driven floor perturbation; never changes robot/object state."""
from pathlib import Path
import json
import math

TILE_BOUNDS = (1.48, 2.35, -.32, .68)
TILE_PATH = '/Office/SlipTestFloor/Surface'


def build_room(base_room, output, slippery=False):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Sdf, Gf
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    stage = Usd.Stage.CreateNew(str(output))
    stage.GetRootLayer().subLayerPaths = [str(Path(base_room).resolve())]
    stage.SetDefaultPrim(stage.GetPrimAtPath('/Office'))
    UsdGeom.SetStageUpAxis(stage, 'Z'); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    original = stage.GetPrimAtPath('/Office/Room/Architecture/Floor/PlaneCollider')
    if not original:
        raise RuntimeError('Missing original floor plane')
    material, _ = UsdShade.MaterialBindingAPI(original).ComputeBoundMaterial('physics')
    UsdPhysics.CollisionAPI(original).CreateCollisionEnabledAttr(False)
    # Nonoverlapping rectangular partition: same z=0 surface, no added step,
    # no infinite old plane underneath that could defeat the slip material.
    x0, x1, y0, y1 = TILE_BOUNDS
    rectangles = [('West', -50., x0, -50., 50.), ('East', x1, 50., -50., 50.),
                  ('South', x0, x1, -50., y0), ('North', x0, x1, y1, 50.),
                  ('Surface', x0, x1, y0, y1)]
    for name, a, b, c, d in rectangles:
        cube = UsdGeom.Cube.Define(stage, '/Office/SlipTestFloor/'+name)
        cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(Gf.Vec3d((a+b)/2., (c+d)/2., -.025))
        cube.AddScaleOp().Set(Gf.Vec3d(b-a, d-c, .05))
        prim = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        for attr_name in ('contactOffset', 'restOffset'):
            old = original.GetAttribute('physxCollision:'+attr_name)
            if old and old.HasAuthoredValueOpinion():
                prim.CreateAttribute('physxCollision:'+attr_name, old.GetTypeName()).Set(old.Get())
        if material:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose='physics')
        UsdGeom.Imageable(prim).MakeInvisible()
        if name == 'Surface':
            body = UsdPhysics.RigidBodyAPI.Apply(prim)
            body.CreateKinematicEnabledAttr(True)
            prim.AddAppliedSchema('PhysxSurfaceVelocityAPI')
            prim.CreateAttribute('physxSurfaceVelocity:surfaceVelocity', Sdf.ValueTypeNames.Vector3f).Set(Gf.Vec3f(0.))
            prim.CreateAttribute('physxSurfaceVelocity:surfaceVelocityEnabled', Sdf.ValueTypeNames.Bool).Set(True)
            prim.CreateAttribute('physxSurfaceVelocity:surfaceVelocityLocalSpace', Sdf.ValueTypeNames.Bool).Set(False)
            if slippery:
                mat = UsdShade.Material.Define(stage, '/Office/SlipTestFloor/LowFriction')
                physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
                physics.CreateStaticFrictionAttr(.18); physics.CreateDynamicFrictionAttr(.15)
                physics.CreateRestitutionAttr(0.)
                mat.GetPrim().AddAppliedSchema('PhysxMaterialAPI')
                mat.GetPrim().CreateAttribute('physxMaterial:frictionCombineMode', Sdf.ValueTypeNames.Token).Set('min')
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose='physics')
    # Visible boundary lies on the floor; these markers have no colliders.
    for i, (pos, size) in enumerate([
        (((x0+x1)/2, y0, .001), (x1-x0, .012, .002)),
        (((x0+x1)/2, y1, .001), (x1-x0, .012, .002)),
        ((x0, (y0+y1)/2, .001), (.012, y1-y0, .002)),
        ((x1, (y0+y1)/2, .001), (.012, y1-y0, .002))]):
        mark = UsdGeom.Cube.Define(stage, '/Office/SlipTestFloor/Boundary'+str(i))
        mark.CreateSizeAttr(1.); mark.AddTranslateOp().Set(Gf.Vec3d(*pos)); mark.AddScaleOp().Set(Gf.Vec3d(*size))
        mark.CreateDisplayColorAttr([Gf.Vec3f(.92, .55, .08)])
    stage.GetRootLayer().Save()
    audit = {'base_room': str(Path(base_room).resolve()), 'output': str(output),
        'old_plane_disabled': not UsdPhysics.CollisionAPI(original).GetCollisionEnabledAttr().Get(),
        'surface_z_m': 0., 'partition_no_area_overlap': True,
        'tile_bounds_xy_m': TILE_BOUNDS, 'low_friction': slippery,
        'surface_velocity_initial_m_s': [0., 0., 0.], 'no_robot_or_bottle_state_writes': True,
        'scope': 'Synthetic contact surface velocity, not natural wet-floor calibration; CPU PhysX test only',
        'api_reference': 'https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.0/dev_guide/rigid_bodies_articulations/rigid_bodies.html'}
    output.with_suffix('.json').write_text(json.dumps(audit, indent=2)+'\n')
    return output


class FloorPulse:
    def __init__(self, raw, enabled=False, speed=.30, duration=.80, yaw_trigger=2.80, direction_y=1., trigger_y_max=-.065):
        self.raw, self.enabled = raw, enabled
        self.speed, self.duration = float(speed), float(duration)
        self.yaw_trigger = float(yaw_trigger)
        self.direction_y = float(direction_y)
        self.trigger_y_max = float(trigger_y_max)
        if not -.20 <= self.trigger_y_max <= .02:
            raise ValueError("Trigger must remain within physical final approach")
        if self.direction_y not in (-1., 1.):
            raise ValueError('Explicit unit surface direction required')
        if not 1.5 <= self.yaw_trigger <= 3.1:
            raise ValueError('Floor trigger must be in measured final-turn orientation range')
        if not 0 <= self.speed <= 1. or not .1 <= self.duration <= 3.:
            raise ValueError('Explicit bounded stress pulse required')
        prim = raw.scene.stage.GetPrimAtPath('/World/envs/env_0'+TILE_PATH)
        if not prim:
            raise RuntimeError('Slip floor is not present in native scene')
        self.attr = prim.GetAttribute('physxSurfaceVelocity:surfaceVelocity')
        self.start = None
        self.direction_xy = [0., self.direction_y]
        self.applied = [0., 0., 0.]
        self.history = []
        self.support_armed = False
        self.support_trigger_readback = None
        self.contact_sensor = raw.scene['body_contacts']
        self.support_ids = [self.contact_sensor.body_names.index(n) for n in
                            ('left_ankle_roll_link', 'right_ankle_roll_link')]

    def step(self):
        from pxr import Gf
        from single_bottle import mdp
        data = self.raw.scene['robot'].data
        p = (data.root_pos_w[0]-self.raw.scene.env_origins[0]).detach().cpu().tolist()
        q = data.root_quat_w[0].detach().cpu().tolist()
        yaw = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))
        t = int(self.raw.common_step_counter)*self.raw.step_dt
        phase = int(mdp._state(self.raw)['phase'][0])
        # Arm inside the physical final-turn area, then trigger on a native
        # double-support -> right-support transition. No timed replay/state write.
        fz = self.contact_sensor.data.net_forces_w[0, self.support_ids, 2].detach().cpu().tolist()
        in_area = (phase >= 4 and 1.60 < p[0] < 2.15 and
                   -.25 < p[1] < self.trigger_y_max and abs(yaw) > self.yaw_trigger)
        if self.enabled and self.start is None and in_area:
            if fz[0] > 50. and fz[1] > 50.:
                self.support_armed = True
        support_transition = self.support_armed and 5. < fz[0] <= 50. and fz[1] > 50.
        if self.enabled and self.start is None and in_area and support_transition:
            self.start = t
            self.support_trigger_readback = {'left_Fz_N': fz[0], 'right_Fz_N': fz[1],
                                            'root_xy_m': p[:2], 'yaw_rad': yaw}
            # Latch the actual geometric direction away from the seated person.
            # Only contact surface velocity changes; no root/body force or state write.
            hp = self.raw.scene["human_contact_pelvis"].data.pos_w[0, 0].detach().cpu().tolist()
            dx, dy = p[0]-hp[0], p[1]-hp[1]
            length = max(1.e-6, math.hypot(dx, dy))
            self.direction_xy = [dx/length, dy/length]
        u = (t-self.start)/self.duration if self.start is not None else -1.
        v = self.speed*math.sin(math.pi*u)**2 if 0. <= u <= 1. else 0.
        # Seated person is at negative Y. Feet pushed +Y can produce a -Y
        # lean through real contact; outcome must be measured, not guaranteed.
        self.applied = [v*self.direction_xy[0], v*self.direction_xy[1], 0.]
        self.attr.Set(Gf.Vec3f(*self.applied))
        return {'enabled': self.enabled, 'trigger_time_s': self.start,
                'trigger_method': 'measured_double_support_to_right_support',
                'support_armed': self.support_armed, 'support_trigger_readback': self.support_trigger_readback,
                'yaw_trigger_rad': self.yaw_trigger, 'trigger_region_xy_m': [1.60,2.15,-.25,self.trigger_y_max],
                'world_y_direction': self.direction_y, 'latched_surface_direction_xy': self.direction_xy, 'direction_mode': 'actual_robot_minus_person_at_trigger',
                'surface_velocity_m_s': self.applied, 'root_xy_m': p[:2],
                'direction_toward_person_expected_not_guaranteed': True}
