"""Pre-simulation authoring of five passive swivel/rolling chair casters.

The original 12 kg chair mass is redistributed, not reduced. Wheel surfaces and
friction are unchanged. No drives propel the chair and no body has a world joint.
Parameters are explicit engineering approximations, not measured caster data.
The zero-velocity bounded axle resistance is dissipative (never propulsive),
max .18 Nm/wheel: 25.7N total rolling drag for 35mm wheels. It is not a brake
that locks chair position. The finite swivels use .15Nm bearing torque caps.
"""
from pathlib import Path
import hashlib,json,math
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Sdf, Gf

CHAIR='/Office/Room/Furniture/Chair1'
ROOT='/Office/PassiveChairCasters'


def matrix(a):return Gf.Matrix4d(np.asarray(a).T.tolist())
def vec(a):return Gf.Vec3f(*map(float,a))
def quat(r):
    a=np.eye(4);a[:3,:3]=r;q=matrix(a).ExtractRotationQuat()
    return Gf.Quatf(float(q.GetReal()),vec(q.GetImaginary()))


def body(stage,path,world,mass,inertia):
    x=UsdGeom.Xform.Define(stage,path);x.MakeMatrixXform().Set(matrix(world));p=x.GetPrim()
    b=UsdPhysics.RigidBodyAPI.Apply(p);b.CreateKinematicEnabledAttr(False);b.CreateStartsAsleepAttr(False)
    m=UsdPhysics.MassAPI.Apply(p);m.CreateMassAttr(mass);m.CreateCenterOfMassAttr(Gf.Vec3f(0.));m.CreateDiagonalInertiaAttr(vec(inertia));m.CreatePrincipalAxesAttr(Gf.Quatf(1.))
    p.AddAppliedSchema('PhysxRigidBodyAPI');p.CreateAttribute('physxRigidBody:disableGravity',Sdf.ValueTypeNames.Bool).Set(False)
    for name,value in [('solverPositionIterationCount',32),('solverVelocityIterationCount',4)]:p.CreateAttribute('physxRigidBody:'+name,Sdf.ValueTypeNames.Int).Set(value)
    p.CreateAttribute('physxRigidBody:linearDamping',Sdf.ValueTypeNames.Float).Set(0.)
    p.CreateAttribute('physxRigidBody:angularDamping',Sdf.ValueTypeNames.Float).Set(0.)
    p.AddAppliedSchema('PhysxContactReportAPI');p.CreateAttribute('physxContactReport:threshold',Sdf.ValueTypeNames.Float).Set(0.)
    return p


def joint(stage,path,b0,b1,w0,w1,anchor,axis,damping_SI,cap):
    j=UsdPhysics.RevoluteJoint.Define(stage,path);j.CreateBody0Rel().SetTargets([b0]);j.CreateBody1Rel().SetTargets([b1]);j.CreateAxisAttr(axis)
    # All bodies use the original chair orientation. Joint axes are local.
    for idx,w in [(0,w0),(1,w1)]:
        getattr(j,'CreateLocalPos'+str(idx)+'Attr')().Set(vec((np.linalg.inv(w)@np.r_[anchor,1.])[:3]))
        getattr(j,'CreateLocalRot'+str(idx)+'Attr')().Set(Gf.Quatf(1.))
    j.CreateCollisionEnabledAttr(False);j.CreateExcludeFromArticulationAttr(False)
    d=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'angular');d.CreateTypeAttr('force');d.CreateStiffnessAttr(0.);d.CreateTargetVelocityAttr(0.);d.CreateTargetPositionAttr(0.)
    d.CreateDampingAttr(damping_SI*math.pi/180.);d.CreateMaxForceAttr(cap)
    for a,b in [(b0,b1),(b1,b0)]:UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(a)).CreateFilteredPairsRel().AddTarget(b)
    return {'path':path,'axis':axis,'body0':b0,'body1':b1,'anchor_w_m':anchor.tolist(),'damping_Nms_per_rad':damping_SI,'torque_cap_Nm':cap,'stiffness':0.,'target_velocity':0.,'world_joint':False}


def install(stage):
    if stage.GetPrimAtPath(ROOT):raise ValueError('Caster assembly already authored')
    chair=stage.GetPrimAtPath(CHAIR)
    if not chair or not chair.HasAPI(UsdPhysics.RigidBodyAPI):raise ValueError('Original dynamic chair required')
    # Same passive joint tree represented in reduced coordinates: no iterative
    # translation drift in the tiny caster forks under the seated person's load.
    UsdPhysics.ArticulationRootAPI.Apply(chair)
    chair.AddAppliedSchema('PhysxArticulationAPI')
    chair.CreateAttribute('physxArticulation:solverPositionIterationCount', Sdf.ValueTypeNames.Int).Set(32)
    chair.CreateAttribute('physxArticulation:solverVelocityIterationCount', Sdf.ValueTypeNames.Int).Set(4)
    chair.CreateAttribute('physxArticulation:enabledSelfCollisions', Sdf.ValueTypeNames.Bool).Set(False)
    original_mass=UsdPhysics.MassAPI(chair).GetMassAttr().Get()
    if abs(original_mass-12.)>1.e-5:raise ValueError('Expected 12kg original chair')
    cache=UsdGeom.XformCache();cw=np.array(cache.GetLocalToWorldTransform(chair)).T
    flat=stage.Flatten();items=[]
    wheel_mass=.27;fork_mass=.08
    for i in range(5):
        old=stage.GetPrimAtPath(CHAIR+'/Caster'+str(i));shape=UsdGeom.Cylinder(old)
        if not shape or shape.GetAxisAttr().Get()!='X':raise ValueError('Original X-axis cylindrical caster required')
        ww=np.array(cache.GetLocalToWorldTransform(old)).T
        radius=float(shape.GetRadiusAttr().Get());width=float(shape.GetHeightAttr().Get())
        # 18mm caster trail supplies a passive steering moment under side load.
        # Initially wheel/contact geometry stays at precisely the original pose.
        fw=ww.copy();fw[:3,3]+=ww[:3,:3]@np.array([0.,.018,.035])
        fork=ROOT+'/Fork'+str(i);wheel=ROOT+'/Wheel'+str(i)
        body(stage,fork,fw,fork_mass,[.00003,.00003,.00002])
        axial=.5*wheel_mass*radius**2;radial=wheel_mass*(3*radius**2+width**2)/12.
        body(stage,wheel,ww,wheel_mass,[axial,radial,radial])
        target=wheel+'/Geometry';Sdf.CopySpec(flat,str(old.GetPath()),stage.GetEditTarget().GetLayer(),target)
        new=stage.GetPrimAtPath(target);UsdGeom.Xformable(new).ClearXformOpOrder()
        # Small round tread shoulder; a sharp analytic cylinder edge is a poor
        # approximation of a rubber office caster under changing normal load.
        new.CreateAttribute('physxConvexGeometry:margin',Sdf.ValueTypeNames.Float).Set(.0015)
        UsdGeom.Imageable(new).MakeVisible()
        # Collision is owned by the new freely rotating wheel, never duplicated.
        UsdPhysics.CollisionAPI(old).CreateCollisionEnabledAttr(False);UsdGeom.Imageable(old).MakeInvisible()
        # Forks have no collision shapes; wheel material is exactly the original.
        j0=joint(stage,ROOT+'/Swivel'+str(i),CHAIR,fork,cw,fw,fw[:3,3],'Z',.04,.15)
        j1=joint(stage,ROOT+'/Axle'+str(i),fork,wheel,fw,ww,ww[:3,3],'X',.06,.18)
        # The wheel may not collide with its own parent chair/spoke.
        for a,b in [(wheel,CHAIR),(CHAIR,wheel)]:UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(a)).CreateFilteredPairsRel().AddTarget(b)
        items.append({'original':str(old.GetPath()),'wheel_body':wheel,'fork_body':fork,'wheel_mass_kg':wheel_mass,'fork_mass_kg':fork_mass,'radius_m':radius,'width_m':width,'wheel_initial_world':ww.tolist(),'swivel_joint':j0,'axle_joint':j1})
    UsdPhysics.MassAPI(chair).CreateMassAttr(12.-5*(wheel_mass+fork_mass))
    # Explicit readback checks; no runtime code can alter this scene.
    cache=UsdGeom.XformCache();max_error=0.
    for item in items:
        actual=np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(item['wheel_body']+'/Geometry'))).T
        max_error=max(max_error,float(np.abs(actual-np.asarray(item['wheel_initial_world'])).max()))
        if max_error>1.e-8:raise RuntimeError('New wheel did not preserve original contact geometry')
        for key in ('swivel_joint','axle_joint'):
            data=item[key];j=UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(data['path']))
            a=np.asarray(data['anchor_w_m'])
            for n in (0,1):
                w=np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(data['body'+str(n)]))).T
                local=getattr(j,'GetLocalPos'+str(n)+'Attr')().Get()
                if np.linalg.norm((w@np.r_[local,1.])[:3]-a)>1.e-6:raise RuntimeError('Joint anchors mismatch')
    return {'scope':'Passive five-caster reduced-coordinate free articulation; 5 free swivel + 5 rolling joints, engineering approximation','chair_mass_kg_before':original_mass,'main_chair_mass_kg_after':UsdPhysics.MassAPI(chair).GetMassAttr().Get(),'total_assembly_mass_kg':12.,'human_mass_and_drives_unchanged':True,'friction_unchanged':True,'original_wheel_size_pose_unchanged':True,'rounded_tread_shoulder_margin_m':.0015,'max_initial_geometry_matrix_error':max_error,'casters':items,'runtime_state_writes':False,'motor_driven_casters':False,'no_world_joints':True,'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'reference':'https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/rigid_bodies_articulations/joints.html'}

if __name__=='__main__':
    from visual_room import physics_signature
    here=Path(__file__).resolve().parent;s=Usd.Stage.Open(str(here/'office_delivery_slip.usda'));s=Usd.Stage.Open(s.Flatten());before=physics_signature(s)
    report=install(s);after=physics_signature(s)
    unchanged=[k for k in before if not k.startswith(CHAIR)]
    assert all(before[k]==after[k] for k in unchanged)
    report['original_nonchair_physical_prims_unchanged']=len(unchanged)
    (here/'chair_casters_v7_cpu_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='casters'},indent=2))
