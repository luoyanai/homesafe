"""Reset-only adapter for the unchanged native11-link passive chair articulation.

Pure USD/NumPy derivation is Kit-free. Runtime reset uses only articulation root
and10DOF q/qd setters, never independent link setters or drive/geometry edits.
"""
from pathlib import Path
import json,math
import numpy as np
from pxr import Usd,UsdPhysics


def multiply(a,b):
    w,x,y,z=a;v,i,j,k=b
    return np.array([w*v-x*i-y*j-z*k,w*i+x*v+y*k-z*j,w*j-x*k+y*v+z*i,w*k+x*j-y*i+z*v])


def conjugate(q):return np.asarray(q)*[1,-1,-1,-1]

def normalized(q):
    q=np.asarray(q,dtype=float);return q/np.linalg.norm(q)


def rotate(q,v):return multiply(multiply(normalized(q),np.r_[0.,v]),conjugate(normalized(q)))[1:]

def usd_quaternion(q):return np.r_[float(q.GetReal()),np.asarray(q.GetImaginary(),float)]


def derive_chair_joint_state(package,room_asset):
    stage=Usd.Stage.Open(str(room_asset)) if not isinstance(room_asset,Usd.Stage) else room_asset
    chair='/Office/Room/Furniture/Chair1';links={chair:'chair/main'}
    for i in range(5):
        links[f'/Office/PassiveChairCasters/Fork{i}']=f'chair/fork{i}';links[f'/Office/PassiveChairCasters/Wheel{i}']=f'chair/wheel{i}'
    root=stage.GetPrimAtPath(chair)
    if not root.HasAPI(UsdPhysics.ArticulationRootAPI):raise ValueError('Native reduced-coordinate chair articulation required')
    bodies=package['rigid_bodies'];rows=[]
    for p in stage.Traverse():
        if not p.IsA(UsdPhysics.RevoluteJoint):continue
        joint=UsdPhysics.RevoluteJoint(p);parents=joint.GetBody0Rel().GetTargets();children=joint.GetBody1Rel().GetTargets()
        if len(parents)!=1 or len(children)!=1 or str(parents[0]) not in links or str(children[0]) not in links:continue
        if joint.GetExcludeFromArticulationAttr().Get():raise ValueError('Caster joint unexpectedly outside native articulation')
        name0,name1=links[str(parents[0])],links[str(children[0])];s0=np.asarray(bodies[name0]);s1=np.asarray(bodies[name1]);r0=usd_quaternion(joint.GetLocalRot0Attr().Get());r1=usd_quaternion(joint.GetLocalRot1Attr().Get());q0=multiply(normalized(s0[3:7]),r0);q1=multiply(normalized(s1[3:7]),r1)
        relative=normalized(multiply(conjugate(q0),q1));axis=np.eye(3)[('X','Y','Z').index(joint.GetAxisAttr().Get())];along=float(relative[1:]@axis);angle=2*math.atan2(along,float(relative[0]));angle=(angle+math.pi)%(2*math.pi)-math.pi
        axis_world=rotate(q0,axis);velocity=float((s1[10:13]-s0[10:13])@axis_world)
        anchor0=s0[:3]+rotate(s0[3:7],np.asarray(joint.GetLocalPos0Attr().Get()));anchor1=s1[:3]+rotate(s1[3:7],np.asarray(joint.GetLocalPos1Attr().Get()))
        off_axis=float(np.linalg.norm(relative[1:]-along*axis));omega_residual=s1[10:13]-s0[10:13]-velocity*axis_world
        rows.append({'name':p.GetName(),'path':str(p.GetPath()),'parent':name0,'child':name1,'axis':joint.GetAxisAttr().Get(),'q_rad':angle,'qd_rad_s':velocity,'anchor_error_m':float(np.linalg.norm(anchor0-anchor1)),'off_axis_quaternion_vector_norm':off_axis,'relative_angular_velocity_off_axis_rad_s':float(np.linalg.norm(omega_residual))})
    if len(rows)!=10:raise ValueError(f'Expected original10passive chair hinges, got{len(rows)}')
    rows.sort(key=lambda x:x['name'])
    return {'joint_names':[x['name'] for x in rows],'q':[x['q_rad'] for x in rows],'qd':[x['qd_rad_s'] for x in rows],'root13':bodies['chair/main'],'joint_diagnostics':rows,'max_anchor_error_m':max(x['anchor_error_m'] for x in rows),'max_off_axis_quaternion_vector_norm':max(x['off_axis_quaternion_vector_norm'] for x in rows),'source_time_s':package['time_s'],'principal_angle_only':True,'unobserved_wheel_full_revolutions_not_recoverable':True,'native_drive_gains_caps_limits_unchanged':True,'native_warmstart_restored':False,'is_full_physx_checkpoint':False}


class NativeChairResetAdapter:
    """Create after native chair Articulation initialization; no physics creation.

    root integration: chair=Articulation(ArticulationCfg(prim_path=
    '/World/envs/env_.*/Office/Room/Furniture/Chair1',spawn=None,actuators={})).
    Register scene.articulations['chair']; RigidObjectCollection holds human16
    only. Empty actuators preserve original passive USD drives; do not supply
    zero-gain ImplicitActuatorCfg which would overwrite the original damping.
    """
    def __init__(self,chair,package,room_asset):
        self.chair=chair;self.package=package;self.derived=derive_chair_joint_state(package,room_asset)
        actual=list(chair.joint_names)
        if len(actual)!=10 or set(actual)!=set(self.derived['joint_names']):raise ValueError('Native chair DOF names mismatch')
        self.order=[self.derived['joint_names'].index(n) for n in actual]

    def plan(self,env_origins,env_ids):
        import torch
        ids=torch.as_tensor(env_ids,device=env_origins.device,dtype=torch.long)
        root=torch.tensor(self.derived['root13'],device=env_origins.device,dtype=env_origins.dtype).expand(len(ids),13).clone();origin=torch.tensor(self.package['source_origin_world_m'],device=env_origins.device,dtype=env_origins.dtype);root[:,:3]+=env_origins[ids]-origin
        q=torch.tensor(self.derived['q'],device=env_origins.device,dtype=env_origins.dtype)[self.order].expand(len(ids),10).clone();qd=torch.tensor(self.derived['qd'],device=env_origins.device,dtype=env_origins.dtype)[self.order].expand(len(ids),10).clone()
        return {'env_ids':ids,'root13':root,'q':q,'qd':qd,'joint_names':list(self.chair.joint_names)}

    def reset(self,env_origins,env_ids):
        plan=self.plan(env_origins,env_ids)
        self.chair.write_root_state_to_sim(plan['root13'],plan['env_ids'])
        self.chair.write_joint_state_to_sim(plan['q'],plan['qd'],env_ids=plan['env_ids'])
        return {'kind':'cold_observable_chair_articulation_reset','env_ids':plan['env_ids'],'native_gains_caps_limits_modified':False,'independent_link_state_writes':False,'principal_angle_only':True}
