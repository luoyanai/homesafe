"""Default-off native substep evidence capture; no state/force/cache writes.

Native link transforms retain PhysX xyzw; Isaac root/body states retain wxyz.
Reads may synchronize physics; use only for a bounded diagnostic run.
"""
from __future__ import annotations
import json
from pathlib import Path
import torch


class CPUSubstepRing:
    def __init__(self,num_envs,width,capacity=32):
        self.capacity=capacity
        self.values=torch.empty(capacity,2,num_envs,width,dtype=torch.float32,device='cpu')
        self.tags=torch.full((capacity,2),-1,dtype=torch.long)
    def put(self,step,phase,value):
        self.values[step%self.capacity,phase].copy_(value.detach().cpu())
        self.tags[step%self.capacity,phase]=step
    def extract(self,env_id):
        records=[]
        for slot in range(self.capacity):
            for phase in range(2):
                tag=int(self.tags[slot,phase])
                if tag>=0:records.append((tag,phase,self.values[slot,phase,env_id].clone()))
        records.sort(key=lambda x:(x[0],x[1]))
        return dict(substeps=torch.tensor([r[0] for r in records]),
            phases=torch.tensor([r[1] for r in records]),
            states=torch.stack([r[2] for r in records]))


def chair_fk_anchor_audit(env):
    """Read native getters only; no update_articulations_kinematic/forward call.

    This intentionally reveals stale native FK instead of repairing it first.
    """
    import numpy as np
    from pxr import UsdPhysics
    chair=env.chair;view=chair.root_physx_view
    transforms=view.get_link_transforms().detach().cpu().numpy().copy()
    velocities=view.get_link_velocities().detach().cpu().numpy().copy()
    q=view.get_dof_positions().detach().cpu().numpy().copy()
    qd=view.get_dof_velocities().detach().cpu().numpy().copy()
    names=list(chair.body_names)
    def rotate(xyzw,v):
        x,y,z,w=xyzw;u=np.array([x,y,z]);v=np.asarray(v)
        return v+2*np.cross(u,np.cross(u,v)+w*v)
    rows=[]
    # Body paths come from native view, not guessed link-name prefixes.
    paths=getattr(view,'link_paths',None)
    lookup={str(p):i for i,p in enumerate(paths[0])} if paths is not None else {}
    byname={name:i for i,name in enumerate(names)}
    for prim in env.scene.stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):continue
        joint=UsdPhysics.RevoluteJoint(prim);a=joint.GetBody0Rel().GetTargets();b=joint.GetBody1Rel().GetTargets()
        if '/env_0/' not in str(prim.GetPath()) or len(a)!=1 or len(b)!=1:continue
        ia=lookup.get(str(a[0]),byname.get(a[0].name))
        ib=lookup.get(str(b[0]),byname.get(b[0].name))
        if ia is None or ib is None:continue
        errors=[]
        for state in transforms:
            pa=state[ia,:3]+rotate(state[ia,3:7],joint.GetLocalPos0Attr().Get())
            pb=state[ib,:3]+rotate(state[ib,3:7],joint.GetLocalPos1Attr().Get())
            errors.append(float(np.linalg.norm(pa-pb)))
        rows.append(dict(joint=str(prim.GetPath()),anchor_error_m=errors))
    return dict(finite=bool(np.isfinite(transforms).all() and np.isfinite(velocities).all() and np.isfinite(q).all() and np.isfinite(qd).all()),body_names=names,anchors=rows,expected_anchor_count=10,observed_anchor_count=len(rows),refresh_performed=False)


class ChairDiagnostics:
    def __init__(self,env,output,*,enabled=False,capacity=32,max_dump_envs=4):
        self.env=env;self.output=Path(output);self.enabled=enabled
        self.capacity=capacity;self.max_dump_envs=max_dump_envs;self.step=0;self.dumped=set();self.nonfinite_dumped=set();self.nonfinite_detected=0
        self.max_finite_joint_speed=0.;self.max_finite_root_speed=0.
        self.serial=torch.zeros(env.num_envs,dtype=torch.long)
        self.first=torch.ones(env.num_envs,dtype=torch.bool)
        self.ring=None;self.layout={};self.installed=False
    def install(self):
        if not self.enabled:return self
        if self.installed:raise RuntimeError('Chair diagnostics already installed')
        self.output.mkdir(parents=True,exist_ok=True)
        e=self.env;original_step=e.sim.step;original_reset=e._reset_idx
        def reset(ids):
            result=original_reset(ids)
            index=torch.arange(e.num_envs) if ids is None else torch.as_tensor(ids).cpu().long()
            self.serial[index]+=1;self.first[index]=True
            return result
        def step(*args,**kwargs):
            self._sample(0)
            result=original_step(*args,**kwargs)
            self._sample(1)
            self.first.zero_();self.step+=1
            return result
        e._reset_idx=reset;e.sim.step=step;self.installed=True
        return self
    def _sample(self,phase):
        e=self.env;v=e.chair.root_physx_view;d=e.robot.data
        def native_root(view):
            pose=view.get_root_transforms();vel=view.get_root_velocities()
            return torch.cat((pose[:,:3],pose[:,6:7],pose[:,3:6],vel),dim=-1)
        robot_view=e.robot.root_physx_view
        rbpose=robot_view.get_link_transforms()[:,e.palm_ids+e.foot_ids]
        rbvel=robot_view.get_link_velocities()[:,e.palm_ids+e.foot_ids]
        values=dict(chair_root=native_root(v),chair_link_transform_xyzw=v.get_link_transforms(),
            chair_link_velocity=v.get_link_velocities(),chair_q=v.get_dof_positions(),chair_qd=v.get_dof_velocities(),
            robot_root=native_root(robot_view),robot_palms_feet=torch.cat((rbpose,rbvel),dim=-1),
            authored_floor_command=e.last_floor_values,clock=e.clock[:,None],episode_length=e.episode_length_buf[:,None],
            reset_serial=self.serial[:,None],first_after_reset=self.first[:,None])
        humanview=e.dynamics.root_physx_view
        humanpose=humanview.get_transforms();humanvel=humanview.get_velocities()
        human=torch.cat((humanpose,humanvel),dim=-1).reshape(len(e.dynamic_names),e.num_envs,13).transpose(0,1)
        selected=[i for i,n in enumerate(e.dynamic_names) if n in ('human/pelvis','human/chest')]
        values['human_pelvis_chest']=human[:,selected]
        fields=[];offset=0
        for name,value in values.items():
            flat=value.detach().reshape(e.num_envs,-1).to(device='cpu',dtype=torch.float32)
            self.layout[name]=[offset,offset+flat.shape[1]];offset+=flat.shape[1];fields.append(flat)
        snapshot=torch.cat(fields,dim=1)
        if self.ring is None:self.ring=CPUSubstepRing(e.num_envs,offset,self.capacity)
        self.ring.put(self.step,phase,snapshot)
        finite=torch.ones(e.num_envs,dtype=torch.bool)
        for name in ('chair_root','chair_link_transform_xyzw','chair_link_velocity','chair_q','chair_qd'):
            start,end=self.layout[name];finite&=torch.isfinite(snapshot[:,start:end]).all(-1)
        start,end=self.layout['chair_root'];speed=snapshot[:,start+7:start+10].norm(dim=-1)
        start,end=self.layout['chair_qd'];qdot=snapshot[:,start:end].abs().amax(-1)
        if torch.isfinite(qdot).any():self.max_finite_joint_speed=max(self.max_finite_joint_speed,float(qdot[torch.isfinite(qdot)].max()))
        if torch.isfinite(speed).any():self.max_finite_root_speed=max(self.max_finite_root_speed,float(speed[torch.isfinite(speed)].max()))
        bad=(~finite)|(speed>3.)|(qdot>200.)
        self.nonfinite_detected+=int((~finite).sum())
        for i in bad.nonzero().flatten().tolist():
            kind='threshold' if bool(finite[i]) else 'first_nonfinite'
            seen=self.dumped if kind=='threshold' else self.nonfinite_dumped
            if i in seen or len(seen)>=self.max_dump_envs:continue
            bad_fields=[name for name in ('chair_root','chair_link_transform_xyzw','chair_link_velocity','chair_q','chair_qd') if not bool(torch.isfinite(snapshot[i,self.layout[name][0]:self.layout[name][1]]).all())]
            self._dump(i,phase,float(speed[i]),float(qdot[i]),bool(finite[i]),bad_fields,kind);seen.add(i)
    def _dump(self,i,phase,speed,qdot,finite,bad_fields,kind):
        import numpy as np
        record=self.ring.extract(i);stem=f'chair_env{i}_{kind}_substep{self.step}_phase{phase}'
        np.savez_compressed(self.output/(stem+'.npz'),**{k:v.numpy() for k,v in record.items()})
        e=self.env
        details=dict(env=i,trigger_class=kind,nonfinite_detected=self.nonfinite_detected,first_bad_substep=self.step,native_sim_step_counter=getattr(e,'_sim_step_counter',None),nonfinite_fields=bad_fields,phase='before' if phase==0 else 'after',
            reset_serial=int(self.serial[i]),first_substep_after_reset=bool(self.first[i]),
            chair_finite=finite,root_linear_speed_m_s=speed,chair_joint_speed_max_rad_s=qdot,
            layout=self.layout,ring_substeps=self.capacity,chair_body_names=list(e.chair.body_names),
            chair_joint_names=list(e.chair.joint_names),physical_writes=False,
            floor_scope='last_floor_values is exact authored command cache, not independent native material-velocity readback')
        try:
            details['actual_floor_usd_command']=list(e.surface_attrs[i].Get())
            contacts=e.contact_channels.read()
            details['trigger_contacts']={k:v[i].detach().cpu().tolist() for k,v in contacts.items() if isinstance(v,torch.Tensor)}
        except Exception as error:details['trigger_read_error']=repr(error)
        # JSON permits no nonfinite literal: threshold NaN recorded as null.
        details['root_linear_speed_m_s']=speed if np.isfinite(speed) else None
        details['chair_joint_speed_max_rad_s']=qdot if np.isfinite(qdot) else None
        def json_safe(value):
            if isinstance(value,float) and not np.isfinite(value):return None
            if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
            if isinstance(value,list):return [json_safe(v) for v in value]
            return value
        (self.output/(stem+'.json')).write_text(json.dumps(json_safe(details),indent=2,allow_nan=False)+'\n')
