"""Batch/reset adapter preserving native41 finite human-attention D6 targets.

Default NOT DEPLOYED. Only existing7DriveAPI targetPosition attributes may be
written after explicit deployed=True. No body state/force/gain/limit setters.
Default state is seeded from observed49s history. Explicit natural_start=True
starts the same finite feedback controller from its original time-zero rest state.
"""
from pathlib import Path
import importlib.util
import copy
import hashlib
import numpy as np
from pxr import UsdPhysics,Sdf

SOURCE=Path('/home/ly/saferobot/scene_variants/seated_delivery_v4_continuous/runs/continuous41_larger_water_contact_fall_hd/capture/human_turn_v3.py')
EXPECTED_SOURCE_SHA256='f7038fc278e757390eef2d80bc8c9efd0cd17a515bddb4365640eae6df04d658'
if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=EXPECTED_SOURCE_SHA256:
    raise RuntimeError('Native41 human attention source SHA256 mismatch: '+str(SOURCE))
_spec=importlib.util.spec_from_file_location('_native41_human_turn',SOURCE)
_native=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_native)
SPEC=copy.deepcopy(_native.SPEC);SETTINGS=copy.deepcopy(_native.SETTINGS);KEYS=list(SPEC)
TILT_NAMES=('pelvis','abdomen','chest');SPEED_NAMES=(*TILT_NAMES,'head')
REASONS={0:None,1:'measured_robot_contact',2:'measured_absolute_disaster_tilt',3:'measured_tilt_from_settled_activation_pose'}


def array(value):
    """One transfer per entire input batch, never per env/joint."""
    if hasattr(value,'detach'):value=value.detach().cpu().numpy()
    return np.asarray(value)


def rotation(q):
    q=np.asarray(q,dtype=float);q=q/np.linalg.norm(q,axis=-1,keepdims=True);w,x,y,z=np.moveaxis(q,-1,0)
    return np.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),axis=-1).reshape(q.shape[:-1]+(3,3))


def slew_batch(position,velocity,goal,dt,rate,acceleration):
    error=goal-position;wanted=np.clip(error/.2,-rate,rate)
    velocity=velocity+np.clip(wanted-velocity,-acceleration*dt,acceleration*dt);step=velocity*dt
    stop=(error*step>=0)&(np.abs(step)>=np.abs(error))
    return np.where(stop,goal,position+step),np.where(stop,0.,velocity)


class BatchedHumanAttention:
    def __init__(self,stage,metadata,reference,human_names,env_prefixes,step_dt=.02,deployed=False,natural_start=False):
        self.source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest();self.stage=stage;self.meta=metadata;self.reference=reference;self.prefixes=list(env_prefixes);self.n=len(self.prefixes);self.step_dt=float(step_dt);self.deployed=bool(deployed)
        self.names=[n.split('/',1)[-1] for n in human_names];self.ids={n:self.names.index(n) for n in SPEED_NAMES}
        self.rest=np.stack([np.asarray(metadata['bodies'][n]['rest_world_matrix'])[:3,:3] for n in TILT_NAMES])
        self.rest_forward=np.asarray(metadata['skin_matrix_world'])[:3,:3]@np.array([0.,-1.,0.])
        self.natural_start=bool(natural_start)
        if self.natural_start:
            self.seed={'time_s':0.,'activation_time_s':None,'freeze_time_s':None,'freeze_reason':None,
                       'targets_deg':{key:0. for key in KEYS},'target_rates_deg_s':{key:0. for key in KEYS},
                       'activation_body_rotations_world':None,'drive_attribute_sets':0}
            self.source_time=0.
        else:
            self.seed=copy.deepcopy(reference['observed_control']['human_turn_partial']);self.source_time=float(reference['time_s'])
        required=('time_s','activation_time_s','targets_deg','target_rates_deg_s','activation_body_rotations_world')
        if any(k not in self.seed for k in required):raise ValueError('Complete observed attention state required')
        self.attrs=[];self.authored=np.zeros((self.n,7),float)
        for i,prefix in enumerate(self.prefixes):
            row=[]
            for j,key in enumerate(KEYS):
                name,axis=key.split(':');entry=metadata['joints'][name];prim=stage.GetPrimAtPath(prefix+entry['path']);drive=UsdPhysics.DriveAPI.Get(prim,axis)
                if not drive:raise ValueError('Missing existing human finiteD6drive: '+prefix+entry['path'])
                original=entry['drives'][axis]
                for getter,field in [('GetStiffnessAttr','USD_kp_Nm_per_deg'),('GetDampingAttr','USD_kd_Nms_per_deg'),('GetMaxForceAttr','max_torque_per_axis_Nm')]:
                    if abs(float(getattr(drive,getter)().Get())-float(original[field]))>1e-5:raise ValueError('Original human drive property mismatch '+key)
                if drive.GetTypeAttr().Get()!='force':raise ValueError('Original force drive required')
                attr=drive.GetTargetPositionAttr();row.append(attr);self.authored[i,j]=float(attr.Get())
            self.attrs.append(row)
        self.targets=np.zeros((self.n,7));self.rates=self.targets.copy();self.last_time=np.zeros(self.n);self.activation_time=np.full(self.n,np.nan);self.freeze_time=np.full(self.n,np.nan);self.freeze_reason=np.zeros(self.n,np.int32);self.activation_rot=np.tile(np.eye(3),(self.n,3,1,1));self.has_activation_rot=np.zeros(self.n,bool);self.attribute_sets=np.zeros(self.n,np.int64)
        self.last_measurements=None;self.reset(np.arange(self.n))

    def _write_targets(self,ids):
        if not self.deployed:return 0
        changed=np.abs(self.targets[ids]-self.authored[ids])>1e-8;rows,cols=np.nonzero(changed)
        with Sdf.ChangeBlock():
            for row,col in zip(rows,cols):
                env=int(ids[row]);value=float(self.targets[env,col]);self.attrs[env][col].Set(value);self.authored[env,col]=value;self.attribute_sets[env]+=1
        return len(rows)

    def reset(self,ids):
        ids=np.asarray(array(ids),dtype=np.int64);s=self.seed
        self.targets[ids]=[s['targets_deg'][k] for k in KEYS];self.rates[ids]=[s['target_rates_deg_s'][k] for k in KEYS];self.last_time[ids]=float(s['time_s'])
        self.activation_time[ids]=np.nan if s['activation_time_s'] is None else float(s['activation_time_s']);self.freeze_time[ids]=np.nan if s.get('freeze_time_s') is None else float(s['freeze_time_s']);self.freeze_reason[ids]=next((k for k,v in REASONS.items() if v==s.get('freeze_reason')),0)
        rotations=s.get('activation_body_rotations_world');self.has_activation_rot[ids]=rotations is not None
        if rotations is not None:self.activation_rot[ids]=np.stack([rotations[n] for n in TILT_NAMES])
        elif self.natural_start:self.activation_rot[ids]=np.eye(3)
        self.attribute_sets[ids]=int(s.get('drive_attribute_sets',0));writes=self._write_targets(ids);self.attribute_sets[ids]=int(s.get('drive_attribute_sets',0));return writes

    def before_physics(self,elapsed_s,human_states,robot_root,contact_channels=None,allow_attention=True,measured_robot_pair_peak_N=None):
        elapsed=np.broadcast_to(array(elapsed_s).astype(float),(self.n,));time=self.source_time+elapsed;changed=time!=self.last_time
        if np.any(time<self.last_time):raise ValueError('Use reset(ids), never run attention clock backwards')
        if not changed.any():return self.status()
        states=array(human_states).astype(float,copy=False);robot=array(robot_root).astype(float,copy=False)
        if states.shape!=(self.n,len(self.names),13) or robot.shape!=(self.n,13):raise ValueError('Expected human[N,H,13],robot[N,13]')
        if measured_robot_pair_peak_N is not None:
            contact=array(measured_robot_pair_peak_N).astype(float,copy=False)
            if contact.shape!=(self.n,) or np.any(contact<0):raise ValueError('Native max-pair norm[N] required')
        else:
            forces=array(contact_channels).astype(float,copy=False)
            if forces.shape[0]!=self.n or forces.ndim<3 or forces.shape[-1]!=3:raise ValueError('Per-pair vectors[N,...,3] or measured_robot_pair_peak_N required')
            contact=np.linalg.norm(forces,axis=-1).reshape(self.n,-1).max(1)
        if not all(np.isfinite(v).all() for v in (states,robot,contact,time)):raise ValueError('Finite native measurements required')
        rotations=rotation(states[:,[self.ids[n] for n in TILT_NAMES],3:7]);pelvis=states[:,self.ids['pelvis']];forward=rotations[:,0]@self.rest[0].T@self.rest_forward;direction=robot[:,:2]-pelvis[:,:2];distance=np.linalg.norm(direction,axis=1)
        a=forward[:,:2]/np.maximum(np.linalg.norm(forward[:,:2],axis=1,keepdims=True),1e-9);b=direction/np.maximum(distance[:,None],1e-9);bearing=np.degrees(np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0],np.sum(a*b,axis=1)));bearing=np.where(distance<.05,0.,bearing)
        delta=rotations@np.swapaxes(self.rest,-1,-2);absolute=np.degrees(np.arccos(np.clip(delta[:,:,2,2],-1,1)));baseline=self.activation_rot@np.swapaxes(self.rest,-1,-2);baseline_tilt=np.degrees(np.arccos(np.clip(baseline[:,:,2,2],-1,1)));relative=np.abs(absolute-baseline_tilt);relative[~self.has_activation_rot]=0.
        tilt=absolute.max(1);relative_max=relative.max(1);speedstates=states[:,[self.ids[n] for n in SPEED_NAMES]];linear=np.linalg.norm(speedstates[:,:,7:10],axis=-1).max(1);angular=np.linalg.norm(speedstates[:,:,10:13],axis=-1).max(1)
        danger=np.where(contact>SETTINGS['contact_freeze_threshold_N'],1,np.where(tilt>=SETTINGS['absolute_disaster_tilt_deg'],2,np.where(relative_max>SETTINGS['body_tilt_freeze_deg'],3,0)))
        freeze=changed&np.isnan(self.freeze_time)&(danger>0)&(~np.isnan(self.activation_time)|(danger==1));self.freeze_time[freeze]=time[freeze];self.freeze_reason[freeze]=danger[freeze];self.rates[freeze]=0.
        settled=(time>=SETTINGS['settling_seconds'])&(linear<=SETTINGS['settled_linear_speed_m_s'])&(angular<=SETTINGS['settled_angular_speed_rad_s'])&(tilt<SETTINGS['maximum_settled_absolute_tilt_deg']);gate=np.broadcast_to(array(allow_attention).astype(bool),(self.n,))
        activate=changed&np.isnan(self.activation_time)&np.isnan(self.freeze_time)&gate&settled&(distance<=SETTINGS['activation_distance_m']);self.activation_time[activate]=time[activate];self.activation_rot[activate]=rotations[activate];self.has_activation_rot[activate]=True
        active=changed&~np.isnan(self.activation_time)&np.isnan(self.freeze_time);ids=np.flatnonzero(active);dt=time-self.last_time
        if ids.size:
            if np.any((dt[ids]<=0)|(dt[ids]>.1)):raise ValueError('Attention native timestep must be0<dt<=.1s')
            u=np.clip(np.maximum(0,time[ids]-self.activation_time[ids])/SETTINGS['ease_in_seconds'],0,1);envelope=u*u*u*(10+u*(-15+6*u));yaw=np.clip(bearing[ids],-55,55);receiving=np.clip(-bearing[ids]/20,0,1)
            goals=np.stack([envelope*(yaw*s['yaw_fraction'] if 'yaw_fraction' in s else s['receiving_deg']*receiving) for s in SPEC.values()],axis=1);limits=np.array([s['max_deg'] for s in SPEC.values()]);goals=np.clip(goals,-limits,limits)
            angle,speed=slew_batch(self.targets[ids],self.rates[ids],goals,dt[ids,None],np.array([s['rate'] for s in SPEC.values()]),np.array([s['acceleration'] for s in SPEC.values()]));self.rates[ids]=speed;move=np.abs(angle-self.targets[ids])>1e-8;self.targets[ids]=np.where(move,angle,self.targets[ids]);writes=self._write_targets(ids)
        else:writes=0
        self.last_time[changed]=time[changed];self.last_measurements={'sampled_robot_contact_N':contact,'bearing_from_actual_pelvis_deg':bearing,'body_absolute_up_tilt_deg':absolute,'body_tilt_from_activation_deg':relative,'distance_m':distance,'linear_speed_m_s':linear,'angular_speed_rad_s':angular,'last_attribute_sets':writes}
        return self.status()

    def get_state(self,ids=None):
        ids=np.arange(self.n) if ids is None else np.asarray(array(ids),np.int64)
        fields={}
        for key in ('targets','rates','last_time','activation_time','freeze_time','freeze_reason','activation_rot','has_activation_rot','attribute_sets'):
            value=getattr(self,key)[ids].copy()
            if key in ('activation_time','freeze_time'):value=np.where(np.isnan(value),-1.,value)
            if not np.isfinite(value).all():raise ValueError('Nonfinite attention RSI state: '+key)
            fields[key]=value.tolist()
        return {'schema':'native41_batched_human_attention.v2','joint_keys':KEYS,'source_time_s':self.source_time,'env_ids':ids.tolist(),'nullable_times':{'fields':['activation_time','freeze_time'],'none_sentinel':-1.0},**fields}

    def restore(self,state,ids=None):
        if state['schema']!='native41_batched_human_attention.v2' or state['joint_keys']!=KEYS or state['source_time_s']!=self.source_time:raise ValueError('Attention RSI state schema/source mismatch')
        ids=np.asarray(state['env_ids'] if ids is None else array(ids),np.int64);validated={}
        for key in ('targets','rates','last_time','activation_time','freeze_time','freeze_reason','activation_rot','has_activation_rot','attribute_sets'):
            value=np.asarray(state[key],dtype=getattr(self,key).dtype)
            if value.shape!=getattr(self,key)[ids].shape:raise ValueError('Attention RSI subset shape mismatch: '+key)
            if not np.isfinite(value).all():raise ValueError('Nonfinite encoded attention RSI state: '+key)
            if key in ('activation_time','freeze_time'):value=np.where(value<0,np.nan,value)
            validated[key]=value
        for key,value in validated.items():getattr(self,key)[ids]=value
        writes=self._write_targets(ids);self.attribute_sets[ids]=np.asarray(state['attribute_sets'],np.int64);return writes

    def status(self):
        return {'schema':'native41_batched_human_attention.v2','not_deployed':not self.deployed,'natural_start':self.natural_start,'source_time_s':self.source_time,'existing_finite_D6_targets_only':True,'body_pose_velocity_force_gain_limit_writes':False,'source_sha256':self.source_sha256,'active_envs':int(np.sum(~np.isnan(self.activation_time)&np.isnan(self.freeze_time))),'frozen_envs':int(np.sum(~np.isnan(self.freeze_time))),'attribute_sets_total':int(self.attribute_sets.sum()),'freeze_reasons':{REASONS[i]:int(np.sum(self.freeze_reason==i)) for i in (1,2,3)}}


def self_test():
    """Pure CPU20ticks against unmodified native scalar controller and slew."""
    import json
    from types import SimpleNamespace
    from pxr import Usd
    root=Path(__file__).resolve().parents[2];folder=root/'training/safety_recovery';capture=SOURCE.parent
    reference=json.loads((folder/'research/observable_reset_49s.json').read_text());meta=json.loads((capture/'human_runtime_metadata.json').read_text())
    source=Usd.Stage.Open(str(folder/'assets/room_training_collision.usdc'));stage=Usd.Stage.Open(source.Flatten())
    names=sorted(n for n in reference['rigid_bodies'] if n.startswith('human/'));human=np.array([[reference['rigid_bodies'][n] for n in names]]);robot=np.array([reference['robot']['root13']])
    adapter=BatchedHumanAttention(stage,meta,reference,names,[''],deployed=True)
    def physical_properties():
        return {str(p.GetPath())+'/'+a.GetName():str(a.Get()) for p in stage.Traverse() for a in p.GetAttributes() if a.GetName().startswith(('physics:','physx','drive:','limit:')) and not a.GetName().endswith('targetPosition')}
    before=physical_properties();seed=reference['observed_control']['human_turn_partial'];values={k:seed['targets_deg'][k] for k in KEYS}
    scalar=_native.HumanTurn.__new__(_native.HumanTurn)
    sensors={}
    for index,name in enumerate(adapter.names):
        state=human[0,index];pose=np.r_[state[:3],state[4:7],state[3]]
        sensors[name]=SimpleNamespace(body_physx_view=SimpleNamespace(get_transforms=lambda pose=pose:pose[None],get_velocities=lambda state=state:state[None,7:13]))
    simhuman=SimpleNamespace(meta=meta,sensors=sensors,state={'sampled_robot_normal_force_N':0.})
    class Scene:
        def __getitem__(self,key):return SimpleNamespace(data=SimpleNamespace(root_pos_w=robot[:,:3]))
    raw=SimpleNamespace(scene=Scene(),common_step_counter=2450,step_dt=.02)
    scalar.raw=raw;scalar.human=simhuman;scalar.meta=meta;scalar.attrs={k:SimpleNamespace(Set=lambda value,k=k:values.__setitem__(k,value)) for k in KEYS};scalar.targets=dict(seed['targets_deg']);scalar.velocities=dict(seed['target_rates_deg_s']);scalar.activation_time=seed['activation_time_s'];scalar.freeze_time=seed['freeze_time_s'];scalar.freeze_reason=seed['freeze_reason'];scalar.activation_body_rotations={k:np.array(v) for k,v in seed['activation_body_rotations_world'].items()};scalar.current_body_rotations={};scalar.last_time=seed['time_s'];scalar.last_status=copy.deepcopy(seed);scalar.attribute_sets=seed['drive_attribute_sets'];scalar.rest_forward=adapter.rest_forward;scalar.rest_pelvis=adapter.rest[0]
    maxerr=0.;writes_at_freeze=None
    for tick in range(20):
        raw.common_step_counter=2450+tick;contact=6. if tick>=10 else 0.;simhuman.state['sampled_robot_normal_force_N']=contact
        expected=scalar.before_physics(allow_attention=True);adapter.before_physics(tick*.02,human,robot,measured_robot_pair_peak_N=np.array([contact]))
        maxerr=max(maxerr,float(np.max(np.abs(adapter.targets[0]-np.array([expected['targets_deg'][k] for k in KEYS])))),float(np.max(np.abs(adapter.rates[0]-np.array([expected['target_rates_deg_s'][k] for k in KEYS])))))
        assert np.allclose(adapter.targets[0],[expected['targets_deg'][k] for k in KEYS],atol=1e-10,rtol=0)
        assert np.allclose(adapter.rates[0],[expected['target_rates_deg_s'][k] for k in KEYS],atol=1e-10,rtol=0)
        if tick==10:writes_at_freeze=int(adapter.attribute_sets[0])
        if tick>10:assert adapter.attribute_sets[0]==writes_at_freeze
    assert adapter.freeze_time[0]==scalar.freeze_time and REASONS[adapter.freeze_reason[0]]==scalar.freeze_reason
    saved=adapter.get_state();adapter.reset([0]);adapter.restore(saved);assert adapter.get_state()['targets']==saved['targets'];assert physical_properties()==before
    rng=np.random.default_rng(57);p=rng.normal(size=(32,7));v=rng.normal(size=(32,7));reference_p=p.copy();reference_v=v.copy()
    for _ in range(20):
        g=rng.uniform(-4,4,size=(32,7));p,v=slew_batch(p,v,g,.02,np.array([s['rate'] for s in SPEC.values()]),np.array([s['acceleration'] for s in SPEC.values()]))
        for i in range(32):
            for j,s in enumerate(SPEC.values()):reference_p[i,j],reference_v[i,j]=_native.slew(reference_p[i,j],reference_v[i,j],g[i,j],.02,s['rate'],s['acceleration'])
        assert np.array_equal(p,reference_p) and np.array_equal(v,reference_v)
    # Default remains dry-run, and pure anatomical world yaw cannot freeze tilt.
    dry=BatchedHumanAttention(stage,meta,reference,names,['']);assert dry.status()['not_deployed']
    stage2=Usd.Stage.CreateInMemory();prefixes=['/World/envs/env_0','/World/envs/env_1']
    for prefix in prefixes:stage2.DefinePrim(prefix+'/Office').GetReferences().AddReference(str(folder/'assets/room_training_collision.usdc'))
    batch=BatchedHumanAttention(stage2,meta,reference,names,prefixes,deployed=True)
    batch.before_physics(0.,np.repeat(human,2,axis=0),np.repeat(robot,2,axis=0),measured_robot_pair_peak_N=np.array([6.,0.]))
    assert not np.isnan(batch.freeze_time[0]) and np.isnan(batch.freeze_time[1])
    row1=batch.get_state([1]);json.dumps(row1,allow_nan=False);assert row1['freeze_time']==[-1.]
    old1=batch.targets[1].copy();batch.reset([0]);assert np.isnan(batch.freeze_time[0]) and np.array_equal(batch.targets[1],old1)
    batch.restore(row1,ids=[0]);assert np.isnan(batch.freeze_time[0])
    assert np.array_equal(batch.targets[0],batch.targets[1]) and batch.last_time[0]==batch.last_time[1]
    # Natural episodes use original time zero, not a shifted49s seed.
    natural_stage=Usd.Stage.Open(source.Flatten())
    natural=BatchedHumanAttention(natural_stage,meta,reference,names,[''],deployed=True,natural_start=True)
    before_natural={str(p.GetPath())+'/'+a.GetName():str(a.Get()) for p in natural_stage.Traverse() for a in p.GetAttributes() if a.GetName().startswith(('physics:','physx','drive:','limit:')) and not a.GetName().endswith('targetPosition')}
    assert natural.source_time==0. and natural.last_time[0]==0.
    assert not natural.targets.any() and not natural.rates.any()
    assert np.isnan(natural.activation_time).all() and np.isnan(natural.freeze_time).all() and not natural.has_activation_rot.any()
    stationary=human.copy();stationary[:,:,7:13]=0.
    for tick in range(int(np.ceil((SETTINGS['settling_seconds']+.2)/.02))+1):
        natural.before_physics(tick*.02,stationary,robot,measured_robot_pair_peak_N=np.zeros(1))
    assert natural.last_time[0]>0. and not np.isnan(natural.activation_time[0])
    # Reset clears a previously active episode, then time resumes from0 safely.
    natural.reset([0]);assert natural.last_time[0]==0. and np.isnan(natural.activation_time[0]) and np.isnan(natural.freeze_time[0])
    assert not natural.targets.any() and not natural.rates.any() and not natural.has_activation_rot.any()
    natural.before_physics(0.,stationary,robot,measured_robot_pair_peak_N=np.zeros(1))
    natural.before_physics(.02,stationary,robot,measured_robot_pair_peak_N=np.zeros(1))
    assert natural.last_time[0]==.02
    after_natural={str(p.GetPath())+'/'+a.GetName():str(a.Get()) for p in natural_stage.Traverse() for a in p.GetAttributes() if a.GetName().startswith(('physics:','physx','drive:','limit:')) and not a.GetName().endswith('targetPosition')}
    assert before_natural==after_natural
    report={'CPU_only':True,'Kit_started':False,'natural_start_zero_targets_rates_time_and_unactivated':True,'natural_start_same_feedback_activates_after_settling':True,'natural_start_reset_then_clock0_to02_no_backwards_error':True,'natural_start_original_drive_gains_limits_and_other_physics_preserved':True,'default_not_deployed':True,'native_scalar_controller_ticks':20,'max_target_or_rate_error_deg':maxerr,'random_slew_scalar_comparisons':32*7*20,'slew_bitwise_equal':True,'measured_pair_contact6N_freezes_after10ticks':True,'frozen_targets_no_additional_USD_writes':True,'restored_activation_time_s':float(adapter.activation_time[0]),'restored_seed_last_time_s':seed['time_s'],'restored7targets_rates_activation_rot_and_freeze':True,'physical_gain_limit_mass_attrs_unchanged':True,'get_state_restore_roundtrip':True,'RSI_schema_v2_finite_minus1_nullable_times_roundtrip':True,'source_SHA256_asserted':EXPECTED_SOURCE_SHA256,'two_env_contact_freeze_isolation_and_subset_reset_restore':True,'runtime_native_validation':'not deployed / no native physics started'}
    print(json.dumps(report,indent=2));return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test:self_test()
