"""Verified measured compact states, used by reset events only.

The state source is a real-contact PhysX probe. Sampling or moving its whole
robot/object configuration is permitted only at reset; no success or contact
flag is restored. Runtime contacts and task criteria must be measured anew.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path

from manipulation.joint_mapping import ALL_43,VELOCITY_HEIGHT_UPPER_31


def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _vector(value,width,name):
    if not isinstance(value,(list,tuple)) or len(value)!=width or not all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in value):
        raise ValueError(f'Invalid finite {name}[{width}]')
    return [float(x) for x in value]


def _quaternion(value,name):
    q=_vector(value,4,name)
    if abs(sum(x*x for x in q)-1.)>.01:raise ValueError(f'Non-unit {name}')
    return q


def _norm(value):return math.sqrt(sum(x*x for x in value))


def _inverse_rotate(q,v):
    w,x,y,z=q
    # Conjugate quaternion rotation, without changing the measured quaternion.
    x,y,z=-x,-y,-z
    ux,uy,uz=y*v[2]-z*v[1],z*v[0]-x*v[2],x*v[1]-y*v[0]
    vx,vy,vz=y*uz-z*uy,z*ux-x*uz,x*uy-y*ux
    return [v[0]+2*(w*ux+vx),v[1]+2*(w*uy+vy),v[2]+2*(w*uz+vz)]


def provenance_paths(path,data=None):
    """Locate immutable sidecars first, then the original retained probe.

    To freeze a bank without rewriting its bytes, copy its source report to
    ``provenance/probe_report.json``, env.yaml to ``provenance/env.yaml`` and the
    source snapshot to ``provenance/source/`` beside the copied bank JSON.
    """
    path=Path(path).expanduser().resolve(strict=True)
    if data is None:data=json.loads(path.read_text())
    local=path.parent/'provenance'
    report_path=local/'probe_report.json'
    if not report_path.is_file():
        original=Path(data['source_probe_report']).expanduser()
        report_path=(original if original.is_absolute() else path.parent/original).resolve(strict=True)
    report=json.loads(report_path.read_text())
    source=local/'source'
    if not source.is_dir():
        original=Path(report['source_snapshot']).expanduser()
        source=(original if original.is_absolute() else report_path.parent/original).resolve(strict=True)
    env=local/'env.yaml'
    if not env.is_file():env=report_path.parent/'env.yaml'
    return {'report':report_path,'source':source,'env':env.resolve(strict=True)}


def load_handoff_bank(path):
    """Return validated bank data and the SHA256 of its unchanged JSON bytes."""
    from play_task import load_saved_yaml
    path=Path(path).expanduser().resolve(strict=True)
    data=json.loads(path.read_text())
    if (data.get('schema_version')!=1 or data.get('kind')!='measured_physical_compact_handoff_candidates'
            or data.get('initialization_only') is not True or data.get('rollout_state_writes_allowed') is not False
            or data.get('requires_reset_contact_revalidation') is not True or data.get('full_delivery_success') is not False):
        raise ValueError('Not a reset-only measured physical compact-handoff bank')
    states=data.get('states')
    if not isinstance(states,list) or not states:raise ValueError('Compact-handoff bank has no physically eligible states')
    files=provenance_paths(path,data)
    if not data.get('source_probe_report_sha256') or _sha(files['report'])!=data['source_probe_report_sha256']:
        raise ValueError('Handoff source report is unfinished or its SHA changed')
    report=json.loads(files['report'].read_text())
    allowed_scopes=('Native physical feedback baseline probe, not an RL policy evaluation',
        'Physical compact-hold collection diagnostic with navigation disabled; not a carry-route evaluation')
    if (report.get('scope') not in allowed_scopes or report.get('status') not in ('completed','stopped')
            or report.get('finite_observations_and_rewards') is not True
            or report.get('handoff_bank_capture_enabled') is not True
            or report.get('rollout_robot_or_bottle_state_writes_by_probe') is not False
            or report.get('animation_reference_enabled') is not False
            or report.get('hold_current_grasp_diagnostic') is True):
        raise ValueError('Handoff source is not a finalized real-contact compact collection')
    manifest_path=files['source']/'manifest.json'
    if _sha(manifest_path)!=data.get('source_manifest_sha256') or report.get('source_manifest_sha256')!=data['source_manifest_sha256']:
        raise ValueError('Handoff source manifest SHA differs')
    manifest=json.loads(manifest_path.read_text())
    if manifest.get('motion_reference') is not None:raise ValueError('Animation-backed handoff sources are not accepted')
    for name,digest in manifest['files'].items():
        payload=(files['source']/name).resolve(strict=True)
        if not payload.is_relative_to(files['source'].resolve()) or _sha(payload)!=digest:
            raise ValueError(f'Handoff source code changed: {name}')
    source_env=load_saved_yaml(files['env'])
    rest=float(source_env['bottle_rest_z'])
    thresholds=data.get('stability_thresholds',{})
    if thresholds!=report.get('bank_stability_thresholds'):raise ValueError('Handoff stability contract differs from source report')
    for key,maximum in (('maximum_bottle_linear_speed_m_s',.03),('maximum_bottle_angular_speed_rad_s',.15),('maximum_root_angular_speed_all_axes_rad_s',.15)):
        value=thresholds.get(key)
        if not isinstance(value,(float,int)) or not 0.<value<=maximum:raise ValueError(f'Unsafe handoff stability threshold: {key}')
    required=thresholds.get('required_consecutive_s',0.)
    if not isinstance(required,(float,int)) or required<.5:raise ValueError('Handoff requires at least0.5s continuous strict stability')
    for index,state in enumerate(states):
        if state.get('source_skill') not in ('pick','carry','place') or state.get('full_delivery_success') is not False:
            raise ValueError('Unknown handoff state source scope')
        for name,expected in (('joint_position_rad',ALL_43),('joint_velocity_rad_s',ALL_43),('upper_motor_target_rad',VELOCITY_HEIGHT_UPPER_31)):
            values=state.get(name,{})
            if set(values)!=set(expected) or not all(isinstance(v,(float,int)) and not isinstance(v,bool) and math.isfinite(v) for v in values.values()):
                raise ValueError(f'Invalid handoff {name} names or values')
        root=_vector(state['root_state_local'],13,'root');_quaternion(root[3:7],'root quaternion')
        if root[2]<.45 or 1.-2.*(root[4]**2+root[5]**2)<math.cos(math.radians(55.)):
            raise ValueError('Handoff source base is fallen')
        if _norm(root[7:9])>=.05 or abs(root[12])>=.10 or _norm(root[10:13])>=.15:
            raise ValueError('Handoff source base is moving too fast')
        evidence=state.get('evidence',{})
        if (evidence.get('grasp_flags')!=[True,True] or evidence.get('table_support')!=[False,False]
                or evidence.get('compact') is not True or evidence.get('stationary') is not True
                or evidence.get('forbidden_contact') is not False
                or evidence.get('capture_timing')!='post-physics before automatic reset'
                or evidence.get('compact_strict_continuous_s',0.)+1.e-6<required):
            raise ValueError('Handoff lacks sustained physical grasp/lift/compact evidence')
        if set(state.get('bottles',{}))!={'left','right'}:raise ValueError('Handoff requires both assigned bottles')
        relative=_vector(evidence['bottle_relative_pelvis_m'][0],3,'left relative')+_vector(evidence['bottle_relative_pelvis_m'][1],3,'right relative')
        for hand,side in enumerate(('left','right')):
            bottle=state['bottles'][side]
            pose=_vector(bottle['pose_local_wxyz'],7,side+' pose');_quaternion(pose[3:7],side+' quaternion')
            linear=_vector(bottle['linear_velocity_world_m_s'],3,side+' velocity')
            angular=_vector(bottle['angular_velocity_world_rad_s'],3,side+' angular velocity')
            complete=_vector(bottle['root_state_local'],13,side+' root state')
            if max(abs(a-b) for a,b in zip(complete,pose+linear+angular))>1.e-6:raise ValueError('Duplicated handoff bottle fields disagree')
            up=1.-2.*(pose[4]**2+pose[5]**2);lift=pose[2]-rest
            if up<=.94 or lift<.10-1.e-5 or _norm(linear)>=.03 or _norm(angular)>=.15:
                raise ValueError('Handoff bottle is tilted, low, or moving')
            if abs(lift-evidence['bottle_lift_m'][hand])>1.e-4 or abs(up-evidence['upright_cosine'][hand])>1.e-4:
                raise ValueError('Handoff lift/upright evidence does not match measured pose')
            body=_inverse_rotate(root[3:7],[pose[i]-root[i] for i in range(3)])
            declared=relative[hand*3:hand*3+3]
            if max(abs(a-b) for a,b in zip(body,declared))>1.e-4:raise ValueError('Handoff root-relative bottle evidence disagrees')
            if not (.12<=body[0]<=.43 and .08<=body[1]*(1. if hand==0 else -1.)<=.35 and .13<=body[2]<=.48):
                raise ValueError('Handoff bottles are not in the compact torso region')
        geometry=evidence.get('compact_geometric_diagnostics',{})
        bends=_vector(geometry.get('elbow_bend_degrees'),2,'measured elbow bend')
        elbows=[_vector(v,3,'measured elbow origin') for v in geometry.get('elbow_relative_pelvis_m',[])]
        if len(elbows)!=2 or not all(25.<=angle<=140. for angle in bends) or any(abs(v[1])>.38 for v in elbows):
            raise ValueError('Handoff lacks natural geometric arm compactness')
        _vector(state['agile_leg_policy_previous_actions'],12,'AGILE history')
        if state.get('source_control_step',0)<1 or not isinstance(state.get('env_id'),int):
            raise ValueError('Handoff capture tick/environment metadata is missing')
    data['_validated_provenance']={'report':str(files['report']),'source':str(files['source']),
        'env':str(files['env']),'bottle_rest_z':rest,'scope':report['scope'],
        'room_sha256':source_env.get('rsi_room_asset_sha256',{}),'state_count':len(states)}
    return data,_sha(path)


def transform_handoff_state(state,target_xy=(),target_yaw=0.):
    """One rigid world SE2 transform; preserve rootZ, joint q/dq and preload."""
    out=copy.deepcopy(state)
    if not target_xy:return out
    xy=_vector(target_xy,2,'target xy')
    if not math.isfinite(float(target_yaw)):raise ValueError('Nonfinite reset yaw')
    root=state['root_state_local'];w,x,y,z=root[3:7]
    yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z));angle=target_yaw-yaw
    cosine,sine=math.cos(angle),math.sin(angle)
    def rotate(v):return [cosine*v[0]-sine*v[1],sine*v[0]+cosine*v[1],v[2]]
    def position(p):
        v=rotate([p[0]-root[0],p[1]-root[1],p[2]])
        return [v[0]+xy[0],v[1]+xy[1],v[2]]
    def quaternion(q):
        h=angle/2;cw,sw=math.cos(h),math.sin(h);w,x,y,z=q
        return [cw*w-sw*z,cw*x-sw*y,cw*y+sw*x,cw*z+sw*w]
    out['root_state_local']=position(root[:3])+quaternion(root[3:7])+rotate(root[7:10])+rotate(root[10:13])
    for side,bottle in state['bottles'].items():
        value=out['bottles'][side];pose=bottle['pose_local_wxyz']
        value['pose_local_wxyz']=position(pose[:3])+quaternion(pose[3:7])
        value['linear_velocity_world_m_s']=rotate(bottle['linear_velocity_world_m_s'])
        value['angular_velocity_world_rad_s']=rotate(bottle['angular_velocity_world_rad_s'])
        value['root_state_local']=value['pose_local_wxyz']+value['linear_velocity_world_m_s']+value['angular_velocity_world_rad_s']
    out['applied_reset_transform']={'target_xy_m':xy,'target_yaw_rad':target_yaw,'delta_yaw_rad':angle}
    return out


def reset_fast_handoff_state(env,env_ids):
    """Reset event only: initialize sampled measured state without success."""
    import torch
    from . import mdp
    if env.cfg.skill_name not in ('carry','place'):raise ValueError('Measured handoff reset is only forcarry/place')
    if env_ids is None:ids=torch.arange(env.num_envs,device=env.device)
    else:ids=torch.as_tensor(env_ids,dtype=torch.long,device=env.device)
    if not len(ids):return
    if not hasattr(env,'_fast_handoff_bank_cache'):
        data,digest=load_handoff_bank(env.cfg.fast_handoff_bank_path)
        if digest!=env.cfg.fast_handoff_bank_sha256:raise ValueError('Handoff bank changed after configuration capture')
        source_rooms={Path(k).name:v for k,v in data['_validated_provenance']['room_sha256'].items()}
        actual_rooms={Path(k).name:v for k,v in env.cfg.rsi_room_asset_sha256.items()}
        if source_rooms!=actual_rooms:raise ValueError('Handoff bank and current office geometry differ')
        env._fast_handoff_bank_cache=data
    data=env._fast_handoff_bank_cache;robot=env.scene['robot'];upper=env.action_manager.get_term('upper_body_joint_pos')
    if set(robot.joint_names)!=set(ALL_43) or set(upper._joint_names)!=set(VELOCITY_HEIGHT_UPPER_31):
        raise ValueError('Handoff reset must use the actual official43/upper31 joints')
    chosen=torch.randint(len(data['states']),(len(ids),),device=env.device)
    sampled=[transform_handoff_state(data['states'][index],env.cfg.rsi_reset_target_xy,env.cfg.rsi_reset_target_yaw)
             for index in chosen.cpu().tolist()]
    q=torch.tensor([[s['joint_position_rad'][name] for name in robot.joint_names] for s in sampled],device=env.device)
    dq=torch.tensor([[s['joint_velocity_rad_s'][name] for name in robot.joint_names] for s in sampled],device=env.device)
    root=torch.tensor([s['root_state_local'] for s in sampled],device=env.device);root[:,:3]+=env.scene.env_origins[ids]
    motor=torch.tensor([[s['upper_motor_target_rad'][name] for name in upper._joint_names] for s in sampled],device=env.device)
    limits=robot.data.joint_pos_limits.expand(env.num_envs,-1,-1)[ids]
    if ((q<limits[...,0]-.003)|(q>limits[...,1]+.003)).any():raise ValueError('Measured handoff joint pose exceeds actual G1 hard limits')
    motor_limits=limits[:,upper._joint_ids]
    if ((motor<motor_limits[...,0]-1.e-4)|(motor>motor_limits[...,1]+1.e-4)).any():raise ValueError('Handoff motor preload exceeds actual G1 hard limits')
    bottles={}
    for side in ('left','right'):
        value=torch.tensor([s['bottles'][side]['root_state_local'] for s in sampled],device=env.device)
        value[:,:3]+=env.scene.env_origins[ids];bottles[side]=value
    lower=env.action_manager.get_term('lower_body_joint_pos')
    history=torch.tensor([s['agile_leg_policy_previous_actions'] for s in sampled],device=env.device)
    if lower.raw_actions.shape[-1]!=12:raise ValueError('Unexpected frozen AGILE previous-action layout')
    # All validation finishes before any reset-state write. Motor preload is
    # preserved separately from measured q, because that PD error grips water.
    robot.write_root_state_to_sim(root,env_ids=ids)
    robot.write_joint_state_to_sim(q,dq,env_ids=ids)
    for side,value in bottles.items():env.scene['bottle_'+side].write_root_state_to_sim(value,env_ids=ids)
    robot.set_joint_position_target(motor,joint_ids=upper._joint_ids,env_ids=ids)
    lower.raw_actions[ids]=history
    mdp.reset_task_state(env,ids);mdp._state(env)['phase'][ids]=3 if env.cfg.skill_name=='carry' else 4
    if not hasattr(env,'_rsi_frame_index'):env._rsi_frame_index=torch.full((env.num_envs,),-1,dtype=torch.long,device=env.device)
    env._rsi_frame_index[ids]=-2  # Explicit conditional handoff marker, never natural pickup.
    if not hasattr(env,'_fast_handoff_sample_index'):env._fast_handoff_sample_index=torch.full((env.num_envs,),-1,dtype=torch.long,device=env.device)
    env._fast_handoff_sample_index[ids]=chosen
