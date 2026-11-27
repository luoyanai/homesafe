"""Reset-only reference-state initialization and bounded residual-policy helpers.

Reference poses are real observed states, not simulated attachments. Contacts
and success must be measured again after reset. No function here writes root or
bottle states during a rollout; reset_reference_state is bound only to reset.
"""
from __future__ import annotations
import hashlib
import json
import math
import copy
from pathlib import Path


def load_reference(path):
    path=Path(path).expanduser().resolve(strict=True)
    data=json.loads(path.read_text())
    if data.get('schema_version')!=1 or data.get('initialization_only') is not True:
        raise ValueError('RSI requires schema1 reset-only reference data')
    if data.get('rollout_root_or_bottle_state_writes_allowed') is not False:
        raise ValueError('Reference must explicitly prohibit rollout state writes')
    if data.get('source_report',{}).get('demonstration_eligible') is not True:
        raise ValueError('Failed/unverified traces cannot supply RSI states')
    if data.get('source_report',{}).get('scope')!='stage0_grasp_lift':
        raise ValueError('This RSI implementation accepts the real stage0-grasp/lift source only')
    states=data.get('states',[])
    if not states:raise ValueError('Reference has no physical states')
    scales=data.get('residual_action_scale_rad',{})
    if len(scales)!=31 or not all(math.isfinite(float(v)) and v>0 for v in scales.values()):
        raise ValueError('Reference must declare the complete finite31-joint residual action scale')
    for state in states:
        if len(state['root_state_local'])!=13 or len(state['joint_position_rad'])!=43 or len(state['joint_velocity_rad_s'])!=43:
            raise ValueError('RSI state must contain root13 and all actual43 joint positions/velocities')
        if set(state['joint_position_rad'])!=set(state['joint_velocity_rad_s']) or len(state['upper_motor_target_rad'])!=31:
            raise ValueError('RSI actual joint state and real upper motor target names are inconsistent')
        if set(scales)!=set(state['upper_motor_target_rad']):raise ValueError('Residual scale and motor target names differ')
        if set(state['bottles'])!={'left','right'}:raise ValueError('Two independent assigned bottle states required')
        values=list(state['root_state_local'])+list(state['joint_position_rad'].values())+list(state['joint_velocity_rad_s'].values())+list(state['upper_motor_target_rad'].values())
        for bottle in state['bottles'].values():
            if len(bottle['pose_local_wxyz'])!=7 or len(bottle['linear_velocity_world_m_s'])!=3 or len(bottle['angular_velocity_world_rad_s'])!=3:
                raise ValueError('Each bottle needs pose7 + actual linear3/angular3 velocities')
            values+=bottle['pose_local_wxyz']+bottle['linear_velocity_world_m_s']+bottle['angular_velocity_world_rad_s']
        if not all(math.isfinite(float(value)) for value in values):raise ValueError('Non-finite reference state')
        evidence=state['evidence']
        if not all(evidence['grasp_flags']) or evidence['forbidden_contact'] is not False:
            raise ValueError('RSI source frame lacks genuine dual contact or has forbidden contact')
    return data,hashlib.sha256(path.read_bytes()).hexdigest()


def transform_reference_state(state,target_xy=(),target_yaw=0.):
    """Apply one world SE(2) transform to robot/bottles and both velocities."""
    result=copy.deepcopy(state)
    if not target_xy:return result
    root=state['root_state_local'];w,x,y,z=root[3:7]
    yaw=math.atan2(2.*(w*z+x*y),1.-2.*(y*y+z*z))
    angle=target_yaw-yaw;c,s=math.cos(angle),math.sin(angle)
    def vector(v):return [c*v[0]-s*v[1],s*v[0]+c*v[1],v[2]]
    def position(p):
        v=vector([p[0]-root[0],p[1]-root[1],p[2]])
        return [v[0]+target_xy[0],v[1]+target_xy[1],v[2]]
    def quaternion(q):
        h=angle/2;ch,sh=math.cos(h),math.sin(h);w,x,y,z=q
        return [ch*w-sh*z,ch*x-sh*y,ch*y+sh*x,ch*z+sh*w]
    result['root_state_local']=position(root[:3])+quaternion(root[3:7])+vector(root[7:10])+vector(root[10:13])
    for side in ('left','right'):
        original=state['bottles'][side];b=result['bottles'][side];pose=original['pose_local_wxyz']
        b['pose_local_wxyz']=position(pose[:3])+quaternion(pose[3:7])
        b['linear_velocity_world_m_s']=vector(original['linear_velocity_world_m_s'])
        b['angular_velocity_world_rad_s']=vector(original['angular_velocity_world_rad_s'])
    result['applied_reset_transform']={'root_target_xy_m':list(target_xy),'target_yaw_rad':target_yaw,'delta_yaw_rad':angle}
    return result


def reset_reference_state(env,env_ids):
    """Isaac reset event; restore a sampled reference without inheriting success.

    Managers run reset events before clearing episode_length_buf, so checking
    that buffer for zero would incorrectly reject normal episode resets. The
    configuration binds this callback exclusively to mode='reset'.
    """
    import torch
    from dual_bottle import mdp
    if env_ids is None:env_ids=torch.arange(env.num_envs,device=env.device)
    else:env_ids=torch.as_tensor(env_ids,dtype=torch.long,device=env.device)
    if not len(env_ids):return
    if not hasattr(env,'_rsi_reference_cache'):
        data,digest=load_reference(env.cfg.rsi_reference_path)
        if digest!=env.cfg.rsi_reference_sha256:raise ValueError('RSI data changed after configuration capture')
        robot=env.scene['robot'];upper=env.action_manager.get_term('upper_body_joint_pos')
        selected=[state for state in data['states'] if state['frame_index'] in env.cfg.rsi_frame_indices]
        if not selected:raise ValueError('Selected RSI frame indices do not exist')
        for state in selected:
            if set(state['joint_position_rad'])!=set(robot.joint_names):raise ValueError('Reference and simulated robot joint names differ')
            if set(state['upper_motor_target_rad'])!=set(upper._joint_names):raise ValueError('Reference upper31 ownership differs')
        env._rsi_reference_cache=(selected,robot,upper)
        env._rsi_reset_count=0
    selected,robot,upper=env._rsi_reference_cache
    choose=torch.rand(len(env_ids),device=env.device)<env.cfg.rsi_fraction
    env_ids=env_ids[choose]
    if not len(env_ids):return
    sampled=torch.randint(len(selected),(len(env_ids),),device=env.device).cpu().tolist()
    states=[transform_reference_state(selected[index],env.cfg.rsi_reset_target_xy,env.cfg.rsi_reset_target_yaw) for index in sampled]
    q=torch.tensor([[state['joint_position_rad'][name] for name in robot.joint_names] for state in states],device=env.device)
    dq=torch.tensor([[state['joint_velocity_rad_s'][name] for name in robot.joint_names] for state in states],device=env.device)
    root=torch.tensor([state['root_state_local'] for state in states],device=env.device)
    root[:,:3]+=env.scene.env_origins[env_ids]
    robot.write_root_state_to_sim(root,env_ids=env_ids)
    robot.write_joint_state_to_sim(q,dq,env_ids=env_ids)
    for side in ('left','right'):
        rows=[state['bottles'][side] for state in states]
        bottle=torch.tensor([row['pose_local_wxyz']+row['linear_velocity_world_m_s']+row['angular_velocity_world_rad_s'] for row in rows],device=env.device)
        bottle[:,:3]+=env.scene.env_origins[env_ids]
        env.scene['bottle_'+side].write_root_state_to_sim(bottle,env_ids=env_ids)
    # Preserve the real closed-finger motor preload. Using measured q as its
    # motor target would discard the PD error that supplies gripping force.
    motor=torch.tensor([[state['upper_motor_target_rad'][name] for name in upper._joint_names] for state in states],device=env.device)
    robot.set_joint_position_target(motor,joint_ids=upper._joint_ids,env_ids=env_ids)
    mdp.reset_task_state(env,env_ids)
    mdp._state(env)['phase'][env_ids]=env.cfg.rsi_initial_phase
    # Record the distribution, not a grasp/success result; all contacts are
    # freshly recomputed during the following real physics steps.
    if not hasattr(env,'_rsi_frame_index'):
        env._rsi_frame_index=torch.full((env.num_envs,),-1,dtype=torch.long,device=env.device)
    env._rsi_frame_index[env_ids]=torch.tensor([state['frame_index'] for state in states],device=env.device)
    env._rsi_reset_count+=len(env_ids)


def initialize_reference_actor(policy,noise_std=.10):
    """New-model prior: output exact hold motor residual + .72m WBC height.

    This is model initialization, not a timed motor script or resumed policy.
    PPO subsequently learns all real actions normally.
    """
    import torch
    final=policy.actor.layers[-1]
    if final.out_features!=35:raise ValueError('Reference lift actor must output upper31+lower4')
    with torch.no_grad():
        final.weight.zero_();final.bias.zero_();final.bias[-1]=1.
        if hasattr(policy,'std'):policy.std.fill_(noise_std)
        elif hasattr(policy,'log_std'):policy.log_std.fill_(math.log(noise_std))
    return {'kind':'new_actor_reference_hold_bias','upper_raw':0.,'lower_raw':[0.,0.,0.,1.],
            'noise_std':noise_std,'learned_grasp_or_lift_claim':False}


def align_upright_reach(env):
    """Reach shaping only before grasping, and never for tipped bottles."""
    from dual_bottle import mdp
    robot,pos,quat,lin,ang,grasp,forces,goals=mdp.tensors(env)
    up=1.-2.*(quat[...,1].square()+quat[...,2].square())
    return mdp.reward_helpers.dual_reach_reward(grasp,pos,std=.25)*(mdp.update(env)['phase']==0)*(up>.94).all(1)


def tipping_penalty(env):
    """Bounded continuous upright error; positive output receives negative weight."""
    from dual_bottle import mdp
    quat=mdp.tensors(env)[2]
    up=1.-2.*(quat[...,1].square()+quat[...,2].square())
    return ((1.-up)/(1.-math.cos(math.radians(env.cfg.bottle_tip_angle_deg)))).clamp(0.,1.).mean(1)


def reset_continuation_state(env,env_ids):
    import torch
    ids=slice(None) if env_ids is None else env_ids
    # Clear the frozen teacher's previous12 actions for ALL reset origins,
    # including natural episodes that will skip reset_reference_state. AGILE
    # does not provide its own action-term reset implementation.
    lower=env.action_manager.get_term('lower_body_joint_pos')
    lower._raw_actions[ids]=0.
    lower._processed_actions[ids]=lower._policy_output_offset[ids]
    if not hasattr(env,'_continuation_tip_time'):
        env._continuation_tip_time=torch.zeros(env.num_envs,device=env.device)
    env._continuation_tip_time[slice(None) if env_ids is None else env_ids]=0.
    env._continuation_tip_last_tick=-1
    if not hasattr(env,'_continuation_release_time'):
        env._continuation_release_time=torch.zeros(env.num_envs,device=env.device)
    env._continuation_release_time[slice(None) if env_ids is None else env_ids]=0.
    env._continuation_release_last_tick=-1
    for name in ('_continuation_carry_success_time','_continuation_carry_lost_time'):
        if not hasattr(env,name):setattr(env,name,torch.zeros(env.num_envs,device=env.device))
        getattr(env,name)[slice(None) if env_ids is None else env_ids]=0.
    env._continuation_carry_last_tick=-1
    if not hasattr(env,'_rsi_frame_index'):
        env._rsi_frame_index=torch.full((env.num_envs,),-1,dtype=torch.long,device=env.device)
    env._rsi_frame_index[slice(None) if env_ids is None else env_ids]=-1


def bottle_tipped(env):
    """End sustained tipping so lying bottles cannot collect reaching reward."""
    import torch
    from dual_bottle import mdp
    if not hasattr(env,'_continuation_tip_time'):reset_continuation_state(env,None)
    tick=int(env.common_step_counter)
    if env._continuation_tip_last_tick!=tick:
        quat=mdp.tensors(env)[2]
        up=1.-2.*(quat[...,1].square()+quat[...,2].square())
        bad=(up<math.cos(math.radians(env.cfg.bottle_tip_angle_deg))).any(1)
        env._continuation_tip_time[:]=torch.where(bad,env._continuation_tip_time+env.step_dt,0.)
        env._continuation_tip_last_tick=tick
    return env._continuation_tip_time>=env.cfg.bottle_tip_grace_s


def continuation_success(env):
    """Full task additionally needs two seconds of actual released hand retreat."""
    import torch
    from dual_bottle import mdp
    state=mdp.update(env)
    if env.cfg.task_final_phase==2:return state['success']
    if env.cfg.task_final_phase==3:
        update_carry_validity(env)
        return env._continuation_carry_success_time>=.5
    if not hasattr(env,'_continuation_release_time'):reset_continuation_state(env,None)
    tick=int(env.common_step_counter)
    if env._continuation_release_last_tick!=tick:
        robot,pos,quat,lin,ang,grasp,forces,goals=mdp.tensors(env)
        flags=mdp.reward_helpers.assigned_bottle_grasp_flags(forces)
        placed=mdp.reward_helpers.dual_place_success(pos,quat,lin,ang,goals,flags,table_contact_flags=mdp.table_support(env))
        retreat=(torch.linalg.vector_norm(grasp-pos,dim=-1)>env.cfg.release_hand_clearance_m).all(1)
        condition=(state['phase']==5)&placed&retreat
        env._continuation_release_time[:]=torch.where(condition,env._continuation_release_time+env.step_dt,0.)
        env._continuation_release_last_tick=tick
    return env._continuation_release_time>=2.


def continuation_success_reward(env):return continuation_success(env).float()/env.step_dt


def update_carry_validity(env):
    import torch
    from dual_bottle import mdp
    if not hasattr(env,'_continuation_carry_success_time'):reset_continuation_state(env,None)
    tick=int(env.common_step_counter)
    if env._continuation_carry_last_tick==tick:return
    state=mdp.update(env);robot,pos,quat,lin,ang,grasp,forces,goals=mdp.tensors(env)
    grasped=mdp.reward_helpers.assigned_bottle_grasp_flags(forces).all(1)
    lifted=(pos[...,2]-env.scene.env_origins[:,None,2]>=env.cfg.bottle_rest_z+.10).all(1)
    upright=(1.-2.*(quat[...,1].square()+quat[...,2].square())>.94).all(1)
    supported=mdp.table_support(env).any(1)
    active=state['phase']==3
    valid=grasped&lifted&upright&~supported
    succeeded=active&state['route_done']&valid
    env._continuation_carry_success_time[:]=torch.where(succeeded,env._continuation_carry_success_time+env.step_dt,0.)
    lost=active&(~lifted|supported)
    env._continuation_carry_lost_time[:]=torch.where(lost,env._continuation_carry_lost_time+env.step_dt,0.)
    env._continuation_carry_last_tick=tick


def carry_payload_lost(env):
    update_carry_validity(env)
    return env._continuation_carry_lost_time>=env.cfg.carry_payload_loss_grace_s
