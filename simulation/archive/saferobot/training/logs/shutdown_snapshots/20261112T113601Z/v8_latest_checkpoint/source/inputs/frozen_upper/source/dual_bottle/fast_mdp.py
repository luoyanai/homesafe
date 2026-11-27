"""Physical-event goals for Cartesian residual skills; no motion trajectories.

Targets below are geometric task goals. They are converted to real bounded
joint motor commands by FastController, never into simulator state writes.
"""
from __future__ import annotations
import math
import torch

from . import mdp
from . import skills_carry_place as cp
from manipulation.observations import quat_apply_wxyz,quat_inverse_apply_wxyz

# Static palm orientations measured in the root frame of the real held837
# state (source control step838), not a sampled animation or future trajectory.
CANONICAL_PALM_QUAT_BODY = (
    (.9995855024702424,-.004615319345981825,.02762424086903149,-.006665087775674296),
    (.9995780474281074,.005302028262020052,.0278212578578493,.006449279597607744),
)


def _state(env):
    if not hasattr(env,'_fast_state'):
        z=lambda:torch.zeros(env.num_envs,device=env.device)
        env._fast_state={'last_tick':-1,'hold':z(),'loss_hold':z(),'ready_hold':z(),
            'walk_ready':z().bool(),'retreat':z().bool(),'approach_ready':z().bool(),'progress':z(),
            'turn_hold':z(),'turn_ready':z().bool(),'turn_waypoint':z().long(),
            'previous_potential':z(),'potential_valid':z().bool(),
            'potential_frame_valid':z().bool(),
            'potential_frame_offsets':torch.zeros((env.num_envs,2,3),device=env.device),
            'potential_frame_latched':torch.zeros((env.num_envs,2),dtype=torch.bool,device=env.device),
            'anchor':torch.zeros((env.num_envs,2,3),device=env.device),
            'place_down_bias_m':torch.zeros((env.num_envs,2),device=env.device),
            'release_authorized':torch.zeros((env.num_envs,2),dtype=torch.bool,device=env.device),
            'release_filter_reset':torch.zeros((env.num_envs,2),dtype=torch.bool,device=env.device),
            'release_hold_world':torch.zeros((env.num_envs,2,3),device=env.device),
            'place_table_load_N':torch.zeros((env.num_envs,2),device=env.device),
            'place_descent_ready':z().bool(),'alignment_hold_s':z(),'realign_count':z(),
            'carry_guard_paused':z().bool(),'carry_guard_bad_s':z(),'carry_guard_recovery_s':z(),
            'carry_guard_rebaseline':z().bool(),'carry_safe_reward':z().bool(),
            'carry_recapture_count':z(),
            'carry_no_progress_s':z(),'carry_normal_imbalance':z(),
            'curriculum_hold_s':z(),'curriculum_done':z().bool(),
            **{f'payload_reason_{name}':z().bool() for name in ('contact_loss','tilt','low_height','table_support','invalid')}}
    return env._fast_state


def reset_fast_state(env,env_ids):
    """Reset bookkeeping only; physical reset events run separately."""
    f=_state(env);common=mdp._state(env)
    ids=slice(None) if env_ids is None else env_ids
    for name,value in f.items():
        if isinstance(value,torch.Tensor):value[ids]=0
    f['last_tick']=int(env.common_step_counter)
    common['phase'][ids]={'pick':0,'carry':3,'place':4}[env.cfg.skill_name]
    common['stable'][ids]=0.;common['success'][ids]=False
    common['phase_bonus'][ids]=0.;common['grip_lost_s'][ids]=0.
    f['anchor'][ids]=mdp.tensors(env)[1][ids]
    if env.cfg.skill_name=='carry' and object_feedback_enabled(env):f['carry_guard_paused'][ids]=True
    common['last_tick']=int(env.common_step_counter)


def _quat_multiply(a,b):
    w=a[...,:1]*b[...,:1]-(a[...,1:]*b[...,1:]).sum(-1,keepdim=True)
    v=a[...,:1]*b[...,1:]+b[...,:1]*a[...,1:]+torch.linalg.cross(a[...,1:],b[...,1:],dim=-1)
    return torch.cat((w,v),-1)


def root_yaw_quaternion(robot):
    q=robot.data.root_quat_w
    yaw=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2].square()+q[:,3].square()))
    out=torch.zeros_like(q);out[:,0]=torch.cos(yaw/2);out[:,3]=torch.sin(yaw/2)
    return out


def palm_orientation_targets(env,robot):
    q=getattr(env,'_fast_canonical_palm_quat_b',None)
    if q is None:q=robot.data.root_quat_w.new_tensor(CANONICAL_PALM_QUAT_BODY)[None].expand(env.num_envs,-1,-1)
    if env.cfg.skill_name=='pick':
        early=mdp._state(env)['phase']<2
        identity=torch.zeros_like(q);identity[...,0]=1.
        q=torch.where(early[:,None,None],identity,q)
    return _quat_multiply(root_yaw_quaternion(robot)[:,None,:].expand_as(q),q)


def geometric_arm_state(shoulder,elbow,wrist,root_pos,root_quat):
    """Elbow bend from three measured link origins; straight arm is0deg.

    Joint sign conventions are deliberately absent. A positive G1 elbow joint
    coordinate is not the anatomical bend angle in its articulated geometry.
    """
    upper=elbow-shoulder;forearm=wrist-elbow
    upper_length=upper.norm(dim=-1);forearm_length=forearm.norm(dim=-1)
    finite=torch.isfinite(shoulder).all(-1)&torch.isfinite(elbow).all(-1)&torch.isfinite(wrist).all(-1)
    valid=finite&(upper_length>1.e-5)&(forearm_length>1.e-5)
    cosine=(upper*forearm).sum(-1)/(upper_length*forearm_length).clamp_min(1.e-10)
    bend=torch.rad2deg(torch.acos(torch.nan_to_num(cosine,nan=1.).clamp(-1.,1.)))
    elbow_relative=quat_inverse_apply_wxyz(root_quat[:,None,:],elbow-root_pos[:,None,:])
    valid&=torch.isfinite(elbow_relative).all(-1)
    return {'elbow_bend_degrees':bend,'elbow_relative_pelvis_m':elbow_relative,'arm_geometry_valid':valid}


def arm_geometry(env):
    robot=env.scene['robot']
    if not hasattr(env,'_fast_compact_body_ids'):
        names=[f'{side}_{part}_link' for side in ('left','right')
            for part in ('shoulder_pitch','elbow','wrist_yaw')]
        ids,actual=robot.find_bodies(names,preserve_order=True)
        if tuple(actual)!=tuple(names):raise ValueError('Fast compactness requires measured shoulder/elbow/wrist link origins')
        env._fast_compact_body_ids=ids
    points=robot.data.body_pos_w[:,env._fast_compact_body_ids].reshape(env.num_envs,2,3,3)
    return geometric_arm_state(points[:,:,0],points[:,:,1],points[:,:,2],
        robot.data.root_pos_w,robot.data.root_quat_w)


def physical_masks(env):
    """Keep real grip/lift criteria; correct compactness to actual geometry."""
    masks=dict(cp.physical_masks(env));geometry=arm_geometry(env)
    relative=masks['bottle_relative'];side_y=relative[...,1]*relative.new_tensor([1.,-1.])
    position=((relative[...,0]>=.12)&(relative[...,0]<=.43)
        &(side_y>=.08)&(side_y<=.35)&(relative[...,2]>=.13)&(relative[...,2]<=.48)).all(1)
    bend=geometry['elbow_bend_degrees'];elbow=geometry['elbow_relative_pelvis_m']
    anatomical=((bend>=env.cfg.fast_compact_min_bend_deg)&(bend<=env.cfg.fast_compact_max_bend_deg)
        &(elbow[...,1].abs()<=env.cfg.fast_compact_max_elbow_lateral_m)&geometry['arm_geometry_valid']).all(1)
    masks.update(geometry)
    masks['compact']=position&anatomical&~masks['invalid']
    return masks


def compact_arm_reward(env):
    masks=physical_masks(env)
    target=masks['bottle_relative'].new_tensor(env.cfg.fast_compact_target_body)[None]
    error=(masks['bottle_relative']-target).square().sum(-1).mean(1)
    bent=torch.exp(-((masks['elbow_bend_degrees']-100.)/50.).square()).mean(1)
    lateral=masks['elbow_relative_pelvis_m'][...,1].abs()
    close=torch.exp(-(torch.relu(lateral-.24)/.14).square()).mean(1)
    active=masks['grasped']&masks['unsupported']&~masks['invalid']&masks['arm_geometry_valid'].all(1)
    if env.cfg.skill_name=='place':active&=False
    score=torch.exp(-error/.12**2)*bent*close
    return torch.where(active,score,torch.zeros_like(score))


def compact_hand_targets(env,robot):
    q=root_yaw_quaternion(robot)[:,None,:].expand(-1,2,-1)
    target=robot.data.root_pos_w[:,None,:]+quat_apply_wxyz(q,
        q.new_tensor(env.cfg.fast_compact_target_body)[None].expand(env.num_envs,-1,-1))
    floor=env.scene.env_origins[:,None,2]+env.cfg.bottle_rest_z+.13
    target[...,2]=torch.maximum(target[...,2],floor)
    return target


def approach_hand_targets(env,robot,pos):
    q=root_yaw_quaternion(robot)
    delta=quat_apply_wxyz(q,q.new_tensor([-env.cfg.fast_approach_backoff_m,0.,env.cfg.fast_approach_clearance_m]).expand(env.num_envs,-1))
    return pos+delta[:,None,:]


def update_navigation_turn_readiness(env,common,f,robot,masks):
    """Start a large loaded turn only after measured physical settling."""
    waypoint=common['waypoint']
    changed=waypoint!=f['turn_waypoint']
    retained=masks['payload_valid']&masks['compact']
    f['turn_ready']&=~changed&retained
    f['turn_hold'][changed]=0.
    f['turn_waypoint'][:]=waypoint
    q=robot.data.root_quat_w
    yaw=torch.atan2(2.*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1.-2.*(q[:,2].square()+q[:,3].square()))
    target_yaw=q.new_tensor(env.cfg.route_waypoints)[waypoint,3]
    error=torch.atan2(torch.sin(target_yaw-yaw),torch.cos(target_yaw-yaw))
    turning=error.abs()>env.cfg.fast_navigation_turn_threshold_rad
    settled=retained&(robot.data.root_lin_vel_w[:,:2].norm(dim=-1)
        <env.cfg.fast_navigation_turn_max_base_speed_m_s)&(robot.data.root_ang_vel_w.norm(dim=-1)
        <env.cfg.fast_navigation_turn_max_base_angular_speed_rad_s)
    f['turn_hold'][:]=torch.where(turning&settled,f['turn_hold']+env.step_dt,0.)
    f['turn_ready']|=turning&(f['turn_hold']+1.e-6>=env.cfg.fast_navigation_turn_settle_hold_s)


def table_load_forces(env):
    """Signed world-up normal force exerted by the table on each bottle.

    The contact sensors are attached to the bottles and filtered to the actual
    table collider. Lateral forces and downward forces cannot count as weight
    support, unlike the legacy any-contact flag used for collision detection.
    """
    forces=torch.stack([env.scene[f'bottle_{side}_support'].data.force_matrix_w.sum(dim=(1,2))
        for side in ('left','right')],dim=1)
    if not hasattr(env,'_fast_bottle_masses_kg'):
        masses=torch.stack([env.scene[f'bottle_{side}'].root_physx_view.get_masses().reshape(env.num_envs,-1).sum(1)
            for side in ('left','right')],dim=1).to(env.device)
        if not torch.isfinite(masses).all() or (masses<=0.).any():
            raise ValueError('Fast placement requires finite positive simulated bottle masses')
        env._fast_bottle_masses_kg=masses
    gravity=abs(float(env.cfg.sim.gravity[2]))
    if gravity<=0.:raise ValueError('Fast placement requires world-down gravity')
    required=env._fast_bottle_masses_kg*gravity*env.cfg.fast_place_support_weight_fraction
    return forces[...,2],required


def active_grasp_points(env,robot,common,fallback):
    """Read the controller's real palm-frame control points without writing state."""
    offsets=getattr(getattr(env,'fast_controller',None),'active_grasp_offsets',None)
    if offsets is None:return fallback
    palms=common['palm_ids']
    return robot.data.body_pos_w[:,palms]+quat_apply_wxyz(robot.data.body_quat_w[:,palms],offsets)


def object_feedback_enabled(env):
    return getattr(env.cfg,'fast_carry_control_experiment_mode','legacy')=='object_feedback'


def carry_payload_diagnostics(env,masks):
    """Separate physical failure causes; preserve the existing composite grace."""
    return {'contact_loss':~masks['grasped'],'tilt':~masks['upright'],
        'low_height':~masks['lifted_carry'],'table_support':~masks['unsupported'],'invalid':masks['invalid']}


def update_carry_guard(env,f,masks):
    controller=getattr(env,'fast_controller',None)
    measure=getattr(controller,'measure_object_feedback',None)
    f['carry_guard_rebaseline'].zero_()
    if measure is None:
        f['carry_guard_paused'][:]=True;f['carry_guard_recovery_s'].zero_()
        return
    metrics=measure()
    tilt=metrics['tilt_rad'];slip=metrics['relative_position_error_m'].norm(dim=-1)
    speed=metrics['relative_linear_speed_m_s'];spin=metrics['relative_angular_speed_rad_s']
    axis=metrics['relative_tilt_error_rad'];valid=metrics['valid_grasp']
    capture=metrics['capture_position_error_m'].norm(dim=-1)
    feasible=metrics['feedback_safe']&(capture<=env.cfg.fast_carry_object_max_relative_shift_m)
    digits=metrics['digit_contact_flags'].all((1,2)) if env.cfg.fast_carry_guard_require_all_digits else valid.all(1)
    finite=torch.isfinite(tilt)&torch.isfinite(slip)&torch.isfinite(speed)&torch.isfinite(spin)&torch.isfinite(axis)
    bad=~digits|(~valid|~finite|~feasible|(tilt>math.radians(env.cfg.fast_carry_guard_stop_tilt_deg))
        |(slip>env.cfg.fast_carry_guard_stop_slip_m)|(axis>math.radians(env.cfg.fast_carry_guard_stop_axis_deg))
        |(speed>env.cfg.fast_carry_guard_stop_relative_speed_m_s)|(spin>env.cfg.fast_carry_guard_stop_relative_angular_speed_rad_s)).any(1)
    f['carry_guard_bad_s'][:]=torch.where(bad,f['carry_guard_bad_s']+env.step_dt,0.)
    f['carry_guard_paused']|=f['carry_guard_bad_s']+1.e-6>=env.cfg.fast_carry_guard_risk_hold_s
    small=(slip<=env.cfg.fast_carry_guard_resume_slip_m)&(speed<=env.cfg.fast_carry_guard_resume_relative_speed_m_s)&(spin<=env.cfg.fast_carry_guard_resume_relative_angular_speed_rad_s)
    recapture=feasible&(speed<=env.cfg.fast_carry_guard_recapture_relative_speed_m_s)&(spin<=env.cfg.fast_carry_guard_recapture_relative_angular_speed_rad_s)
    good=digits&(valid&finite&feasible&(tilt<=math.radians(env.cfg.fast_carry_guard_resume_tilt_deg))&(small|recapture)).all(1)
    # A stable upright regrasp can retain a new relative axis. Do not require
    # the pre-slip axis error to become zero; explicitly rebaseline it instead.
    recover=good&masks['payload_valid']&masks['compact']&masks['standing']
    f['carry_guard_recovery_s'][:]=torch.where(f['carry_guard_paused']&recover,
        f['carry_guard_recovery_s']+env.step_dt,0.)
    resume=f['carry_guard_paused']&(f['carry_guard_recovery_s']+1.e-6>=env.cfg.fast_carry_guard_resume_hold_s)
    f['carry_guard_paused'][resume]=False;f['carry_guard_rebaseline'][:]=resume
    f['carry_recapture_count']+=resume&~small.all(1)
    f['carry_safe_reward'][:]=~bad&~f['carry_guard_paused']&masks['payload_valid']&masks['compact']


def carry_hold_reward(env):
    """Reward retaining the calibrated grasp, never sliding toward a nominal point."""
    robot,pos,_,_,_,grasp,_,_=mdp.tensors(env)
    actual=active_grasp_points(env,robot,mdp._state(env),grasp)
    retained=torch.exp(-(actual-pos).square().sum(-1)/.05**2).mean(1)
    return retained*physical_masks(env)['payload_valid']


def carry_slip_penalty(env):
    robot,pos,_,_,_,grasp,_,_=mdp.tensors(env)
    actual=active_grasp_points(env,robot,mdp._state(env),grasp)
    slip=((actual-pos).norm(dim=-1)/env.cfg.fast_carry_guard_stop_slip_m).square().clamp_max(4.).mean(1)
    return slip*physical_masks(env)['payload_valid']


def carry_tilt_penalty(env):
    quat=mdp.tensors(env)[2]
    tilt=torch.acos((1.-2.*(quat[...,1].square()+quat[...,2].square())).clamp(-1.,1.))
    return (tilt/math.radians(env.cfg.fast_carry_guard_stop_tilt_deg)).square().mean(1)*physical_masks(env)['payload_valid']


def carry_normal_imbalance_penalty(env):
    """Opposing normal-force amplitude imbalance; not total wrench/friction."""
    force=mdp.tensors(env)[6]
    thumb=force[:,:,0].norm(dim=-1)
    opposing=force[:,:,1:].sum(2).norm(dim=-1)
    imbalance=(thumb-opposing).abs()/(thumb+opposing).clamp_min(1.e-6)
    return imbalance.mean(1)*physical_masks(env)['payload_valid']


def carry_idle_penalty(env):
    update(env)
    return (_state(env)['carry_no_progress_s']>=env.cfg.fast_carry_no_progress_grace_s).float()


def terminal_failure(env):
    result=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
    for name in env.termination_manager.active_terms:
        if name not in ('success','curriculum_complete') and not env.termination_manager.get_term_cfg(name).time_out:
            result|=env.termination_manager.get_term(name)
    return result.float()/max(env.step_dt,1.e-6)


def terminal_timeout(env):
    result=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
    for name in env.termination_manager.active_terms:
        if env.termination_manager.get_term_cfg(name).time_out:result|=env.termination_manager.get_term(name)
    return result.float()/max(env.step_dt,1.e-6)


def curriculum_complete(env):
    update(env)
    return _state(env)['curriculum_done'] if env.cfg.skill_name=='carry' else torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)


def curriculum_reward(env):return curriculum_complete(env).float()/max(env.step_dt,1.e-6)


def _geometric_targets(env,common,f,robot,pos,goals):
    phase=common['phase']
    if env.cfg.skill_name=='carry':return compact_hand_targets(env,robot)
    if env.cfg.skill_name=='place':
        target=goals.clone()
        target[...,2]+=f['place_down_bias_m']
        target=torch.where(f['place_descent_ready'][:,None,None],target,f['anchor'])
        target=torch.where((phase==5)[:,None,None],f['release_hold_world'],target)
        yawq=root_yaw_quaternion(robot)
        back=quat_apply_wxyz(yawq,yawq.new_tensor([-.14,0.,.07]).expand(env.num_envs,-1))
        return torch.where(f['retreat'][:,None,None],target+back[:,None,:],target)
    lifted=f['anchor'].clone()
    lifted[...,2]=torch.maximum(lifted[...,2],env.scene.env_origins[:,None,2]+env.cfg.bottle_rest_z+.14)
    # Keep the table goal fixed while fingers contact and compress the bottle.
    # Following its contact-driven displacement would create a pushing loop.
    target=torch.where((phase>=2)[:,None,None],lifted,f['anchor'])
    approaching=(phase==0)&~f['approach_ready']
    target=torch.where(approaching[:,None,None],approach_hand_targets(env,robot,f['anchor']),target)
    return torch.where((phase>=3)[:,None,None],compact_hand_targets(env,robot),target)


def update(env):
    f=_state(env);common=mdp._state(env);tick=int(env.common_step_counter)
    if f['last_tick']==tick:return common
    f['last_tick']=tick;common['last_tick']=tick
    common['phase_bonus'].zero_();common['route_bonus'].zero_();common['progress'].zero_()
    robot,pos,quat,lin,ang,grasp,forces,goals=mdp.tensors(env)
    masks=physical_masks(env)
    phase=common['phase'].clone()
    advance=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
    if env.cfg.skill_name=='pick':
        near=(torch.linalg.vector_norm(grasp-f['anchor'],dim=-1)<env.cfg.fast_close_distance_m).all(1)
        palm_actual=robot.data.body_quat_w[:,common['palm_ids']]
        orientation=(palm_actual*palm_orientation_targets(env,robot)).sum(-1).abs()
        oriented=(orientation>math.cos(math.radians(12.)/2)).all(1)
        pretarget=approach_hand_targets(env,robot,f['anchor'])
        safe_near=(torch.linalg.vector_norm(grasp-pretarget,dim=-1)<env.cfg.fast_approach_distance_m).all(1)
        approach_switch=(phase==0)&~f['approach_ready']&safe_near&oriented&masks['upright']
        f['approach_ready']|=approach_switch
        f['potential_valid'][approach_switch]=False
        valid=masks['grasped']&masks['upright']&masks['unsupported']&~masks['invalid']
        preload=getattr(getattr(env,'fast_controller',None),'closed_preload_ready',None)
        if preload is None:preload=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
        elif preload.shape!=(env.num_envs,) or preload.dtype!=torch.bool:
            raise ValueError('Fast controller closed_preload_ready must be bool[num_envs]')
        condition=((phase==0)&f['approach_ready']&near&oriented&masks['upright']
            |(phase==1)&masks['grasped']&masks['upright']&preload
            |(phase==2)&valid&masks['lifted']
            |(phase==3)&valid&masks['lifted']&masks['compact']&masks['standing'])
        f['hold'][:]=torch.where(condition,f['hold']+env.step_dt,0.)
        required=f['hold'].new_tensor([.08,.30,.50,.50,.50,.50])[phase]
        advance=condition&(f['hold']+1.e-6>=required)&(phase<3)
        starting_lift=advance&(phase==1)
        f['anchor'][starting_lift]=pos[starting_lift]
        common['phase'][advance]+=1;common['phase_bonus'][advance]=1.
        f['hold'][advance]=0.
        common['success'][:]=(phase==3)&condition&(f['hold']+1.e-6>=.50)
        # Leaving the support is the purpose of stage2, so table contact here
        # cannot itself mean a lost payload. Stage3 already proved a lift and
        # must retain real unsupported payload height while retracting.
        retained=masks['grasped']&masks['upright']&~masks['invalid']
        carried=retained&masks['unsupported']&masks['lifted_carry']
        lost=((phase==2)&~retained)|((phase>=3)&~carried)
    elif env.cfg.skill_name=='carry':
        common['phase'][:]=3
        reasons=carry_payload_diagnostics(env,masks)
        for name,value in reasons.items():f['payload_reason_'+name][:]=value
        if object_feedback_enabled(env):update_carry_guard(env,f,masks)
        else:
            actual=active_grasp_points(env,robot,common,grasp)
            slip=(actual-pos).norm(dim=-1).amax(1)
            up=1.-2.*(quat[...,1].square()+quat[...,2].square())
            f['carry_safe_reward'][:]=masks['payload_valid']&masks['compact']&(slip<=env.cfg.fast_carry_guard_stop_slip_m)&(up>=math.cos(math.radians(env.cfg.fast_carry_guard_stop_tilt_deg))).all(1)
        ready=masks['payload_valid']&masks['compact']&masks['standing']
        f['ready_hold'][:]=torch.where(ready,f['ready_hold']+env.step_dt,0.)
        f['walk_ready']|=f['ready_hold']+1.e-6>=env.cfg.fast_carry_ready_hold_s
        navigation_safe=masks['payload_valid']&masks['compact']
        if object_feedback_enabled(env):navigation_safe&=~f['carry_guard_paused']
        mdp.navigation_state(env,common,robot,navigation_safe)
        thumb=forces[:,:,0].norm(dim=-1);opposing=forces[:,:,1:].sum(2).norm(dim=-1)
        f['carry_normal_imbalance'][:]=((thumb-opposing).abs()/(thumb+opposing).clamp_min(1.e-6)).mean(1)
        opportunity=f['carry_safe_reward']&f['walk_ready']&~common['route_done']&(env.cfg.fast_carry_curriculum_mode!='hold')
        stalled=opportunity&(common['progress']<=1.e-5)
        f['carry_no_progress_s'][:]=torch.where(stalled,f['carry_no_progress_s']+env.step_dt,0.)
        update_navigation_turn_readiness(env,common,f,robot,masks)
        condition=common['route_done']&masks['payload_valid']&masks['compact']&masks['standing']
        if object_feedback_enabled(env):condition&=~f['carry_guard_paused']
        f['hold'][:]=torch.where(condition,f['hold']+env.step_dt,0.)
        mode=env.cfg.fast_carry_curriculum_mode
        common['success'][:]=(mode=='full_route')&condition&(f['hold']+1.e-6>=.50)
        held=masks['payload_valid']&masks['compact']&masks['standing']
        if object_feedback_enabled(env):held&=~f['carry_guard_paused']
        f['curriculum_hold_s'][:]=torch.where(held,f['curriculum_hold_s']+env.step_dt,0.)
        f['curriculum_done'][:]=((mode=='hold')&(f['curriculum_hold_s']+1.e-6>=env.cfg.fast_carry_curriculum_hold_s)
            |(mode in ('straight','turn'))&condition&(f['hold']+1.e-6>=.50))
        lost=~masks['payload_valid']
    else:
        placed=cp.placement_masks(env)
        load,required=table_load_forces(env)
        f['place_table_load_N'][:]=load
        f['release_filter_reset'].zero_()
        actual_grasp=active_grasp_points(env,robot,common,grasp)
        up_cos=1.-2.*(quat[...,1].square()+quat[...,2].square())
        upright_each=up_cos>=math.cos(math.radians(env.cfg.fast_place_align_max_tilt_deg))
        angular_slow=torch.linalg.vector_norm(ang,dim=-1)<env.cfg.fast_place_align_max_angular_speed_rad_s
        active_place=phase==4
        # If a held bottle tips during descent, first lift the real control
        # point clear of the table. Rotation resumes only after losing support.
        retry=active_place&f['place_descent_ready']&~upright_each.all(1)
        f['anchor'][retry]=actual_grasp[retry]
        f['anchor'][retry,:,2]+=env.cfg.fast_place_realign_lift_m
        f['place_descent_ready'][retry]=False
        f['place_down_bias_m'][retry]=0.
        f['alignment_hold_s'][retry]=0.
        f['realign_count'][retry]+=1.
        clear=~placed['support_flags'].any(1)
        raised=(actual_grasp[...,2]>=f['anchor'][...,2]-env.cfg.fast_place_align_height_tolerance_m).all(1)
        aligned=active_place&~f['place_descent_ready']&clear&raised&upright_each.all(1)&angular_slow.all(1)&masks['grasped']&~masks['invalid']
        f['alignment_hold_s'][:]=torch.where(aligned,f['alignment_hold_s']+env.step_dt,0.)
        begin_descent=aligned&(f['alignment_hold_s']+1.e-6>=env.cfg.fast_place_align_hold_s)
        f['place_descent_ready']|=begin_descent
        f['potential_valid'][retry|begin_descent]=False
        weight_supported=torch.isfinite(load)&(load>=required)
        # Small compliant goal pressure transfers weight to the real tabletop.
        # It changes only the commanded Cartesian goal, never physical state.
        touching=torch.isfinite(load)&(load>.2)
        near_surface=(pos[...,2]-goals[...,2]).abs()<=env.cfg.fast_place_load_transfer_height_tolerance_m
        bias_active=active_place[:,None]&f['place_descent_ready'][:,None]&(touching|near_surface)&~weight_supported&placed['nearby'][:,None]&upright_each&angular_slow
        f['place_down_bias_m'][:]=torch.where(bias_active,
            (f['place_down_bias_m']-env.cfg.fast_place_down_bias_speed_m_s*env.step_dt).clamp_min(-env.cfg.fast_place_max_down_bias_m),
            f['place_down_bias_m'])
        supported=f['place_descent_ready']&placed['nearby']&weight_supported.all(1)&upright_each.all(1)&angular_slow.all(1)&~masks['invalid']
        f['hold'][:]=torch.where((phase==4)&supported,f['hold']+env.step_dt,0.)
        advance=(phase==4)&supported&(f['hold']+1.e-6>=env.cfg.fast_place_support_hold_s)
        f['release_hold_world'][advance]=actual_grasp[advance]
        f['release_authorized'][advance]=True
        f['release_filter_reset'][advance]=True
        common['phase'][advance]=5;common['phase_bonus'][advance]=1.
        open_preload=getattr(getattr(env,'fast_controller',None),'open_preload_ready',None)
        if open_preload is None:open_preload=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
        elif open_preload.shape!=(env.num_envs,) or open_preload.dtype!=torch.bool:
            raise ValueError('Fast controller open_preload_ready must be bool[num_envs]')
        starting_retreat=(common['phase']==5)&placed['released']&open_preload&~f['retreat']
        f['retreat']|=starting_retreat
        f['potential_valid'][starting_retreat]=False
        succeeded=(common['phase']==5)&f['retreat']&open_preload&placed['placed_released']&masks['standing']&~masks['invalid']
        # Use a separate timer because the stage4 support dwell is not a
        # placement success window and must never count toward the2s hold.
        if 'release_hold' not in f:f['release_hold']=torch.zeros_like(f['hold'])
        f['release_hold'][:]=torch.where(succeeded,f['release_hold']+env.step_dt,0.)
        common['success'][:]=succeeded&(f['release_hold']+1.e-6>=2.)
        lost=(phase==4)&(~placed['grasp_flags']&~placed['support_flags']).any(1)
    f['loss_hold'][:]=torch.where(lost,f['loss_hold']+env.step_dt,0.)
    common['grip_lost_s'][:]=f['loss_hold']
    common['stable'][:]=f.get('release_hold',f['hold']) if env.cfg.skill_name=='place' else f['hold']
    # Potential differences reward actual reduction of task-goal error. Reset
    # and physical phase changes have no spurious target-jump reward.
    target=_geometric_targets(env,common,f,robot,pos,goals)
    controller=getattr(env,'fast_controller',None)
    offsets=getattr(controller,'active_grasp_offsets',torch.zeros_like(f['potential_frame_offsets']))
    latched=getattr(controller,'grasp_latched',torch.zeros_like(f['potential_frame_latched']))
    changed=~f['potential_frame_valid']|((offsets-f['potential_frame_offsets']).abs().amax((1,2))>1.e-7)
    changed|=(latched!=f['potential_frame_latched']).any(1)|f['carry_guard_rebaseline']
    f['potential_valid'][changed]=False
    actual=active_grasp_points(env,robot,common,grasp)
    potential=-torch.linalg.vector_norm(actual-target,dim=-1).mean(1)
    same_phase=phase==common['phase']
    f['progress'][:]=torch.where(f['potential_valid']&same_phase,
        (potential-f['previous_potential']).clamp(-.03,.03)/max(env.step_dt,1.e-6),0.)
    f['previous_potential'][:]=potential;f['potential_valid'][:]=True
    f['potential_frame_offsets'][:]=offsets;f['potential_frame_latched'][:]=latched;f['potential_frame_valid'][:]=True
    if env.cfg.skill_name!='carry':common['nav_observation'].zero_()
    return common


def get_targets(env):
    common=update(env);f=_state(env)
    robot,pos,quat,lin,ang,grasp,forces,goals=mdp.tensors(env)
    masks=physical_masks(env)
    phase=common['phase']
    grip=torch.ones((env.num_envs,2),device=env.device)
    release_allowed=torch.zeros((env.num_envs,2),dtype=torch.bool,device=env.device)
    assigned=mdp.reward_helpers.assigned_bottle_grasp_flags(forces)
    upright_each=(1.-2.*(quat[...,1].square()+quat[...,2].square()))>.94
    if env.cfg.skill_name=='pick':
        preload=getattr(getattr(env,'fast_controller',None),'closed_preload_ready',None)
        if preload is None:preload=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
        elif preload.shape!=(env.num_envs,) or preload.dtype!=torch.bool:
            raise ValueError('Fast controller closed_preload_ready must be bool[num_envs]')
        # A physically secure table-supported grasp is the right time to
        # calibrate the contact frame, before moving the bottle upward.
        latch_allowed=assigned&upright_each&(phase>=2)[:,None]&preload[:,None]
    else:
        latch_allowed=assigned&upright_each&~mdp.table_support(env)
    if env.cfg.skill_name=='pick':grip[:]=((phase>=1).float())[:,None]
    elif env.cfg.skill_name=='place':
        # Once real load transfer was sustained, brief contact noise must not
        # close a hand again while it is releasing a supported bottle.
        release_allowed=f['release_authorized']&(phase==5)[:,None]
        release=release_allowed
        grip=torch.where(release,torch.zeros_like(grip),grip)
    lower=torch.zeros((env.num_envs,4),device=env.device);lower[:,3]=1.
    allowed=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
    if env.cfg.skill_name=='carry':
        allowed=f['walk_ready']&masks['payload_valid']&masks['compact']&~common['route_done']
        if env.cfg.fast_carry_curriculum_mode=='hold':allowed&=False
        if object_feedback_enabled(env):allowed&=~f['carry_guard_paused']
        nav=common['nav_observation']
        error=torch.atan2(nav[:,3],nav[:,4])
        c=torch.cos(error);sn=torch.sin(error)
        # Cross-track error must be measured relative to the route heading.
        # A far forward goal expressed in the current body frame otherwise
        # turns a few degrees of yaw into a false lateral position error.
        position=torch.stack((c*nav[:,0]+sn*nav[:,1],
            -sn*nav[:,0]+c*nav[:,1]),-1)
        velocity=position*env.cfg.fast_navigation_position_gain
        tolerance=velocity.new_tensor(env.cfg.route_waypoint_position_tolerance_m)[common['waypoint']]
        correcting=position.abs()>tolerance[:,None]*.5
        speed=velocity.abs().clamp_min(env.cfg.fast_navigation_position_min_speed_m_s)
        velocity=torch.where(correcting,velocity.sign()*speed,0.)
        corridor=common['waypoint']==6
        # Root sway is measured rather than guessed from a future animation.
        # The corridor is world-east at heading0; damp actual world-y motion
        # and avoid the minimum-speed position floor used in open space.
        lateral=(position[:,1]*env.cfg.fast_navigation_position_gain
            -robot.data.root_lin_vel_w[:,1]*env.cfg.fast_navigation_corridor_lateral_velocity_damping)
        lateral=lateral.clamp(-env.cfg.fast_navigation_corridor_lateral_speed_cap_m_s,
            env.cfg.fast_navigation_corridor_lateral_speed_cap_m_s)
        velocity[:,1]=torch.where(corridor,lateral,velocity[:,1])
        velocity[:,0]=torch.where(corridor,velocity[:,0].clamp(
            -env.cfg.fast_navigation_corridor_forward_speed_m_s,
            env.cfg.fast_navigation_corridor_forward_speed_m_s),velocity[:,0])
        aligned=(position[:,1].abs()<=env.cfg.fast_navigation_corridor_lateral_tolerance_m
            )&(error.abs()<=env.cfg.fast_navigation_corridor_yaw_tolerance_rad)
        velocity[:,0]*=(~corridor|aligned)
        body_velocity=torch.stack((c*velocity[:,0]-sn*velocity[:,1],
            sn*velocity[:,0]+c*velocity[:,1]),-1)
        speed=body_velocity.norm(dim=-1).clamp_min(env.cfg.fast_navigation_translation_speed_cap_m_s)
        body_velocity*= (env.cfg.fast_navigation_translation_speed_cap_m_s/speed)[:,None]
        lower[:,:2]=(body_velocity/lower.new_tensor([.35,.20])).clamp(-1.,1.)
        lower[:,2]=(error*env.cfg.fast_navigation_yaw_gain/.60).clamp(-1.,1.)
        turning=error.abs()>env.cfg.fast_navigation_turn_threshold_rad
        allowed&=~turning|f['turn_ready']
        # The loaded AGILE controller was measured to step and rotate with a
        # side velocity; pure yaw from stand did not keep turning. Position
        # feedback resumes as actual heading approaches the geometric goal.
        lower[:,0]=torch.where(turning,0.,lower[:,0])
        lower[:,1]=torch.where(turning,
            error.sign()*env.cfg.fast_navigation_turn_side_speed_m_s/.20,lower[:,1])
        lower[:,:3]*=allowed[:,None]
    result={'hand_targets_world':_geometric_targets(env,common,f,robot,pos,goals),
        'palm_quat_world':palm_orientation_targets(env,robot),'grip_prior':grip,
        'lower_command_normalized':lower,'walk_allowed':allowed,'release_allowed':release_allowed,
        'release_finger_forces_world':forces,
        'place_align_bottle_upright':(phase==4)[:,None]&assigned&~mdp.table_support(env) if env.cfg.skill_name=='place' else torch.zeros_like(release_allowed),
        'place_hold_palm_orientation':(phase==5)[:,None].expand_as(release_allowed) if env.cfg.skill_name=='place' else torch.zeros_like(release_allowed),
        'latch_allowed':latch_allowed,'grasp_latch_allowed':latch_allowed.all(1),
        'target_filter_reset':f['release_filter_reset'] if env.cfg.skill_name=='place' else torch.zeros_like(release_allowed)}
    if env.cfg.skill_name=='carry' and object_feedback_enabled(env):
        corridor=common['waypoint']==6
        limits=lower.new_tensor(env.cfg.fast_carry_lower_velocity_limits).expand(env.num_envs,-1).clone()
        limits[corridor,:2]=limits.new_tensor([env.cfg.fast_navigation_corridor_forward_speed_m_s,
            env.cfg.fast_navigation_corridor_lateral_speed_cap_m_s])
        result.update(object_feedback_recovery=f['carry_guard_paused'],
            object_feedback_rebaseline=f['carry_guard_rebaseline'],lower_velocity_limits=limits,
            lower_planar_speed_limit=torch.where(corridor,lower.new_tensor(env.cfg.fast_carry_corridor_planar_speed_limit_m_s),lower.new_tensor(env.cfg.fast_navigation_translation_speed_cap_m_s)),
            lower_acceleration_limits=lower.new_tensor(env.cfg.fast_carry_lower_acceleration_limits).expand(env.num_envs,-1))
    return result


def observe_task(env):
    robot,pos,quat,lin,_,grasp,forces,goals=mdp.tensors(env)
    common=update(env)
    features=mdp.relative_bottle_features(robot.data.root_pos_w,robot.data.root_quat_w,grasp,pos,quat,lin,goals)
    return torch.cat((features,torch.nn.functional.one_hot(common['phase'],6).float(),
        mdp.reward_helpers.assigned_bottle_grasp_flags(forces).float(),common['nav_observation']),-1)


def task_progress(env):
    update(env);return _state(env)['progress']


def navigation_progress(env):
    common=update(env)
    return (common['progress']+.25*common['route_bonus'])*_state(env)['carry_safe_reward']/max(env.step_dt,1.e-6)


def phase_progress(env):return update(env)['phase_bonus']/max(env.step_dt,1.e-6)
def success(env):return update(env)['success']
def success_reward(env):return success(env).float()/max(env.step_dt,1.e-6)
def payload_lost(env):update(env);return _state(env)['loss_hold']>=env.cfg.carry_payload_loss_grace_s


def residual_l2(env):
    action=getattr(env,'_fast_last_policy_action',None)
    if action is None:return torch.zeros(env.num_envs,device=env.device)
    return action.square().sum(1)
