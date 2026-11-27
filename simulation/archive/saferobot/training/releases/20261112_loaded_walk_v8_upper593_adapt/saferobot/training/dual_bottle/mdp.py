"""Isaac Lab tensor adapters for real two-object contact and phase rewards."""
import math
import torch
import isaaclab.envs.mdp as base_mdp
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from manipulation import rewards as reward_helpers
from manipulation.observations import relative_bottle_features

SIDES=('left','right')


def reset_upper_seed(env,env_ids):
    values=env.cfg.upper_init_seed
    if not values:return
    robot=env.scene['robot']
    if env_ids is None:env_ids=torch.arange(env.num_envs,device=env.device)
    names=list(values)
    indices,actual=robot.find_joints(names,preserve_order=True)
    targets=torch.tensor([values[name] for name in actual],device=env.device).expand(len(env_ids),-1)
    robot.write_joint_state_to_sim(targets,torch.zeros_like(targets),joint_ids=indices,env_ids=env_ids)
    robot.set_joint_position_target(targets,joint_ids=indices,env_ids=env_ids)


def _state(env):
    if not hasattr(env,'_dual_bottle_state'):
        n=env.num_envs;dev=env.device
        robot=env.scene['robot']
        ids=[]
        for side in SIDES:
            matches,_=robot.find_bodies(f'{side}_hand_palm_link')
            if not matches:raise RuntimeError(f'Missing {side} hand palm body')
            ids.append(matches[0])
        env._dual_bottle_state={'phase':torch.zeros(n,dtype=torch.long,device=dev),
            'stable':torch.zeros(n,device=dev),'phase_bonus':torch.zeros(n,device=dev),
            'success':torch.zeros(n,dtype=torch.bool,device=dev),
            'last_tick':-1,'palm_ids':ids,'previous_distance':torch.zeros(n,device=dev),
            'progress':torch.zeros(n,device=dev),
            'waypoint':torch.zeros(n,dtype=torch.long,device=dev),
            'waypoint_stable':torch.zeros(n,device=dev),'grip_lost_s':torch.zeros(n,device=dev),
            'route_done':torch.zeros(n,dtype=torch.bool,device=dev),
            'route_bonus':torch.zeros(n,device=dev),'nav_observation':torch.zeros((n,5),device=dev)}
    return env._dual_bottle_state


def reset_task_state(env,env_ids):
    s=_state(env)
    if env_ids is None:env_ids=slice(None)
    for name in ['phase','stable','phase_bonus','success','previous_distance','progress',
                 'waypoint','waypoint_stable','grip_lost_s','route_done','route_bonus','nav_observation']:
        s[name][env_ids]=0
    # Physics for this tick has already been accounted for. A subset reset is
    # followed by observations in the same tick; marking it unprocessed would
    # advance every other environment's timers a second time.
    s['last_tick']=int(env.common_step_counter)


def tensors(env):
    s=_state(env);robot=env.scene['robot']
    b=[env.scene['bottle_left'],env.scene['bottle_right']]
    pos=torch.stack([o.data.root_pos_w for o in b],1)
    quat=torch.stack([o.data.root_quat_w for o in b],1)
    lin=torch.stack([o.data.root_lin_vel_w for o in b],1)
    ang=torch.stack([o.data.root_ang_vel_w for o in b],1)
    palm=robot.data.body_pos_w[:,s['palm_ids']]
    palmq=robot.data.body_quat_w[:,s['palm_ids']]
    # Match StandardG1Kinematics' bottle centre between opposing Dex3 fingers,
    # with enough palm-surface clearance for the 64 mm bottle diameter.
    offset=torch.tensor([env.cfg.grasp_offsets_palm_m[side] for side in SIDES],
                        dtype=palm.dtype,device=env.device)[None].expand_as(palm)
    grasp=palm+quat_apply(palmq,offset)
    forces=[]
    for side in SIDES:
        finger=[]
        for digit in ['thumb','index','middle']:
            sensor=env.scene[f'{side}_{digit}_contact']
            matrix=sensor.data.force_matrix_w
            if matrix is None:raise RuntimeError('Assigned-bottle filtered contact force is unavailable')
            finger.append(matrix.sum(dim=(1,2)))
        forces.append(torch.stack(finger,1))
    forces=torch.stack(forces,1)
    origins=env.scene.env_origins
    goals=origins[:,None,:]+torch.tensor(env.cfg.place_goals,device=env.device)[None,:,:]
    return robot,pos,quat,lin,ang,grasp,forces,goals


def table_support(env):
    from manipulation.rewards import table_support_flags
    forces=torch.stack([env.scene[f'bottle_{side}_support'].data.force_matrix_w.sum(dim=(1,2))
                        for side in SIDES],1)
    return table_support_flags(forces)


def navigation_state(env,s,robot,grasped):
    s['route_bonus'].zero_();s['nav_observation'].zero_()
    if env.cfg.stage==0:return
    waypoints=torch.tensor(env.cfg.route_waypoints,device=env.device)
    target=waypoints[s['waypoint']]
    goal=target[:,:3]+env.scene.env_origins
    relative=quat_apply_inverse(robot.data.root_quat_w,goal-robot.data.root_pos_w)
    forward=quat_apply(robot.data.root_quat_w,torch.tensor([1.,0.,0.],device=env.device).expand(env.num_envs,-1))
    yaw=torch.atan2(forward[:,1],forward[:,0])
    if getattr(env.cfg,'route_navigation_yaw_only',False):
        # Walking goals concern the floor plane. Root pitch/roll and a target
        # height difference must not create a spurious lateral position error.
        delta=goal-robot.data.root_pos_w
        c=torch.cos(yaw);sn=torch.sin(yaw)
        relative=torch.stack((c*delta[:,0]+sn*delta[:,1],
            -sn*delta[:,0]+c*delta[:,1],delta[:,2]),-1)
    error=torch.atan2(torch.sin(target[:,3]-yaw),torch.cos(target[:,3]-yaw))
    distance=torch.linalg.vector_norm(relative[:,:2],dim=-1)
    active=s['phase']==3
    s['nav_observation'][:, :3]=relative*active[:,None]
    s['nav_observation'][:, 3]=torch.sin(error)*active
    s['nav_observation'][:, 4]=torch.cos(error)*active
    potential=distance+.10*error.abs()
    s['progress'][:]=torch.where((s['previous_distance']>0)&active,
        (s['previous_distance']-potential).clamp(-.025,.025),0)
    s['previous_distance'][:]=torch.where(active,potential,0)
    position_tolerance=torch.as_tensor(getattr(env.cfg,'route_waypoint_position_tolerance_m',.085),device=env.device)
    yaw_tolerance=torch.as_tensor(getattr(env.cfg,'route_waypoint_yaw_tolerance_rad',.20),device=env.device)
    if position_tolerance.ndim:position_tolerance=position_tolerance[s['waypoint']]
    if yaw_tolerance.ndim:yaw_tolerance=yaw_tolerance[s['waypoint']]
    reached=active&grasped&(distance<position_tolerance)&(error.abs()<yaw_tolerance)
    s['waypoint_stable'][:]=torch.where(reached,s['waypoint_stable']+env.step_dt,0)
    advance=(s['waypoint_stable']>=.12)&~s['route_done']
    final=advance&(s['waypoint']==len(waypoints)-1)
    s['route_done'][final]=True
    increment=advance&~final
    s['waypoint'][increment]+=1
    s['waypoint_stable'][advance]=0;s['previous_distance'][advance]=0
    s['route_bonus'][advance]=1


def update(env):
    s=_state(env);tick=int(env.common_step_counter)
    if s['last_tick']==tick:return s
    s['last_tick']=tick;s['phase_bonus'].zero_();s['progress'].zero_()
    robot,pos,quat,lin,ang,grasp,forces,goals=tensors(env)
    flags=reward_helpers.assigned_bottle_grasp_flags(forces)
    near=(torch.linalg.vector_norm(grasp-pos,dim=-1)<.08).all(1)
    grasped=flags.all(1)
    lifted=(pos[...,2]>env.cfg.bottle_rest_z+.10).all(1)
    up=torch.zeros_like(pos);up[...,2]=1
    upright=(quat_apply(quat,up)[...,2]>.94).all(1)
    navigation_state(env,s,robot,grasped)
    s['grip_lost_s'][:]=torch.where((s['phase']>=2)&(s['phase']<=4)&~grasped,s['grip_lost_s']+env.step_dt,0)
    placed=(torch.linalg.vector_norm(pos[...,:2]-goals[...,:2],dim=-1)<.06).all(1)&((pos[...,2]-goals[...,2]).abs()<.035).all(1)
    released=reward_helpers.dual_place_success(pos,quat,lin,ang,goals,flags,table_contact_flags=table_support(env))
    condition=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
    for phase,predicate in enumerate([near,grasped,lifted&grasped&upright,s['route_done']&grasped,placed,released]):
        condition|=(s['phase']==phase)&predicate
    s['stable'][:]=torch.where(condition,s['stable']+env.step_dt,0)
    required=torch.where(s['phase']==5,2.,.20)
    advance=(s['stable']>=required)&(s['phase']<env.cfg.task_final_phase)
    s['phase_bonus'][advance]=1;s['phase'][advance]+=1;s['stable'][advance]=0
    if env.cfg.stage==3:
        # Opposite-side placement curriculum: no route is needed in this reset
        # distribution. Bottles still must be physically grasped/lifted first.
        skip=s['phase']==3;s['phase'][skip]=4
    # The initial curriculum genuinely succeeds after both bottles are held
    # above the table; full delivery requires release and stable placement.
    if env.cfg.task_final_phase==2:
        s['success'][:]=(s['phase']==2)&lifted&grasped&upright&(s['stable']>=.5)
    elif env.cfg.task_final_phase==3:
        s['success'][:]=(s['phase']==3)&s['route_done']&grasped&upright&(s['stable']>=.5)
    else:
        s['success'][:]=(s['phase']==5)&released&(s['stable']>=2.)
    return s


def observe_task(env):
    robot,pos,quat,lin,ang,grasp,forces,goals=tensors(env)
    s=update(env)
    features=relative_bottle_features(robot.data.root_pos_w,robot.data.root_quat_w,grasp,pos,quat,lin,goals)
    phase=torch.nn.functional.one_hot(s['phase'],6).float()
    contact=reward_helpers.assigned_bottle_grasp_flags(forces).float()
    return torch.cat([features,phase,contact,s['nav_observation']],dim=-1)


def reach(env):
    _,pos,_,_,_,grasp,_,_=tensors(env)
    return reward_helpers.dual_reach_reward(grasp,pos,std=.25)


def grasp(env):
    *_,forces,_=tensors(env)
    return reward_helpers.assigned_bottle_grasp_flags(forces).float().mean(1)


def lift(env):
    _,pos,_,_,_,_,forces,_=tensors(env)
    z=torch.full_like(pos[...,2],env.cfg.bottle_rest_z)
    return reward_helpers.dual_grasp_lift_reward(forces,pos,z)+reward_helpers.dual_lift_reward(pos,z)*reward_helpers.assigned_bottle_grasp_flags(forces).float().mean(1)


def upright(env):
    return reward_helpers.bottle_upright_reward(tensors(env)[2])


def carry(env):
    _,pos,quat,_,_,grasp,forces,_=tensors(env)
    return reward_helpers.bottle_carry_reward(grasp,pos,quat,forces)*(update(env)['phase']==3)


def navigation(env):
    s=update(env)
    return s['progress']*(s['phase']==3)/max(env.step_dt,1e-6)


def place(env):
    _,pos,_,_,_,_,_,goals=tensors(env)
    return reward_helpers.dual_place_reward(pos,goals)*(update(env)['phase']>=4)


def phase_progress(env):
    s=update(env)
    return (s['phase_bonus']+.25*s['route_bonus'])/env.step_dt
def success_reward(env):return update(env)['success'].float()/env.step_dt
def success(env):return update(env)['success']


def fallen_or_dropped(env):
    robot,pos,*_=tensors(env)
    height=robot.data.root_pos_w[:,2]-env.scene.env_origins[:,2]
    tilt=robot.data.projected_gravity_b[:,2]>-math.cos(math.radians(55))
    dropped=(pos[...,2]-env.scene.env_origins[:,None,2]<.35).any(1)
    finite=torch.isfinite(robot.data.root_state_w).all(1)&torch.isfinite(pos).all((1,2))
    return (height<.45)|tilt|dropped|~finite


def base_fallen(env):
    robot=env.scene['robot']
    return ((robot.data.root_pos_w[:,2]-env.scene.env_origins[:,2]<.45)
            |(robot.data.projected_gravity_b[:,2]>-math.cos(math.radians(55))))


def bottle_dropped(env):
    pos=tensors(env)[1]
    return (pos[...,2]-env.scene.env_origins[:,None,2]<.35).any(1)


def grip_lost(env):return update(env)['grip_lost_s']>.30


def invalid_state(env):
    return ~torch.isfinite(env.scene['robot'].data.root_state_w).all(1)


def illegal_contact(env):
    sensor=env.scene['body_contacts']
    names=sensor.body_names
    indices=[i for i,name in enumerate(names) if 'ankle' not in name and 'hand' not in name]
    if not indices:return torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
    forces=sensor.data.net_forces_w
    magnitudes=torch.linalg.vector_norm(forces,dim=-1)
    forbidden=(magnitudes[:,indices]>40.).any(1)
    if getattr(env.cfg,'contact_debug',False):
        # Termination terms are computed before ManagerBasedRLEnv auto-resets.
        # Retain the physical event here: inspecting contact buffers after
        # env.step() would often observe freshly-reset zeros instead.
        if not hasattr(env,'_dual_contact_debug'):
            env._dual_contact_debug={
                'body_names':list(names),'forbidden_body_names':[names[i] for i in indices],
                'maximum_force_n':torch.zeros(len(names),device=env.device),
                'events':[],'event_count':0,'force_history':[],
                'threshold_n':40.,'signal':'net_forces_w (includes unfiltered contacts)',
            }
        debug=env._dual_contact_debug
        debug['maximum_force_n']=torch.maximum(debug['maximum_force_n'],magnitudes.amax(0))
        debug['event_count']+=int(forbidden.sum())
        if getattr(env.cfg,'contact_debug_record_history',False):
            debug['force_history'].append({'step':int(env.common_step_counter),
                'time_s':int(env.common_step_counter)*env.step_dt,
                'net_force_magnitudes_n':magnitudes.detach().cpu().tolist(),
                'root_positions_world_m':env.scene['robot'].data.root_pos_w.detach().cpu().tolist(),
                'forbidden_contact_detected':forbidden.detach().cpu().tolist()})
        remaining=max(0,env.cfg.contact_debug_max_events-len(debug['events']))
        robot=env.scene['robot']
        body_ids={name:i for i,name in enumerate(robot.body_names)}
        for env_id in torch.nonzero(forbidden).flatten()[:remaining].tolist():
            violating=[i for i in indices if magnitudes[env_id,i]>40.]
            ordered=sorted(violating,key=lambda i:float(magnitudes[env_id,i]),reverse=True)
            bodies=[]
            for i in ordered:
                name=names[i];j=body_ids.get(name)
                bodies.append({'name':name,'force_n':float(magnitudes[env_id,i]),
                    'force_world_n':forces[env_id,i].detach().cpu().tolist(),
                    'position_world_m':None if j is None else robot.data.body_pos_w[env_id,j].detach().cpu().tolist(),
                    'quaternion_wxyz':None if j is None else robot.data.body_quat_w[env_id,j].detach().cpu().tolist()})
            debug['events'].append({'step':int(env.common_step_counter),'env_id':env_id,
                'episode_step':int(env.episode_length_buf[env_id]),
                'env_origin_m':env.scene.env_origins[env_id].detach().cpu().tolist(),
                'root_position_world_m':robot.data.root_pos_w[env_id].detach().cpu().tolist(),
                'root_quaternion_wxyz':robot.data.root_quat_w[env_id].detach().cpu().tolist(),
                'root_linear_velocity_world_m_s':robot.data.root_lin_vel_w[env_id].detach().cpu().tolist(),
                'joint_positions_rad':dict(zip(robot.joint_names,robot.data.joint_pos[env_id].detach().cpu().tolist())),
                'contact_bodies_above_1n':[{'name':name,'force_n':float(magnitudes[env_id,i]),
                    'force_world_n':forces[env_id,i].detach().cpu().tolist(),
                    'position_world_m':robot.data.body_pos_w[env_id,body_ids[name]].detach().cpu().tolist(),
                    'quaternion_wxyz':robot.data.body_quat_w[env_id,body_ids[name]].detach().cpu().tolist()}
                    for i,name in enumerate(names) if magnitudes[env_id,i]>1. and name in body_ids],
                'bodies':bodies})
    if getattr(env.cfg,'diagnostic_only_ignore_forbidden_contact',False):
        # Explicit smoke-only diagnostic, never enabled by a training stage.
        # Forces/events above remain recorded so transient/continuous support
        # can be distinguished without an immediate automatic reset.
        return torch.zeros_like(forbidden)
    return forbidden


def curriculum_success(env,env_ids,threshold=.8):
    """Expose completed success rate; geometry progression is a checkpointed run setting."""
    return update(env)['success'].float().mean()
