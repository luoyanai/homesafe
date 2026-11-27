"""Natural pickup/walk prefix using original batched controllers on one scene.

No environment/Kit creation, stepping, body reset or rollout setters. The owner
resets natural tabletop states, calls targets43(), then issues the returned
joint targets through its existing motor interface. Native smoke is required.
"""
from pathlib import Path
from types import SimpleNamespace
import copy,json
import torch

ROOT=Path('/home/ly/saferobot')
CAPTURE=ROOT/'scene_variants/seated_delivery_v4_continuous/runs/continuous41_larger_water_contact_fall_hd/capture'
REQUIRED_SENSORS=('right_thumb_contact','right_index_contact','right_middle_contact','bottle_right_support','body_contacts')


def setup_scene_sensors(scene):
    """Call during owner's setup BEFORE first physics/sensor initialization."""
    from isaaclab.sensors import ContactSensor
    from dual_bottle.env_cfg import DualBottleSceneCfg
    cfg=DualBottleSceneCfg();added=[]
    for name in REQUIRED_SENSORS:
        if name in scene.sensors:continue
        sensor=copy.deepcopy(getattr(cfg,name));sensor.prim_path=sensor.prim_path.replace('{ENV_REGEX_NS}','/World/envs/env_.*')
        sensor.filter_prim_paths_expr=[p.replace('{ENV_REGEX_NS}','/World/envs/env_.*') for p in sensor.filter_prim_paths_expr]
        if name=='bottle_right_support':sensor.filter_prim_paths_expr=['/World/envs/env_.*/Office/Room/Furniture/Table1/Top/Collider']
        sensor.debug_vis=False;scene.sensors[name]=ContactSensor(sensor);added.append(name)
    return added


class _Host:
    """Only shared native scene and controller services, never a second env."""
    def __init__(self,owner,cfg):
        self.owner=owner;self.cfg=cfg;self.scene=owner.scene;self.device=owner.device;self.num_envs=owner.num_envs;self.step_dt=float(owner.step_dt);self.physics_dt=float(owner.physics_dt)
        self.episode_length_buf=torch.zeros(self.num_envs,dtype=torch.long,device=self.device);self.max_episode_length=int(cfg.episode_length_s/self.step_dt)
    def __getattr__(self,name):
        return getattr(self.owner,name)
    @property
    def common_step_counter(self):return int(self.owner.common_step_counter)
    @property
    def unwrapped(self):return self


def load_legacy_cfg():
    """Restore controller/action/observation/route config without spawning scene."""
    import agile.isaaclab_extras.monkey_patches
    from play_task import load_saved_yaml
    from single_bottle.loaded_walk_env_cfg import RightBottlePickLoadedWalkEnvCfg
    cfg=RightBottlePickLoadedWalkEnvCfg();saved=load_saved_yaml(CAPTURE/'env.yaml')
    # This original savedFalse flag was dynamically added by evaluation.
    # False is the original no-randomization behavior; never accept unseenTrue.
    optional='right_pick_reset_randomization_enabled'
    if optional in saved and not hasattr(cfg,optional):
        if saved[optional] is not False:raise ValueError('Unrecognized reset randomization must remain savedFalse')
        setattr(cfg,optional,False)
    excluded={'scene','sim','events','rewards','terminations','viewer','curriculum'}
    restore={k:v for k,v in saved.items() if (k.startswith(('right_','loaded_walk_','frozen_upper_')) or k in ('actions','observations','seed','decimation','episode_length_s')) and hasattr(cfg,k)}
    missing=[k for k in saved if k.startswith(('right_','loaded_walk_','frozen_upper_')) and k not in restore]
    if missing:raise ValueError('OriginalV8 controller config fields unavailable: '+str(missing))
    cfg.seed=saved["seed"]
    cfg.from_dict(restore)
    from play_task import canonical_config_json
    current=cfg.to_dict()
    for key in restore:
        if canonical_config_json(current[key])!=canonical_config_json(saved[key]):raise ValueError('SavedV8 prefix configuration differs: '+key)
    return cfg


def _load_walk_actor(device,checkpoint=None):
    from play_task import load_saved_yaml
    from rsl_rl.modules import ActorCritic,EmpiricalNormalization
    report=json.loads((CAPTURE/'preview_report.json').read_text());path=Path(checkpoint or report['checkpoint'])
    import hashlib
    if checkpoint is None and hashlib.sha256(path.read_bytes()).hexdigest()!=report['checkpoint_sha256']:raise ValueError('Original walk actor SHA mismatch')
    agent=load_saved_yaml(CAPTURE/'agent.yaml');policy=dict(agent['policy']);kind=policy.pop('class_name')
    if kind!='ActorCritic':raise ValueError('Only saved stateless ActorCritic prefix supported')
    weights=torch.load(path,map_location=device,weights_only=False);actor=ActorCritic(143,143,12,**policy).to(device);actor.load_state_dict(weights['model_state_dict'],strict=True);actor.eval().requires_grad_(False)
    normalizer=EmpiricalNormalization(143).to(device);normalizer.load_state_dict(weights['obs_norm_state_dict'],strict=True);normalizer.eval().requires_grad_(False)
    return lambda obs:actor.act_inference(normalizer(obs)),{'checkpoint':str(path),'optimizer_loaded':False,'normalization_updates':False}


def assemble_targets43(seed,upper_ids,upper_targets,leg_ids,leg_targets):
    """Pure target assembly, no state or actuator setters."""
    result=seed.clone();result[:,upper_ids]=upper_targets;result[:,leg_ids]=leg_targets
    if result.shape[1]!=43 or not torch.isfinite(result).all():raise ValueError('Finite43native targets required')
    return result


class PrefixStartUnlock:
    """Disclosed prefix-only command nudge, through unchanged command filter."""
    def __init__(self,num_envs,device,dt):
        self.dt=float(dt);self.hold=torch.zeros(num_envs,device=device);self.elapsed=self.hold.clone();self.trigger_time=torch.full_like(self.hold,-1.);self.clock=self.hold.clone();self.anchor=torch.zeros(num_envs,2,device=device);self.active=torch.zeros(num_envs,dtype=torch.bool,device=device);self.triggered=self.active.clone();self.stop_reason=torch.zeros(num_envs,dtype=torch.long,device=device)
    def reset(self,ids):
        for value in (self.hold,self.elapsed,self.clock,self.anchor,self.active,self.triggered,self.stop_reason):value[ids]=0
        self.trigger_time[ids]=-1.
    def update(self,motor,phase,local_xy,linear_velocity_xy,yaw_rate,physical_enabled):
        requested=motor[:,31:35].clone();requested[:,:3]*=requested.new_tensor((.35,.20,.60))
        qualifying=(phase==4)&physical_enabled&(local_xy[:,0]<0)&(local_xy[:,1]<.4)&(requested[:,:2].norm(dim=-1)<.02)&(requested[:,2].abs()>.3)&(linear_velocity_xy.norm(dim=-1)<.02)&(yaw_rate.abs()<.05)&~self.triggered
        self.hold=torch.where(qualifying,self.hold+self.dt,torch.zeros_like(self.hold))
        start=qualifying&(self.hold>=1.5-1e-6);self.active|=start;self.triggered|=start;self.anchor[start]=local_xy[start];self.trigger_time[start]=self.clock[start];self.elapsed[start]=0.
        displacement=(local_xy-self.anchor).norm(dim=-1);yaw_unlocked=yaw_rate.abs()>.10;translated=displacement>.05;timed_out=self.elapsed>=2.-1e-6;disabled=(phase!=4)|~physical_enabled
        finish=self.active&(yaw_unlocked|translated|timed_out|disabled)
        self.stop_reason[finish]=torch.where(yaw_unlocked[finish],1,torch.where(translated[finish],2,torch.where(timed_out[finish],3,4)))
        self.active&=~finish
        output=motor.clone();output[self.active,31]=.20/.35
        self.elapsed=(self.elapsed+self.active*self.dt).clamp_max(2.);self.clock+=self.dt
        return output
    def telemetry(self):
        return {'schema':'prefix_start_unlock.v1','prefix_only_not_learning_policy':True,'changes_only_body_vx_request':True,'requested_body_vx_m_s':.20,'unchanged_physical_command_filter':True,'triggered':self.triggered.detach().cpu().tolist(),'active':self.active.detach().cpu().tolist(),'qualification_hold_s':self.hold.detach().cpu().tolist(),'trigger_time_s':self.trigger_time.detach().cpu().tolist(),'injection_elapsed_s':self.elapsed.detach().cpu().tolist(),'stop_reason_code':self.stop_reason.detach().cpu().tolist(),'stop_reason_codes':{'1':'measured_yaw_rate_gt.10','2':'measured_xy_displacement_gt.05m','3':'max2s','4':'phase_or_physical_gate_lost'}}


class NaturalPrefix:
    def __init__(self,owner,legacy_cfg=None,walk_policy=None):
        from isaaclab.managers import ActionManager,ObservationManager
        from single_bottle.controller import RightBottleController
        from single_bottle.frozen_upper_policy import FrozenUpperPolicy
        from single_bottle.loaded_walk_curriculum import LoadedWalkCurriculum
        missing=[k for k in REQUIRED_SENSORS if k not in owner.scene.sensors]
        if missing:raise ValueError('Call setup_scene_sensors before physics initialization: '+str(missing))
        cfg=legacy_cfg or load_legacy_cfg();self.host=_Host(owner,cfg);h=self.host
        h._right_last_policy_action=torch.zeros(h.num_envs,8,device=h.device);h._right_last_motor_action=torch.zeros(h.num_envs,35,device=h.device);h._loaded_walk_last_policy_action=torch.zeros(h.num_envs,12,device=h.device)
        h.action_manager=ActionManager(cfg.actions,h);h.right_controller=RightBottleController(h);h.frozen_upper_policy=FrozenUpperPolicy(h)
        h.loaded_walk_curriculum=LoadedWalkCurriculum(h.num_envs,h.device,enabled=cfg.loaded_walk_curriculum_enabled,adaptive=False,initial_level=cfg.loaded_walk_curriculum_initial_level)
        h.observation_manager=ObservationManager(cfg.observations,h);h.obs_buf=h.observation_manager.compute()
        self.policy,self.policy_metadata=_load_walk_actor(h.device) if walk_policy is None else (walk_policy,{'externally_supplied_frozen_policy':True})
        self.upper=h.action_manager.get_term('upper_body_joint_pos');self.lower=h.action_manager.get_term('lower_body_joint_pos');self.ticks=torch.zeros(h.num_envs,dtype=torch.long,device=h.device)
        ids=list(self.upper._joint_ids)+list(self.lower._joint_ids)
        if len(ids)!=43 or sorted(int(i) for i in ids)!=list(range(43)):raise ValueError('Original upper31+leg12 must cover native43exactly')
        self.last_tick=None;self.last_targets=None;self.last_motor=None;self.start_unlock=PrefixStartUnlock(h.num_envs,h.device,h.step_dt)

    @torch.no_grad()
    def targets43(self):
        """Once per native control tick; owner alone sets/applies returned targets."""
        from single_bottle import loaded_walk_mdp as mdp
        from single_bottle.loaded_walk_actions import physical_command
        h=self.host
        if self.last_tick==h.common_step_counter:return self.last_targets.clone()
        h.obs_buf=h.observation_manager.compute();obs=h.obs_buf['policy'];action=self.policy(obs).clamp(-1,1)
        if action.shape!=(h.num_envs,12) or not torch.isfinite(action).all():raise ValueError('Prefix frozen walk actor needs finite[N,12]')
        h._loaded_walk_last_policy_action.copy_(action);mdp.prepare_navigation(h);upper=h.frozen_upper_policy();h._right_last_policy_action.copy_(upper);motor=h.right_controller.command(upper)
        active=mdp.locomotion_enabled(h);linear,yaw,settle=h.loaded_walk_curriculum.command_scales(active,mdp.right_mdp._state(h)['waypoint'],h.step_dt)
        if cfg_value(h.cfg,'loaded_walk_navigation_owns_yaw_profile',False):yaw=torch.ones_like(yaw)
        self.lower.command_filter.acceleration_scale.fill_(1.);self.lower.command_filter.acceleration_scale[:,2].copy_(yaw);motor[:,31:33]*=linear[:,None];motor[:,33]*=yaw;motor[settle,31:34]=0.
        if h.right_controller.waist_balance is not None:
            requested=physical_command(motor[:,31:]);motor=h.right_controller.apply_waist_balance(motor,mdp.right_mdp._state(h)['phase'],active,mdp._state(h)['hard_failure'],h.common_step_counter,requested[:,:2].norm(dim=-1),requested[:,0])
        robot=h.scene['robot'].data
        motor=self.start_unlock.update(motor,mdp.right_mdp._state(h)['phase'],(robot.root_pos_w-h.scene.env_origins)[:,:2],robot.root_lin_vel_w[:,:2],robot.root_ang_vel_w[:,2],active)
        self.lower.stage_residual(action,active,mdp._state(h)['hard_failure']);h._right_last_motor_action.copy_(motor);h.action_manager.process_action(motor)
        self.last_targets=assemble_targets43(h.scene['robot'].data.joint_pos_target,self.upper._joint_ids,self.upper.processed_actions,self.lower._joint_ids,self.lower.processed_actions)
        self.last_motor=motor.clone();self.last_tick=h.common_step_counter;self.ticks+=1;h.episode_length_buf+=1
        return self.last_targets.clone()

    def handoff_ready(self):
        """Measured held payload near wet area, not a timed/pre-recorded handoff."""
        from single_bottle import mdp
        h=self.host;m=mdp.measure(h);state=mdp._state(h);p=h.scene['robot'].data.root_pos_w-h.scene.env_origins
        q=h.scene['robot'].data.root_quat_w;yaw=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2].square()+q[:,3].square()));heading=torch.atan2(torch.sin(yaw+2.),torch.cos(yaw+2.)).abs()<.7
        return (state['phase']==4)&heading&m['grasped']&m['upright']&m['finite']&~m['supported']&(m['lift']>=.08)&(p[:,0]>1.60)&(p[:,0]<2.15)&(p[:,1]>-.15)&(p[:,1]<.40)&(h.scene['robot'].data.projected_gravity_b[:,2]<-.85)

    def before_control(self):
        return self.targets43()

    def ready_to_handoff(self):
        return self.handoff_ready()

    def teacher_history(self):
        """Real original AGILE raw12, never learned residual/processed targets."""
        return self.lower.raw_actions.detach().clone()

    def reset_memory(self,env_ids):
        """Call AFTER owner's natural tabletop physical reset; memory only."""
        from single_bottle import mdp,loaded_walk_mdp
        h=self.host;h.action_manager.reset(env_ids);h.observation_manager.reset(env_ids);h.right_controller.reset(env_ids);h.frozen_upper_policy.reset(env_ids);h.loaded_walk_curriculum.reset(env_ids)
        s=mdp._state(h)
        for key,value in s.items():
            if key not in ('last_tick','palm_id','arm_ids') and isinstance(value,torch.Tensor):value[env_ids]=0
        s['anchor'][env_ids]=h.scene['bottle_right'].data.root_pos_w[env_ids];s['lower_command'][env_ids,3]=1.;s['last_tick']=-1
        w=loaded_walk_mdp._state(h)
        for key,value in w.items():
            if isinstance(value,torch.Tensor):value[env_ids]=0
        w['last_tick']=-1
        if hasattr(h,'_right_smooth_follower'):h._right_smooth_follower.reset(env_ids)
        for value in (h._right_last_policy_action,h._right_last_motor_action,h._loaded_walk_last_policy_action,h.episode_length_buf,self.ticks):value[env_ids]=0
        self.start_unlock.reset(env_ids)
        self.last_tick=None

    def live_handoff(self):
        """Keep original live objects/history; no cold snapshot/warmstart claim."""
        return {'host':self.host,'controller':self.host.right_controller,'action_manager':self.host.action_manager,'observation_manager':self.host.observation_manager,'upper_provider':self.host.frozen_upper_policy,'targets43':None if self.last_targets is None else self.last_targets.clone(),'ready':self.handoff_ready(),'cold_state_restore':False}

    def status(self):
        return {'native_prefix_runtime_verified':False,'second_environment_or_physics_scene_created':False,'rollout_state_or_force_setters':False,'original_route_reimplemented':False,'actions':'same original upper31+teacher leg12 -> native43targets','policy':self.policy_metadata,'prefix_start_unlock':self.start_unlock.telemetry(),'dependencies':list(REQUIRED_SENSORS),'integration':'root resets natural tabletop states then reset_memory(ids); call targets43/controltick; owner applies one43target; use measured handoff_ready; no floor pulse before handoff'}


def cfg_value(cfg,key,default):return getattr(cfg,key,default)

def create(owner,legacy_cfg=None,walk_policy=None):return NaturalPrefix(owner,legacy_cfg,walk_policy)


def self_test_start_unlock():
    helper=PrefixStartUnlock(2,'cpu',.02);motor=torch.zeros(2,35);motor[:,33]=1.;phase=torch.full((2,),4);xy=torch.tensor([[-.19,0.],[-.19,0.]]);velocity=torch.zeros(2,2);omega=torch.zeros(2);enabled=torch.ones(2,dtype=torch.bool)
    for _ in range(74):assert torch.equal(helper.update(motor,phase,xy,velocity,omega,enabled),motor)
    result=helper.update(motor,phase,xy,velocity,omega,enabled);assert torch.allclose(result[:,31],torch.full((2,),.20/.35));assert torch.equal(result[:,:31],motor[:,:31])
    omega[0]=.11;xy[1,0]+=.051;result=helper.update(motor,phase,xy,velocity,omega,enabled);assert torch.equal(result,motor);assert helper.stop_reason.tolist()==[1,2]
    helper.reset(torch.tensor([0,1]));omega.zero_();xy[:,0]=-.19
    for _ in range(176):helper.update(motor,phase,xy,velocity,omega,enabled)
    assert not helper.active.any() and helper.stop_reason.tolist()==[3,3]
    assert float(helper.elapsed.max())<=2.00001
    helper.reset(torch.tensor([0]));assert not helper.triggered[0] and helper.triggered[1]
    print({'prefix_only_unlock_CPU_test':'passed','qualification_s':1.5,'max_injection_s':2.,'body_vx_request_m_s':.20,'no_upper_teacher_physics_changes':True})
