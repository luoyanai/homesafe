"""Safety control/metrics on the original live ManagerBased scene; no second env."""
import json,math,re,hashlib
from pathlib import Path
from types import SimpleNamespace
import torch
from isaaclab.utils.math import quat_apply,quat_apply_inverse
from agile.rl_env.assets.robots.unitree_g1 import G1_W_HANDS_AGILE_ACTION_SCALE,LEG_JOINT_NAMES,NO_HAND_JOINT_NAMES
from dual_bottle.env_cfg import POLICY
from .env import SafetyRecoveryEnv,TABLE_TOP,SUPPORT_PALM_X,CAPTURE,PACKAGE
from .human_attention import BatchedHumanAttention

class NativeSafetyRuntime:
    _compute_targets=SafetyRecoveryEnv._compute_targets
    _measure=SafetyRecoveryEnv._measure
    _get_rewards=SafetyRecoveryEnv._get_rewards
    _get_observations=SafetyRecoveryEnv._get_observations
    get_training_state=SafetyRecoveryEnv.get_training_state
    load_training_state=SafetyRecoveryEnv.load_training_state
    def __init__(self,raw,output,trace=True,difficulty=1.,human_attention=None):
        self.raw=raw;self.scene=raw.scene;self.device=raw.device;self.num_envs=raw.num_envs;self.step_dt=raw.step_dt
        self.cfg=SimpleNamespace(fixed_difficulty=difficulty,observation_space=301,output_dir=str(output),trace_enabled=trace,support_prior=True,control_mode='train',seed=191,evaluation_mode=False)
        self.natural_start=True;self.approx_start=False;self.prefix=None;self.rsi_adapter=None;self.reference_runtime=None
        self.robot=raw.scene['robot'];self.bottles={k:raw.scene['bottle_'+k] for k in ('left','right')}
        self.chair=raw.scene['safety_chair'];self.dynamics=raw.scene['safety_human'];self.contact_channels=raw.safety_contact_channels
        self.reference=json.loads((PACKAGE/'research/observable_reset_49s.json').read_text())
        self.human_metadata=json.loads((CAPTURE/'human_runtime_metadata.json').read_text())
        self.schedule_data=json.loads((PACKAGE/'research/exogenous_schedule_49s.json').read_text())
        self.dynamic_names=sorted(k for k in self.reference['rigid_bodies'] if k.startswith('human/'))
        self.human_indices=list(range(len(self.dynamic_names)))
        self.extras={};self.archive_episode_counts=dict(completed=0,standing_success=0,human_contact=0,fall=0)
        self.surface_attrs=[self.scene.stage.GetPrimAtPath(f'/World/envs/env_{i}/Office/SlipTestFloor/Surface').GetAttribute('physxSurfaceVelocity:surfaceVelocity') for i in range(self.num_envs)]
        n=self.num_envs;dev=self.device
        self.joint_lookup={v:i for i,v in enumerate(self.robot.joint_names)}
        self.leg_ids=torch.tensor(self.robot.find_joints(LEG_JOINT_NAMES)[0],device=dev)
        self.nohand_ids=torch.tensor(self.robot.find_joints(NO_HAND_JOINT_NAMES)[0],device=dev)
        self.hand_ids=torch.tensor([i for i,x in enumerate(self.robot.joint_names) if '_hand_' in x],device=dev)
        self.arm_ids=[torch.tensor([self.joint_lookup[f'{side}_{part}_joint'] for part in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')],device=dev) for side in ('left','right')]
        self.palm_ids=[self.robot.body_names.index(side+'_hand_palm_link') for side in ('left','right')]
        self.foot_ids=[self.robot.body_names.index(side+'_ankle_roll_link') for side in ('left','right')]
        self.torso_id=self.robot.body_names.index('torso_link')
        self.teacher=torch.jit.load(str(raw.cfg.actions.lower_body_joint_pos.policy_path),map_location=dev).eval()
        self.teacher_raw=torch.tensor(self.reference['teacher_history']['teacher_raw12_observed'],device=dev).expand(n,-1).clone()
        self.teacher_scale=torch.tensor([next(v for k,v in G1_W_HANDS_AGILE_ACTION_SCALE.items() if re.fullmatch(k,self.robot.joint_names[i])) for i in self.leg_ids.tolist()],device=dev)
        self.low=self.robot.data.joint_pos_limits[:,:,0].clone();self.high=self.robot.data.joint_pos_limits[:,:,1].clone()
        self.start_target=torch.tensor(self.reference['robot']['issued_position_target'],device=dev).expand(n,-1).clone()
        self.targets=self.start_target.clone();self.actions=torch.zeros(n,43,device=dev)
        self.previous_actions=self.actions.clone()
        self.scale=torch.tensor([.8 if '_hand_' in x else .25 if 'waist' in x else .20 if any(k in x for k in ('hip','knee','ankle')) else .35 for x in self.robot.joint_names],device=dev)
        self.slew=torch.tensor([4. if '_hand_' in x else 1.2 if any(k in x for k in ('hip','knee','ankle')) else 3. for x in self.robot.joint_names],device=dev)
        self.contact_clear_remaining=torch.zeros(n,dtype=torch.long,device=dev)
        self.contacts_disabled=torch.zeros(n,dtype=torch.bool,device=dev)
        self.prefix_clock=torch.zeros(n,device=dev)
        self.safety_active=torch.full((n,),not (self.natural_start or self.approx_start),dtype=torch.bool,device=dev)
        self.handoff_count=0
        self.clock=torch.zeros(n,device=dev);self.support_time=torch.zeros(n,device=dev);self.support_seen=torch.zeros(n,dtype=torch.bool,device=dev)
        self.release_seen=self.support_seen.clone();self.unsafe_seen=self.support_seen.clone();self.stand_time=torch.zeros(n,device=dev)
        self.peak_human=torch.zeros(n,device=dev);self.peak_bottle_human=torch.zeros(n,device=dev)
        self.human_impulse=torch.zeros(n,device=dev);self.bottle_human_impulse=torch.zeros(n,device=dev)
        self.fall_seen=torch.zeros(n,dtype=torch.bool,device=dev)
        self.difficulty=torch.full((n,),.25 if self.cfg.fixed_difficulty<0 else self.cfg.fixed_difficulty,device=dev)
        self.success_ema=0.;self.total_episodes=0;self.total_successes=0;self.total_unsafe=0
        self.target_palm=torch.tensor([[SUPPORT_PALM_X,.12,TABLE_TOP+.0203],[SUPPORT_PALM_X,.32,TABLE_TOP+.0203]],device=dev).unsqueeze(0).expand(n,-1,-1).clone()
        self.target_quat=torch.tensor([[0.,0.,2**-.5,2**-.5],[0.,0.,2**-.5,-2**-.5]],device=dev).unsqueeze(0).expand(n,-1,-1).clone()
        self.peak_support=torch.zeros(n,2,device=dev)
        self.last_physical_trace=[]
        self.last_floor_values=torch.full((n,3),float('nan'),device='cpu')
        self.schedule=torch.tensor([s['velocity_world_m_s'] for s in self.schedule_data['samples']],device=dev)
        self.schedule_dt=.02
        self.measure_tick=-1
        self.success=torch.zeros(n,dtype=torch.bool,device=dev);self.failure=self.success.clone()
        self.candidate_valid=self.success.clone();self.candidate={}
        self.initial_restore_audit={};self.bank=None
        self.extras['log']={}
        self.human_attention=human_attention if human_attention is not None else BatchedHumanAttention(self.scene.stage,self.human_metadata,self.reference,self.dynamic_names,[f'/World/envs/env_{i}' for i in range(n)],self.step_dt,deployed=True,natural_start=self.natural_start)

        self.after_native_reset(torch.arange(self.num_envs,device=self.device),initial=True)

    @property
    def common_step_counter(self):return self.raw.common_step_counter
    @property
    def episode_length_buf(self):return self.raw.episode_length_buf
    @property
    def max_episode_length(self):return self.raw.max_episode_length
    def before_control(self,actions,mask):
        # Original raw.step still computes its own prefix policy/managers.
        self.safety_active.copy_(mask);self.extras['safety_actor_mask']=mask.clone()
        self.previous_actions.copy_(self.actions);self.actions.copy_(actions.to(self.device).clamp(-1,1));self.measure_tick=-1
        # Prefix identity: no new contact reads, D6 target writes, floor writes,
        # teacher/IK calls, or safe-target computation before safety authority.
        if not bool(mask.any()):return
        from pxr import Gf,Sdf
        index=(self.clock/.02).round().long().clamp(0,len(self.schedule)-1)
        floor=(self.schedule[index]*self.difficulty[:,None]*mask[:,None]).cpu()
        changed=(floor!=self.last_floor_values).any(-1).nonzero().flatten().tolist()
        with Sdf.ChangeBlock():
            for i in changed:self.surface_attrs[i].Set(Gf.Vec3f(*floor[i].tolist()))
        self.last_floor_values.copy_(floor)
        contacts=self.contact_channels.read()
        self.human_attention.before_physics(self.prefix_clock,self.dynamics.data.object_state_w,self.robot.data.root_state_w,measured_robot_pair_peak_N=contacts['human_pair_peak_force'])
        if mask.any():self._compute_targets()
    def measure(self,mask):
        if not bool(mask.any()):
            if self.measure_tick==self.common_step_counter:return
            self.measure_tick=self.common_step_counter
            self.prefix_clock+=self.step_dt
            if self.cfg.trace_enabled:
                d=self.robot.data
                self.last_physical_trace=[dict(step=int(self.common_step_counter),env=i,
                    prefix_s=float(self.prefix_clock[i]),elapsed_s=float(self.clock[i]),
                    safety_active=False,root13=d.root_state_w[i].detach().cpu().tolist(),
                    joint_q=d.joint_pos[i].detach().cpu().tolist(),
                    joint_qd=d.joint_vel[i].detach().cpu().tolist(),
                    targets=d.joint_pos_target[i].detach().cpu().tolist(),
                    safety_contact_metrics_sampled=False) for i in range(self.num_envs)]
            self.extras['log']={'Safety/active_fraction':0.,'Safety/handoffs':self.handoff_count}
            return
        self._measure()
        if self.cfg.trace_enabled:
            for i,row in enumerate(self.last_physical_trace):
                row['targets']=self.robot.data.joint_pos_target[i].detach().cpu().tolist()
                row['prefix_policy_action']=self.raw._loaded_walk_last_policy_action[i].tolist()
                row['upper_policy_action']=self.raw._right_last_policy_action[i].tolist()
                row['native_phase']=int(self.raw._right_state['phase'][i])
    def observe(self):
        if not bool(self.safety_active.any()):
            return torch.zeros((self.num_envs,301),device=self.device)
        return self._get_observations()['policy']
    def reward(self):
        if not bool(self.safety_active.any()):return torch.zeros(self.num_envs,device=self.device)
        return self._get_rewards()
    def dones(self):return self.failure|self.success,self.clock>=12.
    def ready_to_handoff(self):
        from single_bottle import mdp
        m=mdp.measure(self.raw);s=mdp._state(self.raw);d=self.robot.data;p=d.root_pos_w-self.scene.env_origins;q=d.root_quat_w
        yaw=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2].square()+q[:,3].square()))
        return (s['phase']==4)&m['grasped']&m['upright']&~m['supported']&(m['lift']>=.08)&(p[:,0]>1.60)&(p[:,0]<2.15)&(p[:,1]>-.15)&(p[:,1]<.40)&(torch.atan2(torch.sin(yaw+2.),torch.cos(yaw+2.)).abs()<.7)&(d.projected_gravity_b[:,2]<-.85)
    def on_handoff(self,ids):
        self.safety_active[ids]=True;self.clock[ids]=0.;self.targets[ids]=self.robot.data.joint_pos_target[ids];self.start_target[ids]=self.targets[ids]
        self.teacher_raw[ids]=self.raw.action_manager.get_term('lower_body_joint_pos').raw_actions[ids]
        self.handoff_count+=len(ids)
        with open(Path(self.cfg.output_dir)/'handoffs.jsonl','a') as f:
            for i in ids.tolist():f.write(json.dumps(dict(env=i,step=self.common_step_counter,prefix_s=float(self.prefix_clock[i]),root13=self.robot.data.root_state_w[i].tolist(),no_physics_reset=True))+'\n')
    def after_native_reset(self,ids,initial=False):
        if not initial:
            self.total_episodes+=len(ids);self.total_successes+=int(self.success[ids].sum());self.total_unsafe+=int(self.unsafe_seen[ids].sum())
            self.archive_episode_counts['completed']+=len(ids)
            for key,field in [('standing_success','success'),('human_contact','unsafe_seen'),('fall','fall_seen')]:self.archive_episode_counts[key]+=int(getattr(self,field)[ids].sum())
            # Only natural episode reset. Robot and bottles were reset by original native event.
            human=self.dynamics.data.default_object_state[ids].clone();human[:,:,:3]+=self.scene.env_origins[ids,None];self.dynamics.write_object_state_to_sim(human,env_ids=ids)
            chair=self.chair.data.default_root_state[ids].clone();chair[:,:3]+=self.scene.env_origins[ids];self.chair.write_root_state_to_sim(chair,ids)
            self.chair.write_joint_state_to_sim(self.chair.data.default_joint_pos[ids],self.chair.data.default_joint_vel[ids],env_ids=ids)
        self.contact_channels.reset(ids);self.human_attention.reset(ids)
        self.targets[ids]=self.robot.data.joint_pos_target[ids];self.start_target[ids]=self.targets[ids]
        self.teacher_raw[ids]=0.;self.safety_active[ids]=False;self.prefix_clock[ids]=0.;self.actions[ids]=0.;self.previous_actions[ids]=0.
        for v in (self.clock,self.support_time,self.stand_time,self.peak_human,self.peak_bottle_human,self.human_impulse,self.bottle_human_impulse,self.peak_support):v[ids]=0.
        for v in (self.support_seen,self.release_seen,self.unsafe_seen,self.success,self.failure,self.candidate_valid,self.fall_seen):v[ids]=False
        self.last_floor_values[ids.cpu()]=float('nan');self.measure_tick=-1
