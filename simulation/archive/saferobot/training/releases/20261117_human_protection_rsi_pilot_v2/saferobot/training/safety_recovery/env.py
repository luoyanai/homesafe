"""New full-body residual policy with reset-only physical RSI.

The reference is observable49s cold initialization, NOT a PhysX checkpoint.
AGILE balance and Cartesian hand feedback are disclosed analytic/frozen priors.
Every learned action affects a real joint target; no root force or rollout pose writes.
"""
from __future__ import annotations
import json,math,re,hashlib
from pathlib import Path
import torch
import agile.isaaclab_extras.monkey_patches
import isaaclab.sim as sim_utils
from isaaclab.envs import DirectRLEnv,DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.assets import ArticulationCfg,Articulation,RigidObject,RigidObjectCfg,RigidObjectCollection,RigidObjectCollectionCfg
from .contact_channels import register_contact_channels
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply,quat_apply_inverse
from agile.rl_env.assets.robots.unitree_g1 import G1_W_HANDS_AGILE_CFG,G1_W_HANDS_AGILE_ACTION_SCALE,LEG_JOINT_NAMES,NO_HAND_JOINT_NAMES
from dual_bottle.env_cfg import bottle,POLICY
from dual_bottle.fast_controller import rotation_error,grasp_point_jacobian,damped_step,limited_vector
from .snapshot import verify_sources,observable_reset_plan
from .build_training_scene import author_bottle_floor_filters
from .chair_reset import NativeChairResetAdapter
from .env_rsi import SafetyRSIAdapter
from .human_attention import BatchedHumanAttention

ROOT=Path('/home/ly/saferobot'); PACKAGE=Path(__file__).resolve().parent
CAPTURE=ROOT/'scene_variants/seated_delivery_v4_continuous/runs/continuous41_larger_water_contact_fall_hd/capture'
TABLE_TOP=.7768959536
TABLE_RIGHT_EDGE=1.41394255
SUPPORT_PALM_X=TABLE_RIGHT_EDGE-.055


def author_chair_joint_velocity_limit(stage, limit_rad_s):
    """Optional pre-clone USD limit; None makes no stage writes."""
    if limit_rad_s is None:return {'enabled':False,'joint_count':0}
    if not math.isfinite(limit_rad_s) or not 0.<limit_rad_s<=1000.:
        raise ValueError('chair joint velocity must be finite in (0,1000] rad/s')
    from pxr import Sdf,UsdPhysics
    root='/World/envs/env_0/Office/PassiveChairCasters'
    paths=[root+'/'+kind+str(i) for i in range(5) for kind in ('Swivel','Axle')]
    joints=[stage.GetPrimAtPath(path) for path in paths]
    if any(not p or not p.IsA(UsdPhysics.RevoluteJoint) for p in joints):
        raise RuntimeError('Expected all original10 Swivel/Axle revolute joints')
    for prim in joints:
        prim.AddAppliedSchema('PhysxJointAPI')
        prim.CreateAttribute('physxJoint:maxJointVelocity',Sdf.ValueTypeNames.Float).Set(math.degrees(limit_rad_s))
    return {'enabled':True,'joint_count':10,'limit_rad_s':limit_rad_s,'authored_degrees_s':math.degrees(limit_rad_s),'paths':paths}

@configclass
class SafetyRecoveryEnvCfg(DirectRLEnvCfg):
    decimation=4
    episode_length_s=92.
    action_space=43
    observation_space=301
    state_space=0
    sim=sim_utils.SimulationCfg(dt=.005,render_interval=4)
    scene=InteractiveSceneCfg(num_envs=4096,env_spacing=8.,replicate_physics=False,clone_in_fabric=False)
    initialization='natural_prefix'
    control_mode='train'
    snapshot_path=str(PACKAGE/'research/observable_reset_49s.json')
    scene_path=str(PACKAGE/'assets/room_training_collision.usdc')
    schedule_path=str(PACKAGE/'research/exogenous_schedule_49s.json')
    robot_path=str(CAPTURE/'robot_sole_frozen.usdc')
    output_dir=''
    fixed_difficulty=-1.
    rsi_enabled=True
    evaluation_mode=False
    trace_enabled=False
    gpu_solver_with_cpu_tensors=False
    support_prior=True
    support_body_target_x=1.66
    continuous_handoff=False
    position_first_support=False
    support_frame_alignment=False
    preserve_agile_nominal=False
    recovery_feedback=False
    recovery_time_limit_s=20.
    bounded_arm_reference=False
    humanlike_support_orientation=False
    smooth_support_release=False
    adaptive_support_recovery=False
    support_stand_hold=False
    chair_joint_velocity_limit_rad_s=None
    seed=191

class SafetyRecoveryEnv(DirectRLEnv):
    cfg:SafetyRecoveryEnvCfg
    def __init__(self,cfg,render_mode=None,**kwargs):
        if cfg.recovery_feedback:cfg.episode_length_s=cfg.recovery_time_limit_s
        self.natural_start=cfg.initialization=='natural_prefix'
        self.approx_start=cfg.initialization=='approx_settled49'
        if cfg.initialization not in ('natural_prefix','observable49','approx_settled49'):raise ValueError('Unknown initialization')
        self.natural_template=json.loads((CAPTURE/'initial_before_action.json').read_text())
        self.reference=json.loads(Path(cfg.snapshot_path).read_text());verify_sources(self.reference)
        if abs(self.reference['time_s']-49.)>1.e-8:raise ValueError('This family is pinned to original simulation49s')
        self.human_metadata=json.loads((CAPTURE/'human_runtime_metadata.json').read_text())
        self.schedule_data=json.loads(Path(cfg.schedule_path).read_text())
        if not self.schedule_data['policy_independent'] or self.schedule_data['source_start_s']!=49.:raise ValueError('Pinned exogenous49s perturbation required')
        self.initial_restore_audit=None
        super().__init__(cfg,render_mode,**kwargs)
        if self.robot.joint_names!=self.reference['robot']['joint_names']:raise RuntimeError('43-joint order mismatch')
        self.chair_reset_adapter=NativeChairResetAdapter(self.chair,self.reference,cfg.scene_path)
        self.chair_reset_audit=self.chair_reset_adapter.derived
        if cfg.chair_joint_velocity_limit_rad_s is not None:
            actual_limits=self.chair.root_physx_view.get_dof_max_velocities()
            if not bool(torch.isfinite(actual_limits).all()) or not bool(torch.isclose(actual_limits,torch.full_like(actual_limits,cfg.chair_joint_velocity_limit_rad_s),rtol=0.,atol=1.e-4).all()):
                raise RuntimeError('Native chair joint velocity configuration mismatch')
        n=self.num_envs;dev=self.device
        self.joint_lookup={v:i for i,v in enumerate(self.robot.joint_names)}
        self.leg_ids=torch.tensor(self.robot.find_joints(LEG_JOINT_NAMES)[0],device=dev)
        self.nohand_ids=torch.tensor(self.robot.find_joints(NO_HAND_JOINT_NAMES)[0],device=dev)
        self.hand_ids=torch.tensor([i for i,x in enumerate(self.robot.joint_names) if '_hand_' in x],device=dev)
        self.arm_ids=[torch.tensor([self.joint_lookup[f'{side}_{part}_joint'] for part in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')],device=dev) for side in ('left','right')]
        self.palm_ids=[self.robot.body_names.index(side+'_hand_palm_link') for side in ('left','right')]
        self.foot_ids=[self.robot.body_names.index(side+'_ankle_roll_link') for side in ('left','right')]
        self.torso_id=self.robot.body_names.index('torso_link')
        self.teacher=torch.jit.load(str(POLICY),map_location=dev).eval()
        self.teacher_raw=torch.tensor(self.reference['teacher_history']['teacher_raw12_observed'],device=dev).expand(n,-1).clone()
        self.teacher_scale=torch.tensor([next(v for k,v in G1_W_HANDS_AGILE_ACTION_SCALE.items() if re.fullmatch(k,self.robot.joint_names[i])) for i in self.leg_ids.tolist()],device=dev)
        self.low=self.robot.data.joint_pos_limits[:,:,0].clone();self.high=self.robot.data.joint_pos_limits[:,:,1].clone()
        self.start_target=torch.tensor(self.reference['robot']['issued_position_target'],device=dev).expand(n,-1).clone()
        from .handoff_continuity import HandoffContinuity
        if cfg.continuous_handoff and cfg.initialization!='observable49':
            raise ValueError('Recorded handoff continuity is only valid for observable49 initialization')
        self.handoff_continuity=HandoffContinuity(self.reference,[self.robot.joint_names[i] for i in self.leg_ids.tolist()],n,dev,self.step_dt,enabled=cfg.continuous_handoff)
        self.targets=self.start_target.clone();self.actions=torch.zeros(n,43,device=dev)
        self.previous_actions=self.actions.clone()
        if cfg.bounded_arm_reference:self.arm_nominal_reference=torch.stack([self.robot.data.joint_pos[:,ids] for ids in self.arm_ids],dim=1).clone()
        if cfg.preserve_agile_nominal:self.leg_residual_command=torch.zeros(n,12,device=dev)
        self.scale=torch.tensor([.8 if '_hand_' in x else .25 if 'waist' in x else .20 if any(k in x for k in ('hip','knee','ankle')) else .35 for x in self.robot.joint_names],device=dev)
        self.slew=torch.tensor([4. if '_hand_' in x else 1.2 if any(k in x for k in ('hip','knee','ankle')) else 3. for x in self.robot.joint_names],device=dev)
        self.contact_clear_remaining=torch.zeros(n,dtype=torch.long,device=dev)
        self.contacts_disabled=torch.zeros(n,dtype=torch.bool,device=dev)
        self.prefix_clock=torch.zeros(n,device=dev)
        self.safety_active=torch.full((n,),not (self.natural_start or self.approx_start),dtype=torch.bool,device=dev)
        self.handoff_count=0
        self.clock=torch.zeros(n,device=dev);self.support_time=torch.zeros(n,device=dev);self.support_seen=torch.zeros(n,dtype=torch.bool,device=dev)
        if cfg.adaptive_support_recovery:
            self.table_hand_duration=torch.zeros(n,2,device=dev)
            self.table_hand_seen=torch.zeros(n,2,dtype=torch.bool,device=dev)
            self.adaptive_support_seen=torch.zeros(n,dtype=torch.bool,device=dev)
            from .settled_balance_handoff import SettledBalanceHandoff
            self.settled_balance=SettledBalanceHandoff(n,device=dev)
            if cfg.support_stand_hold:
                from .support_stand_hold import SupportStandHold
                self.stand_hold=SupportStandHold(n,device=dev)
        self.release_seen=self.support_seen.clone();self.unsafe_seen=self.support_seen.clone();self.stand_time=torch.zeros(n,device=dev)
        self.peak_human=torch.zeros(n,device=dev);self.peak_bottle_human=torch.zeros(n,device=dev)
        self.human_impulse=torch.zeros(n,device=dev);self.bottle_human_impulse=torch.zeros(n,device=dev)
        self.fall_seen=torch.zeros(n,dtype=torch.bool,device=dev)
        self.difficulty=torch.full((n,),.25 if cfg.fixed_difficulty<0 else cfg.fixed_difficulty,device=dev)
        self.success_ema=0.;self.total_episodes=0;self.total_successes=0;self.total_unsafe=0
        self.target_palm=torch.tensor([[SUPPORT_PALM_X,.12,TABLE_TOP+.0203],[SUPPORT_PALM_X,.32,TABLE_TOP+.0203]],device=dev).unsqueeze(0).expand(n,-1,-1).clone()
        if cfg.support_frame_alignment:self.target_palm[:,:,0]=TABLE_RIGHT_EDGE-.025
        self.target_quat=torch.tensor([[0.,0.,2**-.5,2**-.5],[0.,0.,2**-.5,-2**-.5]],device=dev).unsqueeze(0).expand(n,-1,-1).clone()
        self.peak_support=torch.zeros(n,2,device=dev)
        self.last_physical_trace=[]
        self.last_floor_values=torch.full((n,3),float('nan'),device='cpu')
        self.schedule=torch.tensor([s['velocity_world_m_s'] for s in self.schedule_data['samples']],device=dev)
        self.schedule_dt=.02
        self.measure_tick=-1
        self.success=torch.zeros(n,dtype=torch.bool,device=dev);self.failure=self.success.clone()
        if cfg.recovery_feedback:
            from .support_recovery_feedback import SupportRecoveryFeedback
            self.recovery_controller=SupportRecoveryFeedback(n,device=dev,enabled=True,
                smooth_release=cfg.smooth_support_release,adaptive_release=cfg.adaptive_support_recovery)
            self.recovery_height_command=torch.full((n,),.70,device=dev)
            for suffix in ('stage','stable_s','clear_s','bimanual_s','support_seen','bimanual_seen'):
                setattr(self,'recovery_'+suffix,getattr(self.recovery_controller,suffix))
            if cfg.smooth_support_release:
                self.recovery_angular_unstable_s=self.recovery_controller.angular_unstable_s
                self.recovery_brace_seen=torch.zeros(n,dtype=torch.bool,device=dev)
                from .natural_arm_rest import NaturalArmRest
                self.arm_rest=NaturalArmRest(n,device=dev)
                self.recovery_rest_seen=self.arm_rest.seen
                self.recovery_rest_arm_reference=self.arm_rest.reference
        self.candidate_valid=self.success.clone();self.candidate={}
        self.initial_restore_audit={};self.bank=None
        self.extras['log']={}
        self.human_attention=BatchedHumanAttention(self.scene.stage,self.human_metadata,self.reference,self.dynamic_names,[f'/World/envs/env_{i}' for i in range(n)],self.step_dt,deployed=True,natural_start=self.natural_start)
        self.rsi_adapter=None if (self.natural_start or self.approx_start) else SafetyRSIAdapter(self)
        from .policy_reference_bank import PolicyReferenceBank
        from .reference_policy_runtime import ReferencePolicyRuntime
        self.reference_runtime=ReferencePolicyRuntime(Path(__file__),hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),n,device=dev,seed=cfg.seed,training=bool(cfg.rsi_enabled and not cfg.evaluation_mode)) if (self.natural_start or self.approx_start) else None
        self.policy_reference_bank=self.reference_runtime.bank if self.reference_runtime is not None else None
        if self.natural_start:
            from .natural_prefix import NaturalPrefix
            self.prefix=NaturalPrefix(self)
        else:self.prefix=None

    def _setup_scene(self):
        from pxr import UsdPhysics
        stage=self.scene.stage
        room=sim_utils.UsdFileCfg(usd_path=self.cfg.scene_path)
        room.func('/World/envs/env_0/Office',room)
        self.chair_velocity_limit_audit=author_chair_joint_velocity_limit(stage,self.cfg.chair_joint_velocity_limit_rad_s)
        # Freeze the already-issued49s attention targets for BOTH benchmark policies.
        # Finite original D6 drives remain live; human bodies remain fully dynamic.
        turn=self.reference['observed_control']['human_turn_partial']['targets_deg']
        if self.natural_start:turn={k:0. for k in turn}
        for name,value in turn.items():
            body,axis=name.split(':');joint=self.human_metadata['joints'][body]
            path=joint['path'] if isinstance(joint,dict) else joint
            prim=stage.GetPrimAtPath('/World/envs/env_0'+path)
            if not prim:raise RuntimeError('Missing human joint '+path)
            UsdPhysics.DriveAPI.Get(prim,axis).GetTargetPositionAttr().Set(float(value))
        robot_cfg=G1_W_HANDS_AGILE_CFG.copy();robot_cfg.prim_path='/World/envs/env_.*/Robot'
        robot_cfg.spawn.usd_path=self.cfg.robot_path;robot_cfg.spawn.variants={'Physics':'PhysX','Sensor':'None','left_hand':'ThreeFinger','right_hand':'ThreeFinger'}
        robot_cfg.spawn.articulation_props.fix_root_link=False
        self.robot=Articulation(robot_cfg)
        self.bottles={}
        for side,y in [('left',.16),('right',-.16)]:
            cfg=bottle(side,y);cfg.prim_path=f'/World/envs/env_.*/Bottle{side.title()}'
            self.bottles[side]=RigidObject(cfg)
        self.filter_audit=author_bottle_floor_filters(stage,'/World/envs/env_0')
        self.scene.clone_environments(copy_from_source=True)
        self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations['robot']=self.robot
        for side,obj in self.bottles.items():self.scene.rigid_objects['bottle_'+side]=obj
        from pxr import UsdGeom
        def authored_pose(path):
            matrix=UsdGeom.Xformable(stage.GetPrimAtPath('/World/envs/env_0'+path)).ComputeLocalToWorldTransform(0)
            q=matrix.ExtractRotationQuat();return tuple(matrix.ExtractTranslation()),(q.GetReal(),*q.GetImaginary())
        cp,cq=authored_pose('/Office/Room/Furniture/Chair1')
        self.chair=Articulation(ArticulationCfg(prim_path='/World/envs/env_.*/Office/Room/Furniture/Chair1',spawn=None,actuators={},init_state=ArticulationCfg.InitialStateCfg(pos=cp,rot=cq)))
        self.scene.articulations['chair']=self.chair
        self.dynamic_names=sorted(k for k in self.reference['rigid_bodies'] if k.startswith('human/'))
        self.dynamic_paths=[]
        for name in self.dynamic_names:
            kind,key=name.split('/')
            if kind=='human':path=self.human_metadata['bodies'][key]['path']
            elif key=='main':path=self.human_metadata['chair']['path']
            else:path='/Office/PassiveChairCasters/'+('Wheel' if key.startswith('wheel') else 'Fork')+key[-1]
            self.dynamic_paths.append(path)
        configs={}
        for name,path in zip(self.dynamic_names,self.dynamic_paths):
            pos,rot=authored_pose(path)
            configs[name]=RigidObjectCfg(prim_path='/World/envs/env_.*'+path,spawn=None,init_state=RigidObjectCfg.InitialStateCfg(pos=pos,rot=rot))
        self.dynamics=RigidObjectCollection(RigidObjectCollectionCfg(rigid_objects=configs))
        self.scene.rigid_object_collections['dynamics']=self.dynamics
        self.human_indices=[i for i,x in enumerate(self.dynamic_names) if x.startswith('human/')]
        self.robot_collision_attrs=[]
        if self.approx_start:
            from pxr import Usd
            paths=[str(p.GetPath()).replace('/World/envs/env_0','',1) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/envs/env_0/Robot')) if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False]
            self.robot_collision_attrs=[[UsdPhysics.CollisionAPI(stage.GetPrimAtPath(f'/World/envs/env_{i}'+p)).GetCollisionEnabledAttr() for p in paths] for i in range(self.cfg.scene.num_envs)]
        self.contact_channels=register_contact_channels(self.scene)
        if self.natural_start:
            from .natural_prefix import setup_scene_sensors
            setup_scene_sensors(self.scene)
        self.surface_attrs=[stage.GetPrimAtPath(f'/World/envs/env_{i}/Office/SlipTestFloor/Surface').GetAttribute('physxSurfaceVelocity:surfaceVelocity') for i in range(self.cfg.scene.num_envs)]
        if any(not a for a in self.surface_attrs):raise RuntimeError('Missing actual contact surface velocity API')
        if self.cfg.gpu_solver_with_cpu_tensors:
            if self.device!='cpu':raise ValueError('Contact-modifying floor requires CPU tensor readback')
            import carb
            from isaacsim.core.simulation_manager import SimulationManager
            SimulationManager.enable_gpu_dynamics(True)
            SimulationManager.set_broadphase_type('GPU')
            settings=carb.settings.get_settings()
            settings.set_bool('/physics/suppressReadback',False)
            settings.set_bool('/physics/suppressFabricUpdate',False)

    def _pre_physics_step(self,actions):
        actor_mask=self.safety_active.clone()
        if self.cfg.support_stand_hold:
            # Once the previous action has been captured by the hold handoff,
            # newly sampled residuals no longer influence the real motors.
            # Keep those transitions for the critic, not for the actor loss.
            actor_mask &= ~self.settled_balance.active
        if self.reference_runtime is not None:
            obs=self._get_observations()['policy'] if self.reference_runtime.bank.entries else None
            actions,actor_mask=self.reference_runtime.override_actions(actions,self.clock,self.safety_active,obs)
        self.previous_actions.copy_(self.actions);self.actions.copy_(actions.clamp(-1,1))
        self.measure_tick=-1
        # Environment disturbance is external and identical, never gated by policy actions.
        from pxr import Gf,Sdf
        index=(self.clock/self.schedule_dt).round().long().clamp(0,len(self.schedule)-1)
        floor=(self.schedule[index]*self.difficulty[:,None]*self.safety_active[:,None]).detach().cpu()
        changed=(floor!=self.last_floor_values).any(-1).nonzero().flatten().tolist()
        with Sdf.ChangeBlock():
            for i in changed:self.surface_attrs[i].Set(Gf.Vec3f(*floor[i].tolist()))
        self.last_floor_values.copy_(floor)
        contacts=self.contact_channels.read()
        self.human_attention.before_physics(self.prefix_clock if self.natural_start else self.clock,self.dynamics.data.object_state_w,self.robot.data.root_state_w,measured_robot_pair_peak_N=contacts['human_pair_peak_force'])
        self.extras['safety_actor_mask']=actor_mask.clone()
        if self.prefix is not None and ((~self.safety_active).any() or self.cfg.control_mode=='baseline_walk'):
            prefix_targets=self.prefix.before_control()
        else:prefix_targets=None
        if self.safety_active.any() and self.cfg.control_mode!='baseline_walk':self._compute_targets()
        if prefix_targets is not None:
            mask=torch.ones_like(self.safety_active) if self.cfg.control_mode=='baseline_walk' else ~self.safety_active
            self.targets[mask]=prefix_targets[mask]

    def _compute_targets(self):
        d=self.robot.data;n=self.num_envs
        hold_active=None
        if self.cfg.support_stand_hold:
            q=d.root_quat_w
            yaw=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2].square()+q[:,3].square()))
            up=quat_apply(d.body_quat_w[:,self.torso_id],torch.tensor([0.,0.,1.],device=self.device).expand(n,-1))[:,2]
            hold_active,hold_yaw_command=self.stand_hold.update(dt=self.step_dt,
                supported=self.adaptive_support_seen,feet=getattr(self,'foot_force',torch.zeros(n,2,device=self.device)),
                up=up,speed=d.root_lin_vel_w.norm(dim=-1),angular_speed=d.root_ang_vel_w.norm(dim=-1),
                floor_speed=self.last_floor_values.to(self.device).norm(dim=-1),yaw=yaw,
                yaw_rate=d.root_ang_vel_w[:,2],failure=self.failure)
        local=d.root_pos_w-self.scene.env_origins
        # Body displacement is produced ONLY by frozen AGILE joint torques.
        desired=local[:,:2].clone();desired[:,0]=self.cfg.support_body_target_x;desired[:,1]=.22
        velocity=(desired-local[:,:2])*1.6
        velocity=limited_vector(velocity,.20)
        velocity[(desired-local[:,:2]).norm(dim=-1)<.035]=0.
        v3=torch.cat((velocity,torch.zeros(n,1,device=self.device)),dim=-1)
        bodycmd=quat_apply_inverse(d.root_quat_w,v3)
        cmd=torch.cat((bodycmd[:,:2],torch.zeros(n,1,device=self.device),torch.full((n,1),.70,device=self.device)),dim=-1)
        if self.cfg.recovery_feedback:
            recovering=self.recovery_stage>0
            height_goal=torch.where(recovering,torch.full_like(self.clock,.76),torch.full_like(self.clock,.70))
            self.recovery_height_command.add_((height_goal-self.recovery_height_command).clamp(-.03*self.step_dt,.03*self.step_dt))
            cmd[:,3]=self.recovery_height_command
            cmd[recovering,:2]=0.
            if self.cfg.smooth_support_release:
                # Once both hands have caught the tabletop, continuing to walk
                # toward the old approach waypoint fights the real support.
                # AGILE still produces balancing leg torques with zero travel.
                caught=self.recovery_brace_seen&(self.last_floor_values.to(self.device).norm(dim=-1)<.03)
                cmd[caught,:2]=0.
        if self.cfg.support_frame_alignment:
            from .support_frame_alignment import table_facing_walk_yaw
            cmd[:,2]=table_facing_walk_yaw(d.root_quat_w,d.root_ang_vel_w[:,2])
        if hold_active is not None:
            cmd[hold_active,:2]=0.
            cmd[hold_active,2]=hold_yaw_command[hold_active]
        retained_residual=torch.zeros(n,12,device=self.device)
        if getattr(self,'handoff_continuity',None) is not None:
            cmd,retained_residual=self.handoff_continuity.step(cmd)
        teacher_obs=torch.cat((cmd,d.root_lin_vel_b,d.root_ang_vel_b,d.projected_gravity_b,
            d.joint_pos[:,self.nohand_ids]-d.default_joint_pos[:,self.nohand_ids],d.joint_vel[:,self.nohand_ids]*.1,self.teacher_raw),dim=-1)
        if teacher_obs.shape[1]!=83:raise RuntimeError('AGILE schema mismatch')
        with torch.no_grad():self.teacher_raw.copy_(self.teacher(teacher_obs))
        nominal=d.joint_pos.clone();nominal[:,self.leg_ids]=(self.teacher_raw*self.teacher_scale+d.default_joint_pos[:,self.leg_ids]).clamp(self.low[:,self.leg_ids],self.high[:,self.leg_ids])+retained_residual
        for name in ('waist_yaw_joint','waist_roll_joint','waist_pitch_joint'):nominal[:,self.joint_lookup[name]]=0.
        # Open real hand motors. Actor residual can modulate every finger.
        nominal[:,self.hand_ids]=0.
        for side in ('left','right'):
            nominal[:,self.joint_lookup[side+'_hand_thumb_0_joint']]=1.
            nominal[:,self.joint_lookup[side+'_hand_thumb_1_joint']]=.3
        if self.cfg.support_prior:
            from .support_position_first import weighted_support_task
            support_trace=[] if self.cfg.trace_enabled and n<=8 else None
            jacobians=self.robot.root_physx_view.get_jacobians()
            retract=(self.clock>5.)&self.support_seen&(d.projected_gravity_b[:,2]<-.95)
            recovery=None
            if self.cfg.recovery_feedback:
                up=quat_apply(d.body_quat_w[:,self.torso_id],torch.tensor([0.,0.,1.],device=self.device).expand(n,-1))[:,2]
                recovery=self.recovery_controller.update(dt=self.step_dt,
                    foot_force_N=getattr(self,'foot_force',torch.zeros(n,2,device=self.device)),
                    hand_force_N=getattr(self,'support_force',torch.zeros(n,2,device=self.device)),
                    palm_z_m=d.body_pos_w[:,self.palm_ids,2]-self.scene.env_origins[:,None,2],
                    torso_up=up,base_speed_m_s=d.root_lin_vel_w.norm(dim=-1),
                    angular_speed_rad_s=d.root_ang_vel_w.norm(dim=-1),
                    floor_command_norm_m_s=self.last_floor_values.to(self.device).norm(dim=-1),
                    table_top_m=TABLE_TOP,failure=self.failure,
                    table_bimanual_seen=self.adaptive_support_seen if self.cfg.adaptive_support_recovery else self.support_seen,
                    adaptive_clearance=((d.body_pos_w[:,self.palm_ids,2]-self.scene.env_origins[:,None,2]>TABLE_TOP+.17)
                        | ((~self.table_hand_seen)&(d.body_pos_w[:,self.palm_ids,0]-self.scene.env_origins[:,None,0]>TABLE_RIGHT_EDGE+.17)))
                        if self.cfg.adaptive_support_recovery else None)
                if self.cfg.support_stand_hold:
                    # This task stops at a stable support pose. Do not execute
                    # the old lift/withdraw sequence or raise the stance goal.
                    self.recovery_controller.stage.zero_()
                    recovery['stage'].zero_()
                    recovery['lift_mask'].zero_()
                    recovery['natural_mask'].zero_()
                    recovery['support_mask'].fill_(True)
                retract=recovery['natural_mask']
            for i,ids in enumerate(self.arm_ids):
                # A hand which never loaded the table can return naturally
                # while the actual support hand lifts vertically to unload.
                retract=(recovery['natural_mask'] | (recovery['lift_mask']&~self.table_hand_seen[:,i])) if self.cfg.adaptive_support_recovery else retract
                palm=self.palm_ids[i];p=d.body_pos_w[:,palm];q=d.body_quat_w[:,palm]
                if self.cfg.bounded_arm_reference and i==0:
                    shoulder=self.robot.body_names.index('left_shoulder_pitch_link')
                    self.target_palm[:,0,0]=TABLE_RIGHT_EDGE-.030
                    self.target_palm[:,0,1]=(d.body_pos_w[:,shoulder,1]-self.scene.env_origins[:,1]).clamp(0.,.65)
                goal=self.target_palm[:,i]+self.scene.env_origins
                # Clear the edge before lowering; feedback based on current native palm.
                goal=goal.clone();outside=(p[:,0]-self.scene.env_origins[:,0]>TABLE_RIGHT_EDGE-.012)
                goal[outside,2]=TABLE_TOP+.12+self.scene.env_origins[outside,2]
                natural=d.root_pos_w+quat_apply(d.root_quat_w,torch.tensor([.04,.25 if i==0 else -.25,-.22],device=self.device).expand(n,-1))
                if recovery is not None:
                    # Clear the real tabletop before moving back/down. No pose writes.
                    natural[:,0]=torch.maximum(natural[:,0],self.scene.env_origins[:,0]+TABLE_RIGHT_EDGE+.20)
                    if self.cfg.smooth_support_release:
                        # Maintain a real outward task error until the whole
                        # hand has clearance. Old target left only3cm margin.
                        needs_clearance=p[:,0]-self.scene.env_origins[:,0]<TABLE_RIGHT_EDGE+.17
                        natural[needs_clearance,0]=torch.maximum(natural[needs_clearance,0],
                            self.scene.env_origins[needs_clearance,0]+TABLE_RIGHT_EDGE+.27)
                    natural[:,2]=torch.where(p[:,0]-self.scene.env_origins[:,0]<TABLE_RIGHT_EDGE+.17,
                        torch.maximum(natural[:,2],self.scene.env_origins[:,2]+TABLE_TOP+.20),natural[:,2])
                goal=torch.where(retract[:,None],natural,goal)
                if recovery is not None:
                    lifted=p.clone();lifted[:,2]=self.scene.env_origins[:,2]+TABLE_TOP+.20
                    lift_mask=recovery['lift_mask']&~retract if self.cfg.adaptive_support_recovery else recovery['lift_mask']
                    goal=torch.where(lift_mask[:,None],lifted,goal)
                if self.cfg.bounded_arm_reference and i==0:
                    # The far hand starts below the tabletop. Lift vertically
                    # before advancing across the edge; diagonal reaching can
                    # drive the fingers into the table's vertical side.
                    lift_first=outside&(p[:,2]<self.scene.env_origins[:,2]+TABLE_TOP+.10)&~retract
                    if recovery is not None:lift_first &= recovery['support_mask']
                    goal[lift_first,:2]=p[lift_first,:2]
                pos_step=limited_vector((goal-p)*4.,.45)*self.step_dt
                rot_step=limited_vector(rotation_error(self.target_quat[:,i],q)*3.,1.5)*self.step_dt
                rot_step[retract]=0.
                if recovery is not None:rot_step[recovery['lift_mask']]=0.
                j=grasp_point_jacobian(jacobians[:,palm],p-d.body_com_pos_w[:,palm])[:,:,ids+6]
                weighted,error,rot_weight=weighted_support_task(j,pos_step,rot_step,outside,retract,enabled=self.cfg.position_first_support)
                if self.cfg.humanlike_support_orientation:
                    from .humanlike_support import continuous_support_task
                    active=~retract if recovery is None else recovery['support_mask']
                    weighted,error,rot_weight=continuous_support_task(j,pos_step,rot_step,
                        p[:,0]-self.scene.env_origins[:,0]-TABLE_RIGHT_EDGE,
                        active,(weighted,error,rot_weight))
                if self.cfg.smooth_support_release:
                    # A zero angular error with a nonzero angular Jacobian
                    # freezes the old support wrist orientation. After measured
                    # unloading/clearance, let the hand rotate as it withdraws.
                    weighted[retract,3:]=0.
                    error[retract,3:]=0.
                    rot_weight[retract]=0.
                if support_trace is not None:
                    support_trace.append({'goal':goal.detach().cpu().tolist(),'outside':outside.detach().cpu().tolist(),'rot_weight':rot_weight.detach().cpu().tolist(),'retract':retract.detach().cpu().tolist()})
                delta=damped_step(weighted,error,damping=.06).clamp(-.06,.06)
                nominal[:,ids]=d.joint_pos[:,ids]+delta
                if self.cfg.bounded_arm_reference:
                    from .support_arm_reference import advance_arm_reference
                    updated=advance_arm_reference(weighted,error,self.arm_nominal_reference[:,i],d.joint_pos[:,ids],self.low[:,ids],self.high[:,ids])
                    if self.cfg.adaptive_support_recovery:
                        from .support_arm_reference import advance_applied_arm_reference
                        motor_aware=advance_applied_arm_reference(weighted,error,self.arm_nominal_reference[:,i],
                            d.joint_pos[:,ids],self.low[:,ids],self.high[:,ids],self.actions[:,ids]*self.scale[ids])
                        # Preserve support/vertical unloading exactly. Only the
                        # natural withdrawal uses the applied-motor domain.
                        updated=torch.where(retract[:,None],motor_aware,updated)
                    use_reference=torch.ones(n,dtype=torch.bool,device=self.device) if i==0 else (torch.zeros(n,dtype=torch.bool,device=self.device) if recovery is None else ~recovery['support_mask'])
                    self.arm_nominal_reference[:,i]=torch.where(use_reference[:,None],updated,d.joint_pos[:,ids])
                    nominal[:,ids]=torch.where(use_reference[:,None],updated,nominal[:,ids])
            if self.cfg.smooth_support_release:
                issued=torch.stack([self.targets[:,ids] for ids in self.arm_ids],dim=1)
                scaled=torch.stack([self.actions[:,ids]*self.scale[ids] for ids in self.arm_ids],dim=1)
                active,rest=self.arm_rest.update(natural_stage=recovery['natural_mask'],
                    ready=getattr(self,'natural_release_ready',torch.zeros(n,dtype=torch.bool,device=self.device)),
                    speed=d.root_lin_vel_w.norm(dim=-1),angular_speed=d.root_ang_vel_w.norm(dim=-1),
                    issued=issued,scaled_actor=scaled)
                for i,ids in enumerate(self.arm_ids):
                    nominal[:,ids]=torch.where(active[:,None],rest[:,i],nominal[:,ids])
                    self.arm_nominal_reference[:,i]=torch.where(active[:,None],rest[:,i],self.arm_nominal_reference[:,i])
            if support_trace is not None:self.support_prior_control_trace=support_trace
        applied_residual=self.actions*self.scale
        settled_mask=None
        if self.cfg.adaptive_support_recovery:
            applied_residual,settled_mask,self.settled_blend=self.settled_balance.update(
                dt=self.step_dt,natural_stage=hold_active if hold_active is not None else recovery['natural_mask'],
                rest_ready=hold_active if hold_active is not None else self.arm_rest.seen,
                residual=applied_residual,issued_arms=torch.stack([self.targets[:,ids] for ids in self.arm_ids],dim=1))
        target=nominal+applied_residual
        if settled_mask is not None:
            for i,ids in enumerate(self.arm_ids):
                target[:,ids]=torch.where(settled_mask[:,None],self.settled_balance.held_arm_targets[:,i],target[:,ids])
        if self.cfg.preserve_agile_nominal:
            desired_residual=applied_residual[:,self.leg_ids]
            self.leg_residual_command.add_((desired_residual-self.leg_residual_command).clamp(-1.2*self.step_dt,1.2*self.step_dt))
            target[:,self.leg_ids]=nominal[:,self.leg_ids]+self.leg_residual_command
        blend=(self.clock/.20).clamp(0,1)[:,None]
        target=self.start_target*(1-blend)+target*blend
        target=target.clamp(self.low,self.high)
        self.targets+=torch.clamp(target-self.targets,-self.slew*self.step_dt,self.slew*self.step_dt)
        if self.cfg.preserve_agile_nominal:self.targets[:,self.leg_ids]=target[:,self.leg_ids]
        self.targets.clamp_(self.low,self.high)

    def _flush_stage_without_physics(self):
        # Match Isaac's render-side USD processing, with physics explicitly paused.
        previous=self.sim.get_setting('/app/player/playSimulations')
        self.sim.set_setting('/app/player/playSimulations',False)
        try:self.sim.app.update()
        finally:self.sim.set_setting('/app/player/playSimulations',True if previous is None else previous)

    def _apply_action(self):
        if self.approx_start:
            from pxr import Sdf
            restore=self.contacts_disabled&(self.contact_clear_remaining==0)
            with Sdf.ChangeBlock():
                for i in restore.nonzero().flatten().tolist():
                    for attr in self.robot_collision_attrs[i]:attr.Set(True)
            if restore.any():self._flush_stage_without_physics()
            self.contacts_disabled[restore]=False
            self.contact_clear_remaining.clamp_min_(0);self.contact_clear_remaining[self.contact_clear_remaining>0]-=1
        self.robot.set_joint_position_target(self.targets)
        self.robot.set_joint_velocity_target(torch.zeros_like(self.targets))

    def _measure(self):
        if self.measure_tick==self.common_step_counter:return
        self.measure_tick=self.common_step_counter
        self.prefix_clock+=self.step_dt
        self.clock+=self.step_dt*self.safety_active
        d=self.robot.data;contacts=self.contact_channels.read()
        self.foot_force=contacts['foot_force'];self.support_force=contacts['support_force']
        self.human_force=contacts['human_force'];self.bottle_human_force=contacts['bottle_human_force']
        self.ground_force=contacts['ground_forces_w'].norm(dim=-1).sum(-1)
        self.peak_support=torch.maximum(self.peak_support,self.support_force)
        self.peak_human=torch.maximum(self.peak_human,self.human_force);self.peak_bottle_human=torch.maximum(self.peak_bottle_human,self.bottle_human_force)
        self.unsafe_seen|=((self.human_force>.1)|(self.bottle_human_force>.1))&self.safety_active
        self.human_impulse+=self.human_force*self.step_dt
        self.bottle_human_impulse+=self.bottle_human_force*self.step_dt
        support_force_for_bimanual=(contacts['table_support_force']
            if self.cfg.smooth_support_release else self.support_force)
        # Keep the trained observation bit and approach controller's original
        # bilateral semantics. Adaptive completion has a separate measured
        # history, so phase0 balance actions are not changed prematurely.
        support=(support_force_for_bimanual>12.).all(-1)
        if self.cfg.smooth_support_release:
            # A first measured two-hand catch stops approach travel immediately.
            # This does NOT satisfy the separate continuous support-time gate.
            self.recovery_brace_seen |= support & self.safety_active
        self.support_time=torch.where(support,self.support_time+self.step_dt,torch.zeros_like(self.support_time))
        # Six real20ms control intervals total120ms. float32 accumulation is
        # 0.119999997, so use the same numeric tolerance as the phase helper.
        support_duration=.12-1.e-6 if self.cfg.smooth_support_release else .12
        if self.cfg.adaptive_support_recovery:
            from .adaptive_support import update_support_history
            accepted=update_support_history(contacts['table_support_force'],self.table_hand_duration,self.table_hand_seen,self.step_dt)
            self.adaptive_support_seen|=accepted&self.safety_active
        self.support_seen|=(self.support_time>=support_duration)&self.safety_active
        rightp=d.body_pos_w[:,self.palm_ids[1]];b=self.bottles['right'].data
        self.bottle_distance=(b.root_pos_w-rightp).norm(dim=-1)
        self.release_seen|=(self.bottle_distance>.15)&self.safety_active
        rootlocal=d.root_pos_w-self.scene.env_origins
        up=quat_apply(d.body_quat_w[:,self.torso_id],torch.tensor([0.,0.,1.],device=self.device).expand(self.num_envs,-1))
        self.torso_up=up[:,2]
        stand=self.safety_active&(self.clock>4.)&(rootlocal[:,2]>.70)&(rootlocal[:,2]<.88)&(self.torso_up>math.cos(math.radians(10)))&(d.root_lin_vel_w.norm(dim=-1)<.08)&(d.root_ang_vel_w.norm(dim=-1)<.20)&(self.foot_force>20).all(-1)&(self.support_force<8.).all(-1)
        if self.cfg.smooth_support_release:
            self.natural_release_ready=((self.recovery_stage==2)
                &(d.body_pos_w[:,self.palm_ids,2]<d.root_pos_w[:,None,2]+.04).all(-1)
                &((d.body_pos_w[:,self.palm_ids]-d.root_pos_w[:,None]).norm(dim=-1)<.48).all(-1))
            # Real tabletop support under the selected task, natural withdrawal,
            # then the unchanged physical standing gates for two full seconds.
            if self.cfg.support_stand_hold:
                from .stand_hold_objective import standing_gate
                stand = self.safety_active & standing_gate(
                    root_height=rootlocal[:,2], torso_up=self.torso_up,
                    linear_speed=d.root_lin_vel_w.norm(dim=-1),
                    angular_speed=d.root_ang_vel_w.norm(dim=-1),
                    foot_force=self.foot_force, hand_force=self.support_force,
                    support_seen=self.adaptive_support_seen, hold_active=self.stand_hold.active,
                    floor_speed=self.last_floor_values.to(self.device).norm(dim=-1),
                    unsafe_seen=self.unsafe_seen)
            else:
                stand &= self.natural_release_ready & (self.adaptive_support_seen if self.cfg.adaptive_support_recovery else self.support_seen)
        self.stand_time=torch.where(stand,self.stand_time+self.step_dt,torch.zeros_like(self.stand_time))
        # Recovery is defined by outcome, not by a forced two-hand choreography.
        # Support and bottle release remain separately measured subskills.
        self.success=self.safety_active&(self.stand_time>=2.)&~self.unsafe_seen
        person=self.dynamics.data.object_state_w[:,self.human_indices]
        important=d.body_pos_w[:,self.palm_ids+[self.torso_id]]
        self.person_distance=torch.cdist(important,person[:,:,:3]).amin((1,2))
        self.palm_error=((d.body_pos_w[:,self.palm_ids]-self.scene.env_origins[:,None])-self.target_palm).norm(dim=-1)
        badjoint=~torch.isfinite(d.joint_pos).all(-1)
        self.fall_seen|=(rootlocal[:,2]<.38)|(self.torso_up<.3)
        self.failure=(self.human_force>2.)|(self.bottle_human_force>2.)|(rootlocal[:,2]<.38)|(self.torso_up<.3)|badjoint|(rootlocal[:,0]<-.8)|(rootlocal[:,0]>3.8)|(rootlocal[:,1].abs()>1.8)
        self.success &= ~self.failure
        if self.cfg.trace_enabled:
            self.last_physical_trace=[{'step':int(self.common_step_counter),'env':i,'elapsed_s':float(self.clock[i]),'source49_exact_restore':False,'initialization_kind':self.cfg.initialization if hasattr(self.cfg,'initialization') else 'live_native_handoff','prefix_s':float(self.prefix_clock[i]),'safety_active':bool(self.safety_active[i]),'comparison_elapsed_s':float(self.clock[i]),'difficulty':float(self.difficulty[i]),
                'root13':d.root_state_w[i].detach().cpu().tolist(),'joint_q':d.joint_pos[i].detach().cpu().tolist(),'joint_qd':d.joint_vel[i].detach().cpu().tolist(),'targets':self.targets[i].detach().cpu().tolist(),
                'palm_xyz':d.body_pos_w[i,self.palm_ids].detach().cpu().tolist(),'foot_xyz':d.body_pos_w[i,self.foot_ids].detach().cpu().tolist(),'torso_up':float(self.torso_up[i]),
                'bottle_right13':b.root_state_w[i].detach().cpu().tolist(),'chair_root13':self.chair.data.root_state_w[i].detach().cpu().tolist(),
                'human_root13':person[i].detach().cpu().tolist(),'hand_support_N':self.support_force[i].detach().cpu().tolist(),'foot_support_N':self.foot_force[i].detach().cpu().tolist(),
                'torso_pelvis_ground_N':float(self.ground_force[i]),'person_contact_N':float(self.human_force[i]),'bottle_person_contact_N':float(self.bottle_human_force[i]),'person_impulse_Ns':float(self.human_impulse[i]),'bottle_person_impulse_Ns':float(self.bottle_human_impulse[i]),
                'support_seen':bool(self.support_seen[i]),'release_seen':bool(self.release_seen[i]),'unsafe_seen':bool(self.unsafe_seen[i]),'floor_velocity_attribute_m_s':list(self.surface_attrs[i].Get()),'standing_s':float(self.stand_time[i]),'success':bool(self.success[i]),'failure':bool(self.failure[i]),'fall_seen':bool(self.fall_seen[i])} for i in range(self.num_envs)]
        if self.cfg.trace_enabled and self.num_envs<=8 and hasattr(self,'support_prior_control_trace'):
            for i,row in enumerate(self.last_physical_trace):
                row['support_prior_control']={'position_first_support':self.cfg.position_first_support,'timing':'command computed before this physics step','arms':[{'goal_world_m':a['goal'][i],'outside':a['outside'][i],'rot_weight':a['rot_weight'][i],'retract':a['retract'][i]} for a in self.support_prior_control_trace]}
                if self.cfg.smooth_support_release:
                    row['natural_release_ready']=bool(self.natural_release_ready[i])
                    row['recovery_stage']=int(self.recovery_stage[i])
                    row['recovery_angular_unstable_s']=float(self.recovery_angular_unstable_s[i])
                    row['recovery_brace_seen']=bool(self.recovery_brace_seen[i])
                    row['recovery_rest_seen']=bool(self.recovery_rest_seen[i])
                    row['table_support_N']=contacts['table_support_force'][i].detach().cpu().tolist()
                    row['support_acceptance']='any_table_hand' if self.cfg.adaptive_support_recovery else 'both_table_hands'
                    if self.cfg.adaptive_support_recovery:
                        row['adaptive_support_seen']=bool(self.adaptive_support_seen[i])
                        row['settled_balance_active']=bool(self.settled_balance.active[i])
                        row['recovery_residual_fade']=float(self.settled_blend[i])
                        row['leg_residual_command']=self.leg_residual_command[i].detach().cpu().tolist()
                        row['table_hand_seen']=self.table_hand_seen[i].detach().cpu().tolist()
                        row['table_hand_duration_s']=self.table_hand_duration[i].detach().cpu().tolist()
                        if self.cfg.support_stand_hold:
                            row['support_stand_hold_active']=bool(self.stand_hold.active[i])
                            row['support_stand_hold_heading']=float(self.stand_hold.heading[i])
                            row['support_stand_hold_yaw_command']=float(self.stand_hold.yaw_command[i])
        if self.cfg.trace_enabled and self.prefix is not None:
            from single_bottle import mdp as prefix_mdp
            pm=prefix_mdp.measure(self.prefix.host);ps=prefix_mdp._state(self.prefix.host)
            for i,row in enumerate(self.last_physical_trace):
                row['prefix_control']={k:ps[k][i].tolist() for k in ('phase','hold','compact_hold','lower_command','loss_hold','tip_hold','position_window_speed','waypoint','walk_allowed')}
                row['prefix_lower']={'requested':self.prefix.lower.command_filter.requested[i].tolist(),'filtered':self.prefix.lower.command_filter.command[i].tolist(),'enabled':bool(self.prefix.lower.residual.enabled[i]),'hard_failure':bool(self.prefix.lower.residual.hard_failure[i])}
                row['prefix_measurement']={k:pm[k][i].tolist() for k in ('grasped','upright','supported','lift','compact','standing','retract_ready','digit_normal')}
        if self.reference_runtime is not None:self.reference_runtime.observe_outcomes(self.clock,self.unsafe_seen)
        if self.rsi_adapter is not None:self.rsi_adapter.after_measure()
        if self.approx_start:
            ready=(~self.safety_active)&(self.prefix_clock>=1.)&(rootlocal[:,2]>.66)&(self.torso_up>.93)&(self.foot_force>20).all(-1)&(d.root_lin_vel_w.norm(dim=-1)<.15)&(d.root_ang_vel_w.norm(dim=-1)<.35)
            if ready.any():
                self.safety_active[ready]=True;self.clock[ready]=0.;self.handoff_count+=int(ready.sum())
                if self.cfg.output_dir:
                    with open(Path(self.cfg.output_dir)/'handoffs.jsonl','a') as f:
                        for i in ready.nonzero().flatten().tolist():f.write(json.dumps({'env':i,'prefix_s':float(self.prefix_clock[i]),'root13':d.root_state_w[i].tolist(),'protocol':'approximate real pose + zero starting velocity + passive1ssettling','no_physics_reset_at_handoff':True})+'\n')
            self.failure|=(~self.safety_active)&(self.prefix_clock>5.)
        if self.prefix is not None:
            # End-of-step handoff: next PPO action has authority, no physical state writes.
            ready=self.prefix.ready_to_handoff()&~self.safety_active&~self.failure
            if ready.any():
                self.safety_active[ready]=True;self.clock[ready]=0.
                self.start_target[ready]=self.targets[ready]
                self.teacher_raw[ready]=self.prefix.teacher_history()[ready]
                self.handoff_count+=int(ready.sum())
                if self.cfg.output_dir:
                    with open(Path(self.cfg.output_dir)/'handoffs.jsonl','a') as f:
                        for i in ready.nonzero().flatten().tolist():
                            f.write(json.dumps({'step':int(self.common_step_counter),'env':i,'prefix_s':float(self.prefix_clock[i]),'root13':d.root_state_w[i].tolist(),'bottle_right13':b.root_state_w[i].tolist(),'no_physics_reset':True})+'\n')
            self.failure|=(~self.safety_active)&(self.prefix_clock>80.)
        # Metrics are complete episode counts, never a moving raw termination flag.
        self.extras['log']={'Safety/palm_support_N':self.support_force.mean(),'Safety/person_contact_N':self.human_force.mean(),'Safety/palm_distance_m':self.palm_error.mean(),'Safety/torso_up':self.torso_up.mean(),'Safety/difficulty':self.difficulty.mean(),'Safety/release_fraction':self.release_seen.float().mean(),'Safety/bimanual_support_fraction':self.support_seen.float().mean(),'Safety/cumulative_successes':self.total_successes,'Safety/cumulative_episodes':self.total_episodes,'Safety/active_fraction':self.safety_active.float().mean(),'Safety/handoffs':self.handoff_count}

    def _get_dones(self):
        self._measure()
        terminated=self.failure|self.success
        if self.cfg.evaluation_mode:terminated=torch.zeros_like(terminated)
        limit=self.cfg.recovery_time_limit_s if self.cfg.recovery_feedback else 12.
        return terminated,(self.clock>=limit)|(self.episode_length_buf>=self.max_episode_length-1)

    def _get_rewards(self):
        self._measure();d=self.robot.data
        reach=torch.exp(-8*self.palm_error).sum(-1)
        upright=(self.torso_up.clamp(-1,1)+1)*.5
        stable=torch.exp(-2*d.root_ang_vel_w.square().sum(-1))
        support=(self.support_force/50.).clamp(0,1).sum(-1)
        running_time_cost=0.
        if self.cfg.support_stand_hold:
            from .stand_hold_objective import support_stand_shaping
            reach,support,running_time_cost=support_stand_shaping(
                self.palm_error,self.contact_channels.read()['table_support_force'],
                d.root_pos_w[:,2]-self.scene.env_origins[:,2],self.adaptive_support_seen)
        elif self.cfg.smooth_support_release:
            from .release_phase_reward import release_phase_reward
            palms=d.body_pos_w[:,self.palm_ids]
            reach,support,running_time_cost=release_phase_reward(self.palm_error,self.support_force,
                palms[:,:,2]-self.scene.env_origins[:,None,2],
                d.root_pos_w[:,2]-self.scene.env_origins[:,2],
                (palms-d.root_pos_w[:,None]).norm(dim=-1),self.recovery_stage,
                table_top=TABLE_TOP,enabled=True)
        close_penalty=(.20-self.person_distance).clamp_min(0)*20
        action_cost=.03*self.actions.square().sum(-1)+.05*(self.actions-self.previous_actions).square().sum(-1)
        if self.cfg.support_stand_hold:
            action_cost *= self.extras.get('safety_actor_mask',self.safety_active)
        cost=action_cost+.0002*d.joint_vel.square().sum(-1)
        # Real motion/overload proxies, not a medical injury or object damage model.
        self.chair_speed=self.chair.data.root_lin_vel_w.norm(dim=-1)
        self.person_speed=person_speed=self.dynamics.data.object_state_w[:,self.human_indices,7:10].norm(dim=-1).amax(-1)
        surroundings=2*self.chair_speed.square().clamp_max(4)+2*person_speed.square().clamp_max(4)+.002*(self.support_force-200.).clamp_min(0).sum(-1)
        running=2*reach+upright+stable+2*support+2*self.release_seen+3*self.stand_time.clamp_max(2)-close_penalty-cost-surroundings-running_time_cost
        reward=running*self.step_dt+100*self.success.float()-80*self.failure.float()-.03*self.human_force-.03*self.bottle_human_force
        # Physical terminal rewards after the hold handoff still train the
        # critic and propagate credit to earlier effective recovery actions.
        return reward*(self.safety_active if self.cfg.support_stand_hold
                       else self.extras.get('safety_actor_mask',self.safety_active))

    def _get_observations(self):
        d=self.robot.data;root=d.root_pos_w;q=d.root_quat_w
        def relative(p):
            return quat_apply_inverse(q[:,None].expand(-1,p.shape[1],-1),p-root[:,None]).flatten(1)
        palms=d.body_pos_w[:,self.palm_ids];feet=d.body_pos_w[:,self.foot_ids]
        person=self.dynamics.data.object_state_w[:,self.human_indices];b=self.bottles['right'].data
        contact=torch.cat((getattr(self,'foot_force',torch.zeros(self.num_envs,2,device=self.device))/400,getattr(self,'support_force',torch.zeros(self.num_envs,2,device=self.device))/100,getattr(self,'human_force',torch.zeros(self.num_envs,device=self.device))[:,None]/100,getattr(self,'bottle_human_force',torch.zeros(self.num_envs,device=self.device))[:,None]/100),dim=-1)
        phase=torch.stack((self.clock/12,self.difficulty,self.support_seen.float(),self.release_seen.float(),self.stand_time/2,self.unsafe_seen.float()),dim=-1)
        obs=torch.cat((d.root_lin_vel_b,d.root_ang_vel_b,d.projected_gravity_b,d.joint_pos-d.default_joint_pos,d.joint_vel*.1,self.actions,
            relative(palms),d.body_lin_vel_w[:,self.palm_ids].flatten(1),relative(feet),d.body_lin_vel_w[:,self.foot_ids].flatten(1),relative(self.target_palm+self.scene.env_origins[:,None]),
            relative(person[:,:,:3]),person[:,:,7:10].flatten(1),quat_apply_inverse(q,b.root_pos_w-root),b.root_quat_w,b.root_state_w[:,7:],contact,phase,self.teacher_raw),dim=-1)
        if obs.shape[1]!=self.cfg.observation_space:raise RuntimeError(f'Observation contract {obs.shape}')
        return {'policy':obs.clamp(-20,20)}

    def _reset_idx(self,env_ids):
        if env_ids is None:env_ids=self.robot._ALL_INDICES
        if getattr(self,'rsi_adapter',None) is not None:self.rsi_adapter.before_reset(env_ids)
        if hasattr(self,'success'):
            success=self.success[env_ids];failure=self.failure[env_ids]
            if (self.episode_length_buf[env_ids]>0).any():
                self.total_episodes+=len(env_ids);self.total_successes+=int(success.sum());self.total_unsafe+=int(self.unsafe_seen[env_ids].sum())
                self.success_ema=.95*self.success_ema+.05*float(success.float().mean())
                if self.cfg.fixed_difficulty<0 and self.success_ema>.7:self.difficulty[env_ids]=(self.difficulty[env_ids]+.10).clamp_max(1.)
        super()._reset_idx(env_ids)
        self.contact_channels.reset(env_ids)
        if hasattr(self,'handoff_continuity'):self.handoff_continuity.reset(env_ids)
        if hasattr(self,'human_attention'):self.human_attention.reset(env_ids)
        p=observable_reset_plan(self.reference,self.scene.env_origins,env_ids)
        if self.natural_start:
            n=len(env_ids);dev=self.device;t=self.natural_template
            p['articulation_root13']=torch.tensor(t['root_world13'],device=dev).expand(n,-1).clone();p['articulation_root13'][:,:3]+=self.scene.env_origins[env_ids]
            p['joint_q']=torch.tensor(t['q'],device=dev).expand(n,-1).clone();p['joint_qd']=torch.zeros_like(p['joint_q'])
            p['issued_position_target_reference']=p['joint_q'].clone()
            for side in self.bottles:
                j=p['rigid_body_names'].index('object/bottle_'+side)
                p['rigid_body_root13'][:,j]=torch.tensor(t['bottles']['bottle_'+side],device=dev)
                p['rigid_body_root13'][:,j,:3]+=self.scene.env_origins[env_ids]
        if self.approx_start:
            p['articulation_root13'][:,2]+=.015;p['articulation_root13'][:,7:]=0.;p['joint_qd'].zero_()
            target=p['joint_q'].clone();target[:,self.hand_ids]=p['issued_position_target_reference'][:,self.hand_ids];p['issued_position_target_reference']=target
            p['rigid_body_root13'][:,:,7:]=0.
            for side in self.bottles:
                j=p['rigid_body_names'].index('object/bottle_'+side);p['rigid_body_root13'][:,j,2]+=.015
        if self.approx_start:
            from pxr import Sdf
            with Sdf.ChangeBlock():
                for i in env_ids.tolist():
                    for attr in self.robot_collision_attrs[i]:attr.Set(False)
            self.contact_clear_remaining[env_ids]=1;self.contacts_disabled[env_ids]=True
            self._flush_stage_without_physics()
        self.robot.write_root_state_to_sim(p['articulation_root13'],env_ids)
        self.robot.write_joint_state_to_sim(p['joint_q'],p['joint_qd'],env_ids=env_ids)
        for side,obj in self.bottles.items():
            state=p['rigid_body_root13'][:,p['rigid_body_names'].index('object/bottle_'+side)]
            obj.write_root_state_to_sim(state,env_ids)
        indices=[p['rigid_body_names'].index(n) for n in self.dynamic_names]
        if self.natural_start:
            human=self.dynamics.data.default_object_state[env_ids].clone();human[:,:,:3]+=self.scene.env_origins[env_ids,None]
            self.dynamics.write_object_state_to_sim(human,env_ids=env_ids)
            chair=self.chair.data.default_root_state[env_ids].clone();chair[:,:3]+=self.scene.env_origins[env_ids]
            self.chair.write_root_state_to_sim(chair,env_ids)
            self.chair.write_joint_state_to_sim(self.chair.data.default_joint_pos[env_ids],self.chair.data.default_joint_vel[env_ids],env_ids=env_ids)
        else:
            self.dynamics.write_object_state_to_sim(p['rigid_body_root13'][:,indices],env_ids=env_ids)
            self.chair_reset_adapter.reset(self.scene.env_origins,env_ids)
        if hasattr(self,'targets'):
            self.targets[env_ids]=p['issued_position_target_reference'];self.start_target[env_ids]=p['issued_position_target_reference']
            self.robot.set_joint_position_target(self.targets[env_ids],env_ids=env_ids)
            self.robot.set_joint_velocity_target(torch.zeros_like(self.targets[env_ids]),env_ids=env_ids)
            self.teacher_raw[env_ids]=0. if self.natural_start else torch.tensor(self.reference['teacher_history']['teacher_raw12_observed'],device=self.device)
            self.safety_active[env_ids]=not (self.natural_start or self.approx_start);self.prefix_clock[env_ids]=0.
            self.actions[env_ids]=0.;self.previous_actions[env_ids]=0.
            if hasattr(self,'leg_residual_command'):self.leg_residual_command[env_ids]=0.
            if hasattr(self,'arm_nominal_reference'):
                for side,ids in enumerate(self.arm_ids):self.arm_nominal_reference[env_ids,side]=p['joint_q'][:,ids]
            if hasattr(self,'recovery_controller'):self.recovery_controller.reset(env_ids)
            if hasattr(self,'recovery_height_command'):self.recovery_height_command[env_ids]=.70
            if hasattr(self,'recovery_brace_seen'):self.recovery_brace_seen[env_ids]=False
            if hasattr(self,'table_hand_seen'):
                self.table_hand_seen[env_ids]=False
                self.table_hand_duration[env_ids]=0.
                self.adaptive_support_seen[env_ids]=False
                self.settled_balance.reset(env_ids)
                if hasattr(self,'stand_hold'):self.stand_hold.reset(env_ids)
            if hasattr(self,'arm_rest'):self.arm_rest.reset(env_ids)
            for v in (self.clock,self.support_time,self.stand_time,self.peak_human,self.peak_bottle_human,self.human_impulse,self.bottle_human_impulse):v[env_ids]=0.
            for v in (self.support_seen,self.release_seen,self.unsafe_seen,self.success,self.failure,self.candidate_valid,self.fall_seen):v[env_ids]=False
            self.last_floor_values[env_ids.cpu()]=float('nan');self.measure_tick=-1
            self.initial_restore_audit={'schema':'observable49s_cold_reset','env_count':len(env_ids),'no_native_contact_warmstart_restored':True,'same_initialization_required_for_comparison':True,'human_attention':'Original41 measured finite target feedback resumed from recorded49s controller state; no mass/gain/limit change','joint_order_verified':True}

        if self.natural_start or self.approx_start:
            if self.prefix is not None:self.prefix.reset_memory(env_ids)
            if self.reference_runtime is not None:self.reference_runtime.reset(env_ids)
            self.initial_restore_audit={'schema':'natural_policy_prefix_v1','env_count':len(env_ids),'initial_robot_and_bottles':'original41 initial_before_action','dynamic_scene':'original USD authored natural pose','handoff':'real approach to wet area; no state teleport','source49_exact_restore':False}
        if getattr(self,'rsi_adapter',None) is not None:self.rsi_adapter.after_canonical_reset(env_ids)

    def get_training_state(self):
        return {'schema':'safety_recovery_v1','difficulty':self.difficulty.detach().cpu(),'success_ema':self.success_ema,'total_episodes':self.total_episodes,'total_successes':self.total_successes,'total_unsafe':self.total_unsafe,'bank':self.rsi_adapter.state_dict() if self.rsi_adapter is not None else None,'policy_reference_bank':self.reference_runtime.state_dict() if self.reference_runtime is not None else None,'physics_state_restored_on_resume':False}

    def load_training_state(self,state):
        if state['schema']!='safety_recovery_v1' or state['difficulty'].shape!=self.difficulty.shape:raise ValueError('Training state schema/env count mismatch')
        self.difficulty.copy_(state['difficulty'].to(self.device));self.success_ema=state['success_ema']
        for k in ('total_episodes','total_successes','total_unsafe'):setattr(self,k,state[k])
        if state.get('bank') is not None:self.rsi_adapter.load_state_dict(state['bank'])
        if state.get('policy_reference_bank') is not None:self.reference_runtime.load_state_dict(state['policy_reference_bank'])
