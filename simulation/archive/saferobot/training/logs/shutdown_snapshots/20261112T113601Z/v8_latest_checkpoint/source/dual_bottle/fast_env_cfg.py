"""Cartesian residual PPO over physical DLS/AGILE feedback skill controllers."""
from __future__ import annotations
import math
import os
from pathlib import Path
import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg,RewardTermCfg,TerminationTermCfg,ObservationTermCfg
from isaaclab.utils import configclass

from . import fast_mdp
from . import payload_observations
from .skills_env_cfg import IndependentSkillRLEnv,IndependentSkillEnvCfg,PickSkillPPORunnerCfg


class FastSkillRLEnv(IndependentSkillRLEnv):
    """12 policy residuals become35 actual motor/AGILE commands internally."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        from .fast_controller import FastController,FastPolicyActionDomain
        self.motor_hardware_domain=self.rsi_hardware_domain
        self.fast_controller=FastController(self)
        self.rsi_hardware_domain=FastPolicyActionDomain(self)
        self._fast_last_policy_action=torch.zeros((self.num_envs,12),device=self.device)
        self._fast_last_motor_action=torch.zeros((self.num_envs,35),device=self.device)

    def _reset_idx(self,env_ids):
        diagnostics={}
        state=getattr(self,'_fast_state',None)
        if state is not None and self.cfg.skill_name=='carry' and len(env_ids):
            failed=state['loss_hold'][env_ids]>=self.cfg.carry_payload_loss_grace_s
            manager=getattr(self,'termination_manager',None)
            if manager is not None:
                for name in manager.active_terms:
                    if name not in ('success','curriculum_complete') and not manager.get_term_cfg(name).time_out:
                        failed|=manager.get_term(name)[env_ids]
            diagnostics={f'Episode_Diagnostic/payload_{name}':(failed&state['payload_reason_'+name][env_ids]).float().mean()
                for name in ('contact_loss','tilt','low_height','table_support','invalid')}
            diagnostics['Episode_Diagnostic/carry_curriculum_complete']=state['curriculum_done'][env_ids].float().mean()
            diagnostics['Episode_Diagnostic/carry_stable_recaptures']=state['carry_recapture_count'][env_ids].mean()
            diagnostics['Episode_Diagnostic/normal_imbalance_at_terminal']=state['carry_normal_imbalance'][env_ids].mean()
        super()._reset_idx(env_ids)
        if diagnostics:self.extras.setdefault('log',{}).update(diagnostics)
        if hasattr(self,'fast_controller'):
            self.fast_controller.reset(env_ids)
        if hasattr(self,'_fast_last_policy_action'):
            self._fast_last_policy_action[env_ids]=0.

    def step(self,action):
        residual=self.rsi_hardware_domain.apply(action)
        if residual.shape!=(self.num_envs,self.cfg.fast_policy_action_dim):
            raise ValueError('Fast skill actor must produce exactly12 residual actions')
        self._fast_last_policy_action=residual.detach().clone()
        motor=self.fast_controller.command(residual)
        if motor.shape!=(self.num_envs,35) or not torch.isfinite(motor).all():
            raise RuntimeError('Fast controller must produce35 finite physical commands')
        self._fast_last_motor_action=motor.detach().clone()
        # Keep the action manager's actual35 motor command/history contract.
        # The project VecEnv wrapper exposes12 residual actions to PPO.
        return ManagerBasedRLEnv.step(self,motor)


@configclass
class FastSkillEnvCfg(IndependentSkillEnvCfg):
    fast_configured=False
    fast_policy_action_dim=12
    fast_policy_observation_dim=205
    fast_control_version='cartesian_feedback_v3_payload'
    fast_close_distance_m=.012
    fast_approach_backoff_m=.09
    fast_approach_clearance_m=.03
    fast_approach_distance_m=.03
    fast_carry_ready_hold_s=.50
    fast_carry_control_experiment_mode='legacy'
    fast_carry_allow_grip_relaxation=False
    fast_carry_curriculum_mode='full_route'
    fast_carry_curriculum_hold_s=8.
    fast_carry_guard_stop_tilt_deg=10.
    fast_carry_guard_resume_tilt_deg=8.
    fast_carry_guard_stop_slip_m=.006
    fast_carry_guard_resume_slip_m=.005
    fast_carry_guard_stop_axis_deg=6.
    fast_carry_guard_stop_relative_speed_m_s=.04
    fast_carry_guard_resume_relative_speed_m_s=.015
    fast_carry_guard_stop_relative_angular_speed_rad_s=.60
    fast_carry_guard_resume_relative_angular_speed_rad_s=.20
    fast_carry_guard_risk_hold_s=.10
    fast_carry_guard_require_all_digits=True
    fast_carry_guard_resume_hold_s=.30
    fast_carry_guard_recapture_relative_speed_m_s=.003
    fast_carry_guard_recapture_relative_angular_speed_rad_s=.05
    fast_carry_no_progress_grace_s=2.
    fast_carry_lower_velocity_limits=(.15,.10,.60)
    fast_carry_lower_acceleration_limits=(.10,.10,.40)
    fast_carry_corridor_planar_speed_limit_m_s=.10
    fast_carry_object_orientation_speed_rad_s=.10
    fast_carry_object_max_orientation_offset_rad=.30
    fast_carry_object_recenter_speed_m_s=.01
    fast_carry_object_max_relative_shift_m=.02
    fast_carry_object_recenter_deadband_m=.003
    fast_carry_object_minimum_lift_m=.08
    fast_carry_object_velocity_filter_s=.10
    fast_compact_target_body=((.40,.22,.30),(.40,-.22,.30))
    fast_compact_min_bend_deg=25.
    fast_compact_max_bend_deg=140.
    fast_compact_max_elbow_lateral_m=.38
    fast_navigation_position_gain=2.5
    fast_navigation_position_min_speed_m_s=.10
    fast_navigation_translation_speed_cap_m_s=.15
    fast_navigation_yaw_gain=2.
    fast_navigation_turn_threshold_rad=.30
    fast_navigation_turn_side_speed_m_s=.10
    fast_navigation_turn_settle_hold_s=.30
    fast_navigation_turn_max_base_speed_m_s=.03
    fast_navigation_turn_max_base_angular_speed_rad_s=.15
    fast_navigation_corridor_lateral_tolerance_m=.015
    fast_navigation_corridor_yaw_tolerance_rad=.08
    fast_navigation_corridor_forward_speed_m_s=.10
    fast_navigation_corridor_lateral_velocity_damping=.75
    fast_navigation_corridor_lateral_speed_cap_m_s=.08
    fast_xyz_residual_scale_m=.03
    fast_grip_residual_scale=.15
    fast_velocity_residual_scale=.30
    fast_height_residual_scale=.50
    fast_ik_damping=.03
    fast_cartesian_speed_m_s=.035
    fast_finger_motor_rate_rad_s=.5
    fast_place_support_weight_fraction=.80
    fast_place_support_hold_s=.20
    fast_place_down_bias_speed_m_s=.008
    fast_place_max_down_bias_m=.015
    fast_place_load_transfer_height_tolerance_m=.01
    fast_place_align_max_tilt_deg=5.
    fast_place_align_max_angular_speed_rad_s=.15
    fast_place_align_hold_s=.20
    fast_place_realign_lift_m=.02
    fast_place_align_height_tolerance_m=.003
    fast_handoff_bank_path=''
    fast_handoff_bank_sha256=''
    fast_handoff_bank_role='disabled; original measured held837 reset distribution'
    fast_policy_action_mapping={}
    def __post_init__(self):
        super().__post_init__()
        self.fast_configured=True
        self.set_stage(4)

    def set_stage(self,stage):
        IndependentSkillEnvCfg.set_stage(self,stage)
        if not self.fast_configured:return
        if int(stage)!=4:raise ValueError('Fast skills use the original full office stage4')
        self.skill_control_version=self.fast_control_version
        self.fast_policy_action_mapping={'schema_version':1,'policy_action_dimension':12,
            'actual_motor_action_dimension':35,
            'order':('left_dx','left_dy','left_dz','right_dx','right_dy','right_dz',
                'left_grip','right_grip','vx','vy','yaw_rate','height'),
            'bounds':(-1.,1.),'xyz_frame':'root-yaw-oriented Cartesian displacement',
            'xyz_residual_scale_m':self.fast_xyz_residual_scale_m,
            'grip_residual_scale':self.fast_grip_residual_scale,
            'velocity_residual_scale_normalized':self.fast_velocity_residual_scale,
            'height_residual_scale_normalized':self.fast_height_residual_scale,
            'cartesian_target_speed_m_s':self.fast_cartesian_speed_m_s,
            'grasp_frame_memory':'latch actual measured bottle-in-palm offset and palm orientation only after real upright unsupported grasp; no physics state writes',
            'controller':'model-based batched damped-least-squares Cartesian feedback plus frozen AGILE legs',
            'baseline_targets':'physical-event geometric goals, not animation/time trajectories',
            'pick_table_goal':'reset measured world bottle anchor remains fixed through approach/close; real bottle positions become lift anchors only after confirmed grip/preload hold',
            'safe_approach':{'backoff_m':self.fast_approach_backoff_m,
                'clearance_m':self.fast_approach_clearance_m,'pretarget_reach_m':self.fast_approach_distance_m,
                'close_distance_m':self.fast_close_distance_m,
                'early_palm_orientation':'world upright root-yaw identity until physical grasp latch',
                'finger_motor_rate_rad_s':self.fast_finger_motor_rate_rad_s,
                'lift_requires':'commanded closed-finger preload>=95% plus actual dual grip/upright continuous .3s'},
            'compact_target_body_m':self.fast_compact_target_body,
            'compact_anatomy':{'definition':'angle between measured shoulder-to-elbow and elbow-to-wrist link vectors; straight0deg',
                'body_links':('shoulder_pitch_link','elbow_link','wrist_yaw_link'),
                'bend_range_degrees':(self.fast_compact_min_bend_deg,self.fast_compact_max_bend_deg),
                'maximum_elbow_lateral_root_m':self.fast_compact_max_elbow_lateral_m,
                'bottle_body_region':'x[.12,.43], signed side y[.08,.35], z[.13,.48]m'},
            'palm_orientation_source':'static body-frame palm quaternions measured in physical held837/controlstep838',
            'palm_orientation_source_trace_sha256':'48f5421a011949e171f0c332c267e2aeb1533231e615ff12c5146ff3f295a881',
            'standing':'all lower xyz residuals and feedforward exactly zero forpick/place',
            'walking':'physical held/lift/compact/standing .5s before initial walk; actual route_done stops',
            'carry_safety':{'mode':self.fast_carry_control_experiment_mode,
                'schema':'actor205/12, unchanged173prefix plus measured32; explicit append-only checkpoint migration required',
                'stop_tilt_deg':self.fast_carry_guard_stop_tilt_deg,'resume_tilt_deg':self.fast_carry_guard_resume_tilt_deg,
                'stop_slip_m':self.fast_carry_guard_stop_slip_m,'resume_slip_m':self.fast_carry_guard_resume_slip_m,
                'risk_hold_s':self.fast_carry_guard_risk_hold_s,'recovery_hold_s':self.fast_carry_guard_resume_hold_s,
                'stable_recapture':'only within immutable initial20mm grasp volume, real dual contact/unsupported/lift/upright/compact/standing and low relative speed for recovery hold; no physics writes',
                'velocity_limits_m_s_rad_s':self.fast_carry_lower_velocity_limits,
                'acceleration_limits_m_s2_rad_s2':self.fast_carry_lower_acceleration_limits,
                'limits_order':'after learned lower residuals; physical component/planar caps and slew; hard pause zero wins',
                'reward_grasp_point':'same active calibrated bottle-in-palm offset as actual controller; nominal fallback only before calibration',
                'potential_frame_changes':'new grasp latch, calibration offset changes, rebaseline and phase changes invalidate progress; observations retain qualified173-feature semantics',
                'pressure_metric':'bounded opposing normal-amplitude imbalance only; no high-force bonus or full-wrench/friction claim',
                'allow_grip_relaxation':self.fast_carry_allow_grip_relaxation,
                'failure_reasons':'contact_loss, tilt, low_height, table_support, invalid; original composite grace unchanged'},
            'release':{'support':'each bottle signed worldZ table normal force, not any-contact magnitude',
                'pre_descent_alignment':{'maximum_bottle_tilt_deg':self.fast_place_align_max_tilt_deg,
                    'maximum_bottle_angular_speed_rad_s':self.fast_place_align_max_angular_speed_rad_s,
                    'unsupported_alignment_hold_s':self.fast_place_align_hold_s,
                    'retry':'if either held bottle tilts during descent, stop downward bias, lift actual control point before rotating clear of table',
                    'retry_lift_m':self.fast_place_realign_lift_m,
                    'retry_height_tolerance_m':self.fast_place_align_height_tolerance_m},
                'minimum_weight_fraction':self.fast_place_support_weight_fraction,
                'support_hold_s':self.fast_place_support_hold_s,
                'downward_goal_bias_speed_m_s':self.fast_place_down_bias_speed_m_s,
                'maximum_downward_goal_bias_m':self.fast_place_max_down_bias_m,
                'load_transfer_near_surface_m':self.fast_place_load_transfer_height_tolerance_m,
                'load_transfer_trigger':'actual table contact OR measured bottle centre within surface-height tolerance; still requires aligned descent and real load gate before release',
                'opening_hold':'latch actual palm plus calibrated active grasp offset in world coordinates; no nominal goal pursuit',
                'authorization':'latched after verified load transfer; no reclose on transient table contact loss',
                'retreat_requires':'commanded open-finger preload<=5% plus actual released bottles',
                'success':'unchanged actual support/upright/release, >=8cm hand clearance and2s stable hold'},
            'rollout_state_writes':False,'attachments':False,'root_forces':False}
        # Preserve the saved physical affine35 mapping inside this explicit
        # policy12/motor35 contract, needed to restore the real controller.
        self.skill_action_mapping={**self.skill_action_mapping,
            'control_version':self.fast_control_version,'policy_action_dimension':12,
            'actual_motor_action_dimension':35,'fast_policy':self.fast_policy_action_mapping}
        self.skill_observation_layout={**self.skill_observation_layout,'schema_version':4,
            'policy_width':205,'base_prefix_width':173,'payload_feedback_width':32,'last_action_width':35,
            'task':'measured bottle features30 + physical fast phase6 + dual contacts2 + actual navigation error5',
            'last_action':'actual bounded35 motor/AGILE commands; not residual12',
            'future_animation_or_reference':False,'payload_feedback':payload_observations.FEATURE_SPEC}
        self.observations.policy.task.func=fast_mdp.observe_task
        self.observations.policy.payload_feedback=ObservationTermCfg(func=payload_observations.observe_payload_feedback)
        self.events.skill_state=EventTermCfg(func=fast_mdp.reset_fast_state,mode='reset')
        self.events.skill_motor_filter=None
        self.terminations.success=TerminationTermCfg(func=fast_mdp.success)
        self.terminations.grip_lost=TerminationTermCfg(func=fast_mdp.payload_lost)
        self.terminations.curriculum_complete=TerminationTermCfg(func=fast_mdp.curriculum_complete)
        self.carry_payload_loss_grace_s=.30
        self.rewards.reach.weight=0.
        self.rewards.lift.weight=0.
        self.rewards.place.weight=0.
        self.rewards.grasp.weight=.05 if self.skill_name=='carry' else 1.5 if self.skill_name=='pick' else .5
        self.rewards.carry.func=fast_mdp.carry_hold_reward
        self.rewards.carry.weight=.10 if self.skill_name=='carry' else 0.
        self.rewards.navigation.func=fast_mdp.navigation_progress
        self.rewards.navigation.weight=8. if self.skill_name=='carry' else 0.
        self.rewards.phase_progress.func=fast_mdp.phase_progress
        self.rewards.phase_progress.weight=5.
        self.rewards.success.func=fast_mdp.success_reward
        self.rewards.success.weight=40.
        self.rewards.compact_arms.weight=.05 if self.skill_name=='carry' else 2. if self.skill_name=='pick' else 0.
        if self.skill_name=='carry':self.rewards.upright.weight=.05
        self.rewards.compact_arms.func=fast_mdp.compact_arm_reward
        self.rewards.goal_progress=RewardTermCfg(func=fast_mdp.task_progress,weight=0. if self.skill_name=='carry' else 8.)
        self.rewards.policy_residual=RewardTermCfg(func=fast_mdp.residual_l2,weight=-.01)
        self.rewards.task_failure=RewardTermCfg(func=fast_mdp.terminal_failure,weight=-40. if self.skill_name!='pick' else 0.)
        self.rewards.task_timeout=RewardTermCfg(func=fast_mdp.terminal_timeout,weight=-10. if self.skill_name!='pick' else 0.)
        self.rewards.curriculum_progress=RewardTermCfg(func=fast_mdp.curriculum_reward,weight=20. if self.skill_name=='carry' else 0.)
        self.rewards.carry_slip=RewardTermCfg(func=fast_mdp.carry_slip_penalty,weight=-.10 if self.skill_name=='carry' else 0.)
        self.rewards.carry_tilt=RewardTermCfg(func=fast_mdp.carry_tilt_penalty,weight=-.10 if self.skill_name=='carry' else 0.)
        self.rewards.carry_normal_imbalance=RewardTermCfg(func=fast_mdp.carry_normal_imbalance_penalty,weight=0.)
        self.rewards.carry_no_progress=RewardTermCfg(func=fast_mdp.carry_idle_penalty,weight=-.25 if self.skill_name=='carry' else 0.)
        self.initial_policy_action=tuple([0.]*12)
        self.initial_action_noise_std=tuple([.05]*6+([.15]*2 if self.skill_name=='carry' else [.03]*2)+[.10]*3+[.03])
        self.task_final_phase=3 if self.skill_name!='place' else 5
        self.episode_length_s={'pick':40.,'carry':120.,'place':35.}[self.skill_name]
        if self.skill_name=='carry':
            # Geometric feedback goals for a measured loaded side-step turn.
            # No root pose, foot pose, or clock-based trajectory is applied.
            self.route_waypoints=tuple((x,y,.72,yaw) for x,y,yaw in (
                (0.,0.,0.),(-.19,0.,0.),(-.35,.17,math.pi/2),
                (-.35,.74864,math.pi/2),(-.18,.58,0.),(-.18,.74864,0.),
                (2.10,.74864,0.),(1.93,.58,-math.pi/2),(1.93,0.,-math.pi/2),
                (1.76,.17,-math.pi),(1.72,0.,-math.pi)))
            self.route_waypoint_position_tolerance_m=(.085,.085,.085,.085,.085,.015,.015,.085,.085,.085,.085)
            self.route_waypoint_yaw_tolerance_rad=(.20,.20,.20,.20,.20,.05,.05,.20,.20,.20,.20)
            mode=self.fast_carry_curriculum_mode
            if mode not in ('hold','straight','turn','full_route'):raise ValueError('Unknown explicit carry curriculum')
            if mode in ('hold','straight'):self.route_waypoints=self.route_waypoints[:1 if mode=='hold' else 2]
            elif mode=='turn':
                angle=math.pi/6;radius=self.fast_navigation_turn_side_speed_m_s/.60
                self.route_waypoints=self.route_waypoints[:2]+((-.19+radius*(math.cos(angle)-1.),radius*math.sin(angle),.72,angle),)
            if mode!='full_route':
                self.route_waypoint_position_tolerance_m=(.04,)*len(self.route_waypoints)
                self.route_waypoint_yaw_tolerance_rad=(.20,)*len(self.route_waypoints)
                self.episode_length_s={'hold':15.,'straight':25.,'turn':35.}[mode]
            self.route_navigation_yaw_only=True
            self.fast_policy_action_mapping['navigation']={
                'waypoints':self.route_waypoints,
                'position_tolerance_m':self.route_waypoint_position_tolerance_m,
                'yaw_tolerance_rad':self.route_waypoint_yaw_tolerance_rad,
                'large_yaw_turn':'vx0; physical body vy=sign(yaw_error)*.10m/s; yaw feedback capped .60rad/s',
                'turn_threshold_rad':self.fast_navigation_turn_threshold_rad,
                'translation_speed_vector_cap_m_s':self.fast_navigation_translation_speed_cap_m_s,
                'turn_before_motion':{'continuous_physical_hold_s':self.fast_navigation_turn_settle_hold_s,
                    'maximum_root_planar_speed_m_s':self.fast_navigation_turn_max_base_speed_m_s,
                    'maximum_root_angular_norm_rad_s':self.fast_navigation_turn_max_base_angular_speed_rad_s,
                    'also_requires':'actual valid dual payload and compact arms; resets after waypoint change or payload/compact loss'},
                'corridor_waypoint':6,
                'corridor_forward_requires_lateral_error_m':self.fast_navigation_corridor_lateral_tolerance_m,
                'corridor_forward_requires_yaw_error_rad':self.fast_navigation_corridor_yaw_tolerance_rad,
                'position_feedback_frame':'target heading; removes far-goal/yaw cross-track contamination before transforming velocity to actual body frame',
                'position_min_correction_speed_m_s':self.fast_navigation_position_min_speed_m_s,
                'corridor_forward_speed_cap_m_s':self.fast_navigation_corridor_forward_speed_m_s,
                'corridor_lateral_velocity_damping':self.fast_navigation_corridor_lateral_velocity_damping,
                'corridor_lateral_speed_cap_m_s':self.fast_navigation_corridor_lateral_speed_cap_m_s,
                'corridor_lateral_feedback':'world y position error*positiongain minus measured world vy*damping; no minimum lateral correction floor in corridor',
                'source':'physical loaded-turn diagnostic env3: vy+.10,wz+.60; no animation or state writes',
                'geometry_limit':'nominal static collider sweep clear; minimum corridor AABB clearance .0161m, dynamic feasibility not guaranteed'}
            self.fast_policy_action_mapping['navigation']['curriculum']={'mode':mode,
                'hold_duration_s':self.fast_carry_curriculum_hold_s,
                'terminal_semantics':'curriculum_complete is auxiliary and never full-route success; only full_route may fire success'}
        bank=os.environ.get('SAFEROBOT_FAST_HANDOFF_BANK',self.fast_handoff_bank_path)
        if bank:
            from .fast_reset_bank import load_handoff_bank,reset_fast_handoff_state
            path=Path(bank).expanduser().resolve(strict=True)
            _,self.fast_handoff_bank_sha256=load_handoff_bank(path)
            self.fast_handoff_bank_path=str(path)
            if self.skill_name in ('carry','place'):
                self.fast_handoff_bank_role='conditional measured compact-handoff reset; source pickup/navigation are not credited as task success'
                self.events.reference_state=EventTermCfg(func=reset_fast_handoff_state,mode='reset')
            else:
                self.fast_handoff_bank_role='audit input only; natural reset unchanged'
        self.task_scope={'pick':'Fast hybrid feedback+residual standing natural-reset dual grasp, lift>=10cm and compact hold>=.5s; no animation',
            'carry':'Fast hybrid feedback+residual compact dual carry and ordered office navigation; measured held reset, pickup not evaluated',
            'place':'Fast hybrid feedback+residual real support/release/retreat placement stable2s; measured held destination reset, pickup/navigation not evaluated'}[self.skill_name]
        if self.skill_name=='carry' and self.fast_carry_curriculum_mode!='full_route':
            self.task_scope=f"Auxiliary carry curriculum {self.fast_carry_curriculum_mode}; measured real handoff reset; not complete-route or full-delivery success"

    def set_carry_curriculum(self,mode,control_mode=None):
        """Explicit pre-construction task derivation; never a rollout reset."""
        self.fast_carry_curriculum_mode=str(mode)
        if control_mode is not None:self.fast_carry_control_experiment_mode=str(control_mode)
        self.set_stage(4)


@configclass
class FastPickSkillEnvCfg(FastSkillEnvCfg):
    skill_name='pick'


@configclass
class FastCarrySkillEnvCfg(FastSkillEnvCfg):
    skill_name='carry'


@configclass
class FastPlaceSkillEnvCfg(FastSkillEnvCfg):
    skill_name='place'


@configclass
class FastPickSkillPPORunnerCfg(PickSkillPPORunnerCfg):
    experiment_name='saferobot_fast_pick_v1'
    save_interval=25
    max_iterations=1000
    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std=.05
        self.algorithm.learning_rate=3.e-4
        self.algorithm.entropy_coef=0.


@configclass
class FastCarrySkillPPORunnerCfg(FastPickSkillPPORunnerCfg):
    experiment_name='saferobot_fast_carry_v1'


@configclass
class FastPlaceSkillPPORunnerCfg(FastPickSkillPPORunnerCfg):
    experiment_name='saferobot_fast_place_v1'
