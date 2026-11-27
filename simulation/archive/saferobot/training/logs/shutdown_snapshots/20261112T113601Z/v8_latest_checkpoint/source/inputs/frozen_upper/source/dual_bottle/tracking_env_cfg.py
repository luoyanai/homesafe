"""Full-office MotionBricks reference tracking with real physical delivery.

This is a new observation/action-composition contract, requiring a new model.
The reference is a kinematic training target, never physical success evidence.
"""
import hashlib
import math
import os
from pathlib import Path

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.utils import configclass

from .rsi_env_cfg import ReferenceStateLiftEnvCfg, ReferenceStatePPORunnerCfg, ReferenceStateRLEnv
from . import tracking_mdp


class MotionTrackingRLEnv(ReferenceStateRLEnv):
    """Compose motor/velocity references and learned bounded residuals once."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if list(self.action_manager.active_terms) != ['upper_body_joint_pos', 'lower_body_joint_pos'] or list(self.action_manager.action_term_dim) != [31, 4]:
            raise ValueError('Motion composition requires exact upper31 then lower4 action order')
        self.rsi_hardware_domain.domain['policy_input_domain'] = {'meaning': 'reference residual, not physical raw affine target',
            'raw_lower': [-1.] * 35, 'raw_upper': [1.] * 35}
        self.rsi_hardware_domain.domain['reference_composition'] = self.cfg.motion_action_mapping

    def step(self, action):
        import torch
        if not torch.isfinite(action).all():
            raise RuntimeError('Nonfinite learned reference residual rejected before physical step')
        self._motion_last_policy_residual = action.detach().clone()
        self._motion_last_bounded_residual = action.clamp(-1., 1.).detach().clone()
        composed = tracking_mdp.compose_reference_action(self, action)
        executed = self.rsi_hardware_domain.apply(composed)
        self._motion_last_composed_action = executed.detach().clone()
        # ReferenceStateRLEnv.step would apply the same physical projection a
        # second time. The manager receives the actual executed affine action,
        # so its last_action observation never stores an unbounded residual.
        return ManagerBasedRLEnv.step(self, executed)


@configclass
class MotionTrackingEnvCfg(ReferenceStateLiftEnvCfg):
    motion_reference_path = '/home/ly/saferobot/training/motion_reference/assets/full_delivery_reference.npz'
    motion_reference_sha256 = ''
    motion_manifest_path = ''
    motion_manifest_sha256 = ''
    motion_duration_s = 0.
    motion_generation_output_padding = ()
    motion_task_configured = False
    motion_initialization_mode = 'natural'
    motion_reference_reset_fraction = 0.
    motion_future_seconds = (0., .1, .4)
    motion_upper_residual_scale_rad = ()
    motion_lower_residual_scale = (.5, .5, .5, .5)
    motion_lower_feedforward_source = ''
    motion_action_mapping = {}
    motion_observation_layout = {}
    motion_root_lag_slow_m = .20
    motion_root_lag_stop_m = .65
    motion_root_xy_feedback_kp_s_inv = 2.5
    motion_root_yaw_feedback_kp_s_inv = 2.
    motion_root_feedback_velocity_limits = (.35, .20, .60)
    motion_gate_timeout_s = 12.
    motion_stationary_xy_speed_m_s = .05
    motion_stationary_yaw_rate_rad_s = .10
    motion_stationary_hold_s = .50
    motion_carry_min_lift_m = .08
    motion_joint_reward_std = .35
    motion_motor_reward_std = .20

    def __post_init__(self):
        super().__post_init__()
        path = Path(os.environ.get('SAFEROBOT_MOTION_REFERENCE', self.motion_reference_path)).expanduser().resolve(strict=True)
        data, digest = tracking_mdp.load_reference(path)
        self.motion_reference_path = str(path)
        self.motion_reference_sha256 = digest
        self.motion_manifest_path = data['manifest_path']
        self.motion_manifest_sha256 = data['manifest_sha256']
        self.motion_duration_s = (len(data['phase']) - 1) / data['fps']
        self.motion_generation_output_padding = tuple(data['generation_output_padding'])
        self.motion_lower_feedforward_source = ('recorded_commands' if 'lower_commands_normalized' in data else 'phase3_root_velocity_standing_elsewhere')
        if any(not math.isfinite(value) or value < 0. for value in (self.motion_root_xy_feedback_kp_s_inv, self.motion_root_yaw_feedback_kp_s_inv)):
            raise ValueError('Root-pose velocity feedback gains must be finite and nonnegative')
        if len(self.motion_root_feedback_velocity_limits) != 3 or any(not 0. < limit <= maximum for limit, maximum in zip(self.motion_root_feedback_velocity_limits, (.35, .20, .60))):
            raise ValueError('Root-pose feedback correction caps must fit the existing physical AGILE velocity domain')
        natural = data['manifest'].get('natural_start', {})
        if natural.get('grasp_flags') != [False, False] or natural.get('table_support') != [True, True]:
            raise ValueError('Natural tracking start requires measured ungrasped, table-supported teacher frame0 evidence')
        if data['phase'][0] != 0 or any(abs(float(z) - self.bottle_rest_z) > .04 for z in data['bottle_states_local'][0, :, 2]):
            raise ValueError('Motion frame0 must begin with both bottles at their actual table rest height')
        if self.motion_reference_reset_fraction != 0. or self.motion_initialization_mode != 'natural':
            raise ValueError('Initial full tracking task supports only declared natural frame0 resets; reference-held resets require an explicit new curriculum')
        upper_names = tuple(self.rsi_upper_joint_order)
        if set(map(str, data['upper_joint_names'])) != set(upper_names):
            raise ValueError('Motion clip upper motor ownership differs from the physical robot')
        self.motion_upper_residual_scale_rad = tuple(.12 if '_hand_' in name else .18 for name in upper_names)
        self.motion_action_mapping = {'schema_version': 2, 'policy_action': '35 dimensionless residuals clamped[-1,1]',
            'upper_joint_order': upper_names, 'upper_motor_target': 'reference_upper_motor_targets + residual * residual_scale_rad',
            'upper_residual_scale_rad': self.motion_upper_residual_scale_rad,
            'lower_order': ('vx', 'vy', 'yaw_rate', 'height'),
            'lower_feedforward_source': self.motion_lower_feedforward_source,
            'lower_feedforward': 'Prefer recorded lower_commands_normalized: actual teacher commands in measured prefix, bounded generated root-body velocity/yaw by(.35,.20,.60) in carry, other phases stand. If array absent, only phase3 derives root velocity into actual body; all other phases stand. height raw1=.72m',
            'lower_residual_scale': self.motion_lower_residual_scale,
            'lower_pose_feedback': {'meaning': 'analytic reference pose tracking in AGILE velocity commands plus learned residual; no external root force or state overwrite',
                'xy_gain_s_inv': self.motion_root_xy_feedback_kp_s_inv,
                'yaw_gain_s_inv': self.motion_root_yaw_feedback_kp_s_inv,
                'correction_caps_m_s_m_s_rad_s': self.motion_root_feedback_velocity_limits,
                'position_error_frame': 'target env-local root + env origin minus actual root, rotated into actual root body',
                'yaw_error': 'wrapped reference yaw minus actual yaw',
                'activation': 'reference phase3 and actual ordered route not complete only',
                'composition': 'bounded physical feedback added to reference velocity feedforward, then normalized; add policy residual; final existing AGILE domain clip',
                'completed_route': 'zero planar/yaw feedforward, feedback and residual while waiting for physical standstill gate'},
            'manipulation_motion_gate': 'Reference phase!=3: force physical vx/vy/yaw commands to zero, including policy residuals; height residual remains enabled and AGILE balances the free robot. Reference phase3: enable locomotion until actual ordered route_done, then force zero vx/vy/yaw while settling before place.',
            'carry_to_place_gate': {'maximum_actual_xy_speed_m_s': self.motion_stationary_xy_speed_m_s,
                'maximum_actual_absolute_yaw_rate_rad_s': self.motion_stationary_yaw_rate_rad_s,
                'continuous_stationary_hold_s': self.motion_stationary_hold_s,
                'minimum_actual_bottle_lift_m': self.motion_carry_min_lift_m,
                'also_requires': 'actual complete ordered route, opposing dual contacts, both bottles lifted>=8cm, upright, unsupported'},
            'initial_lift_gate': {'minimum_actual_bottle_lift_m': .10, 'continuous_hold_s': .50,
                'also_requires': 'actual opposing dual contacts, upright and no table support'},
            'carry_height_hysteresis': {'active_only_in_reference_phase': 3,
                'minimum_actual_bottle_lift_m': self.motion_carry_min_lift_m,
                'loss_grace_s': self.carry_payload_loss_grace_s,
                'loss_condition': 'either bottle below carry floor or either bottle table-supported; independent grip loss, bottle tip/drop and collision terminations remain'},
            'physical_projection': 'upper actual hard-q affine bounds; lower normalized[-1,1], then frozen AGILE12',
            'last_action': 'actual composed and projected physical affine action, not the policy residual',
            'reference_joint_tracking': 'upper31 only: waist, both arms and fingers; all12 leg reference errors are masked to zero and excluded from the pose reward; actual legs remain controlled by AGILE locomotion',
            'rollout_state_writes': False}
        self.motion_observation_layout = {'schema_version': 1, 'base_policy_width': 173,
            'future_seconds': self.motion_future_seconds, 'global_width': 8,
            'future_width_each': 97, 'reference_width': 8 + 97 * len(self.motion_future_seconds),
            'future_fields': {'joint_position_error_rad': 43, 'upper_motor_error_rad': 31,
                'reference_root_relative_xyz': 3, 'yaw_error_sin_cos': 2,
                'reference_bottle_xyz_in_robot_frame': 6, 'bottle_xyz_error_in_robot_frame': 6, 'reference_phase_one_hot': 6},
            'global_fields': 'reference phase onehot6, normalized reference time1, physically gated/lag blocked flag1',
            'lookahead': 'Clamped to current physical-event-gated reference phase; joint/motor errors bounded[-5,5]rad',
            'joint_position_error_mask': '43-wide layout retained; upper31 errors active, all12 AGILE leg entries exactly zero',
            'motion_joint_reward': 'Mean squared joint error over actual upper31 indices only; leg reference posture is unconstrained',
            'physical_locomotion': 'AGILE controls actual legs; reference phase3 enables walking, manipulation phases force zero planar/yaw commands; completed route must settle before placement. Root/navigation/payload/release success criteria remain real physics.'}
        self.observations.policy.motion_reference = ObservationTermCfg(func=tracking_mdp.observe_reference)
        self.events.motion_reset = EventTermCfg(func=tracking_mdp.reset_motion_state, mode='reset')
        self.rewards.reach.weight = 2.
        self.rewards.grasp.weight = 4.
        self.rewards.lift.weight = 6.
        self.rewards.carry.weight = 3.
        self.rewards.navigation.weight = 5.
        self.rewards.place.weight = 6.
        self.rewards.phase_progress.weight = 8.
        self.rewards.success.weight = 40.
        self.rewards.motion_joint = RewardTermCfg(func=tracking_mdp.reference_joint_reward, weight=.5)
        self.rewards.motion_motor = RewardTermCfg(func=tracking_mdp.reference_motor_reward, weight=.5)
        self.rewards.motion_root = RewardTermCfg(func=tracking_mdp.reference_root_reward, weight=1.)
        self.rewards.motion_bottle = RewardTermCfg(func=tracking_mdp.reference_bottle_reward, weight=.5)
        self.rewards.motion_residual = RewardTermCfg(func=tracking_mdp.policy_residual_l2, weight=-.02)
        self.terminations.reference_stalled = TerminationTermCfg(func=tracking_mdp.reference_stalled)
        self.terminations.carry_payload_lost = TerminationTermCfg(func=tracking_mdp.carry_payload_lost)
        self.motion_task_configured = True
        self.set_stage(4)
        # A zero-mean fresh actor follows the declared reference feedforward;
        # PPO learns residuals. No demonstration success is inferred from this.
        self.initial_policy_action = (0.,) * 35
        self.viewer.eye = (3.3, -3.5, 2.6)
        self.viewer.lookat = (.9, .1, 1.)

    def set_stage(self, stage):
        if not self.motion_task_configured:
            return ReferenceStateLiftEnvCfg.set_stage(self, stage)
        if int(stage) != 4:
            raise ValueError('MotionTracking is the full original-office task; only stage4 is supported')
        ReferenceStateLiftEnvCfg.set_stage(self, 4)
        self.events.reference_state = None
        self.rsi_fraction = 0.
        self.rsi_fullroom_reference_fraction = 0.
        self.rsi_initial_phase = 0
        self.rsi_natural_grasp_evaluation = True
        self.initial_policy_action = (0.,) * 35
        self.episode_length_s = max(120., getattr(self, 'motion_duration_s', 0.) + 6 * self.motion_gate_timeout_s)
        self.task_scope = 'full natural-start original-office dual-bottle delivery with generated reference feedforward/residual tracking; success requires real physical grasp/lift/ordered-route/placement/release/retreat, never reference time'


@configclass
class MotionTrackingEnvCfgPlay(MotionTrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1


@configclass
class MotionTrackingPPORunnerCfg(ReferenceStatePPORunnerCfg):
    experiment_name = 'saferobot_dual_bottle_motion_tracking'
    max_iterations = 300
    save_interval = 25

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = .03
        self.algorithm.entropy_coef = 0.
