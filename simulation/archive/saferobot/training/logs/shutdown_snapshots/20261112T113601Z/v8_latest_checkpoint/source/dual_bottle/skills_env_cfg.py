"""Three independent contact-based skills, without animation references."""
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.utils import configclass

from . import mdp, skills_mdp
from . import skills_carry_place as cp
from .rsi_env_cfg import ReferenceStateLiftEnvCfg, ReferenceStateRLEnv, ReferenceStatePPORunnerCfg


class IndependentSkillRLEnv(ReferenceStateRLEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if list(self.action_manager.active_terms) != ['upper_body_joint_pos', 'lower_body_joint_pos'] or list(self.action_manager.action_term_dim) != [31, 4]:
            raise ValueError('Skills require upper31 then lower4 action layout')
        self.rsi_hardware_domain.domain['independent_skill'] = self.cfg.skill_action_mapping

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        # Manager reset zeros raw action buffers, but raw0 means the affine
        # close-pose offsets rather than the actual neutral/held reset target.
        # Initialize sensor/history buffers after that clear, without touching
        # the reset motor preload or the freshly reset simulation state.
        skills_mdp.reset_action_history(self, env_ids)

    def step(self, action):
        import torch
        requested = skills_mdp.standing_action(self, action)
        bounded = torch.clamp(requested, min=self.rsi_hardware_domain.lower, max=self.rsi_hardware_domain.upper)
        filtered = skills_mdp.limit_upper_motor_rate(self, bounded)
        executed = self.rsi_hardware_domain.apply(filtered)
        return ManagerBasedRLEnv.step(self, executed)


@configclass
class IndependentSkillEnvCfg(ReferenceStateLiftEnvCfg):
    skill_name = 'pick'
    skill_configured = False
    skill_action_mapping = {}
    skill_observation_layout = {}
    initial_action_noise_std = ()
    skill_upper_motor_rate_rad_s = 1.
    skill_finger_motor_rate_rad_s = 2.
    skill_animation_reference_enabled = False
    skill_control_version = 'neutral_reset_motor_history_v2'
    def __post_init__(self):
        super().__post_init__()
        self.skill_configured = True
        self.set_stage(4)

    def set_stage(self, stage):
        if not self.skill_configured:
            return ReferenceStateLiftEnvCfg.set_stage(self, stage)
        if int(stage) != 4:
            raise ValueError('Independent skills use original office stage4 only')
        ReferenceStateLiftEnvCfg.set_stage(self, 4)
        if self.skill_name not in ('pick', 'carry', 'place'):
            raise ValueError('Unknown independent skill')
        # One shared absolute affine action mapping, large enough to bend the
        # elbows/retract bottles while preserving real joint-limit projection.
        upper = self.actions.upper_body_joint_pos
        upper.scale = {name: max(float(value), .35 if name.startswith('waist_') else .7 if 'shoulder_roll' in name else .8 if 'shoulder_yaw' in name else 1.5 if ('shoulder_pitch' in name or 'elbow' in name) else 1.3 if 'wrist' in name else float(value))
                       for name, value in upper.scale.items()}
        self.skill_action_mapping = {'schema_version': 2, 'control_version': self.skill_control_version, 'policy_action_dimension': 35,
            'upper_joint_order': tuple(self.rsi_upper_joint_order), 'upper_offset_rad': dict(upper.offset),
            'upper_scale_rad': dict(upper.scale), 'meaning': 'absolute affine joint position and normalized AGILE velocity/height commands',
            'lower_order': ('vx', 'vy', 'yaw_rate', 'height'), 'lower_velocity_caps': (.35, .20, .60),
            'height': '.70+.02*clamp(raw,-1,1) metres',
            'standing_gate': 'pick/place physical vx,vy,yaw_rate commands exactly zero; AGILE still balances the free robot',
            'carry_gate': 'zero vx,vy,yaw_rate until physical held+compact arm state continuous0.3s; learned velocity until measured ordered route done, then zero while settling',
            'finger_contact_interlock': 'carry preserves closing preload; place permits each hand to open only after its assigned bottle is near its actual target and supported by the actual desk; per-bottle release may be sequential',
            'motor_target_rate_limit_rad_s': {'upper_nonfinger': self.skill_upper_motor_rate_rad_s,
                'finger': self.skill_finger_motor_rate_rad_s,
                'reset_memory': 'actual post-reset joint_pos_target, including physical closed-finger motor preload; no rollout state writes'},
            'reset_action_history': 'after manager resets, action/prev_action upper fields equal actual reset motor target affine inverse; lower(0,0,0,1); observation buffers only, no action processing or physics-state write',
            'rollout_root_or_bottle_state_writes': False, 'animation_trajectory_or_clock': False}
        self.skill_observation_layout = {'schema_version': 2, 'policy_width': 173,
            'proprioception_and_last_actual_action': 'same base G1 sensor layout for all three policies',
            'reset_last_action': 'actual reset upper motor targets expressed in shared affine action mapping, and lower(0,0,0,1)',
            'task': 'measured relative bottles, physical skill phase onehot6, assigned dual contacts2, active navigation error5',
            'reference_or_future_pose_observations': False}
        self.observations.policy.task.func = skills_mdp.observe_task
        self.rewards.reach.func = skills_mdp.reach
        self.rewards.lift.func = skills_mdp.lift
        self.rewards.carry.func = cp.carry_hold_reward
        self.rewards.navigation.func = cp.carry_navigation_reward
        self.rewards.place.func = cp.place_reward
        self.rewards.phase_progress.func = skills_mdp.phase_progress
        self.rewards.success.func = skills_mdp.success_reward
        self.rewards.reach.weight = 3. if self.skill_name == 'pick' else 0.
        self.rewards.grasp.weight = 4. if self.skill_name != 'place' else 1.
        self.rewards.lift.weight = 6. if self.skill_name == 'pick' else 0.
        self.rewards.carry.weight = 4. if self.skill_name == 'carry' else 0.
        self.rewards.navigation.weight = 6. if self.skill_name == 'carry' else 0.
        self.rewards.place.weight = 8. if self.skill_name == 'place' else 0.
        self.rewards.phase_progress.weight = 4.
        self.rewards.success.weight = 40.
        self.rewards.compact_arms = RewardTermCfg(func=cp.compact_arm_reward, weight=4. if self.skill_name != 'place' else .25)
        self.rewards.stand = RewardTermCfg(func=skills_mdp.stand_reward, weight=.5 if self.skill_name != 'carry' else 0.)
        self.terminations.success = TerminationTermCfg(func=skills_mdp.success)
        self.terminations.grip_lost = TerminationTermCfg(func=skills_mdp.grip_lost)
        self.terminations.carry_payload_lost = None
        self.events.skill_state = EventTermCfg(func=skills_mdp.reset_pick_state if self.skill_name == 'pick' else cp.reset_skill_state, mode='reset')
        self.events.skill_motor_filter = EventTermCfg(func=skills_mdp.reset_motor_filter, mode='reset')
        self.episode_length_s = {'pick': 20., 'carry': 100., 'place': 20.}[self.skill_name]
        if self.skill_name == 'pick':
            # Match the genuine physical teacher's neutral, ungrasped reset.
            # In particular, beginning in the geometric pregrasp pose would
            # skip the demonstrated initial state and alter BC's sensor input.
            values = {name: 0. for name in self.rsi_upper_joint_order}
            self.upper_init_seed = values
            self.events.reset_upper_seed = EventTermCfg(func=mdp.reset_upper_seed, mode='reset')
            self.events.reference_state = None
            self.rsi_fraction = 0.
            self.rsi_fullroom_reference_fraction = 0.
            self.rsi_initial_phase = 0
            self.rsi_natural_grasp_evaluation = True
            self.task_final_phase = 2
            initial = values
        else:
            self.events.reset_upper_seed = None
            self.upper_init_seed = {}
            self.rsi_fraction = 1.
            self.rsi_fullroom_reference_fraction = 1.
            self.rsi_frame_indices = (self.rsi_held_frame_index,)
            self.rsi_initial_phase = 3 if self.skill_name == 'carry' else 4
            self.rsi_reset_target_xy = () if self.skill_name == 'carry' else (1.72, 0.)
            self.rsi_reset_target_yaw = 0. if self.skill_name == 'carry' else 3.141592653589793
            self.rsi_natural_grasp_evaluation = False
            self.task_final_phase = 3 if self.skill_name == 'carry' else 5
            from .rsi_mdp import load_reference
            data, _ = load_reference(self.rsi_reference_path)
            initial = next(state for state in data['states'] if state['frame_index'] == self.rsi_held_frame_index)['upper_motor_target_rad']
        self.initial_policy_action = tuple((initial[name] - upper.offset[name]) / upper.scale[name] for name in self.rsi_upper_joint_order) + (0., 0., 0., 1.)
        self.initial_action_noise_std = tuple(.03 if '_hand_' in name and self.skill_name == 'carry' else .05 if '_hand_' in name else .05 if self.skill_name == 'carry' else .06 for name in self.rsi_upper_joint_order) + ((.40, .40, .30, .03) if self.skill_name == 'carry' else (.03, .03, .03, .03))
        self.task_scope = {'pick': 'Independent standing dual-bottle grasp, physical lift>=10cm and natural compact-arm hold>=0.5s, from ungrasped table reset',
            'carry': 'Independent learned walking with two bottles and compact arms over ordered office route; measured held reset only, prior pickup not evaluated',
            'place': 'Independent standing dual-bottle lowering, table support, release and hand retreat stable2s at destination; measured held reset only, prior pickup/navigation not evaluated'}[self.skill_name]


@configclass
class PickSkillEnvCfg(IndependentSkillEnvCfg):
    skill_name = 'pick'


@configclass
class CarrySkillEnvCfg(IndependentSkillEnvCfg):
    skill_name = 'carry'


@configclass
class PlaceSkillEnvCfg(IndependentSkillEnvCfg):
    skill_name = 'place'


@configclass
class PickSkillPPORunnerCfg(ReferenceStatePPORunnerCfg):
    experiment_name = 'saferobot_skill_pick'
    max_iterations = 3000
    save_interval = 25
    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = .08
        self.algorithm.entropy_coef = .0001


@configclass
class CarrySkillPPORunnerCfg(PickSkillPPORunnerCfg):
    experiment_name = 'saferobot_skill_carry'


@configclass
class PlaceSkillPPORunnerCfg(PickSkillPPORunnerCfg):
    experiment_name = 'saferobot_skill_place'
