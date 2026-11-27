"""Separate 143-observation/12-leg-action loaded locomotion learner.

Upper manipulation has an explicit frozen-policy or analytic provenance; the
trainable policy changes only leg targets around the frozen AGILE teacher.
"""
from __future__ import annotations
import torch
import isaaclab.envs.mdp as base_mdp
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import (ObservationGroupCfg as ObsGroup, ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm, EventTermCfg as EventTerm)
from isaaclab.utils import configclass
from agile.rl_env.tasks.pick_place.pick_place_tracking_env_cfg import ObservationsCfg as AgileObservationsCfg
from dual_bottle.env_cfg import ActionsCfg, NormalizedAgileAction
from .env_cfg import SingleBottleRLEnv, RightBottlePickCarryEnvCfg, RightBottlePPORunnerCfg
from . import loaded_walk_mdp as mdp
from .loaded_walk_actions import make_loaded_walk_action_type, LoadedWalkPolicyActionDomain, physical_command
from .frozen_upper_policy import DEFAULT_UPPER_CHECKPOINT, DEFAULT_UPPER_SHA256
from dataclasses import asdict
from .smooth_route import SmoothRouteConfig
from .loaded_walk_schema import (OBSERVATION_DIM, ACTION_DIM, ACTION_NAMES, OBSERVATION_TERMS,
    OBSERVATION_DIMS, PAYLOAD_FEATURES, SCHEMA_KIND, RESIDUAL_BOUND_RAD, RESIDUAL_SLEW_RAD_S, RESIDUAL_BLEND_S)

LoadedWalkAgileAction = make_loaded_walk_action_type(NormalizedAgileAction)


class RightBottleLoadedWalkRLEnv(SingleBottleRLEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rsi_hardware_domain = LoadedWalkPolicyActionDomain(self)
        self._loaded_walk_last_policy_action = torch.zeros((self.num_envs, 12), device=self.device)
        from .loaded_walk_curriculum import LoadedWalkCurriculum
        self.loaded_walk_curriculum = LoadedWalkCurriculum(self.num_envs, self.device,
            enabled=self.cfg.loaded_walk_curriculum_enabled,
            adaptive=self.cfg.loaded_walk_curriculum_adaptive,
            initial_level=self.cfg.loaded_walk_curriculum_initial_level)
        source = self.cfg.loaded_walk_upper_source
        if source == "frozen_pick_policy":
            from .frozen_upper_policy import FrozenUpperPolicy
            self.frozen_upper_policy = FrozenUpperPolicy(self)
        elif source == "analytic_zero_ablation":
            self.frozen_upper_policy = None
        else:
            raise ValueError(f"Unknown loaded upper source: {source}")

    def upper_policy_action(self):
        """Fixed upper provider retains the original151/8 observation stream."""
        if self.frozen_upper_policy is None:
            return torch.zeros_like(self._right_last_policy_action)
        return self.frozen_upper_policy()

    def step(self, action):
        residual = self.rsi_hardware_domain.apply(action)
        self._loaded_walk_last_policy_action.copy_(residual.detach())
        mdp.prepare_navigation(self)
        upper = self.upper_policy_action()
        if upper.shape != (self.num_envs, 8) or not torch.isfinite(upper).all():
            raise RuntimeError("Frozen upper provider must return8 finite manipulation actions")
        self._right_last_policy_action.copy_(upper.detach())
        motor = self.right_controller.command(upper)
        lower = self.action_manager.get_term("lower_body_joint_pos")
        active = mdp.locomotion_enabled(self).clone()
        linear_scale, yaw_scale, settle = self.loaded_walk_curriculum.command_scales(
            active, mdp.right_mdp._state(self)["waypoint"], self.step_dt)
        if self.cfg.loaded_walk_navigation_owns_yaw_profile:
            # A second first-corner multiplier can suppress a small steering
            # request below the teacher's effective turn initiation range.
            # The continuous navigator and unchanged physical filter own yaw.
            yaw_scale = torch.ones_like(yaw_scale)
        lower.command_filter.acceleration_scale.fill_(1.)
        lower.command_filter.acceleration_scale[:, 2].copy_(yaw_scale)
        motor[:, 31:33] *= linear_scale[:, None]
        motor[:, 33] *= yaw_scale
        motor[settle, 31:34] = 0.
        if self.right_controller.waist_balance is not None:
            # Current request in m/s, before the unchanged teacher command
            # acceleration/jerk filter; this does not alter the request itself.
            requested_physical = physical_command(motor[:, 31:])
            requested_translation_speed = torch.linalg.vector_norm(requested_physical[:, :2], dim=-1)
            motor = self.right_controller.apply_waist_balance(motor,
                mdp.right_mdp._state(self)["phase"], active,
                mdp._state(self)["hard_failure"], self.common_step_counter,
                requested_translation_speed, requested_physical[:, 0])
        lower.stage_residual(residual, active, mdp._state(self)["hard_failure"])
        if motor.shape != (self.num_envs, 35) or not torch.isfinite(motor).all():
            raise RuntimeError("Loaded walking manager requires35 finite motor inputs")
        self._right_last_motor_action.copy_(motor.detach())
        # The sampled action's authority is captured before physics/automatic reset.
        result = ManagerBasedRLEnv.step(self, motor)
        result[-1]["loaded_walk_actor_mask"] = active
        return result

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if hasattr(self, "_loaded_walk_last_policy_action"):
            self._loaded_walk_last_policy_action[env_ids] = 0.
        curriculum = getattr(self, "loaded_walk_curriculum", None)
        if curriculum is not None:
            curriculum.reset(env_ids)
        provider = getattr(self, "frozen_upper_policy", None)
        if provider is not None:
            provider.reset(env_ids)


@configclass
class LoadedWalkActionsCfg(ActionsCfg):
    lower_body_joint_pos = ActionsCfg().lower_body_joint_pos.copy()
    lower_body_joint_pos.class_type = LoadedWalkAgileAction


@configclass
class LoadedWalkObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=base_mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel)
        gravity = ObsTerm(func=base_mdp.projected_gravity)
        joint_pos = ObsTerm(func=base_mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=base_mdp.joint_vel_rel, scale=.1)
        physical_command = ObsTerm(func=mdp.physical_teacher_command)
        previous_leg_residual = ObsTerm(func=mdp.previous_leg_residual)
        payload = ObsTerm(func=mdp.observe_payload)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy = PolicyCfg()
    agile_policy = AgileObservationsCfg.AgileTeacherPolicyObservationsCfg()


@configclass
class LoadedWalkRewardsCfg:
    physical_loaded_locomotion = RewTerm(func=mdp.reward, weight=1.)


@configclass
class LoadedWalkNaturalEventsCfg:
    reset_natural = EventTerm(func=mdp.reset_natural, mode="reset")


@configclass
class RightBottlePickLoadedWalkEnvCfg(RightBottlePickCarryEnvCfg):
    right_pick_reset_randomization_enabled = False
    actions = LoadedWalkActionsCfg()
    observations = LoadedWalkObservationsCfg()
    rewards = LoadedWalkRewardsCfg()
    events = LoadedWalkNaturalEventsCfg()
    skill_name = "right_pick_loaded_walk"
    right_pick_only = False
    right_policy_action_dim = ACTION_DIM
    right_policy_observation_dim = OBSERVATION_DIM
    right_training_revision = "right_loaded_walk_v8_upper593_adapt"
    right_reward_semantics = {**mdp.REWARD_SEMANTICS, "uniform_learner_reward_scale": .01,
        "scope": "Uniform numerical scale; original physical success and failure definitions retained"}
    loaded_walk_reward_scale = .01
    loaded_walk_masked_ppo = True
    loaded_walk_curriculum_enabled = True
    loaded_walk_curriculum_adaptive = True
    loaded_walk_curriculum_initial_level = 0
    loaded_walk_navigation_owns_yaw_profile = True
    # Explicit candidate-only physical controller; default retains the old path.
    loaded_walk_waist_balance_enabled = True
    loaded_walk_waist_balance_feedback_frame = "root"
    loaded_walk_waist_balance_gain = .25
    loaded_walk_waist_balance_rate_gain_s = .025
    loaded_walk_waist_balance_limit_rad = .035
    loaded_walk_waist_balance_lpf_tau_s = .10
    loaded_walk_waist_balance_blend_s = 1.
    loaded_walk_waist_balance_slew_rad_s = .20
    loaded_walk_waist_balance_translation_gate_enabled = True
    loaded_walk_waist_balance_translation_gate_min_m_s = .05
    loaded_walk_waist_balance_translation_gate_full_m_s = .15
    loaded_walk_waist_balance_forward_gait_gate_enabled = True
    loaded_walk_waist_balance_forward_gait_request_min_m_s = .05
    loaded_walk_waist_balance_forward_gait_measured_min_m_s = .05
    loaded_walk_waist_balance_forward_gait_window_s = .10
    loaded_walk_waist_balance_forward_gait_hold_s = .30
    loaded_walk_waist_balance_forward_gait_blend_s = 1.
    right_room_asset_revision = "aisle_plus45_v1"
    right_room_expected_sha256 = {'office_training_plane.usdc': '1838acb8338814fbb3babfff02206c348b2b36362ff7c4adb4ed91d4ffcf37c7', 'office_content_plane.usdc': '895810413521bbf7d378af36b40f29ab19615caeaa8df26194b5e9dff36e0222'}
    right_corridor_center_y = .97364
    right_route_mode = 'continuous_arc_v1'
    right_smooth_route_config = asdict(SmoothRouteConfig())
    right_corridor_alignment_tolerance_m = .05
    right_corridor_position_tolerance_m = .06
    # Total room expansion .45m. Turn on the open entry apron before the
    # furniture overlap: vy=-.10,wz=-.60 yields about(+.167,-.167)m for90deg.
    # Offset the starting waypoint so its physical arc lands near the aisle
    # center, avoiding the previous mandatory pure-lateral realignment.
    right_route_waypoints = ((0., 0., 0.), (-.19, 0., 0.), (-.35, .17, 1.5707963268),
        (-.35, 1.14364, 1.5707963268), (-.18, .97364, 0.), (-.18, .97364, 0.),
        (2.10, .97364, 0.), (1.93, .805, -1.5707963268), (1.93, 0., -1.5707963268),
        (1.76, .17, -3.1415926536), (1.72, 0., -3.1415926536))
    right_room_change_semantics = "User-authorized additional.30m to prior.15m: total.45m; centerY.97364; table/bottle/robotreset unchanged; explicit audited migration"
    right_entry_route_semantics = "Continuous C2 candidate path, measured arc progress, smoothly blended body heading and forward-dominant travel; original final pose/physical stop and payload gates; exact legacy pickup features; no state forcing"
    right_pregrasp_depth_m = .002
    right_pregrasp_surface_normal = (.3725, .9100, -.1820)
    right_require_three_digit_preload = True
    right_preload_contact_min_n = .5
    right_corridor_signed_alignment = True
    right_corridor_speed_max_m_s = .12
    right_corridor_correction_min_m_s = .10
    right_grasp_geometry_semantics = "2mm pre-close palm goal shift along measured surface normal; real closure latch unchanged; three distal contacts before lift/walk; no extra torque or friction"
    right_observation_layout = {"schema_version": 1, "kind": SCHEMA_KIND,
        "policy_width": OBSERVATION_DIM, "term_names": OBSERVATION_TERMS,
        "term_dims": tuple((d,) for d in OBSERVATION_DIMS), "payload_features": PAYLOAD_FEATURES,
        "joint_order": "actual articulation joint_names,43", "policy_action_names": ACTION_NAMES,
        "incompatible_with_upper_only": True, "incompatible_with_dual_bottle": True}
    initial_policy_action = (0.,)*12
    initial_action_noise_std = (.10,)*12
    loaded_walk_residual_bound_rad = RESIDUAL_BOUND_RAD
    loaded_walk_residual_slew_rad_s = RESIDUAL_SLEW_RAD_S
    loaded_walk_residual_blend_s = RESIDUAL_BLEND_S
    loaded_walk_command_semantics = {"initial_waypoint": 1,
        "navigation": "measurement-driven continuous C2 path and body-heading blend; legacy frozen-pickup features retained before phase4; milestones are bookkeeping only",
        "corner_yaw_authority": "Continuous navigator owns heading reference, no independent curriculum yaw attenuation; actual acceleration/jerk and hard bounds unchanged; initial physical settle retained",
        "physical_acceleration_limits": (.20, .20, .50), "physical_jerk_limits": (1., 1., 2.),
        "filter_tracking_gain_per_s": 3.,
        "readiness_gate": "verified phase4 handoff latched until confirmed physical failure or reset",
        "transient_payload_loss": "filtered deceleration; residual remains continuous",
        "confirmed_physical_failure": "immediate_stop_and_disable_residual",
        "hard_bounds": "physical_command_clip_before_teacher; clip/emergency override jerk continuity",
        "zero_residual_baseline": "same_filtered_and_hard_clipped_frozen_teacher"}
    loaded_walk_upper_source = "frozen_pick_policy"
    frozen_upper_checkpoint = '/home/ly/saferobot/training/logs/migrations/20261112_right_pick_robust_reset_v1/strict_continuation_20261112T105122Z/parent593_preservation/model_593.pt'
    frozen_upper_checkpoint_sha256 = '332571460357392b9dfa0984e1892deb4652230d21e95dd863d28e5a4e8f5d64'
    loaded_walk_conditional_reset = False
    loaded_walk_reset_bank_path = ""
    task_scope = "Natural tabletop frozen upper pick -> verified compact hold -> trained bounded leg residual route -> stationary stop"
    right_controller_semantics = "Frozen upper151/8 provider + actual RightBottleController; frozen AGILE83/12 + bounded trained leg12 residual, no upper-policy optimizer"
    loaded_walk_policy_initialization = "143/12 only: fresh zero-mean actor or explicit same-task actor-only transfer; actual initialization, normalizer, critic and optimizer provenance recorded in run_report"


@configclass
class LoadedWalkConditionalEventsCfg:
    reset_held = EventTerm(func=mdp.reset_conditional_unavailable, mode="reset")


@configclass
class RightBottleLoadedWalkEnvCfg(RightBottlePickLoadedWalkEnvCfg):
    """Reserved conditional task: deliberately unavailable until a bank is valid."""
    events = LoadedWalkConditionalEventsCfg()
    loaded_walk_conditional_reset = True
    skill_name = "right_loaded_walk_conditional_unavailable"
    task_scope = "Unavailable conditional held reset; never counted as natural full-flow success"


@configclass
class RightBottleLoadedWalkPPORunnerCfg(RightBottlePPORunnerCfg):
    experiment_name = "saferobot_right_loaded_walk_v8_upper593_adapt"
    num_steps_per_env = 32
    max_iterations = 3000
    save_interval = 25

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = .03
        self.num_steps_per_env = 128
        self.save_interval = 25
        self.algorithm.num_mini_batches = 16
        self.algorithm.lam = .99
        self.right_return_horizon = {"gamma": .9998, "lambda": .99,
            "rollout_control_steps": 128, "control_dt_s": .02,
            "direct_gae_e_fold_seconds": 1.95}
        self.algorithm.entropy_coef = .0003
        self.algorithm.gamma = .9998
