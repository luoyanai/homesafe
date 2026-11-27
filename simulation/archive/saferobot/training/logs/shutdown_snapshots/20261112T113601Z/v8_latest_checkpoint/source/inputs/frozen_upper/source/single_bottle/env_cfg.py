"""Fresh right-bottle schema with official free-base G1 and frozen AGILE."""
from __future__ import annotations
from pathlib import Path
import os
import hashlib
import torch
import isaaclab.sim as sim_utils
import isaaclab.envs.mdp as base_mdp
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.managers import (ObservationGroupCfg as ObsGroup, ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm, TerminationTermCfg as DoneTerm, EventTermCfg as EventTerm)
from isaaclab.utils import configclass
from agile.rl_env.tasks.pick_place.pick_place_tracking_env_cfg import ObservationsCfg as AgileObservationsCfg
from dual_bottle.env_cfg import DualBottleSceneCfg, ActionsCfg, LOCAL_USD, POLICY, REST_Z
from dual_bottle.agents import DualBottlePPORunnerCfg
from . import mdp
from .schema import OBSERVATION_DIM, OBSERVATION_TERMS, OBSERVATION_DIMS, TASK_FEATURES, ACTION_NAMES


class SingleBottleRLEnv(ManagerBasedRLEnv):
    """8 policy actions become bounded motor31 and fixed-teacher command4."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from .controller import RightBottleController, RightPolicyActionDomain
        self.right_controller = RightBottleController(self)
        self.motor_hardware_domain = self.right_controller.motor_domain
        self.rsi_hardware_domain = RightPolicyActionDomain(self)
        self._right_last_policy_action = torch.zeros((self.num_envs, 8), device=self.device)
        self._right_last_motor_action = torch.zeros((self.num_envs, 35), device=self.device)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if hasattr(self, "right_controller"):
            self.right_controller.reset(env_ids)
        if hasattr(self, "_right_last_policy_action"):
            self._right_last_policy_action[env_ids] = 0.
            self._right_last_motor_action[env_ids] = 0.

    def step(self, action):
        residual = self.rsi_hardware_domain.apply(action)
        self._right_last_policy_action.copy_(residual.detach())
        motor = self.right_controller.command(residual)
        if motor.shape != (self.num_envs, 35) or not torch.isfinite(motor).all():
            raise RuntimeError("Right controller must return35 finite physical commands")
        self._right_last_motor_action.copy_(motor.detach())
        return ManagerBasedRLEnv.step(self, motor)

    def get_pick_reset_randomization_state(self):
        from .pick_reset_randomization import get_randomizer
        randomizer=get_randomizer(self)
        return None if randomizer is None else randomizer.state_dict()

    def set_pick_reset_randomization_state(self, state):
        from .pick_reset_randomization import get_randomizer
        randomizer=get_randomizer(self)
        if randomizer is None:raise ValueError("Pick reset state cannot restore into disabled randomization")
        return randomizer.load_state_dict(state)


@configclass
class RightObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=base_mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel)
        gravity = ObsTerm(func=base_mdp.projected_gravity)
        joint_pos = ObsTerm(func=base_mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=base_mdp.joint_vel_rel, scale=.1)
        task = ObsTerm(func=mdp.observe_task)
        actions = ObsTerm(func=mdp.last_policy_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy = PolicyCfg()
    agile_policy = AgileObservationsCfg.AgileTeacherPolicyObservationsCfg()


@configclass
class RightRewardsCfg:
    physical_progress = RewTerm(func=mdp.reward, weight=1.)


@configclass
class RightTerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    success = DoneTerm(func=mdp.success)
    fallen_or_invalid = DoneTerm(func=mdp.fallen_or_invalid)
    payload_lost = DoneTerm(func=mdp.lost_payload)
    bottle_tipped = DoneTerm(func=mdp.tipped)
    forbidden_contact = DoneTerm(func=mdp.forbidden_contact)


@configclass
class RightEventsCfg:
    reset_natural = EventTerm(func=mdp.reset_natural, mode="reset")


@configclass
class RightBottlePickCarryEnvCfg(ManagerBasedRLEnvCfg):
    scene = DualBottleSceneCfg(num_envs=32, env_spacing=8., replicate_physics=True)
    actions = ActionsCfg()
    observations = RightObservationsCfg()
    rewards = RightRewardsCfg()
    terminations = RightTerminationsCfg()
    events = RightEventsCfg()
    commands = None
    curriculum = None
    stage = 4
    skill_name = "right_pickcarry"
    right_pick_only = False
    right_policy_action_dim = 8
    right_policy_observation_dim = OBSERVATION_DIM
    right_training_revision = "right_single_v2_reward_units_position_ready"
    right_reward_semantics = mdp.REWARD_SEMANTICS
    right_observation_layout = {"schema_version": 1, "kind": "right_bottle_natural_pickcarry",
        "policy_width": OBSERVATION_DIM,
        "term_names": OBSERVATION_TERMS, "term_dims": tuple((dim,) for dim in OBSERVATION_DIMS),
        "task_features": TASK_FEATURES, "joint_order": "actual articulation joint_names,43",
        "policy_action_names": ACTION_NAMES, "incompatible_with_dual_bottle": True}
    task_scope = "Natural tabletop right-only physical grasp/lift/retract, geometric office route and stationary finish; placement deferred"
    bottle_rest_z = REST_Z
    right_xyz_residual_m = .03
    right_rotation_residual_rad = .25
    right_cartesian_speed_m_s = .035
    right_orientation_speed_rad_s = .20
    right_compact_target_heading = (.30, -.22, .30)
    right_retract_ready_distance_m = .035
    right_retract_ready_bottle_speed_m_s = .03
    right_retract_speed_estimator = "world_link_position_fd"
    right_retract_speed_window_s = .10
    right_corridor_center_y = .74864
    right_route_waypoints = ((0., 0., 0.), (-.19, 0., 0.), (-.35, .17, 1.5707963268),
        (-.35, .74864, 1.5707963268), (-.18, .58, 0.), (-.18, .74864, 0.),
        (2.10, .74864, 0.), (1.93, .58, -1.5707963268), (1.93, 0., -1.5707963268),
        (1.76, .17, -3.1415926536), (1.72, 0., -3.1415926536))
    initial_policy_action = (0.,)*8
    initial_action_noise_std = (.08,)*8
    right_reset_distribution = "official neutral standing, right fingers open, left static natural pose; both bottles on real table; no held bank"
    right_controller_semantics = "physical DLS right residual8 + independent bounded finger differential; frozen AGILE geometric locomotion, no policy navigation residual"
    office_floor_collision_mode = "plane"
    right_room_asset_revision = ""
    rsi_room_asset_path = ""
    rsi_room_asset_sha256 = {}

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 150. if not self.right_pick_only else 50.
        self.sim.dt = .005
        self.sim.render_interval = 4
        self.scene.robot = self.scene.robot.copy()
        self.scene.robot.spawn.usd_path = os.environ.get("SAFEROBOT_G1_USD", str(LOCAL_USD))
        self.scene.robot.spawn.variants = {"Physics": "PhysX", "Sensor": "None", "left_hand": "ThreeFinger", "right_hand": "ThreeFinger"}
        self.scene.robot.spawn.articulation_props.fix_root_link = False
        self.scene.robot.spawn.rigid_props.disable_gravity = False
        self.scene.robot.init_state.pos = (0., 0., .78)
        self.scene.robot.init_state.rot = (1., 0., 0., 0.)
        # The official default_joint_pos remains the frozen teacher's zero
        # reference. Our reset-only left posture does not overwrite it.
        self.actions.lower_body_joint_pos.policy_path = str(POLICY)
        room = Path(os.environ.get("SAFEROBOT_RSI_ROOM", str(Path(__file__).resolve().parents[1]/"dual_bottle/assets"/self.right_room_asset_revision/"office_training_plane.usdc")))
        if not room.is_file():
            raise FileNotFoundError(f"Original office collision asset missing: {room}")
        from pxr import Sdf
        layer = Sdf.Layer.FindOrOpen(str(room))
        room_files = [room]+[(room.parent/path).resolve(strict=True) for path in layer.GetExternalReferences()]
        self.rsi_room_asset_path = str(room)
        self.rsi_room_asset_sha256 = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in room_files}
        expected = getattr(self, "right_room_expected_sha256", None)
        if expected is not None and {Path(path).name: value for path, value in self.rsi_room_asset_sha256.items()} != dict(expected):
            raise ValueError("Selected office geometry does not match this task revision; use the audited room migration or its frozen checkpoint source.")
        self.scene.table = self.scene.ground = self.scene.sofa = None
        self.scene.owner_chair = self.scene.guest_chair = None
        self.scene.office = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Office", spawn=sim_utils.UsdFileCfg(usd_path=str(room)))
        for side in ("left", "right"):
            getattr(self.scene, f"bottle_{side}_support").filter_prim_paths_expr = ["{ENV_REGEX_NS}/Office/Room/Furniture/Table1/Top/Collider"]
        self.viewer.eye = (2.5, -2.5, 2.)
        self.viewer.lookat = (.5, 0., .8)


@configclass
class RightBottlePickEnvCfg(RightBottlePickCarryEnvCfg):
    right_pick_only = True
    skill_name = "right_pick"
    right_training_revision = "right_pick_robust_reset_v1"
    right_pregrasp_depth_m = .002
    right_pregrasp_surface_normal = (.3725, .9100, -.1820)
    right_require_three_digit_preload = True
    right_preload_contact_min_n = .5
    right_pick_reset_randomization_enabled = True
    right_pick_reset_randomization_seed = 0
    right_pick_reset_randomization_robot_xy_m = .01
    right_pick_reset_randomization_robot_yaw_deg = 1.
    right_pick_reset_randomization_right_bottle_xy_m = .005
    task_scope = "Natural tabletop right-only physical grasp/lift/retract and stable compact finish; no held bank"


@configclass
class RightBottlePPORunnerCfg(DualBottlePPORunnerCfg):
    experiment_name = "saferobot_right_pick_robust_reset_v1"
    right_return_horizon = {"version": "right_single_horizon_v2", "gamma": .9998,
        "lambda": .95, "control_dt_s": .02, "efold_horizon_s": 99.99,
        "parent_gamma": .99, "warm_start": "actor_only_fresh_critic_and_optimizer"}
    num_steps_per_env = 32
    max_iterations = 3000
    save_interval = 25

    def __post_init__(self):
        self.policy.init_noise_std = .08
        self.algorithm.entropy_coef = .0003
        # Separate horizon change: ~100s e-folding at the .02s control interval.
        # Lambda remains .95; reward units and horizon require a fresh critic.
        self.algorithm.gamma = .9998
