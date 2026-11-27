"""Dependency-free description of the implemented dual-bottle training task.

This file describes measured world layout and executable learning objectives. It does not
move a robot, attach objects, disable gravity, or claim policy success. Values
with a training-only geometry override belong to curriculum environments; the
final evaluation preserves the office visual/furniture geometry and records
its horizontal-plane floor collision approximation explicitly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class Phase(IntEnum):
    ALIGN = 0
    GRASP = 1
    LIFT = 2
    CARRY = 3
    PLACE = 4
    RELEASE = 5


@dataclass(frozen=True)
class BottleSpec:
    name: str
    assigned_hand: str
    prim_path: str
    initial_root_position_m: tuple[float, float, float]
    goal_root_position_m: tuple[float, float, float]
    radius_m: float = .032
    collision_height_m: float = .215
    mass_kg: float = .45


@dataclass(frozen=True)
class RewardSpec:
    name: str
    weight: float
    phases: tuple[int, ...]
    category: str
    parameters: dict


@dataclass(frozen=True)
class CurriculumSpec:
    level: int
    name: str
    final_phase: int
    navigation_waypoint_count: int
    episode_length_s: float
    scene_kind: str
    reset_distribution: str
    sofa_training_offset_m: float
    requires_both_objects: bool = True
    automatic_stage_advancement: bool = False
    bottle_xy_randomization_m: float = 0.
    bottle_mass_range_kg: tuple[float, float] = (.45,.45)


@dataclass(frozen=True)
class TaskSpec:
    schema_version: int
    task_id: str
    scene_file: str
    scene_sha256: str
    route_file: str
    units: str
    up_axis: str
    table_height_m: float
    robot: dict
    initial_base_xy_m: tuple[float, float]
    initial_base_yaw_rad: float
    final_base_xy_m: tuple[float, float]
    final_base_yaw_rad: float
    bottles: tuple[BottleSpec, ...]
    control: dict
    phases: tuple[dict, ...]
    rewards: tuple[RewardSpec, ...]
    terminations: dict
    curriculum: tuple[CurriculumSpec, ...]
    observations: tuple[dict, ...]
    physics: dict
    evaluation: dict
    limitations: tuple[str, ...]

    def validate(self):
        if self.units != 'meters' or self.up_axis != 'Z':
            raise ValueError('Task requires metric Z-up world coordinates')
        if len(self.bottles) != 2 or {b.assigned_hand for b in self.bottles} != {'left', 'right'}:
            raise ValueError('Two independently assigned bottles are required')
        if [b.assigned_hand for b in self.bottles] != ['left', 'right']:
            raise ValueError('Batched manipulation tensors use [left, right] hand order')
        if len({b.name for b in self.bottles}) != 2:
            raise ValueError('Bottle names must be distinct')
        for xy in (self.initial_base_xy_m, self.final_base_xy_m):
            if len(xy) != 2 or not all(math.isfinite(x) for x in xy):
                raise ValueError('Base XY coordinates must be two finite numbers')
        if not all(math.isfinite(x) for x in (self.initial_base_yaw_rad, self.final_base_yaw_rad)):
            raise ValueError('Base headings must be finite radians')
        for bottle in self.bottles:
            for xyz in (bottle.initial_root_position_m, bottle.goal_root_position_m):
                if len(xyz) != 3 or not all(math.isfinite(x) for x in xyz):
                    raise ValueError(f'{bottle.name} positions must be three finite numbers')
            if bottle.mass_kg <= 0 or bottle.radius_m <= 0 or bottle.collision_height_m <= 0:
                raise ValueError('Bottle physical dimensions and masses must be positive')
            expected_z = self.table_height_m + bottle.collision_height_m / 2
            if abs(bottle.goal_root_position_m[2] - expected_z) > .006:
                raise ValueError(f'{bottle.name} placement root is inconsistent with tabletop support')
        lower = self.control['lower_body_joint_names']
        upper = self.control['upper_body_joint_names']
        if len(lower) != 12 or len(upper) != 31 or set(lower) & set(upper):
            raise ValueError('Velocity-height AGILE ownership must be disjoint lower12/upper31')
        if len(set(lower + upper)) != 43:
            raise ValueError('All standard G1+Dex3 joint names must be covered exactly once')
        if len(self.phases) != len(Phase) or [p['id'] for p in self.phases] != list(range(len(Phase))):
            raise ValueError('Phase IDs must match the stable six-stage contract')
        if not self.rewards or not any(t.weight > 0 for t in self.rewards):
            raise ValueError('A trainable task needs active reward terms')
        for term in self.rewards:
            if not math.isfinite(term.weight) or any(p not in range(len(Phase)) for p in term.phases):
                raise ValueError(f'Invalid reward term {term.name}')
        if self.curriculum[-1].sofa_training_offset_m != 0:
            raise ValueError('Final evaluation must retain the actual room geometry')
        return self

    def as_dict(self):
        return asdict(self)

    def write(self, path):
        self.validate()
        Path(path).write_text(json.dumps(self.as_dict(), ensure_ascii=False, indent=2))


def _joint_ownership():
    lower = [f'{side}_{joint}_joint' for side in ('left', 'right')
             for joint in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')]
    waist = [f'waist_{axis}_joint' for axis in ('yaw', 'roll', 'pitch')]
    arms = [f'{side}_{joint}_joint' for side in ('left', 'right')
            for joint in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
                          'wrist_roll', 'wrist_pitch', 'wrist_yaw')]
    hands = [f'{side}_hand_{joint}_joint' for side in ('left', 'right')
             for joint in ('thumb_0', 'thumb_1', 'thumb_2', 'middle_0', 'middle_1', 'index_0', 'index_1')]
    return lower, waist + arms + hands


def make_task_spec(root: Path = ROOT):
    root = Path(root)
    scene = root / 'completed_scene/office_completed.usdc'
    manifest = json.loads((root / 'completed_scene/scene_manifest.json').read_text())
    plan = json.loads((root / 'completed_scene/delivery_plan.json').read_text())
    assets = {a['name']: a for a in manifest['assets']}
    setup = manifest['manipulation_setup']
    lower, upper = _joint_ownership()
    bottles = tuple(sorted((BottleSpec(
        name=target['bottle'].rsplit('/', 1)[1], assigned_hand=target['hand'], prim_path=target['bottle'],
        initial_root_position_m=tuple(assets[target['bottle'].rsplit('/', 1)[1]]['position_m']),
        goal_root_position_m=tuple(target['bottle_root_m']),
    ) for target in plan['place_targets']), key=lambda b: b.assigned_hand))
    phase_cfg = (
        {'id': 0, 'name': 'align', 'advance_when': 'both_eef_bottle_distance_below_threshold',
         'distance_m': .08, 'minimum_stable_s': .20},
        {'id': 1, 'name': 'grasp', 'advance_when': 'both_assigned_bottles_have_opposing_finger_contact',
         'minimum_distinct_finger_groups': 2, 'require_thumb_and_finger': True,
         'contact_threshold_n': .25, 'minimum_stable_s': .20},
        {'id': 2, 'name': 'lift', 'advance_when': 'both_bottles_lifted_upright_and_still_grasped',
         'minimum_lift_m': .10, 'minimum_up_cosine': .94, 'minimum_stable_s': .20,
         'stage0_success_hold_s': .50},
        {'id': 3, 'name': 'carry', 'advance_when': 'all_ordered_waypoints_reached_while_both_bottles_grasped',
         'waypoint_xy_distance_m': .085, 'heading_error_rad': .20,
         'each_waypoint_stable_s': .12, 'minimum_stable_s': .20,
         'stage1_stage2_success_hold_s': .50, 'stage3_skips_this_phase':True},
        {'id': 4, 'name': 'place', 'advance_when': 'both_bottles_near_assigned_table_goals',
         'xy_error_m': .06, 'height_error_m': .035, 'minimum_stable_s': .20},
        {'id': 5, 'name': 'release', 'advance_when': 'both_table_supported_upright_stationary_without_opposing_finger_grasp',
         'xy_error_m': .07, 'height_error_m': .025, 'linear_speed_m_s': .04,
         'angular_speed_rad_s': .30, 'minimum_up_cosine': .95,
         'minimum_table_support_force_z_n': .5, 'minimum_stable_s': 2.0,
         'hand_retraction_requirement_implemented':False},
    )
    rewards = (
        RewardSpec('reach',2.,tuple(range(6)),'dense',{'sigma_m':.25}),
        RewardSpec('grasp',3.,tuple(range(6)),'dense',{'assigned_bottle_filtered_contacts':True,'threshold_n':.25}),
        RewardSpec('lift',4.,tuple(range(6)),'dense',{'dual_grasp_lift_bonus_threshold_m':.06,'contact_gated_lift_target_m':.15}),
        RewardSpec('upright',.5,tuple(range(6)),'dense',{'cosine_clamped_0_1':True}),
        RewardSpec('carry',2.,(3,),'dense',{'retention_sigma_m':.05,'desired_bottle_bottom_z_m':.94}),
        RewardSpec('navigation',3.,(3,),'potential_difference',{'clip_per_step':.025,'yaw_error_distance_weight':.10}),
        RewardSpec('place',4.,(4,5),'dense',{'sigma_m':.08}),
        RewardSpec('phase_progress',5.,tuple(range(6)),'event',{'forward_phase_bonus':1.,'waypoint_bonus':.25}),
        RewardSpec('success',20.,(2,3,5),'event',{'stage_dependent_success_phase':True}),
        RewardSpec('action_rate',-.01,tuple(range(6)),'dense',{}),
        RewardSpec('joint_velocity',-.0001,tuple(range(6)),'dense',{}),
    )
    curriculum = (
        CurriculumSpec(0,'free_base_dual_grasp_and_lift',2,0,20.,'primitive_desk_only','original_side',0.),
        CurriculumSpec(1,'short_straight_carry',3,4,20.,'desk_sofa_chair_box_proxies','original_side',.30),
        CurriculumSpec(2,'full_route_wide_sofa_aisle',3,10,90.,'desk_sofa_chair_box_proxies','original_side',.30),
        CurriculumSpec(3,'opposite_side_grasp_lift_place_release',5,0,20.,'desk_sofa_chair_box_proxies','opposite_side',0.),
        CurriculumSpec(4,'full_route_actual_office',5,10,90.,'static_original_office_copy','original_side',0.),
    )
    observations = tuple({'name': n, 'shape': s, 'frame': f} for n,s,f in (
        ('base_linear_velocity', [3], 'pelvis'), ('base_angular_velocity', [3], 'pelvis'),
        ('projected_gravity', [3], 'pelvis'), ('joint_position_relative_default', [43], 'joint'),
        ('joint_velocity_scaled_0_1', [43], 'joint'),
        ('bottle_positions_reach_errors_goal_errors_up_directions_linear_velocities',[30],'pelvis'),
        ('phase_one_hot',[6],'task'),('opposing_finger_grasp_flags',[2],'assigned_bottle_only'),
        ('next_waypoint_relative_position_yaw_sin_cos',[5],'pelvis_zero_outside_carry'),
        ('previous_action',[35],'action'),
    ))
    return TaskSpec(
        schema_version=2, task_id='DualBottleDelivery-G1-v0',
        scene_file=str(scene.relative_to(root)), scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),
        route_file='completed_scene/delivery_plan.json', units='meters', up_axis='Z',
        table_height_m=next(a['dimensions_m'][2] for a in manifest['assets'] if a['name']=='Table1'),
        robot={'family':'Unitree G1 29-body-DOF + Dex3 dual hands', 'body_dof':29,'hand_dof':14,
            'total_dof':43,'free_base':True,'external_pelvis_guide_allowed':False,
            'fixed_world_joint_allowed':False,'grasp_attachment_joint_allowed':False,
            'standing_height_mode':'derive_from_standard_robot_asset',
            'legacy_reference_pelvis_z_m':setup['position_m'][2],
            'source_usd':'training/vendor/WBC-AGILE/downloads/isaac/Robots/Unitree/G1/g1.usd',
            'eef_links':{'left':'left_hand_palm_link','right':'right_hand_palm_link'},
            'bottle_grasp_offset_palm_m':{'left':[.125,-.040,0.],'right':[.125,.040,0.]},
            'contact_sensor_requirement':'assigned-bottle-filtered thumb plus index/middle fingertip forces'},
        initial_base_xy_m=tuple(setup['position_m'][:2]), initial_base_yaw_rad=math.radians(setup['yaw_degrees']),
        final_base_xy_m=tuple(plan['waypoints'][-1]['position_m'][:2]),
        final_base_yaw_rad=plan['waypoints'][-1]['yaw_rad'], bottles=bottles,
        control={'backend':'AGILE velocity-height lower policy + learned upper manipulation',
            'lower_body_joint_names':lower,'upper_body_joint_names':upper,
            'tensor_hand_order':['left','right'],
            'lower_body_command_fields':['vx','vy','wz','pelvis_height'],
            'lower_policy_frozen':True,'lower_policy_task':'velocity_height_g1',
            'upper_action_contract':'31 ordered affine joint-position targets; offsets/scales serialized per run',
            'action_dimension':35,'policy_observation_dimension':173,'agile_observation_dimension_without_commands':79,
            'normalized_lower_command_mapping':{'vx_m_s':[-.35,.35],'vy_m_s':[-.20,.20],
                'wz_rad_s':[-.60,.60],'pelvis_height_m':[.68,.72]},
            'runtime_frame':'source world rotated by minus initial robot yaw and translated to initial robot XY',
            'source_coordinates_are_reference_geometry_not_runtime_spawn_coordinates':True,
            'runtime_bottle_rest_z_m':.8853959536,
            'policy_dt_s':.02,'simulation_dt_s':.005},
        phases=phase_cfg,rewards=rewards,
        terminations={'time_limit_s':90.,'base_height_below_m':.45,'base_tilt_above_degrees':55.,
            'bottle_height_below_m':.35,'forbidden_collision_force_n':40.,
            'non_finite_state':True,'success_requires_phase':5,
            'bottle_loss_grace_s':.30,
            'forbidden_signal':'net contact force >40N on any body whose name contains neither ankle nor hand',
            'counterpart_filter_for_forbidden_contacts':False},
        curriculum=curriculum,observations=observations,
        physics={'gravity_m_s2':9.81,'bottle_static_friction':.9,'bottle_dynamic_friction':.8,'bottle_restitution':.02,
            'self_collisions':True,'bottle_radius_m':.032,'bottle_height_m':.215,'bottle_mass_kg':.45,
            'office_floor_collision_default':'unchanged_z0_horizontal_plane_proxy',
            'office_floor_source_mesh_reproduction':'SAFEROBOT_OFFICE_FLOOR=mesh selects original floor collider, reproducing the observed shin support failure',
            'office_floor_visual_and_other_room_geometry_retained':True},
        evaluation={'acceptance_episodes_target_not_yet_executed':100,'full_task_stage':4,
            'all_stages_from_original_initial_state':False,'stage3_uses_opposite_side_reset':True,
            'sofa_training_offset_m':0.,'reset_teleport_during_episode_allowed':False,
            'required_validation_metrics':['dual_contact_grasp','dual_lift','no_drop_carry','no_forbidden_collision',
                               'correct_assigned_placement','both_released_and_stable_2s'],
            'strict_success_is_conjunction':True},
        limitations=('Current room scene contains a legacy37DOF display robot; the training scene must remove it and spawn standard43DOF G1.',
            'Legacy robot root height and measured38cm corridor clearance must be revalidated for the standard model.',
            'The final furniture/layout/visual geometry is unchanged; the horizontal floor uses an explicitly recorded same-height plane collision proxy.',
            'Any sofa displacement belongs only to simplified training curriculum clones.',
            'The scene SHA identifies input geometry only; it is not a simulation or learned-policy success certificate.',
            'Stages are selected manually; bottle pose/mass randomization and automatic curriculum advancement are not implemented.',
            'Release currently requires table support and no opposing fingertip grasp, but does not explicitly measure all palm contacts or hand retraction.',
            'Serialized per-run IsaacLab env_cfg is authoritative for optional IK reset priors and action offsets/scales.',
            'This contract does not itself instantiate an IsaacLab environment or certify any trained policy.'),
    ).validate()


def load_task_spec(path: Path | str | None = None):
    if path is None:return make_task_spec()
    data=json.loads(Path(path).read_text())
    data['bottles']=tuple(BottleSpec(**b) for b in data['bottles'])
    data['rewards']=tuple(RewardSpec(**r) for r in data['rewards'])
    data['curriculum']=tuple(CurriculumSpec(**c) for c in data['curriculum'])
    for name in ['phases','observations','limitations']:data[name]=tuple(data[name])
    return TaskSpec(**data).validate()


if __name__=='__main__':
    path=Path(__file__).with_name('task_config.json')
    task=make_task_spec();task.write(path)
    print(json.dumps({'config':str(path),'task_id':task.task_id,
        'body_dof':task.robot['body_dof'],'hand_dof':task.robot['hand_dof'],
        'reward_terms':len(task.rewards),'curriculum_levels':len(task.curriculum)},indent=2))
