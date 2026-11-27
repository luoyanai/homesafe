"""Free-base dual grasp/lift PPO baseline; full-route curriculum is explicit.

No harness, pelvis guide, fixed root joint, or object attachment is configured.
The baseline scene uses the actual desk/bottle dimensions with simple collision
geometry for fast learning. It is not claimed to be the complete office result.
"""
import os
import json
from pathlib import Path
import isaaclab.sim as sim_utils
import isaaclab.envs.mdp as base_mdp
from isaaclab.assets import ArticulationCfg,AssetBaseCfg,RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup,ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm,TerminationTermCfg as DoneTerm,EventTermCfg as EventTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from agile.rl_env.assets.robots.unitree_g1 import G1_W_HANDS_AGILE_CFG,G1_W_HANDS_AGILE_ACTION_SCALE,LEG_JOINT_NAMES,NO_LEG_JOINT_NAMES
from agile.rl_env.tasks.pick_place.pick_place_tracking_env_cfg import ObservationsCfg as AgileObservationsCfg
from agile.rl_env.mdp.actions.actions_cfg import AgileLowerBodyActionCfg
from agile.rl_env.mdp.actions.policy_actions import AgileBasedLowerBodyAction
from . import mdp
from .course import course_data

ROOT=Path(__file__).resolve().parents[2]
VENDOR=(ROOT/'training/vendor/WBC-AGILE').resolve()
LOCAL_USD=VENDOR/'downloads/isaac/Robots/Unitree/G1/g1.usd'
POLICY=VENDOR/'agile/data/policy/velocity_height_g1/unitree_g1_velocity_height_teacher.pt'
REST_Z=.7768959536+.1075+.001


class NormalizedAgileAction(AgileBasedLowerBodyAction):
    def process_actions(self,actions):
        command=actions.clamp(-1,1).clone()
        command[:,:3]*=command.new_tensor([.35,.20,.60])
        command[:,3]=.70+.02*command[:,3]
        super().process_actions(command)


@configclass
class NormalizedAgileActionCfg(AgileLowerBodyActionCfg):
    class_type=NormalizedAgileAction


def finger_sensor(side,digit):
    last='2' if digit=='thumb' else '1'
    return ContactSensorCfg(prim_path=f'{{ENV_REGEX_NS}}/Robot/{side}_hand/{side}_hand_{digit}_{last}_link',
        update_period=0.,history_length=1,force_threshold=.2,
        filter_prim_paths_expr=[f'{{ENV_REGEX_NS}}/Bottle{side.title()}'])


def bottle(side,y):
    return RigidObjectCfg(prim_path=f'{{ENV_REGEX_NS}}/Bottle{side.title()}',
        init_state=RigidObjectCfg.InitialStateCfg(pos=(.46,y,REST_Z)),
        spawn=sim_utils.CylinderCfg(radius=.032,height=.215,axis='Z',activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False,solver_position_iteration_count=8),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.002,rest_offset=0.),
            mass_props=sim_utils.MassPropertiesCfg(mass=.45),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=.9,dynamic_friction=.8,restitution=.02),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.12,.45,.65))))


@configclass
class DualBottleSceneCfg(InteractiveSceneCfg):
    ground=AssetBaseCfg(prim_path='/World/ground',spawn=sim_utils.GroundPlaneCfg())
    robot=G1_W_HANDS_AGILE_CFG.replace(prim_path='{ENV_REGEX_NS}/Robot')
    table=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/Desk',
        init_state=AssetBaseCfg.InitialStateCfg(pos=(.86,0,.7508959536)),
        spawn=sim_utils.CuboidCfg(size=(1.10788512,2.25439447,.052),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.003),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.55,.40,.25))))
    bottle_left=bottle('left',.16)
    bottle_right=bottle('right',-.16)
    left_thumb_contact=finger_sensor('left','thumb')
    left_index_contact=finger_sensor('left','index')
    left_middle_contact=finger_sensor('left','middle')
    right_thumb_contact=finger_sensor('right','thumb')
    right_index_contact=finger_sensor('right','index')
    right_middle_contact=finger_sensor('right','middle')
    bottle_left_support=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/BottleLeft',update_period=0.,
        filter_prim_paths_expr=['{ENV_REGEX_NS}/Desk/geometry/mesh'])
    bottle_right_support=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/BottleRight',update_period=0.,
        filter_prim_paths_expr=['{ENV_REGEX_NS}/Desk/geometry/mesh'])
    body_contacts=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Robot/.*',update_period=0.,history_length=1)
    sofa=None
    office=None
    owner_chair=None
    guest_chair=None
    light=AssetBaseCfg(prim_path='/World/light',spawn=sim_utils.DomeLightCfg(intensity=2500.))


@configclass
class ActionsCfg:
    upper_body_joint_pos=base_mdp.JointPositionActionCfg(asset_name='robot',joint_names=NO_LEG_JOINT_NAMES,
        scale={'.*hand.*':.6,'waist_.*':.10,'.*shoulder.*':.25,'.*elbow.*':.25,'.*wrist.*':.20},use_default_offset=True)
    lower_body_joint_pos=NormalizedAgileActionCfg(asset_name='robot',joint_names=LEG_JOINT_NAMES,
        obs_group_name='agile_policy',policy_path=str(POLICY),policy_output_scale=G1_W_HANDS_AGILE_ACTION_SCALE,
        clip={'vx':(-.35,.35),'vy':(-.20,.20),'wz':(-.60,.60),'height':(.68,.72)})


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel=ObsTerm(func=base_mdp.base_lin_vel)
        base_ang_vel=ObsTerm(func=base_mdp.base_ang_vel)
        gravity=ObsTerm(func=base_mdp.projected_gravity)
        joint_pos=ObsTerm(func=base_mdp.joint_pos_rel)
        joint_vel=ObsTerm(func=base_mdp.joint_vel_rel,scale=.1)
        task=ObsTerm(func=mdp.observe_task)
        actions=ObsTerm(func=base_mdp.last_action)
        def __post_init__(self):self.enable_corruption=False;self.concatenate_terms=True
    policy=PolicyCfg()
    agile_policy=AgileObservationsCfg.AgileTeacherPolicyObservationsCfg()


@configclass
class RewardsCfg:
    reach=RewTerm(func=mdp.reach,weight=2.)
    grasp=RewTerm(func=mdp.grasp,weight=3.)
    lift=RewTerm(func=mdp.lift,weight=4.)
    upright=RewTerm(func=mdp.upright,weight=.5)
    carry=RewTerm(func=mdp.carry,weight=2.)
    navigation=RewTerm(func=mdp.navigation,weight=3.)
    place=RewTerm(func=mdp.place,weight=4.)
    phase_progress=RewTerm(func=mdp.phase_progress,weight=5.)
    success=RewTerm(func=mdp.success_reward,weight=20.)
    action_rate=RewTerm(func=base_mdp.action_rate_l2,weight=-.01)
    joint_velocity=RewTerm(func=base_mdp.joint_vel_l2,weight=-.0001)


@configclass
class TerminationsCfg:
    time_out=DoneTerm(func=base_mdp.time_out,time_out=True)
    base_fallen=DoneTerm(func=mdp.base_fallen)
    bottle_dropped=DoneTerm(func=mdp.bottle_dropped)
    grip_lost=DoneTerm(func=mdp.grip_lost)
    invalid_state=DoneTerm(func=mdp.invalid_state)
    forbidden_contact=DoneTerm(func=mdp.illegal_contact)
    success=DoneTerm(func=mdp.success)


@configclass
class EventsCfg:
    reset_scene=EventTerm(func=base_mdp.reset_scene_to_default,mode='reset')
    reset_upper_seed=EventTerm(func=mdp.reset_upper_seed,mode='reset')
    reset_task=EventTerm(func=mdp.reset_task_state,mode='reset')


@configclass
class DualBottleLiftEnvCfg(ManagerBasedRLEnvCfg):
    scene=DualBottleSceneCfg(num_envs=32,env_spacing=5.,replicate_physics=True)
    observations=ObservationsCfg()
    actions=ActionsCfg()
    rewards=RewardsCfg()
    terminations=TerminationsCfg()
    events=EventsCfg()
    commands=None
    curriculum=None
    task_final_phase=2
    curriculum_level=0
    stage=0
    task_scope='stage0: simplified desk, free-base dual physical grasp/lift; this stage does not test navigation/delivery'
    bottle_rest_z=REST_Z
    place_goals=((1.26,.16,REST_Z),(1.26,-.16,REST_Z))
    final_base_position=(1.72,0,.72)
    upper_init_seed={}
    grasp_offsets_palm_m={'left':(.125,-.040,0.),'right':(.125,.040,0.)}
    route_waypoints=((0.,0.,.72,0.),)
    contact_debug=False
    contact_debug_max_events=24
    contact_debug_record_history=False
    diagnostic_only_ignore_forbidden_contact=False
    office_floor_collision_mode='plane'
    def __post_init__(self):
        self.decimation=4;self.episode_length_s=20.
        self.sim.dt=.005;self.sim.render_interval=4
        self.scene.robot=self.scene.robot.copy()
        self.scene.robot.spawn.usd_path=os.environ.get('SAFEROBOT_G1_USD',str(LOCAL_USD))
        self.scene.robot.spawn.variants={'Physics':'PhysX','Sensor':'None','left_hand':'ThreeFinger','right_hand':'ThreeFinger'}
        self.scene.robot.spawn.articulation_props.fix_root_link=False
        self.scene.robot.spawn.rigid_props.disable_gravity=False
        self.scene.robot.init_state.pos=(0.,0.,.78)
        self.scene.robot.init_state.rot=(1.,0.,0.,0.)
        seed_path=os.environ.get('SAFEROBOT_GRASP_SEED')
        if seed_path:
            payload=json.loads(Path(seed_path).read_text())
            from manipulation.grasp_frames import seed_grasp_offsets
            self.grasp_offsets_palm_m=seed_grasp_offsets(payload)
            phase_key=os.environ.get('SAFEROBOT_GRASP_SEED_PHASE','pregrasp')
            phases=payload.get('phases',payload)
            selected=phases[phase_key] if isinstance(phases,dict) else next(p for p in phases if p.get('name')==phase_key)
            values=dict(selected.get('upper_targets_rad',selected.get('joints',selected)))
            records=list(phases.values()) if isinstance(phases,dict) else phases
            # Optional half-closed reset prior changes real hand joint targets,
            # never an object pose or a grasp attachment during an episode.
            closure=float(os.environ.get('SAFEROBOT_GRASP_CLOSURE_INIT','0'))
            if not 0.<=closure<=1.:raise ValueError('SAFEROBOT_GRASP_CLOSURE_INIT must lie in [0,1]')
            opened=next(p for p in records if p.get('name')=='approach')['upper_targets_rad']
            closed=next(p for p in records if p.get('name')=='close')['upper_targets_rad']
            for name in values:
                if '_hand_' in name:values[name]=opened[name]+closure*(closed[name]-opened[name])
            self.upper_init_seed=values
            # Preserve robot.default_joint_pos for the frozen lower policy's
            # relative proprioception. Seed upper action offsets/reset state
            # separately; cancelling the upper pose in AGILE observations would
            # conceal its actual centre-of-mass disturbance from the teacher.
            self.actions.upper_body_joint_pos.use_default_offset=False
            self.actions.upper_body_joint_pos.offset=values
            self.actions.upper_body_joint_pos.scale={
                name:max(.10,1.15*max(abs(p['upper_targets_rad'][name]-offset) for p in records))
                for name,offset in values.items()}
        self.viewer.eye=(2.5,-2.5,2.)
        self.viewer.lookat=(.5,0,.8)

    def set_stage(self,stage):
        stage=int(stage)
        if stage not in range(5):raise ValueError('stage must be 0..4')
        self.stage=stage;self.curriculum_level=stage
        if stage==0:
            self.task_final_phase=2
            self.task_scope='stage0: simplified desk, free-base dual physical grasp/lift'
            return
        offset=.30 if stage in (1,2) else 0.
        course=course_data(offset)
        self.scene.env_spacing=8.
        self.scene.table.init_state.pos=tuple(course['table_center'])
        self.place_goals=tuple(tuple(x) for x in course['place_goals'])
        self.final_base_position=tuple(course['final_base'])
        self.route_waypoints=tuple(tuple(x) for x in course['waypoints'])
        self.scene.sofa=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/SofaProxy',
            init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(course['sofa_center'])),
            spawn=sim_utils.CuboidCfg(size=(1.8491,.7890,.7889),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.04,.045,.05))))
        for key,pos,size in [('owner_chair',(1.31,-.5636,.52),(.65,.57,1.04)),
                             ('guest_chair',(.4113,-1.1272,.52),(.70,.57,1.04))]:
            setattr(self.scene,key,AssetBaseCfg(prim_path='{ENV_REGEX_NS}/'+key,
                init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
                spawn=sim_utils.CuboidCfg(size=size,collision_props=sim_utils.CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.05,.05,.05)))))
        if stage==1:
            self.task_final_phase=3
            self.route_waypoints=((0.,0.,.72,0.),(-.19,0.,.72,0.),
                (-.19,0.,.72,1.5707963),(-.19,.30,.72,1.5707963))
            self.task_scope='stage1: simplified room, short genuine dual-bottle carry'
        elif stage==2:
            self.task_final_phase=3
            self.task_scope='stage2: full waypoint route, simplified room with sofa moved outward 30cm for training'
            self.episode_length_s=90.
        elif stage==3:
            self.task_final_phase=5
            self.scene.robot.init_state.pos=tuple([*course['final_base'][:2],.78])
            self.scene.robot.init_state.rot=(0.,0.,0.,1.)
            self.scene.bottle_left.init_state.pos=tuple(course['place_goals'][0])
            self.scene.bottle_right.init_state.pos=tuple(course['place_goals'][1])
            self.task_scope='stage3: opposite-side physical grasp/lift/lower/release curriculum reset distribution; no route'
        else:
            self.task_final_phase=5;self.episode_length_s=90.
            self.office_floor_collision_mode=os.environ.get('SAFEROBOT_OFFICE_FLOOR','plane')
            if self.office_floor_collision_mode not in ('mesh','plane'):
                raise ValueError('SAFEROBOT_OFFICE_FLOOR must be mesh or plane')
            room=Path(__file__).with_name('assets')/('office_training_plane.usdc' if self.office_floor_collision_mode=='plane' else 'office_training.usdc')
            if not room.is_file():
                raise FileNotFoundError('Run /usr/bin/python3 training/dual_bottle/prepare_room.py --floor-collision '+self.office_floor_collision_mode+' before stage4')
            self.scene.table=None;self.scene.ground=None;self.scene.sofa=None
            self.scene.owner_chair=None;self.scene.guest_chair=None
            self.scene.office=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/Office',spawn=sim_utils.UsdFileCfg(usd_path=str(room)))
            for side in ('left','right'):
                getattr(self.scene,f'bottle_{side}_support').filter_prim_paths_expr=['{ENV_REGEX_NS}/Office/Room/Furniture/Table1/Top/Collider']
            self.task_scope='stage4: full route and physical release in static copy of the original office; no geometry resizing or sofa shift'
            if self.office_floor_collision_mode=='plane':
                self.task_scope+='; horizontal-plane floor collision proxy at unchanged z=0, source visual floor retained'


@configclass
class DualBottleLiftEnvCfgPlay(DualBottleLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__();self.scene.num_envs=1
