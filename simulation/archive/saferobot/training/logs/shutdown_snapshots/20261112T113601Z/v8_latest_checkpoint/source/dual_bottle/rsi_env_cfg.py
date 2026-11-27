"""Separate reference-grasp-to-lift curriculum; never claims natural grasp.

All physical terminations and task0 contact/lift/upright/hold criteria remain.
This task deliberately has a new affine action mapping and requires a new model.
"""
import os
import hashlib
import json
import math
from pathlib import Path
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg,RewardTermCfg,TerminationTermCfg
from isaaclab.utils import configclass
from .env_cfg import DualBottleLiftEnvCfg,DualBottleSceneCfg,REST_Z
from .agents import DualBottlePPORunnerCfg
from .rsi_mdp import load_reference,reset_reference_state,reset_continuation_state,align_upright_reach,tipping_penalty,bottle_tipped,continuation_success,continuation_success_reward,carry_payload_lost


class ReferenceStateRLEnv(ManagerBasedRLEnv):
    """Bound physical action inputs before they enter last_action observations."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        from play_task import HardwareActionDomain
        self.rsi_hardware_domain=HardwareActionDomain(self)
        upper=self.action_manager.get_term('upper_body_joint_pos')
        if tuple(upper._joint_names)!=tuple(self.cfg.rsi_upper_joint_order):
            raise ValueError('Actual upper31 action ordering differs from the fixed reference mapping')
        if self.cfg.stage==4:
            assets=self.cfg.rsi_room_asset_sha256
            if any(hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest for path,digest in assets.items()):
                raise ValueError('Frozen room asset geometry changed after configuration capture')

    def step(self,action):
        return super().step(self.rsi_hardware_domain.apply(action))


@configclass
class ReferenceStateLiftEnvCfg(DualBottleLiftEnvCfg):
    rsi_reference_path='/home/ly/saferobot/training/manipulation/rsi_reference_states.json'
    rsi_reference_sha256=''
    rsi_fraction=1.
    rsi_frame_indices=(699,)
    rsi_initial_phase=2
    rsi_natural_grasp_evaluation=False
    rsi_upper_joint_order=()
    rsi_anchor_frame_index=699
    rsi_held_frame_index=837
    rsi_reset_target_xy=()
    rsi_reset_target_yaw=0.
    rsi_fullroom_reference_fraction=.5
    rsi_room_asset_path='/home/ly/saferobot/training/dual_bottle/assets/office_training_plane.usdc'
    rsi_room_asset_sha256={}
    rsi_course_waypoints=((0.,0.,.72,0.),(-.19,0.,.72,0.),(-.19,0.,.72,math.pi/2),
        (-.19,.7464014905,.72,math.pi/2),(-.19,.7464014905,.72,0.),(1.96,.7464014905,.72,0.),
        (1.96,.7464014905,.72,-math.pi/2),(1.96,0.,.72,-math.pi/2),(1.96,0.,.72,-math.pi),(1.72,0.,.72,-math.pi))
    initial_policy_action=tuple([0.]*34+[1.])
    bottle_tip_angle_deg=30.
    bottle_tip_grace_s=.20
    release_hand_clearance_m=.08
    carry_payload_loss_grace_s=.20
    def __post_init__(self):
        super().__post_init__()
        self.rsi_reference_path=str(Path(os.environ.get('SAFEROBOT_RSI_REFERENCE',self.rsi_reference_path)).expanduser().resolve(strict=True))
        data,self.rsi_reference_sha256=load_reference(self.rsi_reference_path)
        states=[state for state in data['states'] if state['frame_index']==self.rsi_anchor_frame_index]
        if len(states)!=1:raise ValueError('Initial RSI implementation intentionally uses exactly one close-hold source frame')
        if not 0.<=self.rsi_fraction<=1. or self.rsi_initial_phase not in (0,1,2):
            raise ValueError('RSI fraction must be[0,1] and declared lift-curriculum phase0/1/2')
        state=states[0]
        if state['phase']!='close':raise ValueError('Initial RSI distribution must start from the measured close-hold state')
        self.grasp_offsets_palm_m=data['grasp_offsets_palm_m']
        self.rsi_upper_joint_order=tuple(state['upper_motor_target_rad'])
        room=Path(os.environ.get('SAFEROBOT_RSI_ROOM',self.rsi_room_asset_path)).expanduser().resolve(strict=True)
        self.rsi_room_asset_path=str(room)
        # The wrapper uses one relative content reference. Capture both files
        # so a later frozen-source stage4 derivation has immutable geometry.
        from pxr import Sdf
        layer=Sdf.Layer.FindOrOpen(str(room))
        references=layer.GetExternalReferences()
        files=[room]+[(room.parent/path).resolve(strict=True) for path in references]
        self.rsi_room_asset_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
        self.upper_init_seed={};self.events.reset_upper_seed=None
        self.events.continuation_state=EventTermCfg(func=reset_continuation_state,mode='reset')
        self.events.reference_state=EventTermCfg(func=reset_reference_state,mode='reset')
        self.rewards.reach.func=align_upright_reach
        self.rewards.tipping=RewardTermCfg(func=tipping_penalty,weight=-3.)
        self.terminations.bottle_tipped=TerminationTermCfg(func=bottle_tipped)
        self.terminations.carry_payload_lost=TerminationTermCfg(func=carry_payload_lost)
        self.terminations.success=TerminationTermCfg(func=continuation_success)
        self.rewards.success.func=continuation_success_reward
        upper=self.actions.upper_body_joint_pos
        upper.use_default_offset=False
        upper.offset=dict(state['upper_motor_target_rad'])
        # One recorded mapping covers all8 collision-aware seed phases,
        # including fully open fingers, and the real servo close→lift targets.
        # Coverage is not a claim of physical success in the remaining phases.
        upper.scale=dict(data['residual_action_scale_rad'])
        self.set_stage(0)

    def set_stage(self,stage):
        stage=int(stage)
        if stage not in range(5):raise ValueError('stage must be0..4')
        # Rebuild every geometry field so repeated4→1→3 calls cannot retain an
        # old Office prim or a removed desk. The43-joint robot/action mapping
        # itself is preserved exactly, including its original default-q data.
        robot=self.scene.robot.copy();robot.init_state.pos=(0.,0.,.78);robot.init_state.rot=(1.,0.,0.,0.)
        count=self.scene.num_envs
        self.scene=DualBottleSceneCfg(num_envs=count,env_spacing=5. if stage==0 else 8.,replicate_physics=True)
        self.scene.robot=robot
        self.stage=stage;self.curriculum_level=stage
        self.rsi_frame_indices=(self.rsi_anchor_frame_index if stage==0 else self.rsi_held_frame_index,)
        self.rsi_initial_phase={0:2,1:3,2:3,3:4,4:3}[stage]
        self.rsi_fraction=self.rsi_fullroom_reference_fraction if stage==4 else 1.
        self.rsi_reset_target_xy=(1.72,0.) if stage==3 else ()
        self.rsi_reset_target_yaw=math.pi if stage==3 else 0.
        self.task_final_phase={0:2,1:3,2:3,3:5,4:5}[stage]
        self.episode_length_s={0:6.,1:20.,2:90.,3:20.,4:120.}[stage]
        self.final_base_position=(1.72,0.,.72)
        self.place_goals=((1.26,-.16,REST_Z),(1.26,.16,REST_Z))
        self.route_waypoints=self.rsi_course_waypoints
        self.office_floor_collision_mode='plane'
        if stage:
            self.scene.table.init_state.pos=(.86,-.5635984342,.7508959536)
            offset=.30 if stage in (1,2) else 0.
            self.scene.sofa=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/SofaProxy',
                init_state=AssetBaseCfg.InitialStateCfg(pos=(1.787,1.3284+offset,.39445)),
                spawn=sim_utils.CuboidCfg(size=(1.8491,.789,.7889),collision_props=sim_utils.CollisionPropertiesCfg()))
            for name,pos,size in [('owner_chair',(1.31,-.5636,.52),(.65,.57,1.04)),
                                  ('guest_chair',(.4113,-1.1272,.52),(.70,.57,1.04))]:
                setattr(self.scene,name,AssetBaseCfg(prim_path='{ENV_REGEX_NS}/'+name,
                    init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
                    spawn=sim_utils.CuboidCfg(size=size,collision_props=sim_utils.CollisionPropertiesCfg())))
            if stage in (1,2):
                self.route_waypoints=tuple((x,y+(.15 if i in (3,4,5,6) else 0.),z,yaw)
                    for i,(x,y,z,yaw) in enumerate(self.rsi_course_waypoints))
            if stage==1:
                self.route_waypoints=((0.,0.,.72,0.),(-.19,0.,.72,0.),(-.19,0.,.72,math.pi/2),(-.19,.30,.72,math.pi/2))
        if stage==4:
            for name in ('ground','table','sofa','owner_chair','guest_chair'):setattr(self.scene,name,None)
            self.scene.office=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/Office',spawn=sim_utils.UsdFileCfg(usd_path=self.rsi_room_asset_path))
            for side in ('left','right'):
                getattr(self.scene,'bottle_'+side+'_support').filter_prim_paths_expr=['{ENV_REGEX_NS}/Office/Room/Furniture/Table1/Top/Collider']
        data,digest=load_reference(self.rsi_reference_path)
        if digest!=self.rsi_reference_sha256:raise ValueError('Reference data changed while deriving curriculum')
        selected=next((s for s in data['states'] if s['frame_index']==self.rsi_frame_indices[0]),None)
        if selected is None:raise ValueError('Curriculum needs a validated measured held-lift reference frame837')
        self.initial_policy_action=tuple((selected['upper_motor_target_rad'][name]-self.actions.upper_body_joint_pos.offset[name])/
            self.actions.upper_body_joint_pos.scale[name] for name in self.rsi_upper_joint_order)+(0.,0.,0.,1.)
        scopes={0:'measured close-grasp→physical lift; natural grasp not evaluated',
            1:'measured held-lift→short collision-aware carry; initial grasp/lift inherited as reset distribution',
            2:'measured held-lift→full ordered route with sofa30cm outward; initial grasp/lift inherited',
            3:'SE2-transformed measured held-lift→opposite-side physical placement/release/hand retreat; navigation not evaluated',
            4:'original-room ordered route+placement with declared reference/natural reset mixture; only natural-reset successes are complete delivery'}
        self.task_scope='RSI stage'+str(stage)+': '+scopes[stage]

    def set_reference_fraction(self,fraction):
        fraction=float(fraction)
        if not 0.<=fraction<=1.:raise ValueError('reference fraction must be[0,1]')
        self.rsi_fraction=fraction
        if self.stage==4:self.rsi_fullroom_reference_fraction=fraction
        self.rsi_natural_grasp_evaluation=fraction==0.


@configclass
class ReferenceStateLiftEnvCfgPlay(ReferenceStateLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__();self.scene.num_envs=1


@configclass
class ReferenceStatePPORunnerCfg(DualBottlePPORunnerCfg):
    experiment_name='saferobot_dual_bottle_rsi_lift'
    max_iterations=300
    save_interval=25
    def __post_init__(self):
        self.policy.init_noise_std=.10
        self.algorithm.entropy_coef=.001
        self.algorithm.learning_rate=1.e-4
