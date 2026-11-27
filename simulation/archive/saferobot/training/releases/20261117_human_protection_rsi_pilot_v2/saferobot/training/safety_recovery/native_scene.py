"""Add only passive views/contact reporting to the proven ManagerBased scene."""
from pathlib import Path
import json
CAPTURE=Path('/home/ly/saferobot/scene_variants/seated_delivery_v4_continuous/runs/continuous41_larger_water_contact_fall_hd/capture')

def setup_native_views(env,env_ids,gpu_readback=False):
    from pxr import UsdGeom
    from isaaclab.assets import Articulation,ArticulationCfg,RigidObjectCollection,RigidObjectCollectionCfg,RigidObjectCfg
    from .contact_channels import register_contact_channels
    meta=json.loads((CAPTURE/'human_runtime_metadata.json').read_text());stage=env.scene.stage
    def pose(path):
        m=UsdGeom.Xformable(stage.GetPrimAtPath('/World/envs/env_0'+path)).ComputeLocalToWorldTransform(0);q=m.ExtractRotationQuat()
        return tuple(m.ExtractTranslation()),(q.GetReal(),*q.GetImaginary())
    configs={}
    for name,b in sorted(meta['bodies'].items()):
        p,q=pose(b['path']);configs['human/'+name]=RigidObjectCfg(prim_path='{ENV_REGEX_NS}'+b['path'],spawn=None,init_state=RigidObjectCfg.InitialStateCfg(pos=p,rot=q))
    for c in configs.values():c.prim_path=c.prim_path.replace('{ENV_REGEX_NS}',env.scene.env_regex_ns)
    env.scene.rigid_object_collections['safety_human']=RigidObjectCollection(RigidObjectCollectionCfg(rigid_objects=configs))
    p,q=pose(meta['chair']['path'])
    env.scene.articulations['safety_chair']=Articulation(ArticulationCfg(prim_path=env.scene.env_regex_ns+meta['chair']['path'],spawn=None,actuators={},init_state=ArticulationCfg.InitialStateCfg(pos=p,rot=q)))
    env.safety_contact_channels=register_contact_channels(env.scene)
    if gpu_readback:
        from isaacsim.core.simulation_manager import SimulationManager
        import carb
        SimulationManager.enable_gpu_dynamics(True);SimulationManager.set_broadphase_type('GPU')
        carb.settings.get_settings().set_bool('/physics/suppressReadback',False)
        carb.settings.get_settings().set_bool('/physics/suppressFabricUpdate',False)

def install_batched_floor_filters(env,env_ids,output_file):
    from .build_training_scene import author_bottle_floor_filters
    if env.sim.is_playing():raise RuntimeError('Floor pair filters require prestartup')
    rows=[author_bottle_floor_filters(env.scene.stage,f'/World/envs/env_{i}') for i in range(env.num_envs)]
    Path(output_file).write_text(json.dumps({'per_env':rows,'same_floor_geometry':True},indent=2)+'\n')

def make_native_cfg(num_envs=1,gpu_readback=False,collision_room=False,output=None):
    import os,hashlib
    manifest=json.loads((CAPTURE/'source/manifest.json').read_text())
    for name,wanted in manifest['files'].items():
        if hashlib.sha256((CAPTURE/'source'/name).read_bytes()).hexdigest()!=wanted:raise RuntimeError('Original source modified: '+name)
    for name,value in manifest['environment'].items():
        if value is None:os.environ.pop(name,None)
        else:os.environ[name]=value
    os.environ['SAFEROBOT_RSI_ROOM']=str(CAPTURE/'source'/manifest['office_assets']['entry'])
    from play_task import load_saved_yaml
    from single_bottle.loaded_walk_env_cfg import RightBottlePickLoadedWalkEnvCfg
    from isaaclab.managers import EventTermCfg
    from .natural_prefix import CAPTURE as C
    parent=Path('/home/ly/saferobot/training/logs/shutdown_snapshots/20261112T113601Z/v8_latest_checkpoint')
    saved=load_saved_yaml(parent/'params/env.yaml');capture=load_saved_yaml(C/'env.yaml')
    cfg=RightBottlePickLoadedWalkEnvCfg();cfg.seed=saved['seed'];cfg.rsi_room_asset_sha256=saved['rsi_room_asset_sha256'];cfg.from_dict(saved)
    from train_task import redirect_frozen_inputs
    redirect_frozen_inputs(cfg,CAPTURE/'source')
    cfg.scene.num_envs=num_envs;cfg.sim.device='cpu';cfg.scene.replicate_physics=False
    cfg.scene.office.spawn.usd_path=str(C/'room_frozen.usdc')
    if collision_room:cfg.scene.office.spawn.usd_path=str(Path(__file__).parent/'assets/room_training_collision.usdc')
    cfg.scene.robot.spawn.usd_path=str(C/'robot_sole_frozen.usdc')
    cfg.right_smooth_route_config=capture['right_smooth_route_config'];cfg.episode_length_s=92.
    cfg.loaded_walk_curriculum_adaptive=False;cfg.loaded_walk_curriculum_initial_level=0
    # Original prestartup bottle-floor pair filters, then passive sensor/view registration.
    import sys
    sys.path.insert(0,str(C))
    from bottle_floor_contact_v1 import install_before_physics
    cfg.events.bottle_floor_contact_selection=EventTermCfg(func=install_batched_floor_filters if collision_room or num_envs>1 else install_before_physics,mode='prestartup',params={'output_file':str(Path(output)/'bottle_floor_filter_audit.json')})
    cfg.events.safety_native_views=EventTermCfg(func=setup_native_views,mode='prestartup',params={'gpu_readback':gpu_readback})
    return cfg
