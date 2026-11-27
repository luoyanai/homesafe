"""V4 foot pair/separation passive startup-substep GPU-solver/CPU-tensor factor probe using immutable native-smoke-v2 environment source.

One process/Kit per case. No optimizer; no mass/solver/geometry/drive changes.
No module in the frozen bundle is modified. Run cases sequentially externally.
"""
from pathlib import Path
import argparse,hashlib,json,sys,traceback
ROOT=Path('/home/ly/saferobot')
DEFAULT=ROOT/'training/releases/20261116_safety_recovery_native_smoke_v2/saferobot/training'
SETTINGS=('/physics/suppressReadback','/physics/suppressFabricUpdate','/physics/disableContactProcessing','/physics/collisionCylinderCustomGeometry','/physics/collisionConeCustomGeometry')

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def val(x):
 if hasattr(x,'detach'):return x.detach().cpu().tolist()
 if hasattr(x,'tolist'):return val(x.tolist())
 if hasattr(x,'numpy'):return val(x.numpy())
 if isinstance(x,dict):return {str(k):val(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [val(v) for v in x]
 if x is None or isinstance(x,(str,int,float,bool)):return x
 return str(x)

def main():
 pre=argparse.ArgumentParser(add_help=False);pre.add_argument('--bundle-training',type=Path,default=DEFAULT)
 known,_=pre.parse_known_args()
 for path in (known.bundle_training,known.bundle_training/'vendor/WBC-AGILE',known.bundle_training/'vendor/WBC-AGILE/agile/algorithms/rsl_rl',known.bundle_training/'vendor/IsaacLab/source/isaaclab'):sys.path.insert(0,str(path))
 from isaaclab.app import AppLauncher
 parser=argparse.ArgumentParser(parents=[pre]);parser.add_argument('--case',choices=['unchanged','readback_on','contact_processing_false','remove_surface_api','gpu_solver_cpu_tensor'],required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--num_envs',type=int,default=4);parser.add_argument('--steps',type=int,default=20);parser.add_argument('--detail-substeps',type=int,default=8);AppLauncher.add_app_launcher_args(parser);args=parser.parse_args()
 if args.device is None:args.device='cuda:0'
 if args.steps<1 or args.num_envs<1:parser.error('Positive steps/num_envs required')
 args.output.mkdir(parents=True,exist_ok=True);app=None;env=None
 report={'case':args.case,'device':args.device,'num_envs':args.num_envs,'steps':args.steps,'optimizer_created':False,'training_updates':0,'scope':'diagnostic-only setup monkeypatch; separate process per case','status':'initializing'}
 try:
  app=AppLauncher(args).app
  import torch,carb
  from pxr import UsdGeom,UsdPhysics,PhysxSchema
  from isaacsim.core.simulation_manager import SimulationManager
  import safety_recovery.env as frozen
  if Path(frozen.__file__).resolve()!=(args.bundle_training/'safety_recovery/env.py').resolve():raise RuntimeError('Wrong environment module import: '+frozen.__file__)
  bundle_sources={str(p):digest(p) for p in (args.bundle_training/'safety_recovery').glob('*.py')}
  report['frozen_sources_sha256']=bundle_sources
  settings=carb.settings.get_settings();report['settings_before_env']={key:val(settings.get(key)) for key in SETTINGS}
  original=frozen.SafetyRecoveryEnv._setup_scene
  def setup(self):
   original(self)
   foot_channel_edits=[]
   channels=self.contact_channels
   for spec in channels.layout['sensors']:
    if spec['body_name'] not in ('left_ankle_roll_link','right_ankle_roll_link'):continue
    sensor=channels.sensors[spec['key']]
    new_targets=[path for path in channels.layout['ground_targets'] if path not in spec['targets']]
    start=len(spec['targets']);spec['targets'].extend(new_targets);spec['ground_indices'].extend(range(start,start+len(new_targets)))
    env_root=channels.layout['env_root']
    sensor.cfg.filter_prim_paths_expr.extend(['/World/envs/env_.*'+path[len(env_root):] for path in new_targets])
    sensor.cfg.track_contact_points=True;sensor.cfg.max_contact_data_count_per_prim=256
    foot_channel_edits.append({'key':spec['key'],'source':spec['source'],'filter_patterns':list(sensor.cfg.filter_prim_paths_expr),'filter_targets':list(spec['targets']),'ground_indices':spec['ground_indices'],'max_contact_data_count_per_prim':256})
   channels.audit=dict(channels.layout)
   report['diagnostic_foot_channels']=foot_channel_edits
   report['sensor_only_change']='Two foot channels append ground filters and enable reported point buffers256; no physical collision/filter/material/actuator modifications.'
   assert not self.sim.is_playing(),'Diagnostic edits must precede first sim.reset'
   before={key:val(settings.get(key)) for key in SETTINGS}
   removed=[]
   if args.case=='gpu_solver_cpu_tensor':
    SimulationManager.enable_gpu_dynamics(True)
    SimulationManager.set_broadphase_type('GPU')
   if args.case in ('readback_on','gpu_solver_cpu_tensor'):
    settings.set_bool('/physics/suppressReadback',False)
    settings.set_bool('/physics/suppressFabricUpdate',False)
   if args.case=='contact_processing_false':settings.set_bool('/physics/disableContactProcessing',False)
   if args.case=='remove_surface_api':
    for i in range(self.cfg.scene.num_envs):
     p=self.scene.stage.GetPrimAtPath(f'/World/envs/env_{i}/Office/SlipTestFloor/Surface')
     if not p.HasAPI(PhysxSchema.PhysxSurfaceVelocityAPI):raise RuntimeError('Surface API missing before diagnostic removal')
     p.RemoveAPI(PhysxSchema.PhysxSurfaceVelocityAPI)
     if p.HasAPI(PhysxSchema.PhysxSurfaceVelocityAPI):raise RuntimeError('Surface API removal failed')
     removed.append(str(p.GetPath()))
   report['setup_factor']={'sim_not_playing':True,'before':before,'after':{key:val(settings.get(key)) for key in SETTINGS},'surface_api_removed_paths':removed}
  frozen.SafetyRecoveryEnv._setup_scene=setup
  cfg=frozen.SafetyRecoveryEnvCfg();cfg.scene.num_envs=args.num_envs;cfg.sim.device='cpu' if args.case=='gpu_solver_cpu_tensor' else args.device;cfg.seed=191;cfg.fixed_difficulty=1.;cfg.rsi_enabled=False;cfg.evaluation_mode=True;cfg.trace_enabled=True;cfg.output_dir=str(args.output)
  base=args.bundle_training/'safety_recovery';cfg.snapshot_path=str(base/'research/observable_reset_49s.json');cfg.scene_path=str(base/'assets/room_training_collision.usdc');cfg.schedule_path=str(base/'research/exogenous_schedule_49s.json')
  report['common_diagnostic_cfg']={'seed':191,'fixed_difficulty':1.,'rsi_enabled':False,'evaluation_mode':True,'physics_tensor_device_requested':cfg.sim.device,'app_device_requested':args.device,'note':'Evaluation mode prevents automatic termination reset during 20-step free-fall test; common to all cases, no physics change.'}
  substep_stream=(args.output/'physics_substeps.jsonl').open('w')
  original_apply=frozen.SafetyRecoveryEnv._apply_action
  substep_count=0
  def native_getters(view,names):
   result={}
   for name in names:
    method=getattr(view,name,None)
    if not callable(method):result[name]={'available':False};continue
    try:result[name]={'available':True,'value':val(method())}
    except Exception as exc:result[name]={'available':True,'error':str(exc)}
   return result
  state_methods=('get_root_transforms','get_root_velocities','get_link_transforms','get_link_velocities','get_dof_positions','get_dof_velocities','get_dof_position_targets','get_dof_velocity_targets','get_dof_actuation_forces','get_dof_projected_joint_forces')
  property_methods=('get_masses','get_inertias','get_coms','get_contact_offsets','get_rest_offsets','get_material_properties','get_dof_limits','get_dof_stiffnesses','get_dof_dampings','get_dof_max_forces','get_dof_armatures')
  def passive_state(self,label):
   d=self.robot.data
   return {'label':label,'sim_current_time':getattr(self.sim,'current_time',None),'robot_root13':val(d.root_state_w),'robot_link_state13':val(d.body_state_w),'robot_joint_q':val(d.joint_pos),'robot_joint_qd':val(d.joint_vel),'cached_issued_joint_position_target':val(d.joint_pos_target),'pending_controller_targets':val(getattr(self,'targets',None)),'applied_joint_torque':val(d.applied_torque),'native':native_getters(self.robot.root_physx_view,state_methods),'contacts':val(self.contact_channels.read()),'env_origins':val(self.scene.env_origins)}
  def apply(self):
   nonlocal substep_count
   sample=passive_state(self,'before_original_apply_action')
   if substep_count<args.detail_substeps:
    foot_detail=[]
    for spec in self.contact_channels.layout['sensors']:
     if spec['body_name'] not in ('left_ankle_roll_link','right_ankle_roll_link'):continue
     sensor=self.contact_channels.sensors[spec['key']];data=sensor.data;view=sensor.contact_physx_view
     detail={'body':spec['body_name'],'sensor_key':spec['key'],'filter_targets':spec['targets'],'filter_patterns':sensor.cfg.filter_prim_paths_expr,'ground_indices':spec['ground_indices'],'native_filter_count':view.filter_count,'native_sensor_count':view.sensor_count,'sensor_body_names':sensor.body_names,'net_forces_w':val(data.net_forces_w),'force_matrix_w':val(data.force_matrix_w),'tracked_contact_pos_w':val(data.contact_pos_w)}
     method=getattr(view,'get_contact_data',None)
     if not callable(method):
      detail['raw_error']='Installed native get_contact_data unavailable'
     else:
      try:
       raw=method(dt=float(self.physics_dt))
       labels=('force_scalar_N','point_world_m','normal_world','separation_m','count','start_index')
       detail['raw']={label:val(value) for label,value in zip(labels,raw)}
       detail['raw_buffer_capacity']=len(raw[0]);detail['raw_used_count']=int(raw[4].sum());detail['raw_at_capacity']=detail['raw_used_count']>=len(raw[0])
      except Exception as exc:detail['raw_error']=str(exc)
     foot_detail.append(detail)
    sample['foot_pair_contact_detail']=foot_detail
   sample['substep_index']=substep_count;sample['diagnostic_expected_elapsed_s']=substep_count*float(self.physics_dt)
   substep_stream.write(json.dumps(val(sample))+'\n');substep_stream.flush();substep_count+=1
   return original_apply(self)
  frozen.SafetyRecoveryEnv._apply_action=apply
  env=frozen.SafetyRecoveryEnv(cfg);env.reset(seed=191)
  initial=passive_state(env,'after_reset_before_first_action')
  reference=env.reference;names=env.robot.body_names;source=reference['robot']['link_reference_root13'];expected=torch.tensor([source[name] for name in names],device=env.device)
  expected_xyz=expected[None,:,:3]-torch.tensor(reference['source_origin_world_m'],device=env.device)[None,None,:]+env.scene.env_origins[:,None,:]
  xyz_error=(env.robot.data.body_pos_w-expected_xyz).norm(dim=-1)
  q=env.robot.data.body_quat_w;q=q/q.norm(dim=-1,keepdim=True);rq=expected[:,3:7];rq=rq/rq.norm(dim=-1,keepdim=True)
  quat_error=2*torch.acos((q*rq[None]).sum(-1).abs().clamp(0,1))*180./3.141592653589793
  initial['reference_FK_comparison']={'body_names':names,'expected_world_xyz':val(expected_xyz),'position_error_m_by_env_body':val(xyz_error),'quat_angle_error_deg_by_env_body':val(quat_error),'max_position_error_m':float(xyz_error.max()),'max_quat_error_deg':float(quat_error.max()),'source_root13':reference['robot']['root13'],'source_joint_q':reference['robot']['q'],'source_joint_qd':reference['robot']['qd']}
  initial['native_properties']=native_getters(env.robot.root_physx_view,property_methods)
  source_report_path=frozen.CAPTURE/'preview_report.json';source_report=json.loads(source_report_path.read_text())
  initial['source41_properties']={key:source_report[key] for key in ('native_robot_masses','native_robot_inertias','native_robot_contact_offsets','native_robot_rest_offsets','robot_body_names','measured_names') if key in source_report}
  initial['source41_report_sha256']=digest(source_report_path)
  (args.output/'initial_native_FK_properties.json').write_text(json.dumps(val(initial),indent=2)+'\n')
  sensor=next(iter(env.contact_channels.sensors.values()));surface=sensor._physics_sim_view.create_rigid_body_view('/World/envs/env_*/Office/SlipTestFloor/Surface')
  if surface.count!=args.num_envs:raise RuntimeError(f'Native Surface actor count {surface.count} != {args.num_envs}')
  def state():
   stage=env.scene.stage;cache=UsdGeom.XformCache();items=[]
   for i in range(args.num_envs):
    p=stage.GetPrimAtPath(f'/World/envs/env_{i}/Office/SlipTestFloor/Surface')
    items.append({'path':str(p.GetPath()),'schemas':p.GetAppliedSchemas(),'world_matrix':[list(row) for row in cache.GetLocalToWorldTransform(p)],'collision_enabled':UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get(),'kinematic_enabled':UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get(),'size':UsdGeom.Cube(p).GetSizeAttr().Get(),'attrs':{a.GetName():val(a.Get()) for a in p.GetAttributes() if a.GetName().startswith(('physics:','physx','xformOp'))},'relationships':{r.GetName():list(map(str,r.GetTargets())) for r in p.GetRelationships()}})
   scenes=[{'path':str(p.GetPath()),'attrs':{a.GetName():val(a.Get()) for a in p.GetAttributes() if a.GetName().startswith(('physics:','physx'))}} for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
   return {'native_surface_actor_count':surface.count,'native_surface_max_shapes':surface.max_shapes,'native_surface_transforms_xyzw':val(surface.get_transforms()),'native_surface_velocities':val(surface.get_velocities()),'native_surface_masses':val(surface.get_masses()),'usd_surfaces':items,'physics_scenes':scenes,'physics_settings':val(settings.get('/physics')),'selected_settings':{key:val(settings.get(key)) for key in SETTINGS},'env_origins':val(env.scene.env_origins)}
  report['backend_readback']={'is_gpu_dynamics_enabled':SimulationManager.is_gpu_dynamics_enabled(),'broadphase':SimulationManager.get_broadphase_type(),'simulation_backend':SimulationManager.get_backend(),'physics_sim_device':SimulationManager.get_physics_sim_device(),'env_device':str(env.device),'root_tensor_device':str(env.robot.data.root_state_w.device),'native_surface_tensor_device':str(surface.get_transforms().device),'ccd_enabled':SimulationManager.is_ccd_enabled()}
  if args.case=='gpu_solver_cpu_tensor':
   if not SimulationManager.is_gpu_dynamics_enabled() or str(env.device)!='cpu' or str(env.robot.data.root_state_w.device)!='cpu':raise RuntimeError('GPU solver/CPU tensor contract failed')
  report['initial_readback']=state();report['native_contact_channels']=env.contact_channels.audit
  actions=torch.zeros((args.num_envs,43),device=env.device)
  with (args.output/'physical_trace.jsonl').open('w') as trace:
   for step in range(args.steps):
    env.step(actions)
    trace.write(json.dumps({'diagnostic_step':step+1,'native_surface_transforms_xyzw':val(surface.get_transforms()),'native_surface_velocities':val(surface.get_velocities()),'physical':val(env.last_physical_trace),'settings':{key:val(settings.get(key)) for key in SETTINGS}})+'\n');trace.flush()
  substep_stream.close();report['physics_substeps_recorded']=substep_count
  report['final_readback']=state();report['status']='completed'
  report['frozen_sources_unchanged']=all(digest(path)==sha for path,sha in bundle_sources.items())
  if not report['frozen_sources_unchanged']:raise RuntimeError('Frozen sources changed')
 except BaseException:
  report['status']='failed';report['error']=traceback.format_exc();raise
 finally:
  (args.output/'diagnostic_report.json').write_text(json.dumps(val(report),indent=2)+'\n')
  if env is not None:env.close()
  if app is not None:app.close(wait_for_replicator=False)

if __name__=='__main__':main()
