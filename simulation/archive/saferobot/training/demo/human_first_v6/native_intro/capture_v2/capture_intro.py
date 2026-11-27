"""Independent native scene-physics demonstration and camera handoff, no robot/policy/optimizer."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,importlib.util,json,math,os,sys,threading,time,traceback
import numpy as np
ROOT=Path('/home/ly/saferobot');HERE=Path(__file__).resolve().parent;PROBE=os.environ.get('CHAIR_PROBE')=='1';OUT=HERE.parent/('probe_v2' if PROBE else 'captured_v2')
SRC=ROOT/'training/releases/20261117_human_protection_rsi_pilot_v2/saferobot/training'
PKG=ROOT/'training/releases/20261117_human_protection_boundary_eval_v5/saferobot/training/safety_recovery'
VIS=ROOT/'scene_variants/seated_delivery_v4_continuous';OLD=VIS/'runs/continuous41_larger_water_contact_fall_hd/capture'
HD=ROOT/'training/demo/native_hd_v2/visual_helpers.py'
WIDTH,HEIGHT,FPS,DURATION=1920,1080,25,(12. if PROBE else 16.)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def smooth(t):
 t=min(1.,max(0.,t));return t*t*t*(10+t*(-15+6*t))
def lerp(a,b,u):return np.asarray(a)*(1-u)+np.asarray(b)*u

def main():
 OUT.mkdir(parents=True,exist_ok=False)
 for p in (SRC,SRC/'vendor/WBC-AGILE',SRC/'vendor/WBC-AGILE/agile/algorithms/rsl_rl',SRC/'vendor/IsaacLab/source/isaaclab',VIS):sys.path.insert(0,str(p))
 source=PKG/'assets/room_eval_visual.usdc'
 first=json.loads(next((OLD/'physical_trace.jsonl').open()));cam0=first['cinematic_camera']
 frame80=json.loads((ROOT/'training/demo/human_first_v2/real2sim/task_pbr_rendered_v3/render_audit.json').read_text())['views'][1]
 M0=np.asarray(frame80['camera_to_world_task_gl']);K=np.asarray(frame80['intrinsics']);start_eye=M0[:3,3];start_look=start_eye-M0[:3,2]*2.;start_up=M0[:3,1]
 start_lens=35.;start_ap=WIDTH*35/K[0,0];start_vap=HEIGHT*35/K[1,1];start_hoff=(960-K[0,2])*35/K[0,0];start_voff=(K[1,2]-300-540)*35/K[1,1]
 end_eye=np.asarray(cam0['eye']);end_look=np.asarray(cam0['look']);end_lens=cam0['focal_length_mm']
 report=dict(status='initializing',scope='Independent scene physics demonstration, then matching camera handoff to separately recorded original policy. Not a policy rollout, training result, or uninterrupted shared physics scene.',entry_sha256=sha(__file__),source_scene=str(source),source_scene_sha256=sha(source),physics_dt_s=.0025,video_resolution=[WIDTH,HEIGHT],fps=FPS,duration_s=DURATION,policy_called=False,optimizer_created=False,robot_loaded=False,human_loaded=False,
 source_actor_handoff=dict(video=str(OLD/'right_bottle_actual.mp4'),first_frame=str(OLD/'first_frame.png'),original_sim_s=.02,original_video_s=0.,camera=cam0,source_trace_sha256=sha(OLD/'physical_trace.jsonl')),
 camera_start=dict(matrix_gl=M0.tolist(),crop_source=[0,300,1920,1380],source_intrinsics=K.tolist(),eye=start_eye.tolist(),look=start_look.tolist(),focal_mm=start_lens,aperture_mm=start_ap,vertical_aperture_mm=start_vap,horizontal_offset_mm=start_hoff,vertical_offset_mm=start_voff),
 camera_end=dict(eye=end_eye.tolist(),look=end_look.tolist(),focal_mm=end_lens,horizontal_aperture_mm=36.,vertical_aperture_mm=20.25,horizontal_offset_mm=0.,vertical_offset_mm=0.),
 phases=[dict(video_s=[0.,3.],name='Empty room camera tour',physics_steps=False),dict(video_s=[3.,6.],name='Bottle natural gravity/collision demonstration',physics_steps=True),dict(video_s=[6.,8.],name='Camera approach to caster closeup',physics_steps=True),dict(video_s=[8.,12.],name='Chair real short external push and natural coast',physics_steps=True),dict(video_s=[12.,14.],name='Camera to original policy starting view',physics_steps=True),dict(video_s=[14.,16.],name='Exact original-camera hold before separately recorded actor scene',physics_steps=True)],
 demonstration_initial_conditions=dict(bottle_drop_gap_above_table_m=.10,bottle_initial_velocity_world_m_s=[.08,0.,0.],bottle_tilt_deg=8.,chair_external_force_world_N=[20.,0.,0.],chair_force_video_interval_s=[8.,8.52]),started=time.time(),frames=0)
 app=sim=writer=annotator=product=None
 try:
  from isaaclab.app import AppLauncher
  app=AppLauncher(dict(headless=True,enable_cameras=True,device='cpu')).app
  import torch,carb
  import isaaclab.sim as sim_utils
  from isaaclab.assets import RigidObject,Articulation,ArticulationCfg
  from isaaclab.sensors import ContactSensor,ContactSensorCfg
  from pxr import Usd,UsdGeom,UsdLux,UsdPhysics,PhysxSchema,Gf
  import omni.replicator.core as rep
  import imageio.v2 as imageio
  from PIL import Image
  from dual_bottle.env_cfg import bottle
  hd=load('independent_demo_hd',HD)
  hd.apply_hd_render_settings()
  cfg=sim_utils.SimulationCfg(dt=.0025,render_interval=16,device='cpu');hd.configure_hd_render(SimpleNamespace(sim=cfg,viewer=SimpleNamespace()))
  sim=sim_utils.SimulationContext(cfg);hd.apply_hd_render_settings();stage=sim.stage
  sim_utils.create_prim('/World/envs/env_0','Xform')
  roomcfg=sim_utils.UsdFileCfg(usd_path=str(source));roomcfg.func('/World/envs/env_0/Office',roomcfg)
  prefix='/World/envs/env_0';human=stage.GetPrimAtPath(prefix+'/Office/ReactiveHuman');human.SetActive(False)
  report['demo_only_deactivated_source_subtrees']=[str(human.GetPath())]
  sim_utils.DomeLightCfg(intensity=1000.).func('/World/light',sim_utils.DomeLightCfg(intensity=1000.))
  bottles={}
  for side,y in [('left',.16),('right',-.16)]:
   c=bottle(side,y);c.prim_path=prefix+'/Bottle'+side.title()
   if side=='right':
    angle=math.radians(8);extent=.1075*math.cos(angle)+.032*math.sin(angle)
    c.init_state.pos=(1.18,.28,.776895954+extent+.10);c.init_state.rot=(math.cos(angle/2),0.,math.sin(angle/2),0.);c.init_state.lin_vel=(.08,0.,0.)
   bottles[side]=RigidObject(c)
   if side=='right':UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(c.prim_path)).CreateVelocityAttr(Gf.Vec3f(.08,0.,0.))
  chair_path=prefix+'/Office/Room/Furniture/Chair1';xf=UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(chair_path));q=xf.ExtractRotationQuat();cp=tuple(xf.ExtractTranslation());cq=(q.GetReal(),*q.GetImaginary())
  # Independent intro single-factor candidate: axle viscous resistance only.
  report['intro_only_axle_damping_change']={'old_Nms_per_rad':.06,'new_Nms_per_rad':.006,'calibrated_to_measurement':False}
  for i in range(5):UsdPhysics.DriveAPI(stage.GetPrimAtPath(prefix+f'/Office/PassiveChairCasters/Axle{i}'),'angular').GetDampingAttr().Set(.006*math.pi/180.)
  chair=Articulation(ArticulationCfg(prim_path=chair_path,spawn=None,actuators={},init_state=ArticulationCfg.InitialStateCfg(pos=cp,rot=cq)))
  PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(prefix+'/Office/PassiveChairCasters/Wheel0'))
  bc=ContactSensor(ContactSensorCfg(prim_path=prefix+'/BottleRight',update_period=0.,history_length=0,filter_prim_paths_expr=[prefix+'/Office/Room/Furniture/Table1/Top/Collider']))
  wc=ContactSensor(ContactSensorCfg(prim_path=prefix+'/Office/PassiveChairCasters/Wheel0',update_period=0.,history_length=0))
  extra_wc=[]
  for i in range(1,5):
   PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(prefix+f'/Office/PassiveChairCasters/Wheel{i}'))
   extra_wc.append(ContactSensor(ContactSensorCfg(prim_path=prefix+f'/Office/PassiveChairCasters/Wheel{i}',update_period=0.,history_length=0)))
  raw=SimpleNamespace(scene=SimpleNamespace(stage=stage,env_origins=torch.zeros((1,3))),num_envs=1)
  from visual_room import install_visual_room,physics_signature
  from visual_room_details_v2 import install_extra_details
  from visual_bottles import install_visual_bottles
  from visual_cabinet_water_v2 import install_visual_cabinet_water
  from restore_table_material import restore_table_material
  from visual_lighting_v3 import install_lighting
  report['visual_audits']=dict(room=install_visual_room(raw),details=install_extra_details(raw),bottles=install_visual_bottles(raw),table=restore_table_material(raw),cabinet=install_visual_cabinet_water(raw),lighting=install_lighting(raw),debug_boundaries=hd.hide_debug_boundaries(stage))
  # Same original bottle floor partition policy; no robot or human is in this demo.
  from safety_recovery.build_training_scene import author_bottle_floor_filters
  report['floor_filter_audit']=author_bottle_floor_filters(stage,prefix)
  camera=UsdGeom.Camera.Define(stage,'/World/IntroCamera');camera.CreateClippingRangeAttr(Gf.Vec2f(.02,100.))
  camera.CreateFocalLengthAttr(start_lens);camera.CreateHorizontalApertureAttr(start_ap);camera.CreateVerticalApertureAttr(start_vap);camera.CreateHorizontalApertureOffsetAttr(start_hoff);camera.CreateVerticalApertureOffsetAttr(start_voff)
  camera_xf=UsdGeom.Xformable(camera).MakeMatrixXform();camera_xf.Set(Gf.Matrix4d(M0.T.tolist()))
  # Record all physical properties before stepping. Only initial states change in demo.
  properties={}
  for p in stage.Traverse():
   if p.HasAPI(UsdPhysics.MassAPI) or p.HasAPI(UsdPhysics.MaterialAPI) or p.IsA(UsdPhysics.Joint):properties[str(p.GetPath())]={a.GetName():str(a.Get()) for a in p.GetAttributes() if a.GetName().startswith(('physics:','physx','drive:','limit:'))}
  report['physical_parameter_snapshot']=properties
  sim.reset()
  for obj in bottles.values():obj.reset()
  chair.reset();bc.reset();wc.reset()
  for sensor in extra_wc:sensor.reset()
  for obj in bottles.values():obj.update(.0025)
  chair.update(.0025)
  report['pre_capture_initialization_physics_steps']=0
  report['native_bottle_masses_kg']={s:o.root_physx_view.get_masses().cpu().tolist() for s,o in bottles.items()}
  report['native_joint_parameters']={k:getattr(chair.data,k).cpu().tolist() for k in ['joint_damping','joint_stiffness','joint_friction_coeff','joint_vel_limits']}
  report['chair_joint_names']=chair.joint_names
  report['chair_body_names']=chair.body_names;report['chair_native_masses_kg']=chair.root_physx_view.get_masses().cpu().tolist()
  report['chair_initial_root13']=chair.data.root_state_w.cpu().tolist();chair_initial=chair.data.root_state_w.clone()
  # During empty-room tour the demonstration object is not yet loaded visually.
  right_prim=stage.GetPrimAtPath(prefix+'/BottleRight');UsdGeom.Imageable(right_prim).MakeInvisible()
  # Match presentation80: hide the counterpart empty occupant, retain static Chair1.
  caster_prim=stage.GetPrimAtPath(prefix+'/Office/PassiveChairCasters');UsdGeom.Imageable(caster_prim).MakeVisible()
  product=rep.create.render_product(str(camera.GetPath()),(WIDTH,HEIGHT));annotator=rep.AnnotatorRegistry.get_annotator('rgb');annotator.attach([product])
  paused_time_before=float(sim.current_time)
  for _ in range(60):sim.render()
  report['time_before_render_warmup']=paused_time_before;report['time_after_render_warmup']=float(sim.current_time)
  spawn_readback=bottles['right'].root_physx_view.get_transforms()[0,:3].cpu().tolist();report['spawn_readback_after_render_warmup_m']=spawn_readback
  if abs(sim.current_time-paused_time_before)>1e-9 or abs(spawn_readback[0]-1.18)>.001 or abs(spawn_readback[1]-.28)>.001 or abs(spawn_readback[2]-(.776895954+.1075*math.cos(math.radians(8))+.032*math.sin(math.radians(8))+.10))>.001:raise RuntimeError('Static render advanced physics or altered authored high spawn before release')
  writer=imageio.get_writer(str(OUT/'intro_native.mp4'),fps=FPS,codec='libx264',quality=9,macro_block_size=1)
  phys_steps=0;events=[];dropped=pushed=False;chair_before_push=None;camera_chair_shift=np.zeros(3)
  # Camera route keeps height above furniture; target transitions are continuous.
  drop_eye=np.array([1.8,1.1,1.9]);drop_look=np.array([1.10,.22,.86]);chair_eye=np.array([2.25,-.2,.62]);chair_look=np.array([1.70,-.58,.16])
  with (OUT/'physics_trace.jsonl').open('w') as trace,(OUT/'camera_timeline.jsonl').open('w') as timeline,(OUT/'substep_trace.jsonl').open('w') as subtrace:
   for frame in range(round(DURATION*FPS)):
    t=frame/FPS
    if t<3:
     u=smooth(t/3);eye=lerp(start_eye,drop_eye,u);look=lerp(start_look,drop_look,u);up=lerp(start_up,[0,0,1],u);lens=(1-u)*start_lens+u*30.;ap=(1-u)*start_ap+u*36.;vap=ap*HEIGHT/WIDTH;hoff=start_hoff*(1-u);voff=start_voff*(1-u)
    elif t<6:eye,look,up,lens,ap,vap,hoff,voff=drop_eye,drop_look,[0,0,1],30.,36.,20.25,0.,0.
    elif t<8:
     u=smooth((t-6)/2);eye=lerp(drop_eye,chair_eye,u);look=lerp(drop_look,chair_look,u);up=[0,0,1];lens=30.;ap=36.;vap=20.25;hoff=voff=0.
    elif t<12:eye,look,up,lens,ap,vap,hoff,voff=chair_eye,chair_look,[0,0,1],30.,36.,20.25,0.,0.
    else:
     u=smooth((t-12)/2);eye=lerp(chair_eye,end_eye,u);look=lerp(chair_look,end_look,u);up=[0,0,1];lens=30*(1-u)+end_lens*u;ap=36.;vap=20.25;hoff=voff=0.
    if t>=8:
     if chair_before_push is None:chair_before_push=chair.data.root_state_w[0,:3].cpu().numpy().copy()
     if t<12:camera_chair_shift=.5*(chair.data.root_state_w[0,:3].cpu().numpy()-chair_before_push);camera_chair_shift[2]=0.
     follow=1. if t<12 else 1.-smooth((t-12)/2)
     eye=np.asarray(eye)+camera_chair_shift*follow;look=np.asarray(look)+camera_chair_shift*follow
    matrix=Gf.Matrix4d(1.).SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*look),Gf.Vec3d(*up)).GetInverse()
    if frame==0:matrix=Gf.Matrix4d(M0.T.tolist())
    camera_xf.Set(matrix);camera.GetFocalLengthAttr().Set(float(lens));camera.GetHorizontalApertureAttr().Set(float(ap));camera.GetVerticalApertureAttr().Set(float(vap));camera.GetHorizontalApertureOffsetAttr().Set(float(hoff));camera.GetVerticalApertureOffsetAttr().Set(float(voff))
    if t>=3 and not dropped:
     UsdGeom.Imageable(right_prim).MakeVisible()
     for _ in range(2):sim.render()
     release_readback=bottles['right'].root_physx_view.get_transforms()[0,:3].cpu().tolist();expected_z=.776895954+.1075*math.cos(math.radians(8))+.032*math.sin(math.radians(8))+.10
     report['release_pose_readback_m']=release_readback;report['release_native_velocity']=bottles['right'].root_physx_view.get_velocities().cpu().tolist()
     if max(abs(release_readback[0]-1.18),abs(release_readback[1]-.28),abs(release_readback[2]-expected_z))>.001 or abs(sim.current_time-paused_time_before)>1e-9:raise RuntimeError('Authored spawn shifted before natural gravity release')
     events.append(dict(video_s=t,event='natural_physics_start_from_authored_bottle_spawn',readback_xyz=release_readback,physics_time_s=float(sim.current_time),runtime_root_pose_write=False));dropped=True
    if t>=8 and not pushed:
     events.append(dict(video_s=t,event='demonstration_external_push_start',world_force_N=[20.,0.,0.],duration_s=.52));pushed=True
    if t<3:
     now=bottles['right'].root_physx_view.get_transforms()[0,:3].cpu().tolist()
     if abs(sim.current_time-paused_time_before)>1e-9 or abs(now[2]-spawn_readback[2])>.001:raise RuntimeError('Physics advanced during empty-room render-only tour')
    if t>=3:
     for _ in range(16):
      for obj in bottles.values():obj.write_data_to_sim()
      force_world=[20.,0.,0.] if 8<=t<8.52 else [0.,0.,0.]
      if _==0:
       force=torch.zeros((1,chair.num_bodies,3));force[0,0]=torch.tensor(force_world)
       chair.set_external_force_and_torque(force,torch.zeros_like(force),is_global=True)
      chair.write_data_to_sim();sim.step(render=False);phys_steps+=1
      for obj in bottles.values():obj.update(.0025)
      chair.update(.0025);bc.update(.0025,force_recompute=True);wc.update(.0025,force_recompute=True)
      for sensor in extra_wc:sensor.update(.0025,force_recompute=True)
      subtrace.write(json.dumps(dict(physics_step=phys_steps,physics_sim_s=phys_steps*.0025,video_frame=frame,video_s=t,chair_external_force_world_N=force_world,bottle_right13=bottles['right'].data.root_state_w[0].cpu().tolist(),bottle_table_force_world_N=bc.data.force_matrix_w[0].cpu().tolist(),chair_root13=chair.data.root_state_w[0].cpu().tolist(),chair_joint_qd=chair.data.joint_vel[0].cpu().tolist(),all_wheel_contact_net_force_world_N=[wc.data.net_forces_w[0].cpu().tolist()]+[sensor.data.net_forces_w[0].cpu().tolist() for sensor in extra_wc],wheel0_contact_net_force_world_N=wc.data.net_forces_w[0].cpu().tolist()))+'\n')
     subtrace.flush()
     if frame==75:
      observed=bottles['right'].data.root_state_w[0].cpu().tolist();report['first40ms_after_release_root13']=observed
      if abs(observed[0]-1.18)>.03 or abs(observed[1]-.28)>.03 or not (observed[2]<expected_z-.002 and observed[2]>expected_z-.03):raise RuntimeError('Release pose overwritten or natural gravity descent absent in first40ms')
     trace.write(json.dumps(dict(video_frame=frame,video_s=t,physics_step=phys_steps,physics_sim_s=phys_steps*.0025,chair_external_force_world_N=force_world,bottle_right13=bottles['right'].data.root_state_w[0].cpu().tolist(),bottle_left13=bottles['left'].data.root_state_w[0].cpu().tolist(),chair_root13=chair.data.root_state_w[0].cpu().tolist(),chair_joint_q=chair.data.joint_pos[0].cpu().tolist(),chair_joint_qd=chair.data.joint_vel[0].cpu().tolist(),bottle_table_force_world_N=bc.data.force_matrix_w[0].cpu().tolist(),all_wheel_contact_net_force_world_N=[wc.data.net_forces_w[0].cpu().tolist()]+[sensor.data.net_forces_w[0].cpu().tolist() for sensor in extra_wc],wheel0_contact_net_force_world_N=wc.data.net_forces_w[0].cpu().tolist()))+'\n');trace.flush()
    for _ in range(2):sim.render()
    rgb=np.asarray(annotator.get_data())[:,:,:3].astype(np.uint8)
    if rgb.shape!=(HEIGHT,WIDTH,3) or rgb.std()<3:raise RuntimeError('Blank/incomplete native frame')
    writer.append_data(rgb);timeline.write(json.dumps(dict(frame=frame,video_s=t,physics_step=phys_steps,physics_sim_s=phys_steps*.0025,eye_world_m=np.asarray(eye).tolist(),look_world_m=np.asarray(look).tolist(),camera_gl_world_matrix=np.asarray(matrix).T.tolist(),focal_mm=float(lens),horizontal_aperture_mm=float(ap),vertical_aperture_mm=float(vap),horizontal_offset_mm=float(hoff),vertical_offset_mm=float(voff)))+'\n');timeline.flush();report['frames']+=1
    if frame in (0,75,150,225,300,349):Image.fromarray(rgb).save(OUT/('first_frame.png' if frame==0 else 'final_frame.png' if frame==349 else f'frame_{frame:04d}.png'))
    if frame%25==0:print(json.dumps(dict(frame=frame,video_s=t,physics_step=phys_steps)),flush=True)
  writer.close();writer=None
  report.update(status='completed',physics_steps=phys_steps,initial_condition_events=events,chair_final_root13=chair.data.root_state_w.cpu().tolist(),source_scene_unchanged=sha(source)==report['source_scene_sha256'],video_sha256=sha(OUT/'intro_native.mp4'),trace_sha256=sha(OUT/'physics_trace.jsonl'),timeline_sha256=sha(OUT/'camera_timeline.jsonl'))
 except BaseException as exc:report.update(status='failed',error=repr(exc),traceback=traceback.format_exc());raise
 finally:
  if writer is not None:writer.close()
  report['wall_s']=time.time()-report['started'];(OUT/'capture_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
  timer=threading.Timer(5.,lambda:os._exit(0 if report['status']=='completed' else 1));timer.daemon=True;timer.start()
  if annotator is not None and product is not None:annotator.detach([product.path]);product.destroy()
  if sim is not None:sim.stop()
  if app is not None:app.close(wait_for_replicator=False)
if __name__=='__main__':main()
