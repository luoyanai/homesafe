"""Low-VRAM native video of one actual frozen safety policy; no replay/reset.

Only rendering quality/texture residency is reduced. Fixed physics/controller
metadata and actor inference are preserved; no concurrent training is touched."""
from pathlib import Path
import sys

# Load the entry-side pure schema helper before selecting an immutable env bundle.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from controller_configuration import restore_controller_configuration,serialize_controller_configuration,validate_controller_configuration
import argparse, hashlib, importlib.util, json, os, sys, threading, traceback, subprocess, math

def load_file(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

# Verified in installed omni.rtx.settings.core common_widgets.py (754–800).
LOW_RENDER_SETTINGS={
    '/rtx-transient/resourcemanager/enableTextureStreaming':True,
    '/rtx-transient/resourcemanager/texturestreaming/memoryBudget':.04,
    '/rtx-transient/resourcemanager/maxMipCount':10,  # official mapping:512px
    '/rtx/translucency/enabled':False,
    '/rtx/reflections/enabled':False,
    '/rtx/indirectDiffuse/enabled':False,
    '/rtx/ambientOcclusion/enabled':False,
    '/rtx-transient/dlssg/enabled':False,
}


def gpu_memory(index):
    result=subprocess.run(['nvidia-smi','-i',str(index),'--query-gpu=uuid,memory.free,memory.total','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True,timeout=10)
    uuid,free,total=[v.strip() for v in result.stdout.strip().split(',')]
    processes=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True,timeout=10)
    own=0
    for line in processes.stdout.splitlines():
        fields=[v.strip() for v in line.split(',')]
        if len(fields)==3 and fields[0]==uuid and fields[1]==str(os.getpid()):own+=int(fields[2])
    return {'gpu_uuid':uuid,'free_mib':int(free),'total_mib':int(total),'recorder_process_mib':own}


class MemoryGuard:
    def __init__(self,args):self.args=args;self.samples=[]
    def check(self,label,preflight=False):
        value=gpu_memory(self.args.gpu_index);value['label']=label;self.samples.append(value)
        required=self.args.min_free_vram_mib if preflight else self.args.reserve_vram_mib
        if value['free_mib']<required:raise RuntimeError('Recorder VRAM guard: free memory below required headroom: '+str(value))
        if value['recorder_process_mib']>self.args.max_recorder_vram_mib:raise RuntimeError('Recorder VRAM guard: own process budget exceeded: '+str(value))
        return value


def apply_low_render_settings():
    import carb
    settings=carb.settings.get_settings()
    for key,value in LOW_RENDER_SETTINGS.items():settings.set(key,value)
    return {key:settings.get(key) for key in LOW_RENDER_SETTINGS}


def configure_low_render(cfg,args):
    render=cfg.sim.render
    render.enable_translucency=False;render.enable_reflections=False;render.enable_global_illumination=False
    render.enable_ambient_occlusion=False;render.enable_direct_lighting=True;render.enable_shadows=True
    render.antialiasing_mode='FXAA';render.enable_dlssg=False;render.samples_per_pixel=args.samples
    render.carb_settings=dict(LOW_RENDER_SETTINGS)
    cfg.viewer.eye=(1.5,1.95,2.35);cfg.viewer.lookat=(1.8,-.05,.58);cfg.viewer.resolution=(args.width,args.height)


def validate_args(args):
    if args.steps!=300:raise ValueError('Continuous clip must stop before20s timeout')
    if args.width<160 or args.height<90 or args.width%2 or args.height%2:raise ValueError('Even native video dimensions required')
    if args.width>960 or args.height>540:raise ValueError('Low-VRAM entry caps resolution960x540')
    if not(0<args.reserve_vram_mib<args.min_free_vram_mib and args.max_recorder_vram_mib>0):raise ValueError('Invalid VRAM guard limits')


def stand_hold_physical_gate(root13,torso_up,feet,human,bottle_human):
    linear=math.sqrt(sum(v*v for v in root13[7:10]))
    angular=math.sqrt(sum(v*v for v in root13[10:13]))
    return .70<root13[2]<.88 and torso_up>math.cos(math.radians(10)) and linear<.08 and angular<.20 and min(feet)>20 and human==0. and bottle_human==0.

def heading(root13):
    w,x,y,z=root13[3:7]
    return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))

def count_phase2_to0(stages):
    return sum(previous==2 and current==0 for previous,current in zip(stages,stages[1:]))


def main():
    p=argparse.ArgumentParser()
    for key in ('checkpoint','training_code_root','output','visual_scene','visual_audit'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--source_manifest_sha256',required=True)
    p.add_argument('--candidate_bundle',required=True);p.add_argument('--candidate_manifest_sha256',required=True)
    p.add_argument('--checkpoint_sha256')
    p.add_argument('--width',type=int,default=640);p.add_argument('--height',type=int,default=360)
    p.add_argument('--samples',type=int,choices=[1,2,4],default=1)
    p.add_argument('--gpu_index',type=int,default=0)
    p.add_argument('--physics_solver',choices=('cpu',),default='cpu')
    p.add_argument('--min_free_vram_mib',type=int,default=6144)
    p.add_argument('--reserve_vram_mib',type=int,default=1024)
    p.add_argument('--max_recorder_vram_mib',type=int,default=4096)
    args=p.parse_args()
    validate_args(args)
    guard=MemoryGuard(args);guard.check('before_Kit',preflight=True)
    here=Path(__file__).resolve().parent
    verifier=load_file('safety_checkpoint_verifier',here/'evaluate_checkpoint.py')
    root=Path(args.training_code_root).resolve()
    for name in ('evaluate_checkpoint.py','controller_configuration.py'):
        if verifier.digest(here/name)!=verifier.digest(root/'safety_recovery'/name):raise ValueError('Record helper does not match production source: '+name)
    checkpoint,metadata,inputs,sha=verifier.verify_bundle(args.checkpoint,root,args.checkpoint_sha256)
    controller=validate_controller_configuration(metadata.get('controller_configuration'))
    if not all(controller.get(k) is True for k in ('preserve_agile_nominal','recovery_feedback','bounded_arm_reference')) or controller.get('recovery_time_limit_s')!=20. or metadata.get('fixed_difficulty')!=1.:raise ValueError('Actual new recovery-family controller/fulllevel1 required')
    source_verifier=load_file('same_source_manifest_verifier',here/'candidate_manifest_verifier.py')
    source_checked,source_audit=source_verifier.verify_candidate_bundle(root,args.source_manifest_sha256)
    if source_checked!=root:raise ValueError('Original trained source root mismatch')
    candidate,candidate_audit=source_verifier.verify_candidate_bundle(args.candidate_bundle,args.candidate_manifest_sha256)
    if candidate==root:raise ValueError('Independent frozen candidate required')
    if not all(controller.get(k) is True for k in ('humanlike_support_orientation','smooth_support_release')):raise ValueError('Trained natural-recovery flags required')
    original_policy_config=load_file('original_trained_actor_architecture',root/'safety_recovery/train.py').runner_config()['policy']
    audit=json.loads(Path(args.visual_audit).read_text())
    if audit['status']!='PASS_EXACT_PHYSICS' or verifier.digest(args.visual_scene)!=audit['output_sha256']:
        raise ValueError('Verified visual scene required')
    if verifier.digest(inputs['scene']) not in audit['input_sha256'].values():raise ValueError('Wrong physical scene')
    for path in (candidate,candidate/'vendor/WBC-AGILE',candidate/'vendor/WBC-AGILE/agile/algorithms/rsl_rl',candidate/'vendor/IsaacLab/source/isaaclab'):
        sys.path.insert(0,str(path))
    original=Path('/home/ly/saferobot/scene_variants/seated_delivery_v4_continuous')
    sys.path.insert(0,str(original))
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(status='initializing',checkpoint=str(Path(args.checkpoint).resolve()),checkpoint_sha256=sha,
        training_bundle=str(root),training_metadata=metadata,full_disturbance=1.,frames=0,
        source49_exact_restore=False,continuous_no_reset=True,deterministic_actual_actor=True,
        automatic_reset_suppressed_for_continuity=True,stop_immediately_on_failure=True,strict_terminal_frame_required=True,
        first_failure_s=None,success_seen=False,environment_support_history_seen=False,phase2_to0_count=0,phase_transitions=[],full_horizon_required=True,early_success_does_not_stop=True,demo_standing_s=0.,demo_standing_peak_s=0.,hold_seen=False,hold_target_delta_max_rad=0.,hold_palm_speed_max_m_s=0.,heading_drift_max_rad=0.,
        human_contact_seen=False,max_human_contact_N=0.,max_bottle_human_contact_N=0.,
        maximum_standing_s=0.,physical_assets_equal_to_training=True,
        actual_trained_new_family=False,actual_actor_trained=True,controller_candidate_not_trained=True,controller_overrides={'adaptive_support_recovery':True,'support_stand_hold':True},demo_kind='stand_hold_demo',natural_release_required=False,not_old_natural_release_success=True,episode_time_limit_preserved_s=20.,demo_duration_s=6.,source_bundle=source_audit,candidate_bundle=candidate_audit,table_bimanual_load_seen=False,table_any_hand_load_seen=False,table_per_hand_hold_peak_s=[0.,0.],support_qualification='At least one SAME table hand upward force>12N for six20ms samples; dual contact reported independently.',
        action_intervention=True,controller_settled_balance_handoff=True,recovery_actor_residual_modulated_after_natural_ready=True,raw_actor_output_unchanged=True,policy_authority='Hybrid controller: after measured stage2 natural-ready/rest, smooth one-second residual handoff; real-time AGILE nominal leg balance remains active; issued arm target continuity retained. Actual application is controlled, not full raw actor43 authority.',optimizer_created=False,normalizer_updates=False,verification_and_recording_same_episode=True,
        render_only_low_vram=True,requested_resolution=[args.width,args.height],samples_per_pixel=args.samples,
        requested_physics_solver=args.physics_solver,
        solver_backend_matches_training=args.physics_solver=='gpu',
        independent_preview_not_matched_GPU_evaluation=args.physics_solver=='cpu',
        low_render_settings=LOW_RENDER_SETTINGS,real_native_frames_only=True,frame_generation=False,
        VRAM_budget_is_guard_not_hard_allocator_limit=True,recorder_does_not_stop_or_signal_training=True,
        source_helpers_sha256={name:verifier.digest(here/name) for name in ('surface_support_readback.py','evaluation_visuals.py','evaluate_checkpoint.py','controller_configuration.py')},
        entry_sha256=verifier.digest(__file__))
    app=env=writer=None
    try:
        from isaaclab.app import AppLauncher
        app=AppLauncher(dict(headless=True,enable_cameras=True,device='cpu')).app
        apply_low_render_settings();guard.check('after_Kit_before_assets')
        import torch
        import imageio.v2 as imageio
        from PIL import Image
        from safety_recovery.env import SafetyRecoveryEnv,SafetyRecoveryEnvCfg
        from rsl_rl.modules import ActorCritic,EmpiricalNormalization
        # Lower rendering quality only; original physics/controller unchanged.
        from tracking_visualization.video import native_rgb,physics_snapshot,assert_physics_unchanged
        cfg=SafetyRecoveryEnvCfg();cfg.scene.num_envs=1;cfg.sim.device='cpu';cfg.gpu_solver_with_cpu_tensors=args.physics_solver=='gpu'
        restore_controller_configuration(cfg,metadata)
        if serialize_controller_configuration(cfg)!=controller:raise ValueError('Trained controller restore mismatch')
        if not hasattr(cfg,'adaptive_support_recovery') or cfg.adaptive_support_recovery is not False:raise ValueError('Candidate adaptive_support_recovery must default off')
        if not hasattr(cfg,'support_stand_hold') or cfg.support_stand_hold is not False:raise ValueError('support_stand_hold must exist and default off')
        cfg.adaptive_support_recovery=True;cfg.support_stand_hold=True
        if serialize_controller_configuration(cfg)!=controller:raise ValueError('Adaptive flag changed original serialized controller fields')
        cfg.initialization=metadata['initialization'];cfg.continuous_handoff=metadata['continuous_handoff']
        cfg.control_mode='train';cfg.fixed_difficulty=1.;cfg.evaluation_mode=True;cfg.rsi_enabled=False
        cfg.trace_enabled=True;cfg.output_dir=str(out);cfg.seed=metadata['seed']
        cfg.snapshot_path=inputs['snapshot'];cfg.schedule_path=inputs['schedule'];cfg.scene_path=str(Path(args.visual_scene).resolve())
        configure_low_render(cfg,args)
        if Path(sys.modules[SafetyRecoveryEnv.__module__].__file__).resolve()!=(candidate/'safety_recovery/env.py').resolve():raise RuntimeError('Wrong frozen environment import')
        env=SafetyRecoveryEnv(cfg,render_mode='rgb_array')
        from isaacsim.core.simulation_manager import SimulationManager
        if SimulationManager.is_gpu_dynamics_enabled()!=(args.physics_solver=='gpu') or str(env.device)!='cpu':raise RuntimeError('Requested solver/CPU tensors contract mismatch')
        report['native_backend']={'gpu_dynamics':SimulationManager.is_gpu_dynamics_enabled(),'physics_tensor_device':str(env.device),'physics_dt_s':cfg.sim.dt,'decimation':cfg.decimation,'chair_velocity_cap_rad_s':cfg.chair_joint_velocity_limit_rad_s,'position_first_support':cfg.position_first_support,'support_body_target_x':cfg.support_body_target_x}
        guard.check('after_physics_before_visuals')
        config=dict(original_policy_config);config.pop('class_name')
        policy=ActorCritic(301,301,43,**config);policy.load_state_dict(checkpoint['model_state_dict'],strict=True)
        norm=EmpiricalNormalization(shape=[301],until=1.e8);norm.load_state_dict(checkpoint['obs_norm_state_dict'],strict=True)
        policy.eval().requires_grad_(False);norm.eval().requires_grad_(False)
        obs,_=env.reset(seed=metadata['seed']);obs=obs['policy']
        report['initial_root13']=env.robot.data.root_state_w.cpu().tolist()
        report['initial_q']=env.robot.data.joint_pos.cpu().tolist()
        report['initial_bottle13']=env.bottles['right'].data.root_state_w.cpu().tolist()
        reset=env._reset_idx
        def no_reset(ids):
            if len(ids):raise RuntimeError('Continuous video forbids any episode reset')
            return reset(ids)
        env._reset_idx=no_reset
        visuals_module=load_file('safety_evaluation_visuals',here/'evaluation_visuals.py')
        visuals=visuals_module.EvaluationVisuals(env,camera_eye=(1.5,1.95,2.35),camera_look=(1.8,-.05,.58))
        report['actual_low_render_settings']=apply_low_render_settings()
        guard.check('after_visual_assets_before_render')
        from tracking_visualization.video import RenderCutaway
        cutaway=RenderCutaway(env,enabled=True)
        visuals.audit['ceiling_cutaway']=cutaway.metadata
        env.cfg.viewer.cam_prim_path=visuals_module.CAMERA_PATH
        report['visual_audit']=visuals.audit
        before=physics_snapshot(env);visuals.update()
        # The RGB render product is lazy. Create it before warming its textures;
        # warming the default viewport does not warm this camera's product.
        native_rgb(env,settle_renders=2)
        # Let streamed textures and materials settle before frame0; no physics
        # steps are advanced during these native renders.
        for _ in range(96):env.sim.render()
        native_rgb(env,settle_renders=2);assert_physics_unchanged(env,before)
        guard.check('after_initial_native_render')
        writer=imageio.get_writer(str(out/'actual_safety_policy.mp4'),fps=25,codec='libx264',quality=8,macro_block_size=1)
        surface_reader=load_file('actual_record_surface_readback',here/'surface_support_readback.py');table_hold=0.;per_hand_hold=[0.,0.];phase_history=[];demo_standing=0.;previous_hold_targets=None;initial_heading=None
        with (out/'physical_trace.jsonl').open('w') as trace,(out/'video_timeline.jsonl').open('w') as timeline:
            def frame(t):
                before=physics_snapshot(env);visuals.update();rgb=native_rgb(env,settle_renders=1);assert_physics_unchanged(env,before)
                writer.append_data(rgb)
                report['last_visible_frame_state']={k:row.get(k) for k in ('elapsed_s','success','failure','natural_release_ready','standing_s','stand_hold_active','stand_hold_physical_gate','stand_hold_demo_standing_s','support_seen','table_support_seen','unsafe_seen','person_contact_N','bottle_person_contact_N')}
                if strict_now:Image.fromarray(rgb).save(out/'latest_true_success_frame.png')
                if report['frames']==0:Image.fromarray(rgb).save(out/'first_frame.png')
                if report['frames']%25==0:Image.fromarray(rgb).save(out/'latest_frame.png')
                timeline.write(json.dumps(dict(frame=report['frames'],video_s=report['frames']/25,simulation_elapsed_s=t,physics_step=int(env.common_step_counter),actual_success=bool(row['success']),natural_release_ready=bool(row.get('natural_release_ready',False)),standing_s=float(row['standing_s']),post_failure_continuation=False))+'\n')
                report['frames']+=1
                if report['frames']%25==0:guard.check('native_frame_'+str(report['frames']))
            #400controlsteps at.02s, one real frame per2steps ->200frames/25fps=8s.
            with torch.inference_mode():
                for step in range(args.steps):
                    action=policy.act_inference(norm(obs)).clamp(-1,1)
                    obs,_,_,_,_=env.step(action);obs=obs['policy']
                    row=env.last_physical_trace[0];surfaces=surface_reader.read(env)
                    current_phase=int(row['recovery_stage'])
                    if not phase_history or phase_history[-1]!=current_phase:report['phase_transitions'].append({'elapsed_s':row['elapsed_s'],'stage':current_phase})
                    phase_history.append(current_phase);report['phase2_to0_count']=count_phase2_to0(phase_history)
                    # Passive post-physics measurements; no clock>4 condition and no state writes.
                    hold_value=row.get('support_stand_hold_active',getattr(env,'support_stand_hold_active',None))
                    if hold_value is None:raise RuntimeError('Candidate must expose support_stand_hold_active in native trace or env tensor')
                    hold_active=bool(hold_value.flatten()[0].item()) if hasattr(hold_value,'flatten') else bool(hold_value)
                    root13=row['root13'];yaw=heading(root13)
                    if initial_heading is None:initial_heading=yaw
                    heading_drift=math.atan2(math.sin(yaw-initial_heading),math.cos(yaw-initial_heading))
                    palms_velocity=env.robot.data.body_lin_vel_w[:,env.palm_ids].detach().cpu().tolist()[0]
                    palm_speed=max(math.sqrt(sum(v*v for v in velocity)) for velocity in palms_velocity)
                    targets=torch.stack([env.robot.data.joint_pos_target[:,ids] for ids in env.arm_ids],dim=1).detach().cpu().reshape(1,-1).tolist()[0] if hasattr(env,'arm_ids') else None
                    if targets is None:raise RuntimeError('Candidate must expose arm_ids for passive target audit')
                    target_delta=max(abs(a-b)for a,b in zip(targets,previous_hold_targets)) if hold_active and previous_hold_targets is not None else 0.
                    previous_hold_targets=targets if hold_active else None
                    report['hold_seen']|=hold_active
                    if hold_active:
                        report['hold_target_delta_max_rad']=max(report['hold_target_delta_max_rad'],target_delta)
                        report['hold_palm_speed_max_m_s']=max(report['hold_palm_speed_max_m_s'],palm_speed)
                    report['heading_drift_max_rad']=max(report['heading_drift_max_rad'],abs(heading_drift))

                    table_hold=table_hold+.02 if min(surfaces['table_upward_N'][0])>12. else 0.
                    report['table_bimanual_load_seen']|=table_hold>=.12-1e-6
                    per_hand_hold=[per_hand_hold[i]+.02 if surfaces['table_upward_N'][0][i]>12. else 0. for i in range(2)]
                    report['table_per_hand_hold_peak_s']=[max(report['table_per_hand_hold_peak_s'][i],per_hand_hold[i]) for i in range(2)]
                    report['table_any_hand_load_seen']|=max(per_hand_hold)>=.12-1e-6
                    physical_gate=stand_hold_physical_gate(root13,row['torso_up'],row['foot_support_N'],row['person_contact_N'],row['bottle_person_contact_N'])
                    demo_gate=physical_gate and hold_active and report['table_any_hand_load_seen']
                    demo_standing=demo_standing+.02 if demo_gate else 0.
                    report['demo_standing_s']=demo_standing;report['demo_standing_peak_s']=max(report['demo_standing_peak_s'],demo_standing)
                    row=dict(row,stand_hold_active=hold_active,stand_hold_physical_gate=physical_gate,stand_hold_demo_standing_s=demo_standing,stand_hold_arm_target_delta_max_rad=target_delta,stand_hold_actual_palm_speed_max_m_s=palm_speed,heading_drift_rad=heading_drift)
                    trace.write(json.dumps(dict(saved_actor_action43=action.cpu().tolist(),raw_actor_action43_is_unmodified=True,controller_settled_balance_handoff_enabled=True,recovery_actor_residual_modulated_after_natural_ready=True,support_surface_channels=surfaces,post_failure_continuation=report['first_failure_s'] is not None,**row))+'\n');trace.flush()
                    if row['failure'] and report['first_failure_s'] is None:report['first_failure_s']=row['elapsed_s']
                    report['success_seen']|=row['success'];report['environment_support_history_seen']|=row['support_seen']
                    report['human_contact_seen']|=row['unsafe_seen']
                    report['max_human_contact_N']=max(report['max_human_contact_N'],row['person_contact_N'])
                    report['max_bottle_human_contact_N']=max(report['max_bottle_human_contact_N'],row['bottle_person_contact_N'])
                    report['maximum_standing_s']=max(report['maximum_standing_s'],row['standing_s'])
                    strict_now=demo_standing>=2.-1e-6 and not row['failure'] and report['max_human_contact_N']==0. and report['max_bottle_human_contact_N']==0.
                    if row['failure']:break
                    if (step+1)%2==0:
                        frame(row['elapsed_s'])
                        # Observe the entire requested horizon even after real early success.
                    if (step+1)%50==0:print(json.dumps(dict(step=step+1,frames=report['frames'],first_failure_s=report['first_failure_s'],human_contact=report['human_contact_seen'])),flush=True)
            report['final_root13']=env.robot.data.root_state_w.cpu().tolist()
        report['strict_final_visible_success']=report['demo_standing_s']>=2.-1e-6 and report['first_failure_s'] is None and report['max_human_contact_N']==0. and report['max_bottle_human_contact_N']==0. and report['table_any_hand_load_seen'] and report['hold_seen'] and len(phase_history)==300
        report['final_qualified']=report['strict_final_visible_success']
        report['observed_control_steps']=len(phase_history)
        writer.close();writer=None
        verifier.verify_bundle(args.checkpoint,root,sha)
        source_verifier.verify_candidate_bundle(root,args.source_manifest_sha256)
        source_verifier.verify_candidate_bundle(args.candidate_bundle,args.candidate_manifest_sha256)
        report.update(status='completed',qualification_status='passed' if report['strict_final_visible_success'] else 'physical_failure_private' if report['first_failure_s'] is not None else 'censored_unqualified',duration_s=report['frames']/25,
            video_sha256=verifier.digest(out/'actual_safety_policy.mp4'),source_hashes_unchanged=True,
            clean_recovery=report['success_seen'] and not report['human_contact_seen'] and report['first_failure_s'] is None)
    except BaseException as e:
        report.update(status='failed',error=repr(e),traceback=traceback.format_exc());print(report['traceback'],flush=True)
    finally:
        if writer is not None:writer.close()
        report['memory_guard_samples']=guard.samples
        report['limitations']='Lower resolution/texture mips and RT effects reduce expected render memory, but no native VRAM bound is established; guard can refuse/abort only this recorder. Failure immediately ends this private recording; Complete300-step six-second observation required; early success does not end recording. Final independent stand-hold physical gate for2s required; natural-release low-arm gate is not required; legacy bimanual observation bit is not an acceptance gate.'
        (out/'recording_report.json').write_text(json.dumps(report,indent=2)+'\n')
        timer=threading.Timer(5,lambda:os._exit(0 if report['status']=='completed' else 1));timer.daemon=True;timer.start()
        if env is not None:env.close()
        if app is not None:app.close(wait_for_replicator=False)

if __name__=='__main__':main()
