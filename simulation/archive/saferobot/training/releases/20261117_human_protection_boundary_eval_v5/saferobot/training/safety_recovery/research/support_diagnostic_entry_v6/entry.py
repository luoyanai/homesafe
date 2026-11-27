#!/usr/bin/env python3
"""Independent CPU arm-residual diagnostic with verified record-v4 visual warmup.
No video/images are saved. Baseline first-step validation is REQUIRED before
interpreting any masked/candidate comparison. Action masking,
when explicitly selected, is NOT actual unmodified policy behavior.

No optimizer, action/state intervention, delayed failure, or old-bundle edits.
Both original checkpoint provenance and the entire candidate manifest are
verified BEFORE starting the single evaluation application.
"""
from __future__ import annotations
import argparse,hashlib,importlib.util,json,math,os,sys,threading,traceback
from pathlib import Path


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def verify_candidate_bundle(bundle,expected_manifest_sha256):
    bundle=Path(bundle).resolve()
    if not (bundle/'code_manifest.json').is_file() and (bundle.parents[1]/'code_manifest.json').is_file():bundle=bundle.parents[1]
    manifest_path=bundle/'code_manifest.json'
    if digest(manifest_path)!=expected_manifest_sha256:raise ValueError('Candidate manifest SHA mismatch')
    manifest=json.loads(manifest_path.read_text());files=manifest.get('files')
    if not isinstance(files,dict) or not files:raise ValueError('Complete candidate files manifest required')
    for relative,expected in files.items():
        name=Path(relative)
        if name.is_absolute() or '..' in name.parts:raise ValueError('Unsafe manifest path')
        if digest(bundle/name)!=expected:raise ValueError('Candidate bundle file mismatch: '+relative)
    root=(bundle/'saferobot/training').resolve()
    if not (root/'safety_recovery/env.py').is_file():raise ValueError('Candidate environment missing')
    # Do not allow an unlisted Python addition to enter candidate imports.
    for path in (root/'safety_recovery').rglob('*.py'):
        if str(path.relative_to(bundle)) not in files:raise ValueError('Unmanifested candidate Python source: '+str(path))
    return root,{'bundle':str(bundle),'manifest':str(manifest_path),'manifest_sha256':expected_manifest_sha256,
                 'verified_file_count':len(files),'env_sha256':digest(root/'safety_recovery/env.py')}


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--checkpoint_sha256')
    p.add_argument('--training_code_root',required=True)
    p.add_argument('--candidate_bundle',required=True);p.add_argument('--candidate_manifest_sha256',required=True)
    p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=600)
    p.add_argument('--stop_after_episodes',type=int,choices=[1],default=1)
    p.add_argument('--position_first_support',choices=['true','false'],default='true')
    p.add_argument('--support_body_target_x',type=float,default=1.58)
    p.add_argument('--physics_substeps',type=int,choices=[8],default=8)
    p.add_argument('--chair_max_joint_velocity',type=float,default=100.)
    p.add_argument('--physics_solver',choices=['cpu'],default='cpu')
    p.add_argument('--zero_left_arm_residual',action='store_true')
    p.add_argument('--zero_all_arm_residual',action='store_true')
    p.add_argument('--support_frame_alignment',choices=['true','false'],default='false')
    p.add_argument('--preserve_agile_nominal',choices=['true','false'],default='false')
    p.add_argument('--recovery_feedback',choices=['true','false'],default='false')
    p.add_argument('--bounded_arm_reference',choices=['true','false'],default='false')
    p.add_argument('--visual_scene',required=True);p.add_argument('--visual_audit',required=True)
    p.add_argument('--width',type=int,default=640);p.add_argument('--height',type=int,default=360)
    p.add_argument('--samples',type=int,choices=[1,2,4],default=1)
    return p


def overrides(args):
    if not 1<=args.steps<=1000 or not math.isfinite(args.support_body_target_x):raise ValueError('Require1..1000steps and finite body target')
    if args.chair_max_joint_velocity is not None and (not math.isfinite(args.chair_max_joint_velocity) or not 0<args.chair_max_joint_velocity<=1000):raise ValueError('Chair cap must be finite in(0,1000]rad/s or omitted')
    return {'chair_max_joint_velocity_rad_s':args.chair_max_joint_velocity,'position_first_support':args.position_first_support=='true',
            'support_body_target_x':args.support_body_target_x,
            'physics_substeps':args.physics_substeps,'control_dt_s':.02,'physics_dt_s':.02/args.physics_substeps}


def configure(cfg,args,metadata,inputs):
    requested=overrides(args)
    for name in ('position_first_support','support_body_target_x'):
        if not hasattr(cfg,name):raise ValueError('Candidate cfg field missing: '+name)
        setattr(cfg,name,requested[name])
    if args.chair_max_joint_velocity is not None:
        if not hasattr(cfg,'chair_joint_velocity_limit_rad_s'):raise ValueError('Candidate cfg field missing: chair_joint_velocity_limit_rad_s')
        cfg.chair_joint_velocity_limit_rad_s=args.chair_max_joint_velocity
    if not hasattr(cfg,'support_frame_alignment'):
        if args.support_frame_alignment=='true' or not getattr(args,'_allow_original_source_without_alignment',False):raise ValueError('Candidate cfg missing support_frame_alignment')
    else:cfg.support_frame_alignment=args.support_frame_alignment=='true'
    if not hasattr(cfg,'preserve_agile_nominal') and args.preserve_agile_nominal=='true':raise ValueError('Missing preserve_agile_nominal cfg')
    if hasattr(cfg,'preserve_agile_nominal'):cfg.preserve_agile_nominal=args.preserve_agile_nominal=='true'
    for flag in ('recovery_feedback','bounded_arm_reference'):
        if not hasattr(cfg,flag) and getattr(args,flag)=='true':raise ValueError('Missing candidate cfg '+flag)
        if hasattr(cfg,flag):setattr(cfg,flag,getattr(args,flag)=='true')
    cfg.decimation=args.physics_substeps;cfg.sim.dt=requested['physics_dt_s'];cfg.sim.render_interval=args.physics_substeps
    cfg.scene.num_envs=1;cfg.sim.device='cpu';cfg.gpu_solver_with_cpu_tensors=False
    cfg.seed=metadata['seed'];cfg.initialization='observable49'
    cfg.continuous_handoff=metadata['continuous_handoff'];cfg.control_mode=metadata.get('control_mode','train')
    if cfg.control_mode!='train':raise ValueError('Actual saved actor must own safety actions')
    cfg.fixed_difficulty=1.;cfg.evaluation_mode=False;cfg.rsi_enabled=False;cfg.trace_enabled=True;cfg.output_dir=str(Path(args.output).resolve())
    cfg.snapshot_path=inputs['snapshot'];cfg.scene_path=inputs['scene'];cfg.schedule_path=inputs['schedule']
    return requested


def jsonable(value):
    if hasattr(value,'detach'):return value.detach().cpu().tolist()
    if hasattr(value,'tolist'):return value.tolist()
    if isinstance(value,dict):return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [jsonable(v) for v in value]
    return value


def tensor_state_hash(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):
        h.update(name.encode());value=value.detach().cpu().contiguous();h.update(str(value.dtype).encode());h.update(str(tuple(value.shape)).encode());h.update(value.numpy().tobytes())
    return h.hexdigest()


def native_properties(env):
    result={}
    for label,asset in (('robot',env.robot),('chair',getattr(env,'chair',None))):
        if asset is None:
            result[label]={'available':False};continue
        view=asset.root_physx_view;values={'available':True,'joint_names':list(asset.joint_names),'body_names':list(asset.body_names)}
        for name in ('get_masses','get_inertias','get_coms','get_contact_offsets','get_rest_offsets','get_material_properties','get_dof_stiffnesses','get_dof_dampings','get_dof_max_forces','get_dof_armatures','get_dof_max_velocities'):
            method=getattr(view,name,None)
            if not callable(method):values[name]={'available':False};continue
            try:values[name]={'available':True,'value':jsonable(method())}
            except Exception as exc:values[name]={'available':True,'error':str(exc)}
        result[label]=values
    return result


def arm_mask_indices(names,zero_left=False,zero_all=False):
    parts=('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')
    arms=[name for name in names if any(name==side+'_'+part+'_joint' for side in ('left','right') for part in parts)]
    if len(arms)!=14:raise ValueError('Exact actual43joint arm mapping failed')
    chosen=arms if zero_all else [name for name in arms if name.startswith('left_')] if zero_left else []
    return chosen,[names.index(name) for name in chosen]


def main():
    args=parser().parse_args();requested=overrides(args)
    evaluator=load_module('_verified_original_evaluator',Path(__file__).with_name('evaluate_checkpoint.py'))
    original=Path(args.training_code_root).resolve()
    checkpoint,metadata,inputs,modelhash=evaluator.verify_bundle(args.checkpoint,original,args.checkpoint_sha256)
    candidate,candidate_audit=verify_candidate_bundle(args.candidate_bundle,args.candidate_manifest_sha256)
    args._allow_original_source_without_alignment=candidate==original
    visual_audit=json.loads(Path(args.visual_audit).read_text())
    if visual_audit['status']!='PASS_EXACT_PHYSICS' or digest(args.visual_scene)!=visual_audit['output_sha256']:raise ValueError('Exact-physics audited visual scene required')
    if digest(inputs['scene']) not in visual_audit['input_sha256'].values():raise ValueError('Visual scene does not match actual training input')
    record_folder=Path('/home/ly/saferobot/training/releases/20261116_safety_low_vram_record_entry_v4')
    record_manifest=json.loads((record_folder/'entry_manifest.json').read_text())
    for name,sha in record_manifest.items():
        if digest(record_folder/name)!=sha:raise ValueError('Proved record-v4 source changed: '+name)
    low=load_module('_proved_record_v4_low_render',record_folder/'record_checkpoint_low_vram.py')
    if args.width%2 or args.height%2 or not 160<=args.width<=960 or not 90<=args.height<=540:raise ValueError('Low VRAM even resolution bounds violated')
    # Actor architecture comes from its verified ORIGINAL code, not candidate.
    original_train=load_module('_original_actor_architecture',original/'safety_recovery/train.py')
    policy_cfg=original_train.runner_config()['policy'];policy_cfg.pop('class_name')
    for path in (candidate,candidate/'vendor/WBC-AGILE',candidate/'vendor/WBC-AGILE/agile/algorithms/rsl_rl',candidate/'vendor/IsaacLab/source/isaaclab'):sys.path.insert(0,str(path))
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    report={'status':'initializing','probe_kind':'CPU_verified_record_v4_render_warm_arm_conflict_diagnostic',
        'candidate_control_was_trained':False,'frame_alignment_candidate':{'enabled':args.support_frame_alignment=='true','scope':'See pinned candidate source: real motor/teacher commands only, no root state intervention.'},'preserve_agile_nominal_candidate':args.preserve_agile_nominal=='true','recovery_feedback_candidate':args.recovery_feedback=='true','bounded_arm_reference_candidate':args.bounded_arm_reference=='true','not_a_candidate_training_success_claim':True,
        'checkpoint':str(Path(args.checkpoint).resolve()),'checkpoint_sha256':modelhash,
        'original_training_code_root':str(original),'original_training_metadata':metadata,
        'candidate_bundle':candidate_audit,'entry_sha256':digest(__file__),
        'requested_candidate_overrides':requested,'only_allowed_candidate_control_overrides':['position_first_support','support_body_target_x','physics_substeps (dt=.02/substeps; control dt fixed.02)','chair_max_joint_velocity -> cfg.chair_joint_velocity_limit_rad_s (optional explicit quality fix, same for matched control comparisons)','support_frame_alignment -> candidate real waist joint target alignment'],
        'post_disturbance_recovery_budget_s':20.,'fixed_evaluation_protocol':{'num_envs':1,'tensor_device':'cpu','GPU_solver':False,'enable_cameras':True,'initialization':'observable49','full_difficulty':1.,'RSI':False,'immediate_original_termination':True,'max_completed_episodes':1},
        'original_inputs':{k:{'path':v,'sha256':digest(v)} for k,v in inputs.items()},
        'saved_video_or_images':False,'production_record_v4_reused':{'path':str(record_folder),'files_sha256':record_manifest},'exact_physics_visual_scene':{'path':str(Path(args.visual_scene).resolve()),'sha256':digest(args.visual_scene)},'baseline_first_step_must_be_valid_before_causal_interpretation':True,
        'optimizer_created':False,'normalizer_updates':False,'state_intervention':False,'action_intervention':args.zero_left_arm_residual or args.zero_all_arm_residual,
        'success':0,'failure':0,'timeout':0,'censored':0}
    app=env=None
    try:
        from isaaclab.app import AppLauncher
        app=AppLauncher(dict(headless=True,enable_cameras=True,device='cpu')).app
        low.apply_low_render_settings()
        import torch
        from safety_recovery.env import SafetyRecoveryEnv,SafetyRecoveryEnvCfg
        from rsl_rl.modules import ActorCritic,EmpiricalNormalization
        if Path(sys.modules[SafetyRecoveryEnv.__module__].__file__).resolve()!=(candidate/'safety_recovery/env.py').resolve():raise RuntimeError('Wrong candidate environment imported')
        cfg=SafetyRecoveryEnvCfg();configure(cfg,args,metadata,inputs)
        cfg.scene_path=str(Path(args.visual_scene).resolve());low.configure_low_render(cfg,args)
        report['candidate_cfg_initialization_original_training_value']=metadata.get('initialization')
        env=SafetyRecoveryEnv(cfg,render_mode='rgb_array')
        from isaacsim.core.simulation_manager import SimulationManager
        if SimulationManager.is_gpu_dynamics_enabled() or str(env.device)!='cpu':raise RuntimeError('CPU physics/tensor contract failed')
        if env.num_envs!=1 or cfg.action_space!=43 or cfg.observation_space!=301:raise RuntimeError('CPU1/301/43 contract failed')
        policy=ActorCritic(301,301,43,**policy_cfg);policy.load_state_dict(checkpoint['model_state_dict'],strict=True)
        norm=EmpiricalNormalization(shape=[301],until=1.e8);norm.load_state_dict(checkpoint['obs_norm_state_dict'],strict=True)
        policy.eval().requires_grad_(False);norm.eval().requires_grad_(False)
        actor_before=tensor_state_hash(policy.state_dict());norm_before=tensor_state_hash(norm.state_dict())
        selected,mask_ids=arm_mask_indices(env.robot.joint_names,args.zero_left_arm_residual,args.zero_all_arm_residual)
        report['action_diagnostic_override']={'zero_left_arm_residual':args.zero_left_arm_residual,'zero_all_arm_residual':args.zero_all_arm_residual,'zeroed_joint_names':selected,'zeroed_action_indices':mask_ids,'unmodified_policy_actions':not selected,'scope':'Only selected seven-joint arm residual action coordinates zeroed; fingers/legs/waist untouched. No state setters.'}
        completed=0;initial_reset_done=False;actual_steps=0
        with (out/'physical_trace.jsonl').open('w') as stream:
            original_reset=env._reset_idx
            def reset(ids):
                nonlocal completed
                chosen=env.robot._ALL_INDICES if ids is None else ids
                for index in chosen.cpu().tolist():
                    if initial_reset_done and int(env.episode_length_buf[index])>0:
                        failed=bool(env.failure[index]);success=bool(env.success[index]) and not failed;timeout=not failed and not success
                        report['failure' if failed else 'success' if success else 'timeout']+=1;completed+=1
                        stream.write(json.dumps(jsonable({'event':'before_reset','env':index,'episode':completed-1,'success':success,'failure':failed,'timeout':timeout,'full_physical_trace':env.last_physical_trace,'elapsed_s':float(env.clock[index]),'supports_N':env.support_force[index],'person_force_N':env.human_force[index],'bottle_person_force_N':env.bottle_human_force[index]}))+'\n');stream.flush()
                return original_reset(ids)
            env._reset_idx=reset
            obs,_=env.reset(seed=metadata['seed']);initial_reset_done=True;obs=obs['policy']
            # Exact proved record-v4 initialization sequence, except no writer.
            original_scene=Path('/home/ly/saferobot/scene_variants/seated_delivery_v4_continuous')
            if str(original_scene) not in sys.path:sys.path.insert(0,str(original_scene))
            visuals_module=load_module('_proved_record_v4_visuals',record_folder/'evaluation_visuals.py')
            visuals=visuals_module.EvaluationVisuals(env,camera_eye=(1.5,1.95,2.35),camera_look=(1.8,-.05,.58))
            report['actual_low_render_settings']=low.apply_low_render_settings()
            from tracking_visualization.video import RenderCutaway,physics_snapshot,assert_physics_unchanged,native_rgb
            cutaway=RenderCutaway(env,enabled=True);env.cfg.viewer.cam_prim_path=visuals_module.CAMERA_PATH
            before=physics_snapshot(env);before_full=visuals.physical_snapshot();visuals.update()
            native_rgb(env,settle_renders=2)
            for _ in range(96):env.sim.render()
            native_rgb(env,settle_renders=2)
            assert_physics_unchanged(env,before);visuals.assert_physical_unchanged(before_full)
            after=physics_snapshot(env)
            report['render_only_warmup']={'native_camera_enabled':True,'warm_render_calls':96,'rgb_readback_used_only_to_attach_and_warm_product':True,'saved_frames':0,'extra_physics_step_or_reset':False,'native_snapshot_equal':True,'all_robot_human_chair_bottle_buffers_equal':True,'before':jsonable(before),'after':jsonable(after),'cutaway':cutaway.metadata,'visual_audit':visuals.audit}
            if tuple(obs.shape)!=(1,301):raise RuntimeError('Actual301 observation shape mismatch')
            report['initial_physical_state']={'robot_root13':jsonable(env.robot.data.root_state_w),'robot_q':jsonable(env.robot.data.joint_pos),'robot_qd':jsonable(env.robot.data.joint_vel),'bottles':{name:jsonable(body.data.root_state_w) for name,body in env.bottles.items()},'env_origins':jsonable(env.scene.env_origins),'initial_restore_audit':env.initial_restore_audit}
            report['initial_native_physical_properties']=native_properties(env)
            report['chair_velocity_limit_authoring_audit']=getattr(env,'chair_velocity_limit_audit',None)
            report['actual_cfg_chair_joint_velocity_limit_rad_s']=getattr(cfg,'chair_joint_velocity_limit_rad_s',None)
            with torch.inference_mode():
                for step in range(args.steps):
                    agent_raw=policy.act_inference(norm(obs)).clamp(-1,1)
                    action=agent_raw.clone()
                    if mask_ids:action[:,mask_ids]=0.
                    precontrol={'root13':env.robot.data.root_state_w,'joint_q':env.robot.data.joint_pos,'joint_qd':env.robot.data.joint_vel,'palm_positions_w':env.robot.data.body_pos_w[:,env.palm_ids],'palm_quaternions_wxyz':env.robot.data.body_quat_w[:,env.palm_ids],'target_palm_local':getattr(env,'target_palm',None),'target_palm_quat_wxyz':getattr(env,'target_quat',None),'last_issued_targets':getattr(env,'targets',None),'previous_IK_trace':getattr(env,'support_prior_control_trace',None)}
                    waist_ids=[env.robot.joint_names.index(name) for name in ('waist_yaw_joint','waist_roll_joint','waist_pitch_joint')]
                    precontrol['waist_readonly']={'joint_names':[env.robot.joint_names[i] for i in waist_ids],'actual_q':env.robot.data.joint_pos[:,waist_ids],'actual_qd':env.robot.data.joint_vel[:,waist_ids],'issued_target':env.robot.data.joint_pos_target[:,waist_ids],'pending_controller_target':env.targets[:,waist_ids],'root_quaternion_wxyz':env.robot.data.root_quat_w,'torso_quaternion_wxyz':env.robot.data.body_quat_w[:,env.torso_id]}
                    precontrol['controller_state']={name:getattr(env,name,None) for name in ('arm_nominal_reference','recovery_stage','recovery_stable_s','recovery_clear_s')}
                    precontrol['applied_joint_effort']=env.robot.data.applied_torque
                    precontrol['teacher_raw12_previous']=env.teacher_raw
                    precontrol['leg_residual_command_previous']=getattr(env,'leg_residual_command',None)
                    precontrol=jsonable(precontrol)
                    if tuple(action.shape)!=(1,43) or not torch.isfinite(action).all():raise RuntimeError('Actual saved actor43 action contract failed')
                    obs,_,terminated,truncated,_=env.step(action.to(env.device));obs=obs['policy'];actual_steps=step+1
                    for row in env.last_physical_trace:stream.write(json.dumps(jsonable({'probe_step':step+1,'episode':max(0,completed-1) if completed else 0,'agent_raw_action43':agent_raw,'issued_diagnostic_action43':action,'precontrol_readonly':precontrol,**row}))+'\n')
                    stream.flush()
                    if completed>=args.stop_after_episodes:break
            report.update(actual_steps=actual_steps,completed_episodes=completed,censored=int(completed==0),stop_reason='first_original_episode_termination' if completed else 'requested_step_cap')
        if tensor_state_hash(policy.state_dict())!=actor_before or tensor_state_hash(norm.state_dict())!=norm_before:raise RuntimeError('Saved actor/normalizer mutated')
        evaluator.verify_bundle(args.checkpoint,original,modelhash);verify_candidate_bundle(args.candidate_bundle,args.candidate_manifest_sha256)
        report.update(status='completed',actor_and_normalizer_unchanged=True,actor_state_sha256=actor_before,normalizer_state_sha256=norm_before,original_and_candidate_sources_reverified=True)
    except BaseException as exc:
        report.update(status='failed',error=repr(exc),traceback=traceback.format_exc());raise
    finally:
        (out/'support_arm_diagnostic_report.json').write_text(json.dumps(jsonable(report),indent=2)+'\n')
        timer=threading.Timer(5,lambda:os._exit(1 if report['status']=='failed' else 0));timer.daemon=True;timer.start()
        try:
            if env is not None:env.close()
        finally:
            if app is not None:app.close(wait_for_replicator=False)

if __name__=='__main__':main()
