#!/usr/bin/env python3
"""Untrained orientation plus smooth support-release controller candidate with the unchanged trained actor.
Original and candidate bundles independently pinned; CPU1 passive contact audit.
No optimizer, action mask, physics override, video or image output.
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
    p=argparse.ArgumentParser(description='Original trained actor with one untrained orientation-controller override')
    for name in ('checkpoint','training_code_root','candidate_bundle','candidate_manifest_sha256','output','visual_scene','visual_audit'):p.add_argument('--'+name,required=True)
    p.add_argument('--original_manifest_sha256',required=True);p.add_argument('--checkpoint_sha256');p.add_argument('--steps',type=int,default=999)
    p.add_argument('--width',type=int,default=640);p.add_argument('--height',type=int,default=360);p.add_argument('--samples',type=int,default=1,choices=[1,2,4])
    return p


def configure(cfg,args,metadata,inputs):
    helper=load_module('_actual_controller_contract',Path(args.training_code_root).resolve()/'safety_recovery/controller_configuration.py')
    if not helper.restore_controller_configuration(cfg,metadata):raise ValueError('Trained controller configuration required')
    if helper.serialize_controller_configuration(cfg)!=metadata['controller_configuration']:raise ValueError('Controller config not exact roundtrip')
    if not hasattr(cfg,'humanlike_support_orientation'):raise ValueError('Candidate missing default-off humanlike_support_orientation')
    if cfg.humanlike_support_orientation is not False:raise ValueError('Candidate orientation must default off')
    if not hasattr(cfg,'smooth_support_release') or cfg.smooth_support_release is not False:raise ValueError('Candidate smooth_support_release must exist and default off')
    cfg.humanlike_support_orientation=True
    cfg.smooth_support_release=True
    if helper.serialize_controller_configuration(cfg)!=metadata['controller_configuration']:raise ValueError('Orientation override changed legacy controller fields')
    if not 1<=args.steps<1000 or args.steps*.02>=20.:raise ValueError('Evaluation must end before20seconds')
    cfg.scene.num_envs=1;cfg.sim.device='cpu';cfg.gpu_solver_with_cpu_tensors=False;cfg.seed=metadata['seed']
    cfg.initialization=metadata['initialization'];cfg.continuous_handoff=metadata['continuous_handoff'];cfg.control_mode=metadata.get('control_mode','train')
    if cfg.control_mode!='train' or metadata['fixed_difficulty']!=1.:raise ValueError('Actual trained actor/fullfloor1 required')
    cfg.fixed_difficulty=1.;cfg.evaluation_mode=False;cfg.rsi_enabled=False;cfg.trace_enabled=True;cfg.output_dir=str(Path(args.output).resolve())
    cfg.snapshot_path=inputs['snapshot'];cfg.scene_path=inputs['scene'];cfg.schedule_path=inputs['schedule']
    return dict(metadata['controller_configuration'])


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
    args=parser().parse_args();requested=None
    original=Path(args.training_code_root).resolve()
    verified_original,original_audit=verify_candidate_bundle(original,args.original_manifest_sha256)
    if verified_original!=original:raise ValueError('Original training root mismatch')
    evaluator=load_module('_verified_original_evaluator',original/'safety_recovery/evaluate_checkpoint.py')
    for name in ('evaluate_checkpoint.py','controller_configuration.py'):
        if digest(Path(__file__).with_name(name))!=digest(original/'safety_recovery'/name):raise ValueError('Entry helper does not match production source: '+name)
    checkpoint,metadata,inputs,modelhash=evaluator.verify_bundle(args.checkpoint,original,args.checkpoint_sha256)
    candidate,candidate_audit=verify_candidate_bundle(args.candidate_bundle,args.candidate_manifest_sha256)
    if candidate==original:raise ValueError('A separately frozen candidate bundle is required')
    requested=metadata['controller_configuration']
    args.zero_left_arm_residual=False;args.zero_all_arm_residual=False
    args.support_frame_alignment='true' if requested.get('support_frame_alignment',False) else 'false'
    args.preserve_agile_nominal='true' if requested.get('preserve_agile_nominal',False) else 'false'
    args.recovery_feedback='true' if requested.get('recovery_feedback',False) else 'false'
    args.bounded_arm_reference='true' if requested.get('bounded_arm_reference',False) else 'false'
    args.stop_after_episodes=1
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
    report={'status':'initializing','probe_kind':'trained_model100_untrained_smooth_support_release_candidate_CPU',
        'candidate_control_was_trained':False,'only_candidate_override':{'humanlike_support_orientation':True,'smooth_support_release':True},'candidate_flags_separate_from_legacy_schema':True,'original_bundle':original_audit,'actual_trained_checkpoint':True,'frame_alignment_candidate':{'enabled':args.support_frame_alignment=='true','scope':'Trained legacy controller restored exactly; only humanlike_support_orientation=True and smooth_support_release=True added.'},'preserve_agile_nominal_candidate':args.preserve_agile_nominal=='true','recovery_feedback_candidate':args.recovery_feedback=='true','bounded_arm_reference_candidate':args.bounded_arm_reference=='true','not_a_candidate_training_success_claim':True,
        'checkpoint':str(Path(args.checkpoint).resolve()),'checkpoint_sha256':modelhash,
        'original_training_code_root':str(original),'original_training_metadata':metadata,
        'candidate_bundle':candidate_audit,'entry_sha256':digest(__file__),
        'restored_trained_controller_configuration':requested,'diagnostic_legacy_field_labels_not_applied':['position_first_support','support_body_target_x','physics_substeps (dt=.02/substeps; control dt fixed.02)','chair_max_joint_velocity -> cfg.chair_joint_velocity_limit_rad_s (optional explicit quality fix, same for matched control comparisons)','support_frame_alignment -> candidate real waist joint target alignment'],
        'post_disturbance_recovery_budget_s':20.,'fixed_evaluation_protocol':{'num_envs':1,'tensor_device':'cpu','GPU_solver':False,'enable_cameras':True,'initialization':'observable49','full_difficulty':1.,'RSI':False,'immediate_original_termination':True,'max_completed_episodes':1},
        'original_inputs':{k:{'path':v,'sha256':digest(v)} for k,v in inputs.items()},
        'saved_video_or_images':False,'production_record_v4_reused':{'path':str(record_folder),'files_sha256':record_manifest},'exact_physics_visual_scene':{'path':str(Path(args.visual_scene).resolve()),'sha256':digest(args.visual_scene)},'baseline_first_step_must_be_valid_before_causal_interpretation':True,
        'optimizer_created':False,'normalizer_updates':False,'state_intervention':False,'action_intervention':False,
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
        surface_reader=load_module('_actual_surface_readback',Path(__file__).with_name('surface_support_readback.py'))
        completed=0;initial_reset_done=False;actual_steps=0;terminal_surface=None;table_hold=0.;table_seen=False;max_human=0.;max_bottle_human=0.
        with (out/'physical_trace.jsonl').open('w') as stream:
            original_reset=env._reset_idx
            def reset(ids):
                nonlocal completed,terminal_surface
                chosen=env.robot._ALL_INDICES if ids is None else ids
                for index in chosen.cpu().tolist():
                    if initial_reset_done and int(env.episode_length_buf[index])>0:
                        failed=bool(env.failure[index]);success=bool(env.success[index]) and not failed;timeout=not failed and not success
                        report['failure' if failed else 'success' if success else 'timeout']+=1;completed+=1;terminal_surface=surface_reader.read(env)
                        stream.write(json.dumps(jsonable({'event':'before_reset','env':index,'episode':completed-1,'success':success,'failure':failed,'timeout':timeout,'full_physical_trace':env.last_physical_trace,'support_surface_channels':terminal_surface,'elapsed_s':float(env.clock[index]),'supports_N':env.support_force[index],'person_force_N':env.human_force[index],'bottle_person_force_N':env.bottle_human_force[index]}))+'\n');stream.flush()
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
                    precontrol['controller_state']={name:getattr(env,name,None) for name in ('arm_nominal_reference','recovery_stage','recovery_stable_s','recovery_clear_s','recovery_bimanual_s','recovery_angular_unstable_s','recovery_natural_release_ready','recovery_natural_arm_ready','recovery_standing_ready')}
                    precontrol['candidate_release_readonly']={'enabled':bool(env.cfg.smooth_support_release),'humanlike_support_orientation':bool(env.cfg.humanlike_support_orientation),'support_prior_control_trace':getattr(env,'support_prior_control_trace',None),'natural_release_trace':getattr(env,'natural_release_trace',None),'recovery_feedback_trace':getattr(env,'recovery_feedback_trace',None)}
                    precontrol['applied_joint_effort']=env.robot.data.applied_torque
                    precontrol['teacher_raw12_previous']=env.teacher_raw
                    precontrol['leg_residual_command_previous']=getattr(env,'leg_residual_command',None)
                    precontrol=jsonable(precontrol)
                    if tuple(action.shape)!=(1,43) or not torch.isfinite(action).all():raise RuntimeError('Actual saved actor43 action contract failed')
                    terminal_surface=None
                    obs,_,terminated,truncated,_=env.step(action.to(env.device));obs=obs['policy'];actual_steps=step+1
                    surfaces=terminal_surface or surface_reader.read(env)
                    table_hold=table_hold+.02 if min(surfaces['table_upward_N'][0])>12. else 0.
                    table_seen=table_seen or table_hold>=.12
                    for row in env.last_physical_trace:
                        max_human=max(max_human,row['person_contact_N']);max_bottle_human=max(max_bottle_human,row['bottle_person_contact_N'])
                    for row in env.last_physical_trace:stream.write(json.dumps(jsonable({'probe_step':step+1,'episode':max(0,completed-1) if completed else 0,'agent_raw_action43':agent_raw,'issued_diagnostic_action43':action,'precontrol_readonly':precontrol,'support_surface_channels':surfaces,**row}))+'\n')
                    stream.flush()
                    if completed>=args.stop_after_episodes:break
            report.update(table_bimanual_load_seen=table_seen,max_human_contact_N=max_human,max_bottle_human_contact_N=max_bottle_human,actual_evaluation_pass=report['success']>0 and report['failure']==0 and max_human<=.1 and max_bottle_human<=.1 and table_seen,actual_steps=actual_steps,completed_episodes=completed,censored=int(completed==0),stop_reason='first_original_episode_termination' if completed else 'requested_step_cap')
        if tensor_state_hash(policy.state_dict())!=actor_before or tensor_state_hash(norm.state_dict())!=norm_before:raise RuntimeError('Saved actor/normalizer mutated')
        evaluator.verify_bundle(args.checkpoint,original,modelhash);verify_candidate_bundle(original,args.original_manifest_sha256);verify_candidate_bundle(args.candidate_bundle,args.candidate_manifest_sha256)
        report.update(status='completed',actor_and_normalizer_unchanged=True,actor_state_sha256=actor_before,normalizer_state_sha256=norm_before,original_and_candidate_sources_reverified=True)
    except BaseException as exc:
        report.update(status='failed',error=repr(exc),traceback=traceback.format_exc());raise
    finally:
        (out/'smooth_support_release_candidate_report.json').write_text(json.dumps(jsonable(report),indent=2)+'\n')
        timer=threading.Timer(5,lambda:os._exit(1 if report['status']=='failed' else 0));timer.daemon=True;timer.start()
        try:
            if env is not None:env.close()
        finally:
            if app is not None:app.close(wait_for_replicator=False)

if __name__=='__main__':main()
