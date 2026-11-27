#!/usr/bin/env python3
"""One native cold49 trial. Imports Kit only inside main, after verification.

No optimizer, training or RSI sampling. zero_reflex is the same configured
controller with zero actor residual, NOT the original nominal walking policy.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import os
import threading
import time
from datetime import datetime, timezone
import traceback

HD_HERE = Path(__file__).resolve().parent
HERE = Path('/home/ly/saferobot/training/releases/20261117_human_protection_boundary_eval_v5/saferobot/training/safety_recovery/experiments/paired_protection_v1')
PACKAGE = Path('/home/ly/saferobot/training/releases/20261117_human_protection_boundary_eval_v5/saferobot/training/safety_recovery')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def capture_initial(env):
    """Read actual complete observable native state before first control step."""
    def values(value):
        return value.detach().cpu().tolist()
    return dict(
        schema='actual_native_observable49_readback.v1',
        root13=values(env.robot.data.root_state_w),
        joint_q=values(env.robot.data.joint_pos), joint_qd=values(env.robot.data.joint_vel),
        targets=values(env.targets), start_target=values(env.start_target),
        teacher_raw=values(env.teacher_raw), actions=values(env.actions),
        previous_actions=values(env.previous_actions),
        bottles={side: values(obj.data.root_state_w) for side, obj in env.bottles.items()},
        dynamics_root13=values(env.dynamics.data.object_state_w),
        dynamic_names=env.dynamic_names,
        chair_root13=values(env.chair.data.root_state_w),
        chair_joint_q=values(env.chair.data.joint_pos), chair_joint_qd=values(env.chair.data.joint_vel),
        floor_velocity_attribute_m_s=[list(attr.Get()) for attr in env.surface_attrs],
        clock=values(env.clock), safety_active=values(env.safety_active),
        joint_names=list(env.robot.joint_names),
        observable_only=True, native_solver_contact_warmstart_restored=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--checkpoint_sha256', required=True)
    p.add_argument('--training_code_root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--case', required=True)
    p.add_argument('--label', required=True)
    p.add_argument('--cases', default=str(HERE / 'cases.json'))
    p.add_argument('--mode', choices=('actor', 'zero_reflex', 'balance_only'), default='actor')
    p.add_argument('--physics_solver', choices=('cpu', 'gpu'), default='gpu')
    p.add_argument('--video', action='store_true')
    p.add_argument('--visual_scene')
    p.add_argument('--visual_audit')
    args = p.parse_args()
    cases = json.loads(Path(args.cases).read_text())
    matches = [case for case in cases['test_cases'] if case['id'] == args.case]
    if len(matches) != 1:
        p.error('case must match exactly one configured test case')
    case = matches[0]
    duration = cases['duration_s']
    if not 0 < duration < 12 or not math.isfinite(case['fixed_difficulty']) or not 0 < case['fixed_difficulty'] <= 1.5:
        p.error('duration must be below12s; fixed difficulty must be positive and at most1.5')
    # A training-strength control point is intentionally retained beside unseen
    # amplitudes. Report its provenance; never relabel it as held-out evidence.
    actual_training_strengths = cases.get('actual_training_strengths') or []
    training_condition = case['fixed_difficulty'] in actual_training_strengths
    root = Path(args.training_code_root).resolve()
    expected_root=Path('/home/ly/saferobot/training/releases/20261117_human_protection_rsi_pilot_v2/saferobot/training')
    if root!=expected_root or args.physics_solver!='cpu' or not args.video or duration!=8.:
        p.error('HD demo requires exact v2 training root, CPU physics, video and 8-second cases')
    import subprocess
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    if free<14000:raise RuntimeError('HD native recording requires an empty GPU slot with at least14000MiB free')
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    if any(line.strip() and int(line.strip())!=os.getpid() for line in processes.splitlines()):
        raise RuntimeError('HD recording requires the exclusive GPU compute slot')
    # Use entry-side helper whose SHA is checked against checkpoint metadata.
    sys.path.insert(0, str(PACKAGE))
    verifier = load('paired_checkpoint_verifier', PACKAGE / 'evaluate_checkpoint.py')
    checkpoint, metadata, inputs, model_sha = verifier.verify_bundle(args.checkpoint, root, args.checkpoint_sha256)
    for path in (root, root / 'vendor/WBC-AGILE', root / 'vendor/WBC-AGILE/agile/algorithms/rsl_rl', root / 'vendor/IsaacLab/source/isaaclab'):
        sys.path.insert(0, str(path))
    visual_audit = None
    if args.video:
        if not args.visual_scene or not args.visual_audit:
            p.error('--video requires --visual_scene and --visual_audit')
        visual_audit = json.loads(Path(args.visual_audit).read_text())
        if visual_audit['status'] != 'PASS_EXACT_PHYSICS' or digest(args.visual_scene) != visual_audit['output_sha256']:
            raise ValueError('Verified physics-equivalent visual scene required')
        if digest(inputs['scene']) not in visual_audit['input_sha256'].values():
            raise ValueError('Visual audit belongs to another physical scene')
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status='initializing', label=args.label, mode=args.mode,
                  started_utc=datetime.now(timezone.utc).isoformat(),
                  case=case, initialization='observable49', evaluation_rsi_enabled=False,
                  actual_training_strengths=actual_training_strengths,
                  is_training_strength=training_condition,
                  checkpoint=str(Path(args.checkpoint).resolve()), checkpoint_sha256=model_sha,
                  training_code_root=str(root), training_metadata=metadata,
                  input_sha256={key: digest(path) for key, path in inputs.items()},
                  entry_sha256=digest(__file__), cases_sha256=digest(args.cases),
                  requested_duration_s=duration, optimizer_created=False,
                  rendering_enabled=args.video, requested_physics_solver=args.physics_solver,
                  render_profile='native_hd_1920x1080_25fps_dlss_balanced_samples4' if args.video else None,
                  rtx_step_updates_enabled=True,
                  rendering_equivalence_to_nonrendered_trial_claimed=False,
                  normalizer_updates=False, original_nominal_policy=False,
                  video=None, frame_mapping=None, physical_termination_suppressed=True,
                  postfailure_continuation=True,
                  outcome_scope='Actual native trial; compare only after initial-state and source audits pass')
    app = env = writer = timeline = None
    wall_started=time.monotonic()
    try:
        from isaaclab.app import AppLauncher
        # Match the validated training step protocol, including USD/RTX stage
        # updates for the contact-modifying floor and dynamic human drives.
        app = AppLauncher(dict(headless=True, enable_cameras=True, device='cpu')).app
        import torch
        from safety_recovery.env import SafetyRecoveryEnv, SafetyRecoveryEnvCfg
        from safety_recovery.train import runner_config
        from rsl_rl.modules import ActorCritic, EmpiricalNormalization
        if Path(sys.modules[SafetyRecoveryEnv.__module__].__file__).resolve() != root / 'safety_recovery/env.py':
            raise RuntimeError('Wrong environment import')
        cfg = SafetyRecoveryEnvCfg()
        verifier.restore_controller_configuration(cfg, metadata)
        cfg.scene.num_envs = 1
        cfg.sim.device = 'cpu'
        cfg.gpu_solver_with_cpu_tensors = args.physics_solver == 'gpu'
        cfg.initialization = 'observable49'
        cfg.continuous_handoff = False
        cfg.control_mode = 'train'
        cfg.fixed_difficulty = case['fixed_difficulty']
        cfg.evaluation_mode = True
        cfg.rsi_enabled = False
        cfg.trace_enabled = True
        cfg.output_dir = str(out)
        cfg.seed = case['seed']
        cfg.snapshot_path = inputs['snapshot']
        cfg.schedule_path = inputs['schedule']
        cfg.scene_path = inputs['scene']
        if args.video:
            from types import SimpleNamespace
            recorder = load('native_hd_render_helpers', HD_HERE / 'visual_helpers.py')
            recorder.apply_hd_render_settings()
            recorder.configure_hd_render(cfg)
            cfg.scene_path = str(Path(args.visual_scene).resolve())
        env = SafetyRecoveryEnv(cfg, render_mode='rgb_array' if args.video else None)
        from isaacsim.core.simulation_manager import SimulationManager
        if SimulationManager.is_gpu_dynamics_enabled() != (args.physics_solver == 'gpu') or str(env.device) != 'cpu':
            raise RuntimeError('Requested solver / CPU tensor contract mismatch')
        report['physics'] = dict(physics_dt_s=cfg.sim.dt, decimation=cfg.decimation,
                                 solver=args.physics_solver, tensor_device=str(env.device),
                                 chair_joint_velocity_limit_rad_s=cfg.chair_joint_velocity_limit_rad_s)
        policy_cfg = runner_config()['policy']
        policy_cfg.pop('class_name')
        policy = ActorCritic(301, 301, 43, **policy_cfg)
        policy.load_state_dict(checkpoint['model_state_dict'], strict=True)
        norm = EmpiricalNormalization(shape=[301], until=1.e8)
        norm.load_state_dict(checkpoint['obs_norm_state_dict'], strict=True)
        policy.eval().requires_grad_(False)
        norm.eval().requires_grad_(False)
        obs, _ = env.reset(seed=case['seed'])
        obs = obs['policy']
        initial = capture_initial(env)
        (out / 'initial_state.json').write_text(json.dumps(initial, indent=2) + '\n')
        report['initial_restore_audit'] = env.initial_restore_audit
        report['initial_state_sha256'] = digest(out / 'initial_state.json')
        reset = env._reset_idx
        def no_reset(ids):
            if ids is None or len(ids):
                raise RuntimeError('Paired trial forbids auto-reset')
            return reset(ids)
        env._reset_idx = no_reset
        if args.mode == 'balance_only':
            from types import MethodType
            balance_path = HERE.parent / 'balance_only.py'
            balance_controller = load('paired_balance_only_ablation', balance_path)
            env._compute_targets = MethodType(balance_controller.compute_targets, env)
            report['controller_intervention'] = dict(
                kind='balance_only_ablation', source_sha256=digest(balance_path),
                nominal_continuation=False, actor_called=False,
                command_body_xy_yaw_height=[0., 0., 0., .70],
                upper_waist_hand_reference='cold49 recorded issued targets',
                target_blend_s=.20, joint_target_slew_applied=True,
                support_ik=False, release_controller=False, physical_state_writes=False)
        else:
            report['controller_intervention'] = dict(kind=args.mode, nominal_continuation=False)
        if args.video:
            import imageio.v2 as imageio
            from tracking_visualization.video import native_rgb, physics_snapshot, assert_physics_unchanged, RenderCutaway
            visuals_module = load('native_hd_visuals', HD_HERE / 'visual_helpers.py')
            visuals = visuals_module.EvaluationVisuals(env)
            cutaway = RenderCutaway(env, enabled=True)
            visuals.audit['ceiling_cutaway'] = cutaway.metadata
            env.cfg.viewer.cam_prim_path = visuals_module.CAMERA_PATH
            before = physics_snapshot(env)
            visuals.update()
            native_rgb(env, settle_renders=2)
            report['warmup_render_count']=60
            for _ in range(60):
                env.sim.render()
            native_rgb(env, settle_renders=2)
            assert_physics_unchanged(env, before)
            import carb
            report['hd_actual_renderer_settings']={key:carb.settings.get_settings().get(key) for key in recorder.HD_SETTINGS}
            report['visual_audit'] = visuals.audit
            report['visual_scene_sha256'] = digest(args.visual_scene)
            report['visual_helper_sha256'] = {'frozen_evaluation_visuals':digest(PACKAGE/'evaluation_visuals.py'),'hd_visual_helpers':digest(HD_HERE/'visual_helpers.py')}
            report['hd_render_profile']=dict(resolution=[1920,1080],fps=25,samples=4,antialiasing='DLSS Balanced',synthetic_frame_generation=False,settings=recorder.HD_SETTINGS)
            report['frames'] = 0
            writer = imageio.get_writer(str(out / 'actual_safety_policy.mp4'), fps=25, codec='libx264', quality=9, macro_block_size=1)
            timeline = (out / 'video_timeline.jsonl').open('w')
        steps = round(duration / env.step_dt)
        if abs(steps * env.step_dt - duration) > 1e-6:
            raise ValueError('Duration does not map to integer control steps')
        with (out / 'physical_trace.jsonl').open('w') as stream, torch.inference_mode():
            for step in range(steps):
                action = policy.act_inference(norm(obs)).clamp(-1, 1) if args.mode == 'actor' else torch.zeros((1, 43), device=env.device)
                obs, _, _, _, _ = env.step(action.to(env.device))
                obs = obs['policy']
                row = dict(env.last_physical_trace[0])
                row.update(evaluation_step=step + 1, saved_actor_action43=action.cpu().tolist(),
                           bottle_person_impulse_Ns=float(env.bottle_human_impulse[0]))
                stream.write(json.dumps(row) + '\n')
                stream.flush()
                if args.video and (step + 1) % 2 == 0:
                    before = physics_snapshot(env)
                    visuals.update()
                    rgb = native_rgb(env, settle_renders=1)
                    assert_physics_unchanged(env, before)
                    writer.append_data(rgb)
                    timeline.write(json.dumps(dict(frame=report['frames'], video_s=report['frames']/25., simulation_elapsed_s=row['elapsed_s'], physics_step=int(env.common_step_counter), evaluation_step=step+1, wall_elapsed_s=time.monotonic()-wall_started)) + '\n')
                    timeline.flush()
                    report['frames'] += 1
                    if report['frames'] == 1:
                        from PIL import Image
                        Image.fromarray(rgb).save(out / 'first_frame.png')
                if (step+1)%50==0:
                    print(json.dumps(dict(step=step+1, sim_s=row['elapsed_s'], human_N=row['person_contact_N'], standing_s=row['standing_s'], failure=row['failure'])),flush=True)
        if writer is not None:
            writer.close()
            writer = None
            timeline.close()
            timeline = None
            report.update(video=str(out / 'actual_safety_policy.mp4'), frame_mapping=str(out / 'video_timeline.jsonl'),
                          video_sha256=digest(out / 'actual_safety_policy.mp4'), frame_mapping_sha256=digest(out / 'video_timeline.jsonl'))
        verifier.verify_bundle(args.checkpoint, root, model_sha)
        report.update(status='completed', steps=steps, actual_duration_s=float(env.clock[0]),
                      source_hashes_unchanged=True, raw_trace_sha256=digest(out / 'physical_trace.jsonl'))
    except BaseException as exc:
        report.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        report['wall_clock_s']=time.monotonic()-wall_started
        report['finished_utc']=datetime.now(timezone.utc).isoformat()
        (out / 'trial_report.json').write_text(json.dumps(report, indent=2) + '\n')
        if writer is not None:
            writer.close()
        if timeline is not None:
            timeline.close()
        timer=threading.Timer(5.,lambda:os._exit(0 if report['status']=='completed' else 1))
        timer.daemon=True
        timer.start()
        if env is not None:
            env.close()
        if app is not None:
            app.close(wait_for_replicator=False)


if __name__ == '__main__':
    main()
