#!/usr/bin/env python3
"""One Kit, three native environments, one source49 intensity pilot grid.

No training/asset/controller edits; actual actor or zero residual support control.
Requires the same3env/solver/step protocol for fair pairing; no seed replication.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import traceback

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('native_single_trial_helpers', HERE / 'run_trial.py')
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)


def local_state(state, origin):
    result = list(state)
    result[:3] = [float(value) - float(offset) for value, offset in zip(result[:3], origin)]
    return result


def split_initial(initial, index, origin):
    """Preserve single-trial schema, with positions in env-local coordinates."""
    result = copy.deepcopy(initial)
    state_keys = ('root13', 'chair_root13')
    scalar_env_keys = ('joint_q', 'joint_qd', 'targets', 'start_target', 'teacher_raw', 'actions',
                       'previous_actions', 'chair_joint_q', 'chair_joint_qd', 'clock', 'safety_active',
                       'floor_velocity_attribute_m_s')
    for key in state_keys:
        result[key] = [local_state(initial[key][index], origin)]
    for key in scalar_env_keys:
        result[key] = [copy.deepcopy(initial[key][index])]
    result['bottles'] = {side: [local_state(states[index], origin)] for side, states in initial['bottles'].items()}
    result['dynamics_root13'] = [[local_state(state, origin) for state in initial['dynamics_root13'][index]]]
    # Origin itself is recorded in the enclosing report, never in the compared
    # local state. Each case can therefore be audited against the same cold49.
    result['position_frame'] = 'env_local_origin_subtracted'
    return result


def normalize_row(row, origin):
    result = copy.deepcopy(row)
    result['grid_env'] = row['env']
    result['env'] = 0
    for key in ('root13', 'chair_root13', 'bottle_right13', 'bottle_left13'):
        if key in result:
            result[key] = local_state(result[key], origin)
    for key in ('human_root13', 'palm_xyz', 'foot_xyz'):
        if key in result:
            result[key] = [local_state(state, origin) for state in result[key]]
    for arm in result.get('support_prior_control', {}).get('arms', []):
        if 'goal_world_m' in arm:
            arm['goal_env_local_m'] = local_state(arm.pop('goal_world_m'), origin)
    result['position_frame'] = 'env_local_origin_subtracted'
    return result


def validate_cases(design):
    """Three explicitly declared strengths; no adaptive selection or expansion."""
    cases = design.get('test_cases')
    if not isinstance(cases, list) or len(cases) != 3:
        raise ValueError('Exactly three explicitly configured cases required')
    ids = [case.get('id') for case in cases]
    if any(not isinstance(value, str) or not value or Path(value).name != value or value in ('.', '..') for value in ids) or len(set(ids)) != 3:
        raise ValueError('Three unique nonempty case directory IDs required')
    strengths = [case.get('fixed_difficulty') for case in cases]
    if any(type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1.5 for value in strengths):
        raise ValueError('Explicit intensity must be finite and positive, at most1.5')
    seeds = [case.get('seed') for case in cases]
    if any(type(value) is not int or value < 0 for value in seeds) or len(set(seeds)) != 1:
        raise ValueError('All three cases must share one nonnegative integer reset seed')
    duration = design.get('duration_s')
    if type(duration) not in (int, float) or not math.isfinite(duration) or not 0 < duration < 12:
        raise ValueError('Duration must be finite, positive and below12s')
    if design.get('initialization') != 'observable49' or design.get('rsi_at_evaluation') is not False:
        raise ValueError('Protocol requires observable49 cold reset and evaluation RSI off')
    return cases, strengths, duration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'checkpoint_sha256', 'training_code_root', 'output', 'label'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--mode', choices=('actor', 'zero_reflex'), default='actor')
    parser.add_argument('--physics_solver', choices=('cpu', 'gpu'), default='gpu')
    parser.add_argument('--cases', default=str(HERE / 'cases.json'))
    args = parser.parse_args()
    design = json.loads(Path(args.cases).read_text())
    try:
        cases, strengths, duration = validate_cases(design)
    except ValueError as exc:
        parser.error(str(exc))
    root = Path(args.training_code_root).resolve()
    sys.path.insert(0, str(trial.PACKAGE))
    verifier = trial.load('grid_checkpoint_verifier', trial.PACKAGE / 'evaluate_checkpoint.py')
    checkpoint, metadata, inputs, sha = verifier.verify_bundle(args.checkpoint, root, args.checkpoint_sha256)
    for path in (root, root / 'vendor/WBC-AGILE', root / 'vendor/WBC-AGILE/agile/algorithms/rsl_rl', root / 'vendor/IsaacLab/source/isaaclab'):
        sys.path.insert(0, str(path))
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    common = dict(status='initializing', label=args.label, mode=args.mode,
                  started_utc=datetime.now(timezone.utc).isoformat(),
                  initialization='observable49', evaluation_rsi_enabled=False,
                  checkpoint=str(Path(args.checkpoint).resolve()), checkpoint_sha256=sha,
                  training_code_root=str(root), training_metadata=metadata,
                  input_sha256={key: trial.digest(path) for key, path in inputs.items()},
                  entry_sha256=trial.digest(__file__), cases_sha256=trial.digest(args.cases),
                  helper_sha256=trial.digest(HERE / 'run_trial.py'),
                  requested_duration_s=duration, optimizer_created=False, normalizer_updates=False,
                  rendering_enabled=False, rtx_step_updates_enabled=True, render_profile=None,
                  requested_physics_solver=args.physics_solver, video=None, frame_mapping=None,
                  physical_termination_suppressed=True, postfailure_continuation=True,
                  original_nominal_policy=False, grid_env_count=3,
                  case_env_mapping={case['id']: i for i, case in enumerate(cases)},
                  coordinate_frame='env_local_origin_subtracted',
                  controller_intervention=dict(kind=args.mode, nominal_continuation=False),
                  actual_training_strengths=design.get('actual_training_strengths'),
                  grid_scope=design.get('scope', 'Single source49, one seed, 3 intensities; one-dimensional pilot, not broad robustness'))
    reports = [dict(copy.deepcopy(common), case=case, grid_env=i) for i, case in enumerate(cases)]
    dirs = [out / case['id'] for case in cases]
    for directory in dirs:
        directory.mkdir()
    app = env = None
    streams = []
    combined = None
    try:
        from isaaclab.app import AppLauncher
        # Camera/stage updates are part of the validated physical sync protocol,
        # even though no RGB frames are recorded by this grid entry.
        app = AppLauncher(dict(headless=True, enable_cameras=True, device='cpu')).app
        import torch
        from safety_recovery.env import SafetyRecoveryEnv, SafetyRecoveryEnvCfg
        from safety_recovery.train import runner_config
        from rsl_rl.modules import ActorCritic, EmpiricalNormalization
        if Path(sys.modules[SafetyRecoveryEnv.__module__].__file__).resolve() != root / 'safety_recovery/env.py':
            raise RuntimeError('Wrong frozen environment import')
        cfg = SafetyRecoveryEnvCfg()
        verifier.restore_controller_configuration(cfg, metadata)
        cfg.scene.num_envs = 3
        cfg.sim.device = 'cpu'
        cfg.gpu_solver_with_cpu_tensors = args.physics_solver == 'gpu'
        cfg.initialization = 'observable49'
        cfg.continuous_handoff = False
        cfg.control_mode = 'train'
        cfg.fixed_difficulty = 1.
        cfg.evaluation_mode = True
        cfg.rsi_enabled = False
        cfg.trace_enabled = True
        cfg.output_dir = str(out)
        cfg.seed = cases[0]['seed']
        cfg.snapshot_path = inputs['snapshot']
        cfg.schedule_path = inputs['schedule']
        cfg.scene_path = inputs['scene']
        env = SafetyRecoveryEnv(cfg)
        from isaacsim.core.simulation_manager import SimulationManager
        if SimulationManager.is_gpu_dynamics_enabled() != (args.physics_solver == 'gpu') or str(env.device) != 'cpu':
            raise RuntimeError('Requested solver / CPU tensor contract mismatch')
        physics = dict(physics_dt_s=cfg.sim.dt, decimation=cfg.decimation, solver=args.physics_solver,
                       tensor_device=str(env.device), chair_joint_velocity_limit_rad_s=cfg.chair_joint_velocity_limit_rad_s,
                       grid_env_count=3, rtx_step_updates_enabled=True)
        policy_cfg = runner_config()['policy']
        policy_cfg.pop('class_name')
        policy = ActorCritic(301,301,43,**policy_cfg)
        policy.load_state_dict(checkpoint['model_state_dict'], strict=True)
        norm = EmpiricalNormalization(shape=[301], until=1.e8)
        norm.load_state_dict(checkpoint['obs_norm_state_dict'], strict=True)
        policy.eval().requires_grad_(False)
        norm.eval().requires_grad_(False)
        observations, _ = env.reset(seed=cases[0]['seed'])
        # Only native difficulty values change after canonical reset: no poses,
        # root states, object parameters, timing or waveform are written here.
        env.difficulty.copy_(torch.tensor(strengths, device=env.device, dtype=env.difficulty.dtype))
        # difficulty is an observation feature; refresh cached observations after
        # assignment without advancing a physics/control step.
        observations = env._get_observations()['policy']
        origins = env.scene.env_origins.detach().cpu().tolist()
        initial = trial.capture_initial(env)
        (out / 'initial_state_all_world.json').write_text(json.dumps(initial, indent=2) + '\n')
        for i, (directory, report) in enumerate(zip(dirs, reports)):
            local = split_initial(initial, i, origins[i])
            (directory / 'initial_state.json').write_text(json.dumps(local, indent=2) + '\n')
            report.update(physics=physics, env_origin_world_m=origins[i],
                          initial_restore_audit=copy.deepcopy(env.initial_restore_audit),
                          initial_state_sha256=trial.digest(directory / 'initial_state.json'))
            streams.append((directory / 'physical_trace.jsonl').open('w'))
        reset = env._reset_idx
        def no_reset(ids):
            if ids is None or len(ids):
                raise RuntimeError('Grid trial forbids auto-reset')
            return reset(ids)
        env._reset_idx = no_reset
        steps = round(duration / env.step_dt)
        if abs(steps * env.step_dt - duration) > 1e-6:
            raise ValueError('Duration must be an integer count of control steps')
        combined = (out / 'physical_trace_all_world.jsonl').open('w')
        with torch.inference_mode():
            for step in range(steps):
                action = policy.act_inference(norm(observations)).clamp(-1,1) if args.mode == 'actor' else torch.zeros((3,43), device=env.device)
                result, _, _, _, _ = env.step(action.to(env.device))
                observations = result['policy']
                wall_elapsed = time.monotonic()-started
                if sorted(row['env'] for row in env.last_physical_trace) != [0, 1, 2]:
                    raise RuntimeError('Expected exactly one physical trace row per grid environment')
                for row in env.last_physical_trace:
                    i = row['env']
                    actual = dict(row, evaluation_step=step+1, wall_elapsed_s=wall_elapsed,
                                  saved_actor_action43=action[i:i+1].cpu().tolist(),
                                  bottle_person_impulse_Ns=float(env.bottle_human_impulse[i]),
                                  bottle_left13=env.bottles['left'].data.root_state_w[i].detach().cpu().tolist())
                    combined.write(json.dumps(actual) + '\n')
                    streams[i].write(json.dumps(normalize_row(actual, origins[i])) + '\n')
                combined.flush()
                for stream in streams:
                    stream.flush()
                if (step+1)%50 == 0:
                    print(json.dumps(dict(step=step+1, sim_s=[float(value) for value in env.clock], wall_elapsed_s=wall_elapsed)), flush=True)
        verifier.verify_bundle(args.checkpoint, root, sha)
        for i, report in enumerate(reports):
            report.update(status='completed', steps=steps, actual_duration_s=float(env.clock[i]), source_hashes_unchanged=True)
    except BaseException as exc:
        for report in reports:
            report.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        for stream in streams:
            stream.close()
        if combined is not None:
            combined.close()
        finished = datetime.now(timezone.utc).isoformat()
        wall_s = time.monotonic()-started
        for directory, report in zip(dirs, reports):
            report.update(finished_utc=finished, wall_clock_s=wall_s,
                          wall_clock=dict(started_utc=common['started_utc'], finished_utc=finished, total_s=wall_s))
            if (directory / 'physical_trace.jsonl').exists():
                report['raw_trace_sha256'] = trial.digest(directory / 'physical_trace.jsonl')
            (directory / 'trial_report.json').write_text(json.dumps(report, indent=2) + '\n')
        artifact_paths = [out / 'initial_state_all_world.json', out / 'physical_trace_all_world.jsonl']
        artifact_paths += [directory / name for directory in dirs for name in ('trial_report.json','initial_state.json','physical_trace.jsonl')]
        (out / 'grid_report.json').write_text(json.dumps(dict(
            common, status='completed' if all(report['status']=='completed' for report in reports) else 'failed',
            finished_utc=finished, wall_clock_s=wall_s,
            artifacts_sha256={str(path.relative_to(out)): trial.digest(path) for path in artifact_paths if path.exists()}), indent=2) + '\n')
        timer = threading.Timer(5., lambda: os._exit(0 if all(report['status']=='completed' for report in reports) else 1))
        timer.daemon = True
        timer.start()
        if env is not None:
            env.close()
        if app is not None:
            app.close(wait_for_replicator=False)


if __name__ == '__main__':
    main()
