#!/usr/bin/env python3
"""Export actual eligible-episode states for reset-only curriculum references.

This CPU utility does not run a simulator or alter a rollout. Restoring a state
does not certify renewed physical contact/balance; those must be revalidated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def export(report_path, output_path, frame_indices, action_span_seed=None, action_offset_frame=699):
    from pretrain_bc import validate_demonstration
    from train_task import sha256
    validated = validate_demonstration(report_path)
    report = validated['report']
    if report['demonstration_scope'] != 'stage0_grasp_lift':
        raise ValueError('This RSI exporter accepts only the validated stage0 teacher scope')
    cfg = validated['env_cfg']
    trace_path = validated['paths']['trace']
    env_path = validated['paths']['env']
    trace = np.load(trace_path, allow_pickle=False)
    initial = np.asarray(report['initial_bottle_positions_w'])[0]
    configured = np.asarray([cfg['scene'][f'bottle_{side}']['init_state']['pos'] for side in ('left', 'right')])
    origins = initial - configured
    if not np.allclose(origins[0], origins[1], atol=2.e-6):
        raise ValueError('Cannot consistently derive the source environment origin from its real reset states')
    origin = origins.mean(axis=0)
    origin[abs(origin) < 1.e-6] = 0.
    joint_names = report['joint_names']
    upper_names = report['upper_joint_order']
    if len(joint_names) != 43 or len(upper_names) != 31:
        raise ValueError('Expected the exact official 43 joint / 31 upper motor contract')
    body_names = report['robot_table_contact_body_order']
    forbidden_indices = [i for i, name in enumerate(body_names) if 'hand' not in name and 'ankle' not in name]
    baseline = np.maximum(np.asarray(report['settled_bottle_positions_w'])[0, :, 2], cfg['bottle_rest_z'])
    states = []
    for frame in frame_indices:
        if frame < 0 or frame >= len(trace['phase']):raise ValueError(f'Invalid actual frame index: {frame}')
        phase = str(trace['phase'][frame])
        if phase not in ('close', 'lift'):raise ValueError('RSI references must come from actual close/lift phases')
        if not trace['grasp_flags'][frame].all():raise ValueError('Selected state does not show real dual assigned-bottle contact')
        force = np.linalg.norm(trace['robot_table_forces_w'][frame], axis=-1)
        forbidden_peak = float(force[forbidden_indices].max()) if forbidden_indices else 0.
        if forbidden_peak > 40.:raise ValueError('Selected state violates the recorded task contact rule')
        root = trace['root_state_w'][frame].astype(float).copy()
        root[:3] -= origin
        bottles = {}
        pose = trace['bottle_pose_w'][frame].astype(float).copy()
        pose[:, :3] -= origin
        for index, side in enumerate(('left', 'right')):
            bottles[side] = dict(pose_local_wxyz=pose[index].tolist(),
                linear_velocity_world_m_s=trace['bottle_lin_vel_w'][frame, index].tolist(),
                angular_velocity_world_rad_s=trace['bottle_ang_vel_w'][frame, index].tolist())
        state = dict(frame_index=int(frame), source_control_step=int(trace['step'][frame]),
            time_s=float(trace['time_s'][frame]), phase=phase, env_origin_world_m=origin.tolist(),
            root_state_local=root.tolist(),
            joint_position_rad=dict(zip(joint_names, trace['joint_pos'][frame].tolist())),
            joint_velocity_rad_s=dict(zip(joint_names, trace['joint_vel'][frame].tolist())),
            upper_motor_target_rad=dict(zip(upper_names, trace['upper_target'][frame].tolist())),
            bottles=bottles,
            evidence=dict(grasp_flags=trace['grasp_flags'][frame].tolist(),
                table_support=trace['table_support'][frame].tolist(),
                bottle_lift_m=(trace['bottle_pose_w'][frame, :, 2] - baseline).tolist(),
                upright_cosine=(1. - 2. * (pose[:, 4] ** 2 + pose[:, 5] ** 2)).tolist(),
                forbidden_contact=False, maximum_filtered_forbidden_table_force_n=forbidden_peak,
                source_episode_completed_without_reset=True),
            teacher_controller_reference=dict(joint_servo_bias_rad=trace['joint_servo_bias_rad'][frame].tolist(),
                grasp_offsets_palm_m=dict(zip(('left', 'right'), trace['controller_grasp_offsets_palm_m'][frame].tolist())),
                original_raw_action=trace['action'][frame, 0].tolist(),
                learned_policy=False, controller_state_restore_not_part_of_training_task_state=True))
        state['evidence']['source_runtime_task_success'] = bool(trace['runtime_success_triggered'][frame])
        state['evidence']['source_runtime_continuous_success_s'] = float(trace['runtime_task_success_stable_s'][frame])
        state['evidence']['is_suspended_held_reference'] = bool(phase == 'lift'
            and not trace['table_support'][frame].any()
            and (np.asarray(state['evidence']['bottle_lift_m']) >= .10).all()
            and (np.asarray(state['evidence']['upright_cosine']) > .94).all())
        if phase == 'close':
            window = max(1, round(.5 / report['control_dt']))
            start = max(0, frame - window + 1)
            local = trace['bottle_in_palm'][start:frame + 1]
            state['evidence']['preceding_dual_contact_duration_s'] = float((frame - start + 1) * report['control_dt'])
            state['evidence']['preceding_dual_contact_all_samples'] = bool(trace['grasp_flags'][start:frame + 1].all())
            state['evidence']['preceding_bottle_in_palm_std_m'] = local.std(axis=0).tolist()
            if not state['evidence']['preceding_dual_contact_all_samples']:
                raise ValueError('Close RSI reference lacks the requested preceding real contact window')
        states.append(state)
    span_seed_path = Path(action_span_seed or Path(__file__).with_name('collisionaware_seed.json')).resolve(strict=True)
    span_seed = json.loads(span_seed_path.read_text())
    for phase in span_seed['phases']:
        if set(phase['upper_targets_rad']) != set(upper_names):
            raise ValueError('Action-span seed does not match the real named upper motor contract')
    seed_targets = np.asarray([[phase['upper_targets_rad'][name] for name in upper_names] for phase in span_seed['phases']])
    real_targets = trace['upper_target'][np.isin(trace['phase'], ['close', 'lift'])]
    covered_targets = np.concatenate((seed_targets, real_targets), axis=0)
    if action_offset_frame < 0 or action_offset_frame >= len(trace['phase']):
        raise ValueError('Invalid fixed common action-offset source frame')
    if str(trace['phase'][action_offset_frame]) != 'close':
        raise ValueError('The common motor offset must remain anchored to the real close state')
    offset = trace['upper_target'][action_offset_frame].astype(float)
    maximum_deltas = abs(covered_targets - offset).max(axis=0)
    residual_scale = np.maximum(.1, 1.15 * maximum_deltas)
    for state in states:
        target = np.asarray([state['upper_motor_target_rad'][name] for name in upper_names])
        state['upper_residual_action_from_common_close_offset'] = dict(zip(upper_names, ((target - offset) / residual_scale).tolist()))
    result = dict(schema_version=1, status='reset_reference_only_physical_revalidation_required',
        source_report=dict(path=str(validated['report_path']), sha256=sha256(validated['report_path']),
            demonstration_eligible=True, scope=report['demonstration_scope'], scope_description=report['scope']),
        source_trace=dict(path=str(trace_path), sha256=sha256(trace_path)),
        source_env_config=dict(path=str(env_path), sha256=sha256(env_path)),
        grasp_offsets_palm_m=report['mdp_observation_grasp_offsets_fixed_palm_m'],
        residual_action_offset_rad=dict(zip(upper_names, offset.tolist())),
        residual_action_scale_rad=dict(zip(upper_names, residual_scale.tolist())),
        action_span_source=dict(seed_path=str(span_seed_path), seed_sha256=sha256(span_seed_path),
            trace_sha256=sha256(trace_path), semantics='coverage only; no full8phase physical success claim',
            offset_source_frame_index=int(action_offset_frame),
            selected_reference_frame_indices=[state['frame_index'] for state in states],
            seed_phase_names=[phase['name'] for phase in span_seed['phases']], trace_phase_names=['close', 'lift'],
            formula='max(0.1, 1.15 * max(abs(all seed phase targets and actual close/lift targets - fixed close699 upper motor offset)))'),
        env_origin_world_m=origin.tolist(),
        state_frame='World axes translated by env_origin; WXYZ quaternion; velocities retain world axes. Root state stores root-link pose and centre-of-mass velocity.',
        initialization_only=True, rollout_root_or_bottle_state_writes_allowed=False,
        inherits_task_phase_success_or_stable_timer=False,
        lower_policy_internal_history_available=False, lower_motor_targets_12_available=False,
        required_revalidation=['Recompute actual contacts after reset',
            'Verify free-base balance with freshly reset frozen-lower policy history',
            'Verify the initialized physical grip remains valid under the new policy/control actions'],
        states=states)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('rsi_reference_states.json'))
    parser.add_argument('--frame-index', type=int, nargs='+', default=[699, 837])
    parser.add_argument('--action-offset-frame', type=int, default=699)
    parser.add_argument('--action-span-seed', type=Path, default=Path(__file__).with_name('collisionaware_seed.json'))
    args = parser.parse_args()
    result = export(args.report, args.output, args.frame_index, args.action_span_seed, args.action_offset_frame)
    print(json.dumps(dict(output=str(args.output.resolve()), frames=[s['frame_index'] for s in result['states']],
                         scope=result['source_report']['scope'], initialization_only=True)))


if __name__ == '__main__':main()
