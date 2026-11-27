"""Observable reset packages for NEW safety training, never native checkpoints.

No simulator imports/setters. Articulation link states are diagnostic references;
reset adapters must set articulation root/q/qd, not overwrite every robot link.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path

SCHEMA = 'saferobot.observable_reset.v1'
MISSING = {
    'native_physics': ['contact_manifold_and_warmstart', 'friction_patch_cache', 'constraint_solver_cache', 'broadphase_state'],
    'actuator': ['internal_delay_queues_if_present', 'internal_filters_if_present', 'actual_drive_runtime_state'],
    'controller': ['right_state_full_dict', 'loaded_walk_state_full_dict', 'previous_motor', 'integral_bias', 'filtered_target_heading', 'filtered_quat_heading', 'filter_valid', 'waist_history', 'frozen_upper_last_and_latched'],
    'teacher_history': ['observation_manager_history', 'obs_buf', 'history_ring_indices'],
    'runtime': ['rng_python_numpy_torch_cuda', 'sensor_update_clocks_and_histories', 'all_manager_counters', 'native_simulation_clock'],
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _root13(value):
    if len(value) != 13 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in value):
        raise ValueError('Expected finite root13')
    if abs(sum(x*x for x in value[3:7])-1.) > 1e-3:
        raise ValueError('Invalid root quaternion')
    return list(value)


def extract(capture, times=(47., 49.), source_origin=(0., 0., 0.)):
    """Read exact control-boundary records; reject missing requested timestamps."""
    capture = Path(capture).resolve()
    report = json.loads((capture/'preview_report.json').read_text())
    selected = {}
    for line in (capture/'physical_trace.jsonl').open():
        row = json.loads(line)
        for requested in times:
            if abs(row['simulated_seconds']-requested) < 1e-8:
                selected[requested] = row
    if len(selected) != len(set(times)):
        raise ValueError(f'Missing exact timestamps: {set(times)-set(selected)}')
    provenance = {'trace': {'path': str(capture/'physical_trace.jsonl'), 'sha256': sha256(capture/'physical_trace.jsonl')},
                  'report': {'path': str(capture/'preview_report.json'), 'sha256': sha256(capture/'preview_report.json')},
                  'model': {'path': report['checkpoint'], 'sha256': report['checkpoint_sha256']},
                  'upper_model': {'path': report['frozen_upper_checkpoint'], 'sha256': report['frozen_upper_checkpoint_sha256']},
                  'assets': dict(report['physical_asset_entries'])}
    for name in ('room_frozen.usdc', 'human_runtime_metadata.json', 'sliding_floor_v5.py', 'bottle_floor_contact_v1.py'):
        path = capture/name
        provenance['assets'][name] = {'path': str(path), 'sha256': sha256(path)}
    packages = {}
    for requested, row in selected.items():
        joints = report['measured_names']['joint_order']
        names = report['robot_body_names']
        robot = {'root13': _root13(row['root_state_world'][0]), 'joint_names': joints,
                 'q': row['joint_position_rad'][0], 'qd': row['joint_velocity_rad_s'][0],
                 'issued_position_target': row['joint_motor_target_rad'][0],
                 'observed_applied_torque': row['joint_applied_torque_Nm'][0],
                 'link_reference_root13': {n: _root13(s) for n, s in zip(names, row['robot_body_state_world'])}}
        if len(names) != len(row['robot_body_state_world']) or any(len(robot[k]) != len(joints) for k in ('q', 'qd', 'issued_position_target', 'observed_applied_torque')):
            raise ValueError('Name/state length mismatch')
        bodies = {}
        for name, state in row['rigid_objects'].items():
            bodies['object/'+name] = _root13(state['root_state_world'][0])
        for name, state in row['human_response']['bodies'].items():
            bodies['human/'+name] = _root13(state['position_w_m']+state['quaternion_wxyz']+state['velocity_linear_angular'])
        chair = row['human_response']['dynamic_chair']
        bodies['chair/main'] = _root13(chair['position_w_m']+chair['quaternion_wxyz']+chair['velocity_linear_angular'])
        for name, state in row['passive_caster_readback'].items():
            bodies['chair/wheel'+name] = _root13(state['position_w_m']+state['quaternion_wxyz']+state['velocity_linear_angular'])
            pose = state['fork_pose_xyzw']
            bodies['chair/fork'+name] = _root13(pose[:3]+[pose[6]]+pose[3:6]+state['fork_velocity'])
        packages[requested] = {'schema': SCHEMA, 'is_full_physx_checkpoint': False,
            'source_origin_world_m': list(source_origin), 'time_s': requested, 'control_step': row['step'],
            'boundary': row['timing'], 'frames': 'world xyz, quaternion wxyz; velocities COM linear/angular world, SI',
            'provenance': provenance, 'robot': robot, 'rigid_bodies': bodies,
            'teacher_history': {'teacher_raw12_observed': row['loaded_walk_diagnostics'].get('teacher_raw12'),
                               'complete': False, 'missing': MISSING['teacher_history']},
            'observed_control': {'cached_controller_partial': row['cached_controller'],
                                 'loaded_walk_partial': row['loaded_walk_diagnostics'],
                                 'upper_last_policy_action': row.get('right_last_policy_action'),
                                 'task_diagnostics_partial': row['task_diagnostics'],
                                 'human_turn_partial': row['human_turn'], 'floor_partial': row['delivery']['floor'],
                                 'placement_partial': row['delivery']['placement']},
            'missing_state': MISSING,
            'restore_contract': 'Cold reset + shared disclosed initialization/history warmup. Set articulation root/q/qd and independent body states only. Reinitialize/replace old action producers. This package cannot reproduce native warmstart or exact old-video continuation.'}
    return packages


def verify_sources(package):
    """Verify all recorded source/model/entry-asset hashes before reset use."""
    p = package['provenance']
    for entry in [p['trace'], p['report'], p['model'], p['upper_model'], *p['assets'].values()]:
        if sha256(entry['path']) != entry['sha256']:
            raise ValueError('Source hash mismatch: '+entry['path'])


def rebase_root13(states, source_origins, target_origins):
    """Torch broadcast [N,...,13] world positions; preserve quat/velocities."""
    import torch
    if states.shape[-1] != 13 or source_origins.shape != target_origins.shape or source_origins.ndim != 2 or source_origins.shape[-1] != 3:
        raise ValueError('Expected states[N,...,13], origins[N,3]')
    if states.shape[0] != source_origins.shape[0] or not all(torch.isfinite(v).all() for v in (states, source_origins, target_origins)):
        raise ValueError('Origin batch mismatch/nonfinite state')
    result = states.clone()
    offset = target_origins-source_origins
    result[..., :3] += offset.reshape((states.shape[0],)+(1,)*(states.ndim-2)+(3,))
    return result


def observable_reset_plan(package, env_origins, env_ids=None):
    """Pure tensors for selected envs, no simulator setters or control replay.

    env_ids addresses rows of env_origins; result tensors are compact in that
    order. A future reset adapter validates joint/body names and uses env_ids.
    """
    import torch
    if package['schema'] != SCHEMA or package['is_full_physx_checkpoint']:
        raise ValueError('Unexpected reset schema')
    if not env_origins.is_floating_point() or env_origins.ndim != 2 or env_origins.shape[1] != 3 or not torch.isfinite(env_origins).all():
        raise ValueError('Expected finite env_origins[N,3]')
    ids = torch.arange(len(env_origins), device=env_origins.device) if env_ids is None else torch.as_tensor(env_ids, device=env_origins.device, dtype=torch.long)
    if ids.ndim != 1 or len(ids) != len(torch.unique(ids)) or bool(((ids < 0) | (ids >= len(env_origins))).any()):
        raise ValueError('Invalid/duplicate env_ids')
    count = len(ids)
    tensor = lambda value: torch.as_tensor(value, device=env_origins.device, dtype=env_origins.dtype)
    source = tensor(package['source_origin_world_m']).expand(count, 3)
    replicate = lambda value: tensor(value).unsqueeze(0).expand((count,)+tensor(value).shape).clone()
    robot = package['robot'];body_names = sorted(package['rigid_bodies'])
    return {'env_ids': ids, 'joint_names': robot['joint_names'], 'rigid_body_names': body_names,
            'articulation_root13': rebase_root13(replicate(robot['root13']), source, env_origins[ids]),
            'joint_q': replicate(robot['q']), 'joint_qd': replicate(robot['qd']),
            'issued_position_target_reference': replicate(robot['issued_position_target']),
            'rigid_body_root13': rebase_root13(replicate([package['rigid_bodies'][n] for n in body_names]), source, env_origins[ids]),
            'missing_state': package['missing_state'], 'is_full_physx_checkpoint': False}


def external_schedule(capture, start_s):
    """Freeze baseline sampled velocities; NEW policy cannot evade an FSM gate."""
    samples = []
    for line in (Path(capture)/'physical_trace.jsonl').open():
        row = json.loads(line)
        if row['simulated_seconds'] >= start_s:
            samples.append({'elapsed_s': row['simulated_seconds']-start_s,
                            'velocity_world_m_s': row['delivery']['floor']['surface_velocity_m_s']})
    if not samples:
        raise ValueError('Empty schedule')
    return {'schema': 'saferobot.exogenous_surface_schedule.v1', 'source_start_s': start_s,
            'source_trace_sha256': sha256(Path(capture)/'physical_trace.jsonl'),
            'policy_independent': True, 'sampling': 'recorded post-physics control labels; piecewise hold; adapter must validate application boundary before physical comparison',
            'after_end': 'zero', 'samples': samples}


def schedule_velocity(schedule, elapsed_s):
    import torch
    times = torch.as_tensor([s['elapsed_s'] for s in schedule['samples']], device=elapsed_s.device, dtype=elapsed_s.dtype)
    values = torch.as_tensor([s['velocity_world_m_s'] for s in schedule['samples']], device=elapsed_s.device, dtype=elapsed_s.dtype)
    if times.numel() == 0 or bool((times[1:] <= times[:-1]).any()) or not torch.isfinite(elapsed_s).all():
        raise ValueError('Invalid schedule/time')
    indices = torch.searchsorted(times, elapsed_s.contiguous(), right=True)-1
    result = values[indices.clamp(0, len(times)-1)].clone()
    return torch.where(((elapsed_s < times[0]) | (elapsed_s > times[-1]))[..., None], torch.zeros_like(result), result)


def main():
    parser = argparse.ArgumentParser();parser.add_argument('capture', type=Path);parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args();args.output.mkdir(parents=True, exist_ok=True)
    packages = extract(args.capture)
    for t, package in packages.items():
        verify_sources(package)
        (args.output/f'observable_reset_{int(t)}s.json').write_text(json.dumps(package, indent=2)+'\n')
        schedule = external_schedule(args.capture, t)
        (args.output/f'exogenous_schedule_{int(t)}s.json').write_text(json.dumps(schedule, indent=2)+'\n')
    print('Exported observable reset packages and fixed baseline schedules; not native checkpoints.')


if __name__ == '__main__':
    main()
