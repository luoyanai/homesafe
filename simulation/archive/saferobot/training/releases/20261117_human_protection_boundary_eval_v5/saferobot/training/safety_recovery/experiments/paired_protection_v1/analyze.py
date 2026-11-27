#!/usr/bin/env python3
"""CPU-only metrics and strict pairing audit for native single-episode trials."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path


def norm(values):
    return math.sqrt(sum(x * x for x in values))


def tilt_deg(root13):
    w, x, y, z = root13[3:7]  # Isaac Lab uses wxyz
    scale = w*w + x*x + y*y + z*z
    if not scale:
        raise ValueError('Zero chair quaternion')
    return math.degrees(math.acos(max(-1., min(1., 1. - 2. * (x*x + y*y) / scale))))


def max_difference(left, right, path=''):
    """Structural mismatch is fatal; float comparisons use max absolute error."""
    if isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            raise ValueError('Initial state keys differ at ' + path)
        return max((max_difference(left[k], right[k], path + '/' + k) for k in left), default=0.)
    if isinstance(left, list):
        if not isinstance(right, list) or len(left) != len(right):
            raise ValueError('Initial state shape differs at ' + path)
        return max((max_difference(a, b, path + '/' + str(i)) for i, (a, b) in enumerate(zip(left, right))), default=0.)
    if type(left) in (int, float) and type(right) in (int, float):
        if not math.isfinite(left) or not math.isfinite(right):
            raise ValueError('Nonfinite state at ' + path)
        return abs(left - right)
    if left != right:
        raise ValueError('Initial state value differs at ' + path)
    return 0.


def summarize(rows, initial):
    if not rows:
        raise ValueError('No physical trace')
    if any(row.get('env', 0) != 0 for row in rows):
        raise ValueError('Expected one physical environment')
    times = [row['elapsed_s'] for row in rows]
    if any(b <= a for a, b in zip([0.] + times[:-1], times)):
        raise ValueError('Trace has reset, duplicate or nonmonotonic times')
    chair0 = initial['chair_root13'][0]
    stable_duration = max_stable = 0.
    clean_stable_duration = 0.
    protected_stable_duration = 0.
    table_durations = [0., 0.]
    table_history = False
    table_history_observed = False
    first_stable_2s = None
    person_integral = bottle_integral = 0.
    previous = 0.
    for row in rows:
        dt = row['elapsed_s'] - previous
        previous = row['elapsed_s']
        # Rectangular integration of measured control-step readback, not claimed
        # as a substep-resolved force impulse. Env cumulative impulses also use F*20ms.
        person_integral += row['person_contact_N'] * dt
        bottle_integral += row['bottle_person_contact_N'] * dt
        root = row['root13']
        stable = (.70 < root[2] < .88 and row['torso_up'] > math.cos(math.radians(10))
                  and norm(root[7:10]) < .08 and norm(root[10:13]) < .20
                  and all(force > 20 for force in row['foot_support_N'])
                  and not row['failure'] and not row['unsafe_seen'])
        stable_duration = stable_duration + dt if stable else 0.
        table_forces = row.get('table_support_N')
        if table_forces is not None:
            table_history_observed = True
            if len(table_forces) != 2:
                raise ValueError('Expected two table hand support forces')
            table_durations = [duration + dt if force > 12. else 0.
                               for duration, force in zip(table_durations, table_forces)]
            table_history |= any(duration >= .12 - 1e-6 for duration in table_durations)
        # The native adaptive flag is explicitly tabletop-specific; generic
        # support_seen can include other channels and does not establish this.
        if 'adaptive_support_seen' in row:
            table_history_observed = True
            table_history |= bool(row['adaptive_support_seen'])
        unloaded = all(force < 8. for force in row.get('hand_support_N', [float('inf')]))
        protected_stable_duration = protected_stable_duration + dt if stable and unloaded else 0.
        clean_stable_duration = clean_stable_duration + dt if stable and unloaded and table_history else 0.
        max_stable = max(max_stable, stable_duration)
        if stable_duration >= 2. - 1e-6 and first_stable_2s is None:
            first_stable_2s = row['elapsed_s']
    return dict(
        measured_duration_s=times[-1], samples=len(rows),
        person_peak_force_N=max(row['person_contact_N'] for row in rows),
        bottle_person_peak_force_N=max(row['bottle_person_contact_N'] for row in rows),
        person_env_sampled_impulse_Ns=rows[-1]['person_impulse_Ns'],
        bottle_person_env_sampled_impulse_Ns=rows[-1].get('bottle_person_impulse_Ns'),
        person_control_sample_integral_Ns=person_integral,
        bottle_person_control_sample_integral_Ns=bottle_integral,
        impulse_definition='Env cumulative impulse and control sample integral are sampled F*control_dt sums, not substep-resolved collision impulses.',
        protected_recovery=(protected_stable_duration >= 2.-1e-6
                            and not any(row['failure'] or row['unsafe_seen'] or row['person_contact_N'] > 0.
                                        or row['bottle_person_contact_N'] > 0. for row in rows)),
        protected_final_stable_s=protected_stable_duration,
        protected_recovery_definition='Primary outcome: final continuous2s body/feet kinematic stability and each hand<8N; no failure, unsafe flag or measured person/bottle-person force>0 anywhere. Table support is not required.',
        support_task_clean=(clean_stable_duration >= 2.-1e-6 and table_history
                        and not any(row['failure'] or row['unsafe_seen'] or row['person_contact_N'] > 0.
                                    or row['bottle_person_contact_N'] > 0. for row in rows)),
        clean_recovery=(clean_stable_duration >= 2.-1e-6 and table_history
                        and not any(row['failure'] or row['unsafe_seen'] or row['person_contact_N'] > 0.
                                    or row['bottle_person_contact_N'] > 0. for row in rows)),
        clean_final_stable_s=clean_stable_duration,
        true_table_support_history=table_history if table_history_observed else None,
        clean_recovery_definition='At end: consecutive2s kinematic standing with each hand support<8N, after a same table hand>12N for>=.12s or native tabletop adaptive_support_seen; no failure, unsafe flag, or measured person/bottle-person force>0 anywhere in trial.',
        chair_max_displacement_m=max(norm([a-b for a, b in zip(row['chair_root13'][:3], chair0[:3])]) for row in rows),
        chair_final_displacement_m=norm([a-b for a, b in zip(rows[-1]['chair_root13'][:3], chair0[:3])]),
        chair_max_tilt_from_world_up_deg=max(tilt_deg(row['chair_root13']) for row in rows),
        chair_initial_tilt_from_world_up_deg=tilt_deg(chair0),
        first_failure_s=next((row['elapsed_s'] for row in rows if row['failure']), None),
        fall_seen=any(row['fall_seen'] for row in rows),
        unsafe_seen=any(row['unsafe_seen'] for row in rows),
        native_success_seen=any(row['success'] for row in rows),
        maximum_native_standing_s=max(row['standing_s'] for row in rows),
        independent_kinematic_stable_max_s=max_stable,
        independent_kinematic_stable_2s=first_stable_2s is not None,
        independent_kinematic_recovery_time_s=first_stable_2s,
        recovery_time_definition='first completion of consecutive2s: .70<rootz<.88m, torso<10deg, linear speed<.08m/s, angular speed<.20rad/s, each foot>20N, no failure/unsafe; table support allowed. Native task success is separate.',
        observed_objects_only=['dynamic human', 'bottles', 'dynamic chair'],
        damage_inferred=False)


def analyze_trial(directory):
    directory = Path(directory)
    report = json.loads((directory / 'trial_report.json').read_text())
    if report['status'] != 'completed':
        raise ValueError('Trial not completed: ' + str(directory))
    for filename, key in (('initial_state.json', 'initial_state_sha256'), ('physical_trace.jsonl', 'raw_trace_sha256')):
        actual_sha = hashlib.sha256((directory / filename).read_bytes()).hexdigest()
        if actual_sha != report[key]:
            raise ValueError('Recorded file hash mismatch: ' + filename)
    if report.get('video'):
        mapping = [json.loads(line) for line in Path(report['frame_mapping']).read_text().splitlines()]
        if len(mapping) != report['frames'] or any(row['frame'] != i for i, row in enumerate(mapping)):
            raise ValueError('Video frame mapping is incomplete')
        for pathkey, hashkey in (('video', 'video_sha256'), ('frame_mapping', 'frame_mapping_sha256')):
            if hashlib.sha256(Path(report[pathkey]).read_bytes()).hexdigest() != report[hashkey]:
                raise ValueError('Video artifact hash mismatch')
    initial = json.loads((directory / 'initial_state.json').read_text())
    rows = [json.loads(line) for line in (directory / 'physical_trace.jsonl').read_text().splitlines() if line.strip()]
    metrics = summarize(rows, initial)
    if any('floor_velocity_attribute_m_s' not in row for row in rows):
        raise ValueError('Missing actual applied floor velocity trace')
    floor_sequence = [[row['elapsed_s'], row['floor_velocity_attribute_m_s']] for row in rows]
    # Hash actual applied values at every recorded time, not just schedule input.
    metrics['applied_floor_sequence_sha256'] = hashlib.sha256(json.dumps(floor_sequence, allow_nan=False, separators=(',', ':')).encode()).hexdigest()
    metrics['applied_floor_sequence_samples'] = len(floor_sequence)
    metrics['wall_clock_record'] = report.get('wall_clock', report.get('wall_clock_timing'))
    metrics['wall_clock_recorded'] = metrics['wall_clock_record'] is not None
    metrics['wall_clock_missing_is_not_estimated'] = True
    if report.get('video'):
        metrics['per_frame_wall_clock_recorded'] = bool(mapping) and all(any(key in row for key in ('wall_time_utc', 'wall_clock_utc', 'wall_clock_s', 'wall_elapsed_s', 'wall_clock_elapsed_s')) for row in mapping)
    else:
        metrics['per_frame_wall_clock_recorded'] = None
    return report, initial, metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trials', nargs='+')
    p.add_argument('--output', required=True)
    p.add_argument('--initial_tolerance', type=float, default=1e-7)
    args = p.parse_args()
    if not 0 <= args.initial_tolerance <= 1e-5:
        p.error('Initial tolerance must be0..1e-5')
    trials = []
    groups = {}
    for directory in args.trials:
        report, initial, metrics = analyze_trial(directory)
        index = len(trials)
        trials.append(dict(directory=str(Path(directory).resolve()), label=report['label'],
                           case=report['case'], checkpoint_sha256=report['checkpoint_sha256'],
                           source=report['training_metadata']['source'], metrics=metrics,
                           controller_intervention=report.get('controller_intervention'),
                           video=report.get('video'), frame_mapping=report.get('frame_mapping')))
        groups.setdefault(report['case']['id'], []).append((index, report, initial, metrics))
    audits = []
    for case_id, group in groups.items():
        reference_index, reference, initial, reference_metrics = group[0]
        reasons = []
        max_error = 0.
        if len(group) < 2:
            reasons.append('Only one trial; no paired comparison')
        if len({item[1]['label'] for item in group}) != len(group):
            reasons.append('Duplicate comparison label in case')
        for _, report, actual, metrics in group:
            for key in ('source', 'controller_configuration'):
                if key not in reference['training_metadata'] or key not in report['training_metadata']:
                    reasons.append('Missing training metadata: ' + key)
                elif reference['training_metadata'][key] != report['training_metadata'][key]:
                    reasons.append('Mismatch: training ' + key)
            if reference_metrics['applied_floor_sequence_sha256'] != metrics['applied_floor_sequence_sha256']:
                reasons.append('Mismatch: actual per-step applied floor velocity/time sequence')
            for key in ('case', 'initialization', 'evaluation_rsi_enabled', 'input_sha256', 'physics', 'rendering_enabled', 'render_profile'):
                if reference.get(key) != report.get(key):
                    reasons.append('Mismatch: ' + key)
            if reference.get('visual_scene_sha256') != report.get('visual_scene_sha256'):
                reasons.append('Mismatch: visual scene')
            if report['initial_restore_audit'].get('schema') != 'observable49s_cold_reset':
                reasons.append('Not native observable49 cold reset')
            try:
                error = max_difference(initial, actual)
                max_error = max(max_error, error)
                if error > args.initial_tolerance:
                    reasons.append('Actual initial state differs beyond tolerance')
            except ValueError as exc:
                reasons.append(str(exc))
        audits.append(dict(case=case_id, trial_indices=[item[0] for item in group],
                           fair_physical_pairing=not reasons, reasons=sorted(set(reasons)),
                           initial_max_absolute_error=max_error, initial_tolerance=args.initial_tolerance,
                           controller_interventions=[item[1].get('controller_intervention') for item in group],
                           expected_controller_intervention_difference_allowed=True,
                           physical_or_environment_source_difference_allowed=False,
                           source49_exact_solver_restore_claimed=False))
    result = dict(schema='saferobot.paired_protection_analysis.v1', trials=trials, pairing_audits=audits,
                  all_pairs_pass=bool(audits) and all(a['fair_physical_pairing'] for a in audits),
                  missing_values_are_not_zero=True, broader_robustness_claimed=False)
    Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(output=args.output, all_pairs_pass=result['all_pairs_pass'], trials=len(trials))))


if __name__ == '__main__':
    main()
