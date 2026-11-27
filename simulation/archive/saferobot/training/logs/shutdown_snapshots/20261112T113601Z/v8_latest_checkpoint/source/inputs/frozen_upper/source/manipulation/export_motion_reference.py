#!/usr/bin/env python3
"""Export the exact validated stage0 teacher samples, without synthesizing motion.

The staging NPZ preserves recorded fields. It is deliberately not advertised as
a complete AGILE MotionData clip: full-body poses/velocities were not recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


# Units/frame semantics are explicit for every exported field.
FIELDS = {
    'step': ('control-step index', 'episode', 'Recorded post-step control index.'),
    'time_s': ('s', 'episode clock', 'Actual simulation timestamps; first sample is after the first control step.'),
    'phase': ('phase label', 'collector plan', 'Recorded settle/pregrasp/approach/close/lift labels, not newly inferred phases.'),
    'holding': ('boolean', 'collector plan', 'True only for a planned pose plateau; runtime success may occur while still lifting.'),
    'root_state_w': ('m, dimensionless WXYZ, m/s, rad/s', 'world', 'Root-link position/quaternion followed by root centre-of-mass linear/angular velocity.'),
    'joint_pos': ('rad', 'named USD joint coordinates', 'Measured 43 joint angles in joint_names order.'),
    'joint_vel': ('rad/s', 'named USD joint coordinates', 'Measured 43 joint velocities in joint_names order.'),
    'upper_target': ('rad', 'named motor joint coordinates', 'Actual 31 upper position-motor targets after integral compensation.'),
    'upper_nominal_target': ('rad', 'named motor joint coordinates', 'Recorded 31 nominal upper/IK targets before the arm integral bias.'),
    'applied_torque': ('N m', 'named motor joint axes', 'Isaac implicit-actuator clipped PD torque estimate; not a measured full contact wrench.'),
    'action': ('mixed dimensionless raw action coordinates', 'exact saved action-manager mapping', 'Pre-action 31 upper affine inputs plus four normalized base commands; upper raw actions are not assumed bounded by one.'),
    'policy_observation': ('mixed; exact schema in saved env YAML', 'exact saved actor observation mapping', 'Actual pre-action 173-wide actor observations; keep the single environment dimension.'),
    'bottle_pose_w': ('m and dimensionless WXYZ', 'world', 'Measured assigned left/right bottle root-link poses.'),
    'bottle_lin_vel_w': ('m/s', 'world axes', 'Measured assigned left/right bottle linear velocities.'),
    'bottle_ang_vel_w': ('rad/s', 'world axes', 'Measured assigned left/right bottle angular velocities.'),
    'bottle_in_palm': ('m', 'each measured hand-palm actor frame', 'Recorded measured bottle centre relative to its assigned palm.'),
    'palm_pose_w': ('m and dimensionless WXYZ', 'world', 'Measured left/right hand-palm actor poses; only two robot bodies, not the full 46-body motion.'),
    'palm_orientation_error_degrees': ('degrees', 'desired upright world-hand orientation', 'Recorded actual palm orientation tracking errors.'),
    'assigned_finger_forces_w': ('N', 'world axes', 'Filtered normal-contact vectors, hand order left/right and digit order thumb/index/middle; not full tangential friction wrenches.'),
    'robot_table_forces_w': ('N', 'world axes', 'Filtered per-body normal-contact vectors against the table, in robot_table_contact_body_order.'),
    'grasp_flags': ('boolean', 'assigned left/right bottle contacts', 'Recorded thumb AND at least one opposing-finger contact predicate.'),
    'table_support': ('boolean', 'assigned left/right bottle-to-table contacts', 'Recorded physical tabletop-support contact predicate.'),
    'controller_grasp_offsets_palm_m': ('m', 'each hand-palm actor frame', 'Recorded controller-only grasp reference; the after-close latch does not create a physical attachment.'),
    'joint_servo_bias_rad': ('rad', '14 named arm motor coordinates', 'Recorded upper controller integral state, not newly generated joint motion.'),
    'base_tilt_deg': ('degrees', 'gravity versus root upright axis', 'Recorded physical root tilt.'),
    'runtime_task_condition': ('boolean', 'stage0 physical predicate', 'Recorded per-step dual contact, upright, lifted and unsupported condition.'),
    'runtime_task_success_stable_s': ('s', 'stage0 continuous success clock', 'Recorded runtime accumulation; do not inherit as a reset success timer.'),
    'runtime_success_triggered': ('boolean', 'predeclared stage0 endpoint', 'Recorded runtime termination event, not a post-hoc relabel.'),
}


def export(report_path, output_prefix):
    from pretrain_bc import validate_demonstration
    from train_task import sha256
    from play_task import load_saved_yaml
    validated = validate_demonstration(report_path)
    report = validated['report']
    if report['demonstration_scope'] != 'stage0_grasp_lift' or report['full_delivery_success']:
        raise ValueError('Expected the actual stage0-only teacher demonstration')
    output_prefix = output_prefix.expanduser().resolve()
    npz_path = output_prefix.with_suffix('.npz')
    manifest_path = output_prefix.with_suffix('.manifest.json')
    if npz_path.exists() or manifest_path.exists():raise FileExistsError('Preserve an existing reference; select a new output prefix')
    trace_path = validated['paths']['trace']
    source_hash_before = sha256(trace_path)
    report_hash_before = sha256(validated['report_path'])
    source = np.load(trace_path, allow_pickle=False)
    arrays = {key: source[key].copy() for key in FIELDS}
    frame_count = len(arrays['step'])
    if frame_count != report['steps']:raise ValueError('Trace length differs from its validated report')
    for name, value in arrays.items():
        if len(value) != frame_count:raise ValueError(f'Incorrect frame count in {name}')
        if value.dtype.kind in 'fc' and not np.isfinite(value).all():raise ValueError(f'Nonfinite primary motion data in {name}')
    dt = float(report['control_dt'])
    if not np.allclose(np.diff(arrays['time_s']), dt, atol=1.e-10, rtol=1.e-10):
        raise ValueError('Actual timestamps are not uniformly sampled at the recorded control dt')
    arrays['fps'] = np.asarray(1. / dt, dtype=np.float64)
    field_manifest = {}
    for name, value in arrays.items():
        if name == 'fps':
            units, frame, meaning = 'frames/s', 'sampling metadata', 'Reciprocal of the source control_dt; no resampling or new motion samples.'
            origin = 'validated report control_dt'
        else:
            units, frame, meaning = FIELDS[name]
            origin = f'trace.npz:{name}, all original samples in original order'
        field_manifest[name] = dict(shape=list(value.shape), dtype=str(value.dtype), units=units,
            coordinate_frame=frame, source=origin, semantics=meaning,
            array_bytes_sha256=hashlib.sha256(value.tobytes(order='C')).hexdigest())
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **arrays)
    with np.load(npz_path, allow_pickle=False) as check:
        for name in FIELDS:
            if check[name].dtype != source[name].dtype or not np.array_equal(check[name], source[name]):
                raise ValueError(f'Export changed the recorded data field {name}')
    env = load_saved_yaml(validated['paths']['env'])
    asset = Path(env['scene']['robot']['spawn']['usd_path'])
    loader = Path(__file__).resolve().parents[1] / 'vendor/WBC-AGILE/agile/common/motion_data.py'
    required = ['fps', 'joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w']
    manifest = dict(schema_version=1, scope='stage0_grasp_lift_only', frame_count=frame_count,
        source_role='real physical teacher; frozen AGILE legs and contact-feedback upper motors',
        learned_upper_policy=False, full_delivery_success=False,
        output_npz=str(npz_path), output_npz_sha256=sha256(npz_path), fields=field_manifest,
        source_report=dict(path=str(validated['report_path']), sha256=report_hash_before, demonstration_eligible=True),
        source_trace=dict(path=str(trace_path), sha256=source_hash_before),
        source_env_config=dict(path=str(validated['paths']['env']), sha256=sha256(validated['paths']['env'])),
        source_plan=dict(path=report['rollout_plan_file'], sha256=report['rollout_plan_sha256']),
        source_repositories=report['repositories'],
        sampling=dict(control_dt_s=dt, fps=1. / dt, first_timestamp_s=float(arrays['time_s'][0]),
            last_timestamp_s=float(arrays['time_s'][-1]), original_control_steps=[int(arrays['step'][0]), int(arrays['step'][-1])],
            resampled=False, interpolated=False, padded=False, generated_motion_samples=0),
        quaternion_order='wxyz', joint_names=report['joint_names'], upper_joint_order=report['upper_joint_order'],
        arm_integral_joint_order=report['joint_servo_integral']['joint_names'],
        action_term_order=report['action_term_order'],
        action_mapping_sha256=report['action_mapping_sha256'], observation_mapping_sha256=report['observation_mapping_sha256'],
        object_order=['left assigned bottle', 'right assigned bottle'], digit_order=['thumb', 'index', 'middle'],
        robot_table_contact_body_order=report['robot_table_contact_body_order'],
        robot_asset=dict(path=str(asset), root_layer_sha256=sha256(asset), variants=env['scene']['robot']['spawn']['variants']),
        runtime_endpoint=dict(step=report['runtime_success_step'], time_s=report['runtime_success_time_s'],
            continuous_success_s=report['runtime_success_continuous_seconds']),
        agile_motion_data=dict(loader_source=str(loader), loader_source_sha256=sha256(loader), directly_loadable=False,
            required_keys=required, missing_keys=[key for key in required if key not in arrays],
            required_next_adapter='Use the exact named official USD joint frames and root pose to generate all 46 body poses by FK, then explicitly derive or recollect body velocities. Record these as derived fields and supply named joint/body remaps; do not silently pad them.'),
        unavailable_from_this_record=['Full46 body poses and velocities', 'Measured foot contact forces/flags',
            'Actual lower12 policy outputs and lower12 motor targets', 'Exact lower83 pre-action observations/internal previous-action history',
            'Full tangential friction/contact wrenches', 'Successful carried walking, destination placement, or a full delivery trajectory'],
        intended_uses=['Exact replay/animation reference of the recorded grasp/lift subskill',
            'Named-joint and object-aware reference rewards or RSI after a separate adapter and physical validation',
            'Actual pre-action observation/action pairs for the already-validated stage0 BC contract'],
        prohibitions=['Do not extend or relabel this clip as carried walking or full delivery',
            'Do not treat an animated replay or FK-derived body pose as a newly simulated successful policy',
            'Do not feed this staging NPZ directly to AGILE MotionData while its required body fields are absent'])
    if sha256(trace_path) != source_hash_before or sha256(validated['report_path']) != report_hash_before:
        raise RuntimeError('Source changed during read-only export')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest_path, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output-prefix', type=Path, required=True)
    args = parser.parse_args()
    path, manifest = export(args.report, args.output_prefix)
    print(json.dumps(dict(manifest=str(path), npz=manifest['output_npz'], frames=manifest['frame_count'],
        fps=manifest['sampling']['fps'], directly_agile_loadable=False, full_delivery_success=False)))


if __name__ == '__main__':main()
