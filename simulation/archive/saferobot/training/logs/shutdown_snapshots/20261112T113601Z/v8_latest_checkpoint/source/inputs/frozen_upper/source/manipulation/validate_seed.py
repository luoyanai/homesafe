#!/usr/bin/env python3
"""Validate eight upper-body seed phases with a free G1 and frozen AGILE legs.

Run with training/run_python.sh. This executes real joint motor targets and
records physical contacts; it never attaches bottles or writes root/object
states. The place phase returns to the initial desk positions. Navigation and
complete delivery are outside this standing manipulation validation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

PHASE_NAMES = ('pregrasp', 'approach', 'close', 'lift', 'carry', 'place', 'release', 'retreat')
TRAINING_DIR = Path(__file__).resolve().parents[1]


def load_seed(path):
    from manipulation.joint_mapping import VELOCITY_HEIGHT_UPPER_31
    payload = json.loads(path.read_text())
    phases = payload['phases']
    if tuple(phase['name'] for phase in phases) != PHASE_NAMES:
        raise ValueError(f'Expected these eight phases in order: {PHASE_NAMES}')
    names = set(VELOCITY_HEIGHT_UPPER_31)
    for phase in phases:
        if set(phase['upper_targets_rad']) != names:
            raise ValueError(f'{phase["name"]}: seed must contain all 31 named upper joints')
        if phase['duration_s'] <= 0:
            raise ValueError('Seed phase duration must be positive')
    return payload


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def smoothstep(fraction):
    value = min(max(float(fraction), 0.), 1.)
    return value * value * (3. - 2. * value)


def rotation_wxyz(quaternion):
    """Column-vector rotation matrix, independent of Isaac's runtime."""
    import numpy as np
    w, x, y, z = np.asarray(quaternion, dtype=float)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def world_phase_goals(seed, bottle_positions, heading_rotation):
    """Anchor both assigned bottle centres, then apply seed phase displacements."""
    import numpy as np
    approach = next(p for p in seed['phases'] if p['name'] == 'approach')
    initial = np.asarray(bottle_positions)
    return {phase['name']: np.stack([
        initial[index] + heading_rotation @ (
            np.asarray(phase['grasp_targets_pelvis_m'][side]) -
            np.asarray(approach['grasp_targets_pelvis_m'][side]))
        for index, side in enumerate(('left', 'right'))]) for phase in seed['phases']}


def estimate_latched_grasp(records, control_dt, stable_seconds=.5, maximum_std_m=.003):
    """Measure a controller reference after sustained real opposing contact.

    This returns local frame data only; no simulator state or constraint is
    changed. A supported bottle during close is not considered a lifted bottle.
    """
    import numpy as np
    from manipulation.grasp_frames import normalize_grasp_offsets
    count = max(1, int(np.ceil(stable_seconds / control_dt - 1.e-9)))
    samples = [item for item in records if item['phase'] == 'close' and item['holding']][-count:]
    if len(samples) < count:
        raise ValueError(f'Latch requires {count} complete close-hold samples')
    if not np.asarray([item['grasp_flags'] for item in samples]).all():
        raise ValueError('Latch requires both assigned-bottle opposing-contact flags throughout the hold')
    local = np.asarray([item['bottle_in_palm'] for item in samples])
    mean, std = local.mean(axis=0), local.std(axis=0)
    if (std > maximum_std_m).any():
        raise ValueError(f'Latch local bottle centre is not stable: std={std.tolist()}')
    return dict(grasp_offsets_palm_m=normalize_grasp_offsets(dict(zip(('left', 'right'), mean))),
                sample_count=count, stable_seconds=count * control_dt,
                measured_local_mean_m=mean.tolist(), measured_local_std_m=std.tolist(),
                source_time_window_s=[samples[0]['time_s'], samples[-1]['time_s']],
                opposing_contacts_valid_throughout=True,
                bottle_positions_world_m=samples[-1]['bottle_pose_w'][:, :3].tolist())


def stage0_success_condition(record, baseline_z, minimum_lift=.10, minimum_up_cos=.94):
    """The training stage's real dual-grasp/lift predicate, without resetting."""
    import numpy as np
    pose = record['bottle_pose_w']
    up_cos = 1. - 2. * (pose[:, 4] ** 2 + pose[:, 5] ** 2)
    return bool(np.asarray(record['grasp_flags']).all()
                and not np.asarray(record['table_support']).any()
                and (pose[:, 2] > np.asarray(baseline_z) + minimum_lift).all()
                and (up_cos > minimum_up_cos).all())


def validate(args, simulation_app):
    seed = load_seed(args.seed_file)
    planned_phases = seed['phases'][:PHASE_NAMES.index(args.stop_after) + 1]
    planned_names = [phase['name'] for phase in planned_phases]
    termination_rule = args.lift_stop_rule if args.stop_after == 'lift' else 'planned_duration'
    output = args.output_dir or TRAINING_DIR / 'logs' / 'seed_validation' / datetime.now().strftime('%Y-%m-%d_%H-%M-%S-%f')
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / 'report.json'
    trace_path = output / 'trace.npz'
    report = dict(status='initializing', started_utc=datetime.now(timezone.utc).isoformat(),
                  schema_version=3, observation_timing='pre_action',
                  demonstration_scope='stage0_grasp_lift' if args.stop_after == 'lift' else 'standing_pick_place',
                  scope=('stage0_grasp_lift: free-base dual contact grasp and lift, no carry/navigation/delivery.' if args.stop_after == 'lift'
                         else 'standing_pick_place: free-base grasp/lift/carry/place-back, no navigation or opposite-side delivery.'),
                  requested_stop_after=args.stop_after, planned_phases=planned_names,
                  termination_rule=termination_rule, runtime_success_triggered=False,
                  execution_stopped_as_planned=False,
                  seed_file=str(args.seed_file), seed_sha256=hashlib.sha256(args.seed_file.read_bytes()).hexdigest(),
                  seed_status=seed.get('status'), num_envs=1,
                  world_ik_enabled=args.world_ik, ik_update_interval_control_steps=args.ik_interval,
                  latch_grasp_frame_after_close_requested=args.latch_grasp_frame_after_close,
                  intervention=dict(root_pose_writes=False, bottle_pose_writes=False, grasp_attachments=False,
                                    external_root_forces=False, seeded_joint_state_writes=False,
                                    lower_policy_weights_frozen=True),
                  demonstration_eligible=False, full_delivery_success=False,
                  phase_summaries=[], errors=[])
    write_json(report_path, report)
    env = None
    media = None
    records = []
    started = time.monotonic()
    completed = []
    failed = False
    stopped = False
    runtime_success_triggered = False
    runtime_success_seconds = 0.
    runtime_success_count = 0
    step = 0
    try:
        from train_task import capture_sources, check_sources_unchanged, load_task_configs, runtime_report, sha256
        from play_task import canonical_config_json, load_saved_yaml
        snapshot_dir = output / 'source'
        capture_sources(snapshot_dir)
        seed_snapshot = snapshot_dir / 'inputs' / 'validation_seed.json'
        seed_snapshot.parent.mkdir(exist_ok=True)
        seed_snapshot.write_bytes(args.seed_file.read_bytes())
        manifest_path = snapshot_dir / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['validation_seed'] = dict(original_path=str(args.seed_file), snapshot_path='inputs/validation_seed.json',
                                           sha256=sha256(seed_snapshot), usage='motor target and grasp-frame input; no seed joint-state writes')
        write_json(manifest_path, manifest)
        report.update(seed_snapshot_file=str(seed_snapshot), seed_snapshot_sha256=sha256(seed_snapshot))
        import gymnasium as gym
        import numpy as np
        import torch
        import agile.isaaclab_extras.monkey_patches  # noqa: F401
        from isaaclab.utils.math import quat_apply, quat_apply_inverse
        from isaaclab.utils.io import dump_yaml
        from dual_bottle import mdp
        from manipulation.joint_mapping import ARMS_14, control_partition
        from isaaclab.sensors import ContactSensorCfg
        from manipulation.kinematics import StandardG1Kinematics
        from manipulation.rewards import assigned_bottle_grasp_flags
        from manipulation.feedback import ApproachBottleTracker, CartesianPI, JointServoIntegral
        from manipulation.grasp_frames import normalize_grasp_offsets, seed_grasp_offsets
        from manipulation.media import RenderMediaRecorder
        cfg, agent_cfg = load_task_configs(args, play=True)
        report.update(task=args.task, repositories=runtime_report(args, 'seed_validation')['repositories'])
        # Reset only to the task's normal initial state. The seed enters through
        # motor actions; even if a training seed environment variable is set,
        # its joint-state reset hook must not teleport the validator's arms.
        cfg.upper_init_seed = {}
        cfg.events.reset_upper_seed = None
        cfg.terminations.success = None
        cfg.task_final_phase = 2 if args.stop_after == 'lift' else 5
        cfg.grasp_offsets_palm_m = seed_grasp_offsets(seed)
        report['grasp_offsets_palm_m'] = cfg.grasp_offsets_palm_m
        plan = dict(schema_version=3, demonstration_scope=report['demonstration_scope'],
                    requested_stop_after=args.stop_after, planned_phases=planned_names,
                    training_stage=int(cfg.stage), task_final_phase=cfg.task_final_phase,
                    minimum_lift_m=.10 if args.stop_after == 'lift' else .15,
                    minimum_hold_s=.5 if args.stop_after == 'lift' else 1.,
                    termination_rule=termination_rule,
                    success_condition=dict(assigned_bottle_opposing_contacts_both=True,
                        minimum_lift_above_training_rest_z_m=.10, minimum_bottle_up_cos=.94,
                        both_bottles_without_table_support=True, continuous_duration_s=.5,
                        training_mdp_success_required=termination_rule == 'on_task_success',
                        pose_plateau_required=termination_rule == 'planned_duration'),
                    maximum_lift_duration_s=next(p['duration_s'] for p in planned_phases if p['name'] == 'lift') * args.time_scale + args.hold_seconds,
                    controller_strategy=dict(world_ik=args.world_ik, cartesian_feedback=args.cartesian_feedback,
                        joint_servo_integral=args.joint_servo_integral,
                        latch_grasp_frame_after_close=args.latch_grasp_frame_after_close,
                        mdp_observation_frame_fixed=True))
        plan_path = output / 'rollout_plan.json'
        write_json(plan_path, plan)
        report.update(rollout_plan_file=str(plan_path), rollout_plan_sha256=sha256(plan_path),
                      training_stage=plan['training_stage'], task_final_phase=plan['task_final_phase'])
        total = args.settle_seconds + sum(p['duration_s'] * args.time_scale + args.hold_seconds for p in planned_phases)
        total += max(0., args.carry_hold_seconds - args.hold_seconds) + 2. * max(0., args.release_hold_seconds - args.hold_seconds)
        cfg.episode_length_s = total + 5.
        cfg.task_scope = report['scope']
        if args.camera_eye is not None:cfg.viewer.eye = tuple(args.camera_eye)
        if args.camera_lookat is not None:cfg.viewer.lookat = tuple(args.camera_lookat)
        if args.render_resolution is not None:cfg.viewer.resolution = tuple(args.render_resolution)
        if cfg.scene.robot.spawn.articulation_props.fix_root_link:
            raise ValueError('Validator requires a free articulation root')
        if cfg.scene.robot.spawn.rigid_props.disable_gravity:
            raise ValueError('Validator requires physical gravity')
        # A separate single-body sensor per link preserves filtered force
        # matrices. Isaac's multi-body contact filters do not provide reliable
        # many-to-many body attribution. Sensors observe contacts only.
        kin = StandardG1Kinematics(cfg.scene.robot.spawn.usd_path, grasp_offsets=cfg.grasp_offsets_palm_m)
        table_sensor_names = []
        table_body_names = []
        for index, (body, path) in enumerate(sorted(kin.paths.items())):
            name = f'validate_table_contact_{index}'
            relative_path = path[len(kin.robot_path):]
            setattr(cfg.scene, name, ContactSensorCfg(
                prim_path='{ENV_REGEX_NS}/Robot' + relative_path,
                update_period=0., history_length=1,
                filter_prim_paths_expr=['{ENV_REGEX_NS}/Desk/geometry/mesh']))
            table_sensor_names.append(name)
            table_body_names.append(body)
        env_config_path = output / 'env.yaml'
        agent_config_path = output / 'agent.yaml'
        dump_yaml(str(env_config_path), cfg)
        dump_yaml(str(agent_config_path), agent_cfg)
        saved_env = load_saved_yaml(env_config_path)
        action_mapping = saved_env['actions']
        mapping_json = canonical_config_json(action_mapping)
        observation_json = canonical_config_json(saved_env['observations'])
        report.update(source_snapshot=str(snapshot_dir), env_config_file=str(env_config_path),
                      agent_config_file=str(agent_config_path), action_mapping_sha256=hashlib.sha256(mapping_json.encode()).hexdigest(),
                      observation_mapping_sha256=hashlib.sha256(observation_json.encode()).hexdigest(),
                      source_manifest_sha256=sha256(snapshot_dir / 'manifest.json'),
                      env_config_sha256=sha256(env_config_path), agent_config_sha256=sha256(agent_config_path))
        check_sources_unchanged(snapshot_dir)
        render_enabled = args.video or args.capture_success
        env = gym.make(args.task, cfg=cfg, render_mode='rgb_array' if render_enabled else None)
        raw = env.unwrapped
        robot = raw.scene['robot']
        groups = control_partition(robot.joint_names)
        manager = raw.action_manager
        upper = manager.get_term('upper_body_joint_pos')
        lower = manager.get_term('lower_body_joint_pos')
        if set(upper._joint_names) != set(groups['upper_names']) or set(lower._joint_names) != set(groups['lower_names']):
            raise ValueError('Actual action terms do not match the official 31 upper + 12 leg joint partition')
        if upper.cfg.clip is not None:
            raise ValueError('Upper action clipping prevents exact seed motor targets')
        lower._policy.eval()
        for parameter in lower._policy.parameters():
            parameter.requires_grad_(False)
        action_slices = {}
        cursor = 0
        for name, dimension in zip(manager.active_terms, manager.action_term_dim):
            action_slices[name] = slice(cursor, cursor + dimension)
            cursor += dimension
        if lower.action_dim != 4 or upper.action_dim != 31 or cursor != 35:
            raise ValueError('Expected 31 upper motor residuals + 4 normalized WBC commands')
        actions = torch.zeros((1, cursor), device=raw.device)
        # Config's normalized lower command maps zero to v=0, yaw-rate=0,
        # height=.70 m; teacher computes moving leg motor targets normally.
        actions[:, action_slices['lower_body_joint_pos']] = actions.new_tensor([0., 0., 0., (args.lower_height - .70) / .02])
        obs, _ = env.reset(seed=args.seed)
        if render_enabled:
            media = RenderMediaRecorder(output / 'media', raw.step_dt, video=args.video,
                                        every=args.video_every, capture_success=args.capture_success)
            # Initialize the live camera without advancing physics or controls.
            env.render()
            for _ in range(3):
                raw.sim.render()
                env.render()
            report['rendering'] = dict(enabled=True, source='live Isaac env.render rgb_array',
                learned_upper_policy=False, warmup_renders_without_physics=3,
                resolution=list(cfg.viewer.resolution), camera_eye=list(cfg.viewer.eye),
                camera_lookat=list(cfg.viewer.lookat), video=args.video,
                capture_success=args.capture_success or args.video)
        initial_bottles = torch.stack([raw.scene[f'bottle_{s}'].data.root_pos_w for s in ('left', 'right')], 1).clone()
        palm_ids = mdp._state(raw)['palm_ids']
        report.update(status='running', control_dt_s=raw.step_dt, control_dt=raw.step_dt, action_dimension=cursor,
                      observation_dimension=raw.obs_buf['policy'].shape[-1],
                      joint_names=list(robot.joint_names), upper_joint_order=list(upper._joint_names),
                      lower_joint_order=list(lower._joint_names), lower_height_command_m=args.lower_height,
                      official_hand_actuators={name: {'stiffness': str(act.cfg.stiffness), 'damping': str(act.cfg.damping),
                                                     'effort_limit_sim': str(act.cfg.effort_limit_sim)}
                                               for name, act in robot.actuators.items() if 'hand' in name},
                      action_scale=as_list(upper._scale), action_offset=as_list(upper._offset),
                      actual_start_root_state_w=as_list(robot.data.root_state_w),
                      initial_bottle_positions_w=as_list(initial_bottles),
                      robot_table_contact_body_order=table_body_names)
        training_lift_baseline_z = np.full(2, cfg.bottle_rest_z) + raw.scene.env_origins[0, 2].item()
        report.update(upper_joint_hard_limits=as_list(robot.data.joint_pos_limits[0, upper._joint_ids]),
                      upper_joint_soft_limits=as_list(robot.data.soft_joint_pos_limits[0, upper._joint_ids]),
                      joint_effort_limits=as_list(robot.data.joint_effort_limits[0]),
                      action_term_order=list(manager.active_terms),
                      lower_command_internal_clamp=[-1., 1.], upper_raw_action_clipping=False)
        check_sources_unchanged(snapshot_dir)
        write_json(report_path, report)
        ik_log = []
        last_ik_joints = None
        last_ik_success = np.full(2, -1, dtype=np.int8)
        last_ik_error = np.full(2, np.nan)
        last_corrected_goal = np.full((2, 3), np.nan)
        bottle_tracker = None
        tracking_phase_anchor = np.full((2, 3), np.nan)
        world_orientation = np.eye(3)
        upper_lookup = {name: index for index, name in enumerate(upper._joint_names)}
        arm_indices = [robot.joint_names.index(name) for name in ARMS_14]
        arm_upper_indices = [upper_lookup[name] for name in ARMS_14]
        arm_hard_limits = robot.data.joint_pos_limits[0, arm_indices].cpu().numpy()
        arm_effort_limits = robot.data.joint_effort_limits[0, arm_indices].cpu().numpy()
        joint_integral = JointServoIntegral(ARMS_14, arm_hard_limits[:, 0], arm_hard_limits[:, 1],
            ki=args.joint_integral_ki, bias_limit_rad=args.joint_integral_limit,
            rate_limit_rad_s=args.joint_integral_rate)
        joint_servo_log = []
        feedback = CartesianPI(kp=args.feedback_kp, ki=args.feedback_ki,
                               integral_limit_m=args.feedback_integral_limit,
                               correction_limit_m=args.feedback_correction_limit)
        report['cartesian_feedback'] = dict(enabled=args.cartesian_feedback, **feedback.parameters())
        report['joint_servo_integral'] = dict(enabled=args.joint_servo_integral, **joint_integral.parameters())
        report['filtered_contact_force_semantics'] = 'Filtered normal contact forces confirm touching/opposition; their vector sum is not the full friction/contact wrench.'
        report['controller_grasp_offsets_initial_palm_m'] = seed_grasp_offsets(seed)
        report['mdp_observation_grasp_offsets_fixed_palm_m'] = seed_grasp_offsets(seed)
        report['actual_grasp_position_semantics'] = 'Controller frame; fixed MDP observation frame is recorded separately.'
        report['approach_bottle_tracking'] = dict(enabled=args.approach_bottle_tracking,
            phases=['approach', 'close'], speed_limit_m_s=args.bottle_tracking_speed,
            maximum_shift_m=.05, maximum_height_shift_m=.02, minimum_up_cos=.95,
            requires_table_support=True, stable_contact_lock_s=.30,
            placement_target='original table positions; lift starts at locked contact centres')

        def controller_grasp_positions():
            palm_position = robot.data.body_pos_w[:, palm_ids]
            palm_rotation = robot.data.body_quat_w[:, palm_ids]
            offset = palm_position.new_tensor([[kin.grasp_offset(side).tolist() for side in ('left', 'right')]])
            return palm_position + quat_apply(palm_rotation, offset)

        def capture_media(record, success=False):
            if media is not None and media.needs_frame(record['step'], success):
                media.capture(env.render(), record, success)

        def snapshot(phase, holding, target, nominal_target, observation, reward, world_goal):
            _, pos, quat, lin, ang, grasp, forces, _ = mdp.tensors(raw)
            controller_grasp = controller_grasp_positions()
            flags = assigned_bottle_grasp_flags(forces)
            palm_pos = robot.data.body_pos_w[:, palm_ids]
            palm_quat = robot.data.body_quat_w[:, palm_ids]
            local_bottle = quat_apply_inverse(palm_quat, pos - palm_pos)
            actual_palm_rotations = np.stack([rotation_wxyz(q) for q in palm_quat[0].cpu().numpy()])
            cosine = (np.trace(world_orientation.T @ actual_palm_rotations, axis1=-2, axis2=-1) - 1.) / 2.
            orientation_error_degrees = np.rad2deg(np.arccos(cosine.clip(-1., 1.)))
            named_target = dict(zip(upper._joint_names, target[0].tolist()))
            target_root = target.new_tensor(np.stack([kin.grasp_pose(side, named_target)[:3, 3]
                                                      for side in ('left', 'right')])[None])
            target_world = robot.data.root_pos_w[:, None, :] + quat_apply(robot.data.root_quat_w[:, None, :].expand(-1, 2, -1), target_root)
            actual_joints = dict(zip(robot.joint_names, robot.data.joint_pos[0].tolist()))
            actual_fk_root = target.new_tensor(np.stack([kin.grasp_pose(side, actual_joints)[:3, 3]
                                                         for side in ('left', 'right')])[None])
            actual_fk_world = robot.data.root_pos_w[:, None, :] + quat_apply(robot.data.root_quat_w[:, None, :].expand(-1, 2, -1), actual_fk_root)
            table_forces = torch.stack([raw.scene[name].data.force_matrix_w.sum(dim=(1, 2))
                                        for name in table_sensor_names], 1)
            all_motor_targets = torch.empty_like(robot.data.joint_pos[0])
            all_motor_targets[upper._joint_ids] = target[0]
            all_motor_targets[lower._joint_ids] = lower.processed_actions[0]
            actual_base_command = actions.new_tensor([[0., 0., 0., args.lower_height]])
            actual_lower_input = lower._compose_policy_input(actual_base_command, observation['agile_policy'])
            record = dict(step=step, time_s=step * raw.step_dt, phase=phase, holding=holding,
                          root_state_w=as_array(robot.data.root_state_w[0]),
                          joint_pos=as_array(robot.data.joint_pos[0]),
                          joint_vel=as_array(robot.data.joint_vel[0]),
                          applied_torque=as_array(robot.data.applied_torque[0]),
                          upper_target=as_array(target[0]), upper_nominal_target=as_array(nominal_target[0]), action=as_array(actions),
                          lower_motor_target_rad=as_array(lower.processed_actions[0]),
                          lower_policy_raw_action=as_array(lower.raw_actions[0]),
                          lower_policy_input_pre_action=as_array(actual_lower_input),
                          all_motor_target_rad=as_array(all_motor_targets),
                          actual_lower_base_command=as_array(actual_base_command[0]),
                          policy_observation=as_array(observation['policy']),
                          bottle_pose_w=as_array(torch.cat((pos[0], quat[0]), -1)),
                          bottle_lin_vel_w=as_array(lin[0]), bottle_ang_vel_w=as_array(ang[0]),
                          bottle_in_palm=as_array(local_bottle[0]),
                          palm_pose_w=as_array(torch.cat((palm_pos[0], palm_quat[0]), -1)),
                          desired_palm_orientation_matrix_w=world_orientation.copy(),
                          palm_orientation_error_degrees=orientation_error_degrees,
                          actual_grasp_pos_w=as_array(controller_grasp[0]),
                          controller_grasp_pos_w=as_array(controller_grasp[0]),
                          mdp_observation_grasp_pos_w=as_array(grasp[0]),
                          controller_grasp_offsets_palm_m=np.asarray([kin.grasp_offset(side) for side in ('left', 'right')]),
                          motor_target_grasp_pelvis_m=as_array(target_root[0]),
                          motor_target_grasp_pos_w=as_array(target_world[0]),
                          motor_grasp_tracking_error_m=as_array(torch.linalg.vector_norm(controller_grasp[0] - target_world[0], dim=-1)),
                          actual_joint_fk_grasp_pos_w=as_array(actual_fk_world[0]),
                          measured_body_vs_actual_joint_fk_error_m=as_array(torch.linalg.vector_norm(controller_grasp[0] - actual_fk_world[0], dim=-1)),
                          upper_motor_joint_tracking_error_rad=as_array(target[0] - robot.data.joint_pos[0, upper._joint_ids]),
                          requested_grasp_target_world=as_array(target_world[0]) if world_goal is None else np.asarray(world_goal).copy(),
                          latest_ik_success=last_ik_success.copy(), latest_ik_position_error_m=last_ik_error.copy(),
                          corrected_ik_grasp_target_world=last_corrected_goal.copy(),
                          cartesian_feedback_error_m=feedback.error.copy(),
                          cartesian_feedback_integral_m=feedback.integral.copy(),
                          cartesian_feedback_correction_m=feedback.correction.copy(),
                          joint_servo_bias_rad=joint_integral.bias.copy(),
                          joint_servo_nominal_error_rad=joint_integral.error.copy(),
                          joint_servo_torque_blocked=joint_integral.torque_blocked.copy(),
                          joint_servo_hard_limit_clipped=joint_integral.hard_limit_clipped.copy(),
                          tracked_bottle_target_world=np.full((2, 3), np.nan) if bottle_tracker is None else bottle_tracker.centers.copy(),
                          bottle_tracking_locked=np.zeros(2, dtype=bool) if bottle_tracker is None else bottle_tracker.locked.copy(),
                          assigned_finger_forces_w=as_array(forces[0]),
                          robot_table_forces_w=as_array(table_forces[0]),
                          grasp_flags=as_array(flags[0]), table_support=as_array(mdp.table_support(raw)[0]),
                          grasp_error_m=as_array(torch.linalg.vector_norm(controller_grasp[0] - pos[0], dim=-1)),
                          mdp_observation_grasp_error_m=as_array(torch.linalg.vector_norm(grasp[0] - pos[0], dim=-1)),
                          base_tilt_deg=float(torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[0, 2]).clamp(-1, 1))).item()),
                          runtime_task_condition=False, runtime_task_success_stable_s=0.,
                          runtime_success_triggered=False,
                          reward=float(reward[0].item()))
            records.append(record)

        def tick(phase, target, holding=False, world_goal=None):
            nonlocal step, failed, stopped, last_ik_joints, last_ik_success, last_ik_error, last_corrected_goal
            nonlocal runtime_success_triggered, runtime_success_seconds, runtime_success_count
            if not simulation_app.is_running() or (args.max_steps and step >= args.max_steps):
                stopped = True
                return False
            if args.approach_bottle_tracking and phase in ('approach', 'close'):
                _, positions, quaternions, velocities, _, _, forces, _ = mdp.tensors(raw)
                quats = quaternions[0].cpu().numpy()
                up_cos = 1. - 2. * (quats[:, 1] ** 2 + quats[:, 2] ** 2)
                bottle_tracker.update(positions[0].cpu().numpy(), velocities[0].cpu().numpy(), up_cos,
                    assigned_bottle_grasp_flags(forces)[0].cpu().numpy(), mdp.table_support(raw)[0].cpu().numpy(), raw.step_dt)
                world_goal = np.asarray(world_goal) + bottle_tracker.centers - tracking_phase_anchor
            ik_updated = False
            if args.world_ik and world_goal is not None:
                if last_ik_joints is None or step % args.ik_interval == 0:
                    ik_updated = True
                    root_position = robot.data.root_pos_w[0].cpu().numpy()
                    root_rotation = rotation_wxyz(robot.data.root_quat_w[0].cpu().numpy())
                    actual = dict(zip(robot.joint_names, robot.data.joint_pos[0].tolist()))
                    corrected_goal = np.asarray(world_goal).copy()
                    if args.cartesian_feedback:
                        measured_grasp = controller_grasp_positions()[0].cpu().numpy()
                        corrected_goal = feedback.update(world_goal, measured_grasp, raw.step_dt * args.ik_interval)
                    last_corrected_goal = corrected_goal.copy()
                    last_ik_joints = {}
                    last_ik_success = np.zeros(2, dtype=np.int8)
                    last_ik_error = np.zeros(2)
                    for index, side in enumerate(('left', 'right')):
                        desired_local = root_rotation.T @ (corrected_goal[index] - root_position)
                        result = kin.solve_arm(side, desired_local, seed=actual,
                            desired_rotation=root_rotation.T @ world_orientation, max_nfev=args.ik_max_nfev)
                        actual.update(result.joints)
                        last_ik_joints.update(result.joints)
                        last_ik_success[index] = int(result.success)
                        last_ik_error[index] = result.position_error_m
                        ik_log.append(dict(step=step, phase=phase, side=side,
                            requested_grasp_world_m=world_goal[index].tolist(),
                            corrected_ik_grasp_world_m=corrected_goal[index].tolist(),
                            feedback_integral_m=feedback.integral[index].tolist(),
                            requested_grasp_pelvis_m=desired_local.tolist(), result=result.as_dict()))
                    if args.cartesian_feedback:feedback.reject_unreachable(last_ik_success)
                target = target.clone()
                for name, value in last_ik_joints.items():target[0, upper_lookup[name]] = value
            nominal_target = target.clone()
            if args.joint_servo_integral and world_goal is not None:
                if ik_updated:
                    nominal_arm = target[0, arm_upper_indices].cpu().numpy()
                    measured_arm = robot.data.joint_pos[0, arm_indices].cpu().numpy()
                    torque = robot.data.applied_torque[0, arm_indices].cpu().numpy()
                    joint_integral.update(nominal_arm, measured_arm, raw.step_dt * args.ik_interval,
                        applied_torque=torque, effort_limits=arm_effort_limits,
                        enabled=np.repeat(last_ik_success.astype(bool), 7))
                    joint_servo_log.append(dict(step=step, phase=phase, nominal_arm_rad=nominal_arm.tolist(),
                        actual_arm_rad=measured_arm.tolist(), bias_rad=joint_integral.bias.tolist(),
                        nominal_error_rad=joint_integral.error.tolist(),
                        torque_saturation_blocks=joint_integral.torque_blocked.tolist(),
                        hard_limit_clipped=joint_integral.hard_limit_clipped.tolist()))
                target[0, arm_upper_indices] = target.new_tensor(joint_integral.command)
            raw_upper = (target - upper._offset) / upper._scale
            actions[:, action_slices['upper_body_joint_pos']] = raw_upper
            # The observation saved beside action is the pre-action observation.
            before = {name: raw.obs_buf[name].clone() for name in ('policy', 'agile_policy')}
            obs, reward, terminated, truncated, _ = env.step(actions)
            step += 1
            if bool((terminated | truncated).any().item()):
                # ManagerBasedRLEnv already auto-resets a terminated environment.
                # Exclude that post-reset state from physical trajectory evidence.
                failed = True
                report['errors'].append(dict(step=step, phase=phase, terminated=as_list(terminated),
                                             truncated=as_list(truncated), reason='environment terminated; post-auto-reset state excluded'))
                return False
            snapshot(phase, holding, target, nominal_target, before, reward, world_goal)
            if termination_rule == 'on_task_success' and phase == 'lift':
                condition = stage0_success_condition(records[-1], training_lift_baseline_z)
                runtime_success_seconds = runtime_success_seconds + raw.step_dt if condition else 0.
                runtime_success_count = runtime_success_count + 1 if condition else 0
                training_success = bool(mdp.success(raw)[0].item())
                records[-1]['runtime_task_condition'] = condition
                records[-1]['runtime_task_success_stable_s'] = runtime_success_seconds
                if runtime_success_seconds >= .5 - 1.e-9 and training_success:
                    runtime_success_triggered = True
                    records[-1]['runtime_success_triggered'] = True
                    report.update(runtime_success_triggered=True, runtime_success_step=step,
                        runtime_success_time_s=step * raw.step_dt,
                        runtime_success_window_start_step=step - runtime_success_count + 1,
                        runtime_success_continuous_steps=runtime_success_count,
                        runtime_success_continuous_seconds=runtime_success_seconds,
                        runtime_training_mdp_success=True,
                        runtime_success_during_pose_plateau=holding)
                    print('SEED_TASK_SUCCESS', json.dumps(dict(step=step, simulated_seconds=step * raw.step_dt,
                          continuous_seconds=runtime_success_seconds, during_pose_plateau=holding)), flush=True)
                    capture_media(records[-1], success=True)
                    return False
            capture_media(records[-1])
            if step == 1 or step % args.info_interval == 0:
                last = records[-1]
                print('SEED_STEP', json.dumps(dict(step=step, phase=phase, base_tilt_deg=last['base_tilt_deg'],
                      pelvis_z_m=float(last['root_state_w'][2]), grasp_flags=last['grasp_flags'].tolist(),
                      bottle_z_m=last['bottle_pose_w'][:, 2].tolist())), flush=True)
            return True

        with torch.inference_mode():
            target = robot.data.joint_pos[:, upper._joint_ids].clone()
            for _ in range(round(args.settle_seconds / raw.step_dt)):
                if not tick('settle', target, holding=True):
                    break
            if not (failed or stopped):
                report['settled_root_state_w'] = as_list(robot.data.root_state_w)
                report['settled_bottle_positions_w'] = as_list(torch.stack([raw.scene[f'bottle_{s}'].data.root_pos_w for s in ('left', 'right')], 1))
                report['seed_base_height_difference_m'] = float(robot.data.root_pos_w[0, 2].item() - seed['assumed_base_height_m'])
                report['settled_table_support_flags'] = as_list(mdp.table_support(raw))
                rotation = rotation_wxyz(robot.data.root_quat_w[0].cpu().numpy())
                yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
                world_orientation = np.array([[np.cos(yaw), -np.sin(yaw), 0.], [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
                world_goals = world_phase_goals(seed, np.asarray(report['settled_bottle_positions_w'])[0], world_orientation)
                bottle_tracker = ApproachBottleTracker(np.asarray(report['settled_bottle_positions_w'])[0],
                                                       speed_limit_m_s=args.bottle_tracking_speed)
                previous_world = mdp.tensors(raw)[5][0].cpu().numpy().copy()
                report['world_phase_goals_m'] = {name: value.tolist() for name, value in world_goals.items()}
            for phase in planned_phases:
                if failed or stopped or runtime_success_triggered:
                    break
                start_index = len(records)
                previous = target.clone()
                desired = target.new_tensor([[phase['upper_targets_rad'][name] for name in upper._joint_names]])
                desired_world = world_goals[phase['name']]
                tracking_phase_anchor = bottle_tracker.centers.copy()
                count = max(1, round(phase['duration_s'] * args.time_scale / raw.step_dt))
                for index in range(count):
                    blend = smoothstep((index + 1) / count)
                    target = previous + blend * (desired - previous)
                    world_goal = previous_world + blend * (desired_world - previous_world)
                    if not tick(phase['name'], target, world_goal=world_goal):
                        break
                hold = args.hold_seconds
                if phase['name'] == 'carry':hold = max(hold, args.carry_hold_seconds)
                if phase['name'] in ('release', 'retreat'):hold = max(hold, args.release_hold_seconds)
                for _ in range(round(hold / raw.step_dt)):
                    if failed or stopped or runtime_success_triggered or not tick(phase['name'], desired, holding=True, world_goal=desired_world):
                        break
                if not (failed or stopped):completed.append(phase['name'])
                previous_world = desired_world.copy()
                if args.approach_bottle_tracking and phase['name'] in ('approach', 'close'):
                    previous_world += bottle_tracker.centers - tracking_phase_anchor
                    if phase['name'] == 'approach':world_goals['close'] = bottle_tracker.centers.copy()
                    if phase['name'] == 'close':
                        world_goals['lift'] += bottle_tracker.centers - bottle_tracker.anchor
                        report['locked_lift_start_centers_world_m'] = bottle_tracker.centers.tolist()
                if args.latch_grasp_frame_after_close and phase['name'] == 'close' and not (failed or stopped):
                    try:
                        latch = estimate_latched_grasp(records, raw.step_dt, args.latch_stable_seconds, args.latch_max_std)
                        previous_offsets = normalize_grasp_offsets(kin.grasp_offsets)
                        kin.grasp_offsets = normalize_grasp_offsets(latch['grasp_offsets_palm_m'])
                        measured_centers = mdp.tensors(raw)[1][0].cpu().numpy().copy()
                        original_centers = np.asarray(report['settled_bottle_positions_w'])[0]
                        previous_goals = {name: world_goals[name].copy() for name in ('lift', 'carry')}
                        for name in ('lift', 'carry'):
                            world_goals[name] = measured_centers + (previous_goals[name] - original_centers)
                        previous_world = measured_centers.copy()
                        last_ik_joints = None
                        report['grasp_frame_latch'] = dict(**latch, step=step, time_s=step * raw.step_dt,
                            previous_controller_offsets_palm_m=previous_offsets,
                            controller_only=True, mdp_observation_frame_changed=False,
                            creates_physics_constraint=False, retains_cartesian_pi_integral=True,
                            pi_integral_at_latch_m=feedback.integral.tolist(),
                            retains_joint_servo_integral=True,
                            joint_servo_bias_at_latch_rad=joint_integral.bias.tolist(),
                            trajectory_anchor_world_m=measured_centers.tolist(),
                            previous_world_goals_m={name: value.tolist() for name, value in previous_goals.items()},
                            latched_world_goals_m={name: world_goals[name].tolist() for name in ('lift', 'carry')})
                    except ValueError as error:
                        failed = True
                        report['errors'].append(dict(step=step, phase='close', reason='grasp-frame latch rejected', detail=str(error)))
                segment = records[start_index:]
                report['phase_summaries'].append(summarize_phase(phase['name'], segment))
                write_json(report_path, report)

        report.update(status='failed_physical_rollout' if failed else 'stopped' if stopped else 'completed_unverified_rollout',
                      completed_seed_phases=completed, completed_phases=completed,
                      steps=step, simulated_seconds=step * raw.step_dt)
        report['controller_grasp_offsets_final_palm_m'] = normalize_grasp_offsets(kin.grasp_offsets)
        if records:
            report.update(assess_rollout(records, initial_bottles[0].cpu().numpy(), raw.step_dt, completed,
                                         table_body_names=table_body_names, stop_after=args.stop_after))
            if termination_rule == 'on_task_success':
                report['scope_checks']['runtime_training_task_success_triggered'] = runtime_success_triggered
                passed = all(report['scope_checks'].values())
                report['manipulation_subskill_checks_passed'] = passed
                report['demonstration_eligible'] = passed
            hard = robot.data.joint_pos_limits[0, upper._joint_ids].cpu().numpy()
            soft = robot.data.soft_joint_pos_limits[0, upper._joint_ids].cpu().numpy()
            targets = np.asarray([r['upper_target'] for r in records])
            report['upper_hard_limit_violation'] = bool(((targets < hard[:, 0] - 1.e-5) | (targets > hard[:, 1] + 1.e-5)).any())
            report['upper_soft_limit_violation'] = bool(((targets < soft[:, 0] - 1.e-5) | (targets > soft[:, 1] + 1.e-5)).any())
            if report['upper_hard_limit_violation']:report['demonstration_eligible'] = False
            if report['demonstration_eligible']:
                report['status'] = 'completed'
                report['execution_stopped_as_planned'] = True
                if not runtime_success_triggered:capture_media(records[-1], success=True)
            arrays = {key: np.asarray([item[key] for item in records]) for key in records[0]}
            np.savez_compressed(trace_path, **arrays)
            report['trace'] = str(trace_path)
            report['trace_file'] = str(trace_path)
            report['trace_sha256'] = sha256(trace_path)
            report['trace_shapes'] = {name: list(value.shape) for name, value in arrays.items()}
            report['training_use'] = ('Candidate standing manipulation reference only; review contact and base stability before imitation.'
                                      if report['demonstration_eligible'] else 'Failure/diagnostic rollout; do not label as a successful expert demonstration.')
        if ik_log:
            write_json(output / 'ik_updates.json', ik_log)
            report['ik_diagnostics'] = dict(updates_file=str(output / 'ik_updates.json'),
                solves=len(ik_log), successful_solves=sum(int(item['result']['success']) for item in ik_log),
                maximum_position_error_m=max(item['result']['position_error_m'] for item in ik_log))
        if joint_servo_log:
            write_json(output / 'joint_servo_updates.json', joint_servo_log)
            report['joint_servo_update_file'] = str(output / 'joint_servo_updates.json')
    except BaseException as error:
        report.update(status='error', exception=repr(error), steps=step)
        raise
    finally:
        report['wall_seconds'] = time.monotonic() - started
        if media is not None:
            media.close()
            report['media'] = media.summary()
        write_json(report_path, report)
        if env is not None:env.close()
        print('SEED_REPORT', str(report_path), flush=True)


def as_array(value):
    return value.detach().cpu().numpy().copy()


def as_list(value):
    return as_array(value).tolist() if hasattr(value, 'detach') else value


def summarize_phase(name, records):
    import numpy as np
    if not records:return dict(phase=name, recorded_steps=0)
    held = [r for r in records if r['holding']] or records
    relative = np.asarray([r['bottle_in_palm'] for r in held])
    drift = np.linalg.norm(relative - relative[0], axis=-1).max(axis=0)
    return dict(phase=name, recorded_steps=len(records),
                end_bottle_pose_w=records[-1]['bottle_pose_w'].tolist(),
                final_grasp_flags=records[-1]['grasp_flags'].tolist(),
                final_table_support=records[-1]['table_support'].tolist(),
                final_grasp_error_m=records[-1]['grasp_error_m'].tolist(),
                final_motor_grasp_tracking_error_m=records[-1]['motor_grasp_tracking_error_m'].tolist(),
                final_palm_orientation_error_degrees=records[-1]['palm_orientation_error_degrees'].tolist(),
                final_actual_grasp_pos_w=records[-1]['actual_grasp_pos_w'].tolist(),
                final_motor_target_grasp_pos_w=records[-1]['motor_target_grasp_pos_w'].tolist(),
                final_measured_body_vs_actual_joint_fk_error_m=records[-1]['measured_body_vs_actual_joint_fk_error_m'].tolist(),
                final_requested_grasp_target_world=records[-1]['requested_grasp_target_world'].tolist(),
                final_actual_to_requested_world_grasp_error_m=np.linalg.norm(records[-1]['actual_grasp_pos_w'] - records[-1]['requested_grasp_target_world'], axis=-1).tolist(),
                maximum_measured_body_vs_actual_joint_fk_error_m=np.asarray([r['measured_body_vs_actual_joint_fk_error_m'] for r in records]).max(axis=0).tolist(),
                final_ik_success=records[-1]['latest_ik_success'].tolist(),
                hold_maximum_bottle_drift_in_palm_m=drift.tolist(),
                maximum_base_tilt_deg=max(r['base_tilt_deg'] for r in records),
                maximum_robot_table_contact_force_n=float(np.linalg.norm(np.asarray([r['robot_table_forces_w'] for r in records]), axis=-1).max()),
                maximum_finger_contact_force_n=np.linalg.norm(np.asarray([r['assigned_finger_forces_w'] for r in records]), axis=-1).max(axis=0).tolist())


def assess_rollout(records, initial_positions, control_dt, completed, table_body_names=None, stop_after='retreat'):
    """Conservative, sustained physical checks; never labels full delivery."""
    import numpy as np
    lift = [r for r in records if r['phase'] in ('lift', 'carry')]
    carry_hold = [r for r in records if r['phase'] == 'carry' and r['holding']]
    final_hold = [r for r in records if r['phase'] == 'retreat' and r['holding']]
    def upright(record, minimum_up=.95):
        q = record['bottle_pose_w'][:, 3:]
        return (1. - 2. * (q[:, 1] ** 2 + q[:, 2] ** 2) > minimum_up).all()
    lift_threshold = .10 if stop_after == 'lift' else .15
    lifted = [bool(r['grasp_flags'].all() and upright(r, .94 if stop_after == 'lift' else .95)
                   and not r['table_support'].any()
                   and ((r['bottle_pose_w'][:, 2] - initial_positions[:, 2]) >= lift_threshold).all()) for r in lift]
    carry_valid = [bool(r['grasp_flags'].all() and upright(r) and not r['table_support'].any()
                        and (r['bottle_pose_w'][:, 2] - .1075 >= .94).all()) for r in carry_hold]
    placed = []
    for r in final_hold:
        pose = r['bottle_pose_w'];q = pose[:, 3:]
        up_cos = 1. - 2. * (q[:, 1] ** 2 + q[:, 2] ** 2)
        placed.append(bool((np.linalg.norm(pose[:, :2] - initial_positions[:, :2], axis=-1) < .07).all()
                           and (abs(pose[:, 2] - initial_positions[:, 2]) < .025).all()
                           and (np.linalg.norm(r['bottle_lin_vel_w'], axis=-1) < .04).all()
                           and (np.linalg.norm(r['bottle_ang_vel_w'], axis=-1) < .3).all()
                           and (up_cos > .95).all() and not r['grasp_flags'].any() and r['table_support'].all()))
    def sustained(values, seconds):
        longest = current = 0
        for value in values:
            current = current + 1 if value else 0
            longest = max(longest, current)
        return longest * control_dt >= seconds - 1.e-6
    def terminal_sustained(values, seconds):
        count = int(np.ceil((seconds - 1.e-9) / control_dt))
        return len(values) >= count and all(values[-count:])
    base_stable = max(r['base_tilt_deg'] for r in records) < 55. and min(r['root_state_w'][2] for r in records) > .45
    table_force = max(np.linalg.norm(r['robot_table_forces_w'], axis=-1).max() for r in records)
    table_peaks = np.linalg.norm(np.asarray([r['robot_table_forces_w'] for r in records]), axis=-1).max(axis=0)
    body_names = table_body_names or [str(index) for index in range(len(table_peaks))]
    forbidden = [index for index, name in enumerate(body_names) if 'hand' not in name and 'ankle' not in name]
    forbidden_peak = float(table_peaks[forbidden].max()) if forbidden else 0.
    action_magnitude = float(max(np.max(np.abs(r['action'])) for r in records))
    expected_phases = PHASE_NAMES[:PHASE_NAMES.index(stop_after) + 1]
    checks = dict(all_planned_phases_completed=tuple(completed) == expected_phases,
                  dual_contact_upright_lift_no_table_support=(terminal_sustained(lifted, .5) if stop_after == 'lift' else sustained(lifted, 1.)),
                  no_forbidden_nonhand_nonankle_table_contact_over_40n=forbidden_peak <= 40.,
                  free_base_within_task_fall_limits=bool(base_stable))
    if stop_after == 'retreat':
        checks.update(raised_dual_contact_carry_for_2s=sustained(carry_valid, 2.),
                      released_stationary_table_supported_for_2s=sustained(placed, 2.))
    passed = all(checks.values())
    return dict(physical_checks=checks, scope_checks=checks, manipulation_subskill_checks_passed=passed,
                scope_thresholds=dict(lift_m=lift_threshold, lift_hold_s=.5 if stop_after == 'lift' else 1.,
                                      minimum_bottle_up_cos=.94 if stop_after == 'lift' else .95,
                                      base_fall_tilt_deg=55., minimum_base_height_m=.45,
                                      forbidden_table_contact_n=40., allowed_table_contact_names_contain=['hand', 'ankle']),
                demonstration_eligible=passed, full_delivery_success=False,
                compatible_with_normalized_policy_action_range=action_magnitude <= 1.0001,
                maximum_raw_action_magnitude=action_magnitude,
                maximum_robot_table_contact_force_n=float(table_force),
                maximum_forbidden_robot_table_contact_force_n=forbidden_peak,
                robot_table_contact_peaks_n=dict(zip(body_names, map(float, table_peaks))),
                base_horizontal_displacement_m=float(np.linalg.norm(records[-1]['root_state_w'][:2] - records[0]['root_state_w'][:2])),
                maximum_base_tilt_deg=max(r['base_tilt_deg'] for r in records),
                minimum_base_height_m=float(min(r['root_state_w'][2] for r in records)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', default='SafeRobot-DualBottleLift-G1-v0')
    parser.add_argument('--seed-file', type=Path, default=Path(__file__).with_name('standard_grasp_seed.json'))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--settle-seconds', type=float, default=2.)
    parser.add_argument('--time-scale', type=float, default=1.)
    parser.add_argument('--hold-seconds', type=float, default=1.)
    parser.add_argument('--carry-hold-seconds', type=float, default=2.)
    parser.add_argument('--release-hold-seconds', type=float, default=2.)
    parser.add_argument('--lower-height', type=float, default=.70)
    parser.add_argument('--stop-after', choices=('lift', 'retreat'), default='retreat',
                        help='Predeclare a stage0 grasp/lift demonstration or the complete standing pick/place-back validation.')
    parser.add_argument('--lift-stop-rule', choices=('on_task_success', 'planned_duration'), default='on_task_success',
                        help='For a declared lift scope, stop during execution as soon as training success holds for 0.5 s, or reproduce the old full-duration endpoint.')
    parser.add_argument('--max-steps', type=int, default=0, help='Optional short diagnostic cut-off; zero executes every phase.')
    parser.add_argument('--info-interval', type=int, default=50)
    parser.add_argument('--video', action='store_true', help='Record actual Isaac env.render frames, with physical-state JSONL alongside.')
    parser.add_argument('--video-every', type=int, default=1, help='Record every N control steps; playback FPS follows simulation time.')
    parser.add_argument('--capture-success', action='store_true', help='Capture the actual rendered frame at the runtime success step (also included with --video).')
    parser.add_argument('--render-resolution', nargs=2, type=int, metavar=('WIDTH', 'HEIGHT'))
    parser.add_argument('--camera-eye', nargs=3, type=float)
    parser.add_argument('--camera-lookat', nargs=3, type=float)
    parser.add_argument('--world-ik', action='store_true', help='Recompute arm motor targets from live free-root pose and fixed world grasp trajectories.')
    parser.add_argument('--ik-interval', type=int, default=5)
    parser.add_argument('--ik-max-nfev', type=int, default=120)
    parser.add_argument('--cartesian-feedback', action='store_true', help='Use bounded measured-palm PI compensation on the world IK motor references.')
    parser.add_argument('--feedback-kp', type=float, default=.25)
    parser.add_argument('--feedback-ki', type=float, default=.8)
    parser.add_argument('--feedback-integral-limit', type=float, default=.06)
    parser.add_argument('--feedback-correction-limit', type=float, default=.08)
    parser.add_argument('--joint-servo-integral', action='store_true',
                        help='Independently compensate the 14 arm joint tracking errors using bounded motor-position bias.')
    parser.add_argument('--joint-integral-ki', type=float, default=1.)
    parser.add_argument('--joint-integral-limit', type=float, default=.15)
    parser.add_argument('--joint-integral-rate', type=float, default=.10)
    parser.add_argument('--approach-bottle-tracking', action='store_true',
                        help='Optionally track slowly moving tabletop bottle centres during approach/close, then lock the lift trajectory.')
    parser.add_argument('--bottle-tracking-speed', type=float, default=.015)
    parser.add_argument('--latch-grasp-frame-after-close', action='store_true',
                        help='After stable real bimanual contact, measure controller-only palm offsets and anchor the lift/carry trajectory to the actual bottles.')
    parser.add_argument('--latch-stable-seconds', type=float, default=.5)
    parser.add_argument('--latch-max-std', type=float, default=.003)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.num_envs = 1
    args.stage = 0
    args.seed_file = args.seed_file.expanduser().resolve(strict=True)
    if not .68 <= args.lower_height <= .72:parser.error('--lower-height must lie in [.68,.72]')
    if min(args.time_scale, args.info_interval) <= 0 or min(args.settle_seconds, args.hold_seconds, args.carry_hold_seconds, args.release_hold_seconds, args.max_steps) < 0:
        parser.error('Durations and step limit must be nonnegative; time scale/info interval must be positive')
    if min(args.ik_interval, args.ik_max_nfev) < 1:parser.error('IK interval and iteration limit must be positive')
    if args.video_every < 1:parser.error('--video-every must be positive')
    if args.render_resolution is not None and any(value <= 0 or value % 2 for value in args.render_resolution):
        parser.error('Render width and height must be positive even numbers for the video codec')
    if args.cartesian_feedback and not args.world_ik:parser.error('--cartesian-feedback requires --world-ik')
    if args.joint_servo_integral and not args.world_ik:parser.error('--joint-servo-integral requires --world-ik')
    if args.joint_servo_integral and args.cartesian_feedback:
        parser.error('Test joint-servo integral and Cartesian PI independently; select only one outer compensation loop')
    if min(args.joint_integral_ki, args.joint_integral_limit, args.joint_integral_rate) < 0:
        parser.error('Joint integral gain, bound and rate must be nonnegative')
    if args.approach_bottle_tracking and not args.world_ik:parser.error('--approach-bottle-tracking requires --world-ik')
    if args.latch_grasp_frame_after_close and not args.world_ik:parser.error('--latch-grasp-frame-after-close requires --world-ik')
    if args.latch_grasp_frame_after_close and args.approach_bottle_tracking:
        parser.error('Test latch and approach tracking independently; select only one for this validation')
    if min(args.latch_stable_seconds, args.latch_max_std) <= 0:parser.error('Latch duration and stability bound must be positive')
    if args.bottle_tracking_speed <= 0:parser.error('--bottle-tracking-speed must be positive')
    if min(args.feedback_kp, args.feedback_ki, args.feedback_integral_limit, args.feedback_correction_limit) < 0:
        parser.error('Feedback gains and bounds must be nonnegative')
    if args.video or args.capture_success:args.enable_cameras = True
    launcher = AppLauncher(args)
    try:validate(args, launcher.app)
    finally:launcher.app.close()


if __name__ == '__main__':main()
