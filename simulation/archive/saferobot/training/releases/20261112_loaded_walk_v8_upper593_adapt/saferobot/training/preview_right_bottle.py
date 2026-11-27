#!/usr/bin/env python3
"""Native right-bottle evaluation, with explicit baseline/policy labels.

This separate process never learns or modifies a training process.  Every
measurement is copied before automatic reset; video frames index that trace.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

TRAINING_DIR = Path(__file__).resolve().parent
TASKS = ("Saferobot-RightBottle-Pick-v0", "Saferobot-RightBottle-PickCarry-v0",
         "Saferobot-RightBottle-PickLoadedWalk-v0")
LEFT_HIP_SENSOR = 'diagnostic_left_hip_contact'
LEFT_HIP_FILTER_LINKS = (
    'left_wrist_roll_link', 'left_wrist_pitch_link', 'left_wrist_yaw_link',
    'left_hand/left_hand_thumb_1_link', 'left_hand/left_hand_thumb_2_link',
    'left_hand/left_hand_palm_link',
)


def validate_grasp_depths_mm(values, num_envs):
    """Broadcast one physical probe depth, or require one per environment."""
    if values is None:
        return None
    if len(values) not in (1, num_envs) or any(not math.isfinite(v) or not 0. <= v <= 10. for v in values):
        raise ValueError('--diagnostic_grasp_depths_mm requires one or num_envs finite values in [0, 10] mm')
    return list(values) * num_envs if len(values) == 1 else list(values)


def grasp_depth_offsets(values, num_envs, device='cpu'):
    """Pick49/SAT-grounded palm-local normal; changes goals, never poses."""
    import torch
    depths = validate_grasp_depths_mm(values, num_envs)
    normal = torch.tensor((.3725, .9100, -.1820), device=device)
    normal = normal / normal.norm()
    nominal = normal.new_tensor((.125, .040, 0.))
    offsets = nominal - torch.tensor(depths, device=device)[:, None] * .001 * normal
    return depths, offsets, normal


def install_grasp_depth_probe(raw, args):
    """Override only the instance's reset-time pregrasp goal, preserving its latch."""
    values = getattr(args, 'diagnostic_grasp_depths_mm', None)
    if values is None:
        return None
    import torch
    controller = raw.right_controller
    depths, offsets, normal = grasp_depth_offsets(values, raw.num_envs, raw.device)
    if not torch.allclose(controller.nominal_offset, offsets.new_tensor((.125, .040, 0.))):
        raise ValueError('Depth probe requires the verified nominal grasp offset (.125, .040, 0)')
    if controller.grasp_latched.any():
        raise ValueError('Depth probe must be installed at natural start before the physical grasp latch')
    original_reset = controller.reset

    def apply_goal(env_ids=None):
        before = physical_buffers(raw)
        ids = slice(None) if env_ids is None else env_ids
        controller.active_grasp_offset[ids] = offsets[ids]
        assert_render_unchanged(raw, before)

    def reset_with_probe(env_ids=None):
        original_reset(env_ids)
        apply_goal(env_ids)

    controller.reset = reset_with_probe
    apply_goal()  # The controller's initial reset already ran during gym.make.
    args.diagnostic_grasp_depths_mm = depths
    args.diagnostic_cfg_diff['pregrasp_depth_goal_override'] = {
        'mode': 'explicit_diagnostic_goal_probe', 'per_env_depth_mm': depths,
        'nominal_offset_palm_local_m': [.125, .040, 0.],
        'normal_palm_local_unit': normal.cpu().tolist(),
        'normal_provenance': 'Pick49 actual palm pose / SAT normal (.3725, .9100, -.1820), normalized',
        'per_env_pregrasp_offset_palm_local_m': offsets.cpu().tolist(),
        'formula': 'nominal_offset - depth_mm/1000 * normal_palm_local_unit',
        'effect': 'Move the commanded palm goal bottleward before closure; no physical pose writes',
        'latch_behavior': 'Original controller captures the REAL measured palm-to-bottle offset once closure allows latching',
        'trained_policy_control_goal_modified': bool(args.checkpoint),
        'unmodified_checkpoint_evaluation': False,
        'applied_after_checkpoint_config_validation': bool(args.checkpoint),
        'physical_buffers_unchanged_on_every_goal_application': True,
        'frozen_source_or_manifest_modified': False,
    }
    return original_reset


def add_left_hip_diagnostic(cfg, args):
    """Attach a passive evaluation sensor only after saved config validation."""
    args.diagnostic_cfg_diff = {}
    if not getattr(args, LEFT_HIP_SENSOR, False):
        return
    from isaaclab.sensors import ContactSensorCfg
    if getattr(cfg.scene, LEFT_HIP_SENSOR, None) is not None:
        raise ValueError('Diagnostic sensor name already exists in task configuration')
    sensor = ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Robot/left_hip_roll_link',
        update_period=0., history_length=1, debug_vis=False,
        filter_prim_paths_expr=['{ENV_REGEX_NS}/Robot/'+link for link in LEFT_HIP_FILTER_LINKS])
    setattr(cfg.scene, LEFT_HIP_SENSOR, sensor)
    args.diagnostic_cfg_diff = {
        'enabled': True, 'added_scene_sensor': LEFT_HIP_SENSOR,
        'sensor_cfg': {'class_type': 'isaaclab.sensors.ContactSensor',
            **{name: getattr(sensor, name) for name in ('prim_path', 'update_period',
                'history_length', 'debug_vis', 'filter_prim_paths_expr')}},
        'applied_after_checkpoint_config_validation': bool(args.checkpoint),
        'configuration_origin': 'validated_checkpoint' if args.checkpoint else 'workspace_source_snapshot',
        'sensor_scope': 'Passive contact reporting only; no collision, control, action or actor observation changes',
        'frozen_source_or_manifest_modified': False,
    }


def override_right_compact_x(cfg, args):
    """Explicit evaluation goal experiment; never alter the frozen config."""
    value = getattr(args, 'diagnostic_right_compact_x', None)
    if value is None:
        return
    if not .25 <= value <= .40:
        raise ValueError('Diagnostic compact x must be between 0.25 and 0.40 m')
    before = tuple(cfg.right_compact_target_heading)
    if len(before) != 3:
        raise ValueError('Expected a three-coordinate right compact heading target')
    after = (float(value), before[1], before[2])
    cfg.right_compact_target_heading = after
    args.diagnostic_cfg_diff['control_goal_override'] = {
        'field': 'right_compact_target_heading', 'before': list(before), 'after': list(after),
        'applied_after_checkpoint_config_validation': bool(args.checkpoint),
        'configuration_origin': 'validated_checkpoint' if args.checkpoint else 'workspace_source_snapshot',
        'trained_policy_control_goal_modified': bool(args.checkpoint and before != after),
        'scope': 'Explicit evaluation control-goal experiment; x only. Actor/observation interface and physics unchanged',
        'frozen_source_or_manifest_modified': False,
    }


def raw_bottle_velocity_sample(raw):
    """Read independent native samples; never write back to cached task data."""
    bottle = raw.scene['bottle_right']
    view = bottle.root_physx_view
    # Order matters: copy cached state before any native getter can refill a
    # shared buffer, then clone each native getter before calling the next.
    cached = cloned_cpu(bottle.data.root_state_w)
    velocity = cloned_cpu(view.get_velocities())
    transform = cloned_cpu(view.get_transforms())
    get_coms = getattr(view, 'get_coms', None)
    com = cloned_cpu(get_coms()) if callable(get_coms) else None
    return {'cached_root_state_world': cached, 'native_velocity_world': velocity,
        'native_link_transform_world_xyzw': transform,
        'native_com_pose_in_link_xyzw': com,
        'metadata': {'getter_order': ['cached data.root_state_w', 'native get_velocities',
            'native get_transforms', 'native get_coms if available'],
            'cached_root_state_layout': 'link/actor world xyz, world orientation wxyz, COM linear world xyz m/s, angular world xyz rad/s',
            'native_velocity_layout': 'COM linear world xyz m/s, angular world xyz rad/s (6)',
            'native_transform_layout': 'link/actor world xyz m, world orientation xyzw (7)',
            'native_com_layout': 'COM/principal-axes pose relative to link/actor: local xyz m, local orientation xyzw (7)',
            'get_coms_available': callable(get_coms),
            'copy_semantics': 'Each getter is immediately detached and cloned independently to CPU',
            'scope': 'Read-only diagnostic; no cache writeback, frame conversion, state correction or bug-fix claim'}}


def cloned_cpu(value):
    """Detach independent copies, including separate copies of aliased sensors."""
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().clone().cpu()
    if isinstance(value, dict):
        return {str(k): cloned_cpu(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [cloned_cpu(v) for v in value]
    return value


def json_values(value):
    """Represent invalid physical samples as null rather than silently dropping."""
    if hasattr(value, 'tolist'):
        return json_values(value.tolist())
    if isinstance(value, dict):
        return {str(k): json_values(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_values(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    from train_task import write_report
    write_report(Path(path), json_values(value))


def frozen_upper_runtime_state(raw):
    """Hash fixed inference tensors without advancing policy or normalization."""
    import hashlib
    provider = getattr(raw, 'frozen_upper_policy', None)
    if provider is None:
        return None
    result = {}
    for name, module in (('actor', provider.actor), ('normalizer', provider.normalizer)):
        digest = hashlib.sha256()
        for key, tensor in sorted(module.state_dict().items()):
            value = tensor.detach().cpu().contiguous()
            digest.update(key.encode());digest.update(str(value.dtype).encode())
            digest.update(str(tuple(value.shape)).encode());digest.update(value.numpy().tobytes())
        result[name] = {'state_sha256': digest.hexdigest(), 'training': bool(module.training),
                        'any_parameter_requires_grad': any(p.requires_grad for p in module.parameters())}
    return result


def root_local_and_yaw(root_state, origins):
    import torch
    if root_state.ndim != 2 or root_state.shape[1] != 13 or origins.shape != root_state[:, :3].shape:
        raise ValueError('Expected root13 and one origin3 per clone')
    q = root_state[:, 3:7]
    yaw = torch.atan2(2*(q[:, 0]*q[:, 3]+q[:, 1]*q[:, 2]),
                      1-2*(q[:, 2].square()+q[:, 3].square()))
    return root_state[:, :3]-origins, yaw


def quaternion_inverse_rotate(q, vector):
    import torch
    v = -q[..., 1:]
    return vector+2*q[..., :1]*torch.cross(v, vector, dim=-1)+2*torch.cross(v, torch.cross(v, vector, dim=-1), dim=-1)


def action_width(raw):
    """Read a declared policy interface; do not infer it from old motor35."""
    for key in ('right_policy_action_dim', 'single_bottle_policy_action_dim', 'single_policy_action_dim', 'policy_action_dim', 'fast_policy_action_dim'):
        value = getattr(raw.cfg, key, None)
        if value is not None:
            if int(value) < 1:
                raise ValueError('Invalid declared policy dimension')
            return int(value)
    shape = getattr(getattr(raw, 'single_action_space', None), 'shape', ())
    if len(shape) == 1 and shape[0] > 0:
        return int(shape[0])
    raise ValueError('Environment must declare its policy action dimension')


def register_tasks():
    package = importlib.import_module('single_bottle')
    register = getattr(package, 'register_envs', None)
    if callable(register):
        register()
    return package


def source_snapshot(args):
    from train_task import capture_sources, sha256
    snapshot = args.output_dir/'source'
    if args.checkpoint:
        from play_task import prepare_checkpoint
        parent = prepare_checkpoint(args)
        shutil.copytree(args.checkpoint.parent/'source', snapshot)
        if not (snapshot/'single_bottle/__init__.py').is_file():
            raise ValueError('Checkpoint does not freeze the single_bottle package; refuse live-code fallback')
        sys.path.insert(0, str(snapshot))
    else:
        # Same verified physical inputs as the project native probes.  These
        # are reset/config inputs, never rollout state edits.
        defaults = {
            'SAFEROBOT_RSI_REFERENCE': TRAINING_DIR/'manipulation/rsi_reference_states.json',
            'SAFEROBOT_RSI_ROOM': TRAINING_DIR/'dual_bottle/assets/office_training_plane.usdc',
            'SAFEROBOT_GRASP_SEED': TRAINING_DIR/'manipulation/collisionaware_seed.json',
            'SAFEROBOT_G1_USD': TRAINING_DIR/'vendor/WBC-AGILE/downloads/isaac/Robots/Unitree/G1/g1.usd',
        }
        for key, value in defaults.items():
            os.environ.setdefault(key, str(value))
        os.environ.pop('SAFEROBOT_MOTION_REFERENCE', None)
        os.environ.setdefault('SAFEROBOT_GRASP_SEED_PHASE', 'pregrasp')
        capture_sources(snapshot)
        package = TRAINING_DIR/'single_bottle'
        if not (package/'__init__.py').is_file():
            raise FileNotFoundError('Single-bottle task has not been installed')
        for source in sorted(package.rglob('*.py')):
            target = snapshot/source.relative_to(TRAINING_DIR)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        manifest = json.loads((snapshot/'manifest.json').read_text())
        manifest['files'].update({str(p.relative_to(snapshot)): sha256(p) for p in sorted((snapshot/'single_bottle').rglob('*.py'))})
        write_json(snapshot/'manifest.json', manifest)
        parent = None
    args.frozen_input_snapshot = snapshot
    shutil.copy2(Path(__file__), args.output_dir/'executed_preview_right_bottle.py')
    return snapshot, parent


def load_configs(args):
    import agile.isaaclab_extras.monkey_patches  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from play_task import (load_saved_yaml, canonical_config_json, right_checkpoint_mapping_names,
                           configure_loaded_walk_evaluation_curriculum)
    from train_task import redirect_frozen_inputs, capture_frozen_upper_input
    register_tasks()
    cfg = load_cfg_from_registry(args.task, 'env_cfg_entry_point')
    agent = load_cfg_from_registry(args.task, 'rsl_rl_cfg_entry_point')
    if args.checkpoint:
        saved = load_saved_yaml(args.checkpoint.parent/'params/env.yaml')
        saved_agent = load_saved_yaml(args.checkpoint.parent/'params/agent.yaml')
        if saved.get('stage') is not None and callable(getattr(cfg, 'set_stage', None)):
            cfg.set_stage(saved['stage'])
        # Hash dictionaries may have absolute keys in their original location.
        for name in ('rsi_room_asset_sha256',):
            if name in saved:
                current = {Path(k).name: v for k, v in getattr(cfg, name).items()}
                expected = {Path(k).name: v for k, v in saved[name].items()}
                if current != expected:
                    raise ValueError('Saved physical office inputs differ')
                setattr(cfg, name, dict(saved[name]))
        cfg.seed = saved['seed']
        cfg.from_dict(saved)
        agent.from_dict(saved_agent)
        restored = cfg.to_dict()
        for name in ['actions', 'observations', 'scene', 'sim'] + right_checkpoint_mapping_names(saved):
            if canonical_config_json(restored[name]) != canonical_config_json(saved[name]):
                raise ValueError(f'Checkpoint {name} configuration was not restored exactly')
    else:
        capture_frozen_upper_input(cfg, args.frozen_input_snapshot)
    args.loaded_walk_curriculum_evaluation = None
    requested_level = getattr(args, 'loaded_walk_curriculum_level', None)
    if (args.checkpoint and getattr(cfg, 'loaded_walk_curriculum_enabled', False)) or requested_level is not None:
        import torch
        data = torch.load(args.checkpoint, map_location='cpu', weights_only=False) if args.checkpoint else {}
        args.loaded_walk_curriculum_evaluation = configure_loaded_walk_evaluation_curriculum(cfg, data, requested_level)
        del data
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = agent.device = args.device
    if args.seed is not None:
        cfg.seed = agent.seed = args.seed
    agent.logger = 'tensorboard'
    mapping = redirect_frozen_inputs(cfg, args.frozen_input_snapshot)
    cfg.viewer.eye = tuple(args.camera_eye)
    cfg.viewer.lookat = tuple(args.camera_lookat)
    cfg.viewer.resolution = (args.width, args.height)
    if args.record_video or args.live_view:
        cfg.sim.render_interval = max(cfg.sim.render_interval, args.capture_stride*cfg.decimation)
    # Never make a diagnostic sensor part of the strict checkpoint restore.
    add_left_hip_diagnostic(cfg, args)
    override_right_compact_x(cfg, args)
    return cfg, agent, mapping


def physical_buffers(raw):
    """Rendering guard reads native PhysX, including all actual rigid objects."""
    result = {'tick': int(raw.common_step_counter)}
    for name, asset in raw.scene.articulations.items():
        result[name+'/root'] = asset.root_physx_view.get_root_transforms().clone()
        result[name+'/joint'] = asset.root_physx_view.get_dof_positions().clone()
    for name, asset in raw.scene.rigid_objects.items():
        result[name] = asset.root_physx_view.get_transforms().clone()
    return result


def assert_render_unchanged(raw, before):
    import torch
    after = physical_buffers(raw)
    if before.keys() != after.keys() or any(
            before[k] != after[k] if k == 'tick' else not torch.equal(before[k], after[k]) for k in before):
        raise RuntimeError('Rendering changed native physical state')


class TraceCapture:
    """Read post-physics before reset; no controller/MDP update calls."""

    def __init__(self, raw, args, report, writer=None, font=None):
        import torch
        self.raw, self.args, self.report = raw, args, report
        self.writer, self.font = writer, font
        self.frames = 0
        self.episodes = torch.zeros(raw.num_envs, dtype=torch.long)
        self.completed = torch.zeros_like(self.episodes)
        self.successes = torch.zeros_like(self.episodes)
        self.counts = {name: 0 for name in raw.termination_manager.active_terms}
        self.trace = (args.output_dir/'physical_trace.jsonl').open('w')
        self.timeline = (args.output_dir/'video_timeline.jsonl').open('w')
        self.original = raw.termination_manager.compute
        self.last = None
        self.action = None
        self.robot = raw.scene['robot']
        diagnostic_module = importlib.import_module('single_bottle.mdp')
        self.diagnostic_reader = getattr(diagnostic_module, 'diagnostic_state', None)
        if not callable(self.diagnostic_reader):
            raise ValueError('Single-bottle environment must expose read-only diagnostic_state(env)')
        from policy_vec_wrapper import is_loaded_walk_config
        self.loaded_diagnostic_reader = None
        if is_loaded_walk_config(raw.cfg):
            self.loaded_diagnostic_reader = importlib.import_module('single_bottle.loaded_walk_mdp').diagnostic_state
        self.previous_foot_contact = torch.zeros((raw.num_envs, 2), dtype=torch.bool)
        self.foot_contact_anchor = torch.zeros((raw.num_envs, 2, 3))
        self.previous_episode_ended = torch.ones(raw.num_envs, dtype=torch.bool)
        self.body_names = list(self.robot.body_names)
        self.torso_id = next((i for i, name in enumerate(self.body_names) if name == 'torso_link'), None)
        self.joint_names = list(self.robot.joint_names)
        self.palm_ids = [self.body_names.index(n) for n in ('left_rubber_hand', 'right_rubber_hand') if n in self.body_names]
        # A trace can reveal the chosen body names; missing bodies are explicit.
        if len(self.palm_ids) != 2:
            self.palm_ids = [next((i for i, n in enumerate(self.body_names) if side in n and ('hand_palm' in n or 'palm' in n)), -1) for side in ('left', 'right')]
        self.foot_ids = [next((i for i, n in enumerate(self.body_names) if n == side+'_ankle_roll_link'), -1) for side in ('left', 'right')]
        self.lower_ids = [i for i, n in enumerate(self.joint_names) if any(part in n for part in ('hip_', 'knee_', 'ankle_'))]
        self.left_arm_ids = [i for i, n in enumerate(self.joint_names) if n.startswith('left_') and any(part in n for part in ('shoulder_', 'elbow_', 'wrist_'))]
        self.report['measured_names'] = {'joint_order': self.joint_names, 'body_order': self.body_names,
            'palm_indices': self.palm_ids, 'foot_indices': self.foot_ids, 'lower_joint_indices': self.lower_ids,
            'left_arm_joint_indices': self.left_arm_ids,
            'torso_body_index': self.torso_id,
            'sensors': {name: {'body_names': list(getattr(sensor, 'body_names', [])),
                'prim_path': str(getattr(sensor.cfg, 'prim_path', '')),
                'filter_paths': list(getattr(sensor.cfg, 'filter_prim_paths_expr', []) or [])}
                for name, sensor in raw.scene.sensors.items()}}
        self.leg_motion = None
        if getattr(args, 'diagnostic_leg_motion', False):
            # Resolve this evaluation helper beside the entry, never from a
            # task snapshot that may contain a different version of it.
            from importlib import util as importlib_util
            path = Path(__file__).with_name('diagnostic_leg_motion.py')
            spec = importlib_util.spec_from_file_location('_saferobot_leg_motion_evaluation', path)
            module = importlib_util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.leg_motion = module.LegMotionTelemetry(raw)
            self.report['diagnostic_leg_motion'] = self.leg_motion.metadata()
        if getattr(args, LEFT_HIP_SENSOR, False):
            sensor = raw.scene.sensors[LEFT_HIP_SENSOR]
            metadata = self.report['measured_names']['sensors'][LEFT_HIP_SENSOR]
            filters = metadata['filter_paths']
            bodies = metadata['body_names']
            matrix = sensor.data.force_matrix_w
            if bodies != ['left_hip_roll_link'] or matrix is None or tuple(matrix.shape) != (raw.num_envs, 1, len(LEFT_HIP_FILTER_LINKS), 3):
                raise ValueError('Diagnostic left-hip sensor body/filter matrix does not match declared pair indices')
            if len(filters) != len(LEFT_HIP_FILTER_LINKS):
                raise ValueError('Diagnostic left-hip filter count changed')
            metadata.update(force_matrix_axes=['environment', 'sensor_body', 'filter', 'world_xyz'],
                force_units='N', body_indices=[{'index': 0, 'body_name': bodies[0]}],
                filter_indices=[{'index': i, 'body_name': link.rsplit('/', 1)[-1], 'prim_path_expr': path}
                    for i, (link, path) in enumerate(zip(LEFT_HIP_FILTER_LINKS, filters))],
                body_prim_paths=list(sensor.body_physx_view.prim_paths),
                physx_filter_count=int(sensor.contact_physx_view.filter_count),
                measurement='Native PhysX filtered normal contact force on left hip; world frame',
                passive=True)
            self.left_hip_sensor_metadata = metadata

    def measure(self, done, fired):
        import torch
        raw, robot = self.raw, self.robot
        root = robot.data.root_state_w
        body_pos = getattr(robot.data, 'body_link_pos_w', robot.data.body_pos_w)
        body_quat = getattr(robot.data, 'body_link_quat_w', robot.data.body_quat_w)
        local, yaw = root_local_and_yaw(root, raw.scene.env_origins)
        record = {'step': int(raw.common_step_counter), 'simulated_seconds': float(raw.common_step_counter*raw.step_dt),
            'episode_ids': self.episodes, 'timing': 'post_physics_before_automatic_reset',
            'learned_policy': bool(self.args.checkpoint), 'zero_residual_baseline': self.args.zero_residual,
            'root_state_world': root, 'root_local_m': local, 'root_yaw_rad': yaw,
            'joint_position_rad': robot.data.joint_pos, 'joint_velocity_rad_s': robot.data.joint_vel,
            'joint_motor_target_rad': robot.data.joint_pos_target,
            'joint_applied_torque_Nm': robot.data.applied_torque,
            'left_arm_joint_position_rad': robot.data.joint_pos[:, self.left_arm_ids],
            'lower_joint_position_rad': robot.data.joint_pos[:, self.lower_ids],
            'lower_joint_velocity_rad_s': robot.data.joint_vel[:, self.lower_ids],
            'issued_policy_action': self.action, 'actual_motor_action': raw.action_manager.action,
            'termination_terms': fired, 'done': done, 'sensors': {}, 'rigid_objects': {}}
        if getattr(self.args, 'diagnostic_grasp_depths_mm', None) is not None:
            record['diagnostic_grasp_depths_mm_per_env'] = self.args.diagnostic_grasp_depths_mm
            record['diagnostic_pregrasp_active_offset_palm_local_m'] = cloned_cpu(raw.right_controller.active_grasp_offset)
            record['diagnostic_grasp_latched'] = cloned_cpu(raw.right_controller.grasp_latched)
        # The task owner guarantees this reader only inspects already computed
        # predicates and raw tensors, with no MDP/controller/filter advancement.
        record['task_diagnostics'] = cloned_cpu(self.diagnostic_reader(raw))
        if self.loaded_diagnostic_reader is not None:
            record['loaded_walk_diagnostics'] = cloned_cpu(self.loaded_diagnostic_reader(raw))
        if self.torso_id is not None:
            q = body_quat[:, self.torso_id]
            angular = getattr(robot.data, 'body_link_ang_vel_w', robot.data.body_ang_vel_w)[:, self.torso_id]
            gravity = torch.zeros_like(angular);gravity[:, 2] = -1.
            record['torso_imu'] = cloned_cpu({'orientation_world_wxyz': q,
                'angular_velocity_world_rad_s': angular,
                'angular_velocity_body_rad_s': quaternion_inverse_rotate(q, angular),
                'projected_gravity_body': quaternion_inverse_rotate(q, gravity)})
        for name in ('_right_last_policy_action', '_right_last_motor_action'):
            if hasattr(raw, name):
                record[name.removeprefix('_')] = cloned_cpu(getattr(raw, name))
        if all(i >= 0 for i in self.palm_ids):
            palm_pos = body_pos[:, self.palm_ids]
            record['hand_position_world_m'] = palm_pos
            record['hand_position_body_m'] = quaternion_inverse_rotate(root[:, None, 3:7].expand(-1, 2, -1), palm_pos-root[:, None, :3])
            record['hand_orientation_world_wxyz'] = body_quat[:, self.palm_ids]
        if all(i >= 0 for i in self.foot_ids):
            record['foot_position_world_m'] = body_pos[:, self.foot_ids]
            velocity = getattr(robot.data, 'body_link_lin_vel_w', robot.data.body_lin_vel_w)
            record['foot_linear_velocity_world_m_s'] = velocity[:, self.foot_ids]
            record['foot_velocity_reference'] = 'world link-origin linear velocity' if hasattr(robot.data, 'body_link_lin_vel_w') else 'world body COM linear velocity (link-origin unavailable)'
        for name, obj in raw.scene.rigid_objects.items():
            record['rigid_objects'][name] = {'root_state_world': obj.data.root_state_w}
        # Clone each sensor field immediately: some PhysX getter buffers alias
        # other getters, so cloning only after building the dict is too late.
        for name, sensor in raw.scene.sensors.items():
            data = sensor.data
            fields = {}
            for key in ('net_forces_w', 'force_matrix_w', 'friction_forces_w', 'contact_pos_w', 'current_contact_time', 'last_air_time'):
                value = getattr(data, key, None)
                if isinstance(value, torch.Tensor):
                    fields[key] = cloned_cpu(value)
            if fields:
                record['sensors'][name] = fields
                if name == LEFT_HIP_SENSOR:
                    # Keep the axis mapping beside each pre-reset matrix.
                    fields['index_metadata'] = self.left_hip_sensor_metadata
            body_names = list(getattr(sensor, 'body_names', []))
            foot_names = [self.body_names[i] for i in self.foot_ids if i >= 0]
            if len(foot_names) == 2 and all(n in body_names for n in foot_names) and 'net_forces_w' in fields:
                ids = [body_names.index(n) for n in foot_names]
                force = fields['net_forces_w'][:, ids]
                contact = force.norm(dim=-1) > 1.0
                feet = cloned_cpu(body_pos[:, self.foot_ids])
                newly = contact & (~self.previous_foot_contact | self.previous_episode_ended[:, None])
                self.foot_contact_anchor[newly] = feet[newly]
                drift = feet-self.foot_contact_anchor
                drift[~contact] = 0.
                record['foot_contact'] = contact
                record['foot_contact_force_world_N'] = force
                record['foot_link_continuous_contact_drift_m'] = drift
                record['foot_link_stance_xy_drift_m'] = drift[..., :2].norm(dim=-1)
                self.previous_foot_contact.copy_(contact)
        state = getattr(raw, '_single_bottle_state', None)
        if isinstance(state, dict):
            record['cached_task_state'] = {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}
        controller = getattr(raw, 'right_controller', getattr(raw, 'single_bottle_controller', getattr(raw, 'fast_controller', None)))
        if controller is not None:
            record['cached_controller'] = {key: getattr(controller, key) for key in (
                'last_motor', 'last_lower_command', 'active_grasp_offsets', 'grasp_latched',
                'finger_closure_fraction', 'object_feedback_metrics', 'active_grasp_offset',
                'last_command', 'last_target_world', 'last_grasp_error', 'last_orientation_error',
                'finger_fraction', 'closed_preload_ready') if hasattr(controller, key)}
        if getattr(self.args, 'diagnostic_dls_tracking', False):
            # command samples describe the pre-physics controller input; these
            # measured joints describe the matching post-physics/pre-reset result.
            record['dls_tracking_diagnostic'] = cloned_cpu(controller.last_tracking_diagnostic)
            ids = controller.arm_ids
            record['dls_tracking_post_physics'] = cloned_cpu({
                'arm_measured_rad': robot.data.joint_pos[:, ids],
                'arm_velocity_rad_s': robot.data.joint_vel[:, ids],
                'arm_target_rad': robot.data.joint_pos_target[:, ids],
                'arm_applied_torque_Nm': robot.data.applied_torque[:, ids],
                'arm_computed_torque_Nm': robot.data.computed_torque[:, ids],
                'arm_effort_limit_Nm': robot.data.joint_effort_limits.expand(raw.num_envs, -1)[:, ids],
            })
        if getattr(self, 'stall_ablation', None) is not None:
            record['diagnostic_stall_residual_fade'] = self.stall_ablation.last
        result = cloned_cpu(record)
        if self.leg_motion is not None:
            result['leg_motion_diagnostic'] = self.leg_motion.sample(result['sensors'])
        if getattr(self, 'forward_start_probe', None) is not None:
            result['forward_start_probe'] = cloned_cpu(self.forward_start_probe.last)
        if getattr(self.args, 'diagnostic_raw_bottle_velocity', False):
            # Preserve all existing measurements before the extra getters.
            result['raw_bottle_velocity_diagnostic'] = raw_bottle_velocity_sample(raw)
        return result

    def capture(self):
        import torch
        done = self.original()
        fired = {name: self.raw.termination_manager.get_term(name).clone() for name in self.counts}
        failure = torch.zeros_like(done)
        for name, value in fired.items():
            self.counts[name] += int(value.sum())
            if name != 'success' and not self.raw.termination_manager.get_term_cfg(name).time_out:
                failure |= value
        clean = fired.get('success', torch.zeros_like(done)) & ~failure
        self.successes += clean.detach().cpu().long()
        self.completed += done.detach().cpu().long()
        record = self.measure(done, fired)
        record['clean_task_success'] = cloned_cpu(clean)
        self.last = json_values(record)
        self.trace.write(json.dumps(self.last, allow_nan=False)+'\n')
        tick = int(self.raw.common_step_counter)
        if (self.writer is not None or self.args.live_view) and ((tick-1) % self.args.capture_stride == 0 or tick == self.args.steps or bool(done[self.args.video_env])):
            self.frame(self.last)
        if tick % self.args.progress_interval == 0 or bool(done.any()):
            print('RIGHT_BOTTLE_PREVIEW', json.dumps({'step': tick, 'simulated_seconds': record['simulated_seconds'],
                'completed_attempts': self.completed.tolist(), 'clean_successes': self.successes.tolist(),
                'termination_counts': self.counts}), flush=True)
            self.trace.flush()
        self.previous_episode_ended.copy_(done.detach().cpu())
        self.episodes += done.detach().cpu().long()
        return done

    def frame(self, record):
        import numpy as np
        from PIL import Image, ImageDraw
        from tracking_visualization.video import native_rgb
        if self.raw.scene.stage.GetPrimAtPath('/World/TrackingReferenceGhost').IsValid():
            raise RuntimeError('Reference ghost contaminates physical playback')
        before = physical_buffers(self.raw)
        rgb = native_rgb(self.raw)
        assert_render_unchanged(self.raw, before)
        h, w = rgb.shape[:2]
        panel = Image.new('RGB', (w, h+84), (14, 20, 29));panel.paste(Image.fromarray(rgb), (0, 84))
        draw = ImageDraw.Draw(panel)
        role = ('ACTUAL SAVED POLICY PREVIEW' if self.args.live_view else 'TRAINED DETERMINISTIC POLICY') if self.args.checkpoint else 'ZERO RESIDUAL PHYSICAL BASELINE / NOT TRAINED'
        if getattr(self.args, 'diagnostic_stall_residual_fade', False):
            role = 'SAVED POLICY + LEG RESIDUAL FADE DIAGNOSTIC'
        if self.report.get('task_family') == 'right_loaded_walk' and not self.args.checkpoint:
            role = 'ZERO LEG RESIDUAL BASELINE / LOWER POLICY NOT TRAINED'
        draw.text((10, 4), f'RIGHT BOTTLE | {role}', font=self.font, fill=(120, 240, 180))
        env_id = self.args.video_env
        draw.text((10, 30), f"{self.args.task}  t={record['simulated_seconds']:.2f}s  env={env_id} attempt={record['episode_ids'][env_id]+1}", font=self.font, fill='white')
        terms = ','.join(k for k, v in record['termination_terms'].items() if v[env_id]) or 'running'
        draw.text((10, 56), f'Actual PhysX | {terms} | training continues separately' if self.args.live_view else f'Actual PhysX, no animation | {terms} | full task success is measured', font=self.font, fill=(255, 213, 125))
        if self.writer is not None:
            self.writer.append_data(np.asarray(panel))
        if self.args.live_view:
            image_tmp = self.args.output_dir/'latest_frame.tmp.jpg'
            panel.save(image_tmp, quality=85)
            image_tmp.replace(self.args.output_dir/'latest_frame.jpg')
            diagnostic = record['task_diagnostics']
            state = {'status': 'playing', 'updated_utc': datetime.now(timezone.utc).isoformat(),
                'step': record['step'], 'simulated_seconds': record['simulated_seconds'],
                'phase': diagnostic.get('phase'), 'waypoint': diagnostic.get('waypoint'),
                'terminal': record['done'][env_id], 'termination_terms': terms,
                'checkpoint': self.report['checkpoint'], 'checkpoint_sha256': self.report['checkpoint_sha256'],
                'fixed_checkpoint': True, 'training_process_modified': False,
                'render_physical_state_unchanged': True, 'episode': record['episode_ids'][env_id]+1}
            state_tmp = self.args.output_dir/'live_state.tmp.json'
            write_json(state_tmp, state)
            state_tmp.replace(self.args.output_dir/'live_state.json')
        if self.frames == 0:
            panel.save(self.args.output_dir/'first_frame.png')
        if self.frames % 50 == 0 or record['done'][env_id] or record['step'] == self.args.steps:
            panel.save(self.args.output_dir/'latest_frame.png')
        timeline = {'video_frame': self.frames, 'video_seconds': self.frames/self.report['video_fps'],
            'control_step': record['step'], 'simulated_seconds': record['simulated_seconds'], 'env_id': env_id,
            'episode': record['episode_ids'][env_id], 'terminal': record['done'][env_id],
            'clean_task_success': record['clean_task_success'][env_id]}
        self.timeline.write(json.dumps(timeline)+'\n');self.timeline.flush()
        self.frames += 1

    def close(self):
        self.raw.termination_manager.compute = self.original
        self.trace.close();self.timeline.close()


def playback(args, app):
    import gymnasium as gym
    import torch
    from isaaclab.utils.io import dump_yaml
    from train_task import check_sources_unchanged, sha256
    snapshot, parent = source_snapshot(args)
    cfg, agent, mapping = load_configs(args)
    if not args.checkpoint:
        check_sources_unchanged(snapshot)
    helper_hashes = {}
    helper_dir = args.output_dir/'evaluation_helpers';helper_dir.mkdir()
    for name in ('train_task.py', 'play_task.py', 'policy_vec_wrapper.py', 'tracking_visualization/video.py') + (('serve_right_bottle_live.py',) if args.live_view else ()) + (('diagnostic_loaded_walk_stall.py',) if getattr(args, 'diagnostic_stall_residual_fade', False) or getattr(args, 'diagnostic_stall_forward_speeds', None) is not None else ()) + (('diagnostic_leg_motion.py',) if getattr(args, 'diagnostic_leg_motion', False) else ()) + (('diagnostic_forward_start.py',) if getattr(args, 'diagnostic_stall_forward_speeds', None) is not None else ()):
        source = TRAINING_DIR/name
        target = helper_dir/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        helper_hashes[name] = {'original_path': str(source), 'archive_path': str(target), 'sha256': sha256(target)}
    report = {'status': 'initializing', 'started_utc': datetime.now(timezone.utc).isoformat(),
        'task': args.task, 'num_envs': args.num_envs, 'device': args.device, 'effective_seed': cfg.seed,
        'learned_policy': bool(args.checkpoint), 'zero_residual_baseline': args.zero_residual,
        'learning_enabled': False, 'optimizer_loaded': False, 'training_process_modified': False,
        'animation_reference_enabled': False, 'rollout_physical_state_writes_by_preview': False,
        'scope': 'Natural right-bottle task with actual frozen controller; zero residual is not a trained policy',
        'full_delivery_success_count': 0, 'place_evaluated': False,
        'source_snapshot': str(snapshot), 'source_manifest_sha256': sha256(snapshot/'manifest.json'),
        'executed_entry': str(Path(__file__).resolve()), 'executed_entry_sha256': sha256(Path(__file__)),
        'executed_helpers': helper_hashes,
        'checkpoint': str(args.checkpoint) if args.checkpoint else None,
        'checkpoint_sha256': sha256(args.checkpoint) if args.checkpoint else None,
        'frozen_input_path_overrides': mapping, 'physical_trace_timing': 'post_physics_before_automatic_reset',
        'diagnostic_cfg_diff': args.diagnostic_cfg_diff,
        'diagnostic_raw_bottle_velocity_enabled': getattr(args, 'diagnostic_raw_bottle_velocity', False),
        'diagnostic_leg_motion_enabled': getattr(args, 'diagnostic_leg_motion', False),
        'loaded_walk_curriculum_evaluation': args.loaded_walk_curriculum_evaluation,
        'sensor_copy_semantics': 'Every sensor field is independently detached and cloned immediately after its getter; all trace tensors copied before reset',
        'foot_slip_measurement': 'Measured ankle-link XY drift since each continuous >1N contact onset; this is a link-level stance diagnostic, not an inferred sole/contact-patch displacement',
        'render_only_overrides': ['dedicated camera', 'resolution', 'visual cutaway', 'render cadence'],
        'video_path': str(args.output_dir/'right_bottle_actual.mp4') if args.record_video else None}
    from policy_vec_wrapper import is_loaded_walk_config
    if is_loaded_walk_config(cfg):
        report.update(task_family='right_loaded_walk', learned_lower_residual=bool(args.checkpoint),
            policy_observation_kind=cfg.right_observation_layout['kind'],
            frozen_upper_source=cfg.loaded_walk_upper_source,
            frozen_upper_checkpoint=cfg.frozen_upper_checkpoint if cfg.loaded_walk_upper_source == 'frozen_pick_policy' else None,
            frozen_upper_checkpoint_sha256=cfg.frozen_upper_checkpoint_sha256 if cfg.loaded_walk_upper_source == 'frozen_pick_policy' else None,
            upper_policy_optimized=False,
            zero_residual_scope='Same filtered and hard-clipped frozen AGILE teacher; learned leg residual disabled' if args.zero_residual else None)
    asset_paths = {'robot_usd_entry': Path(cfg.scene.robot.spawn.usd_path),
        'frozen_AGILE_teacher_weights': Path(cfg.actions.lower_body_joint_pos.policy_path)}
    report['physical_asset_entries'] = {name: {'path': str(path), 'sha256': sha256(path)}
        for name, path in asset_paths.items()}
    write_json(args.output_dir/'preview_report.json', report)
    env = capture = writer = cutaway = None
    original_grasp_reset = None
    started = time.monotonic();steps = 0
    try:
        env = gym.make(args.task, cfg=cfg, render_mode='rgb_array' if args.record_video or args.live_view else None)
        raw = env.unwrapped
        original_grasp_reset = install_grasp_depth_probe(raw, args)
        if original_grasp_reset is not None:
            report.update(diagnostic_grasp_depths_mm_per_env=args.diagnostic_grasp_depths_mm,
                unmodified_checkpoint_evaluation=False,
                scope='Explicit diagnostic pregrasp-goal override; saved actor, if used, is evaluated with modified goals')
            write_json(args.output_dir/'preview_report.json', report)
        width = action_width(raw)
        from policy_vec_wrapper import validate_loaded_walk_observation_contract, validate_right_observation_contract
        actual_width = raw.observation_manager.group_obs_dim['policy'][0]
        if is_loaded_walk_config(cfg):
            validate_loaded_walk_observation_contract(raw, actual_width)
        else:
            validate_right_observation_contract(raw, actual_width)
        if getattr(args, 'diagnostic_dls_tracking', False):
            controller = raw.right_controller
            controller.diagnostic_tracking = True
            controller.diagnostic_dls_gain = args.diagnostic_dls_gain
            report['diagnostic_dls_tracking'] = {
                'enabled': True, 'nominal_gain_before': 1.5, 'nominal_gain_after': args.diagnostic_dls_gain,
                'arm_joint_order': controller.arm_names,
                'applied_after_strict_config_restore': True,
                'scope': 'Explicit analytic controller evaluation override; no trained-policy claim or physical state writes',
                'timing': 'Controller internals copied before physics; joint/effort/contact results copied after physics before reset',
                'other_limits_unchanged': {'dq_cap_rad': .25, 'arm_slew_rad_s': 1.,
                    'cartesian_speed_m_s': cfg.right_cartesian_speed_m_s,
                    'orientation_speed_rad_s': cfg.right_orientation_speed_rad_s},
            }
        if hasattr(raw, 'right_controller'):
            report['physical_controller'] = raw.right_controller.summary()
        if getattr(raw, 'frozen_upper_policy', None) is not None:
            report['frozen_upper_provider'] = raw.frozen_upper_policy.summary()
            report['frozen_upper_runtime_state_before'] = frozen_upper_runtime_state(raw)
        runner = None
        if args.checkpoint:
            from rsl_rl.runners import OnPolicyRunner
            from policy_vec_wrapper import validate_policy_network_dimensions, make_policy_vec_env
            wrapper = make_policy_vec_env(env, clip_actions=agent.clip_actions)
            data = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
            norm = data.get('obs_norm_state_dict') if getattr(agent, 'empirical_normalization', False) else None
            validate_policy_network_dimensions(data['model_state_dict'], wrapper.num_obs, width, norm)
            report['checkpoint_iteration'] = int(data['iter']);del data
            runner = OnPolicyRunner(wrapper, agent.to_dict(), log_dir=None, device=args.device)
            runner.load(str(args.checkpoint), load_optimizer=False)
            policy = runner.get_inference_policy(device=args.device)
            observation, _ = wrapper.get_observations()
        else:
            observation, _ = env.reset(seed=cfg.seed)
        observation_width = int(raw.observation_manager.group_obs_dim['policy'][0])
        report.update(policy_action_dimension=width, motor_action_dimension=raw.action_manager.total_action_dim,
            observation_dimension=observation_width, control_dt=raw.step_dt)
        if args.record_video or args.live_view:
            from pxr import UsdGeom, Gf
            import imageio.v2 as imageio
            from PIL import ImageFont
            from tracking_visualization.video import RenderCutaway
            cutaway = RenderCutaway(raw, enabled=True)
            eye = raw.scene.env_origins[args.video_env].detach().cpu().tolist()
            eye = [a+b for a, b in zip(eye, args.camera_eye)]
            lookat = [a+b for a, b in zip(raw.scene.env_origins[args.video_env].detach().cpu().tolist(), args.camera_lookat)]
            path = '/World/RightBottlePreviewCamera'
            camera = UsdGeom.Camera.Define(raw.scene.stage, path)
            camera.GetFocalLengthAttr().Set(24.);camera.GetHorizontalApertureAttr().Set(36.)
            camera.GetVerticalApertureAttr().Set(36.*args.height/args.width)
            camera.GetClippingRangeAttr().Set(Gf.Vec2f(.05, 100.))
            transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*lookat), Gf.Vec3d(0., 0., 1.)).GetInverse()
            UsdGeom.Xformable(camera.GetPrim()).MakeMatrixXform().Set(transform)
            cfg.viewer.cam_prim_path = path
            report['render_camera'] = {'path': path, 'eye_world': eye, 'lookat_world': lookat,
                'resolution': [args.width, args.height], 'focal_length_mm': 24., 'horizontal_aperture_mm': 36.}
            report['render_cutaway'] = cutaway.metadata
            report['video_fps'] = 1./(raw.step_dt*args.capture_stride)
            report['video_cadence'] = 'fixed stride plus explicit terminal frames; timeline records exact simulated time'
            if args.record_video:
                writer = imageio.get_writer(str(args.output_dir/'right_bottle_actual.mp4'), fps=report['video_fps'],
                    codec='libx264', quality=7, macro_block_size=1)
            font_file = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
            font = ImageFont.truetype(font_file, max(12, min(18, args.width//52)))
        else:
            font = None
        dump_yaml(str(args.output_dir/'env.yaml'), cfg)
        dump_yaml(str(args.output_dir/'agent.yaml'), agent)
        capture = TraceCapture(raw, args, report, writer, font)
        stall_ablation = None
        forward_probe = None
        if getattr(args, 'diagnostic_stall_forward_speeds', None) is not None:
            if width != 12 or not is_loaded_walk_config(cfg):
                raise ValueError('Forward startup probe requires the actual loaded143/12 checkpoint task')
            from diagnostic_forward_start import ForwardStartProbe
            forward_probe = ForwardStartProbe(raw, args.diagnostic_stall_forward_speeds)
            capture.forward_start_probe = forward_probe
            report['diagnostic_stall_forward_speeds'] = forward_probe.metadata()
            report['scope'] = 'Saved actor with explicit single-factor measured-stall forward velocity probe; not unmodified policy success'
            report['unmodified_checkpoint_evaluation'] = False
        if getattr(args, 'diagnostic_stall_residual_fade', False):
            if width != 12 or getattr(raw.cfg, 'right_observation_layout', {}).get('kind') != 'right_bottle_loaded_walk_v1':
                raise ValueError('Stall residual fade requires the actual loaded143/12 checkpoint task')
            # The evaluation helper belongs to this entry, never to a different
            # checkpoint task snapshot that happens to contain the same name.
            import importlib.util
            module_path = Path(__file__).with_name('diagnostic_loaded_walk_stall.py')
            spec = importlib.util.spec_from_file_location('_saferobot_stall_evaluation', module_path)
            stall_module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = stall_module
            spec.loader.exec_module(stall_module)
            measured_snapshot = stall_module.measured_snapshot
            stall_ablation = stall_module.CorridorStallResidualFade(raw.num_envs, raw.device, raw.step_dt,
                selected_envs=args.diagnostic_stall_fade_envs, config=stall_module.StallFadeConfig(enabled=True))
            capture.stall_ablation = stall_ablation
            report['diagnostic_stall_residual_fade'] = stall_ablation.metadata()
            report['diagnostic_stall_residual_fade']['module_sha256'] = sha256(Path(__file__).with_name('diagnostic_loaded_walk_stall.py'))
            report['scope'] = 'Actual saved actor with an explicit measured-stall leg-residual intervention; not an unmodified saved-policy success claim'
            report['unmodified_checkpoint_evaluation'] = False
        raw.termination_manager.compute = capture.capture
        report['status'] = 'playing';write_json(args.output_dir/'preview_report.json', report)
        with torch.inference_mode():
            for step in range(args.steps):
                tick_started = time.monotonic()
                if not app.is_running():
                    break
                action = policy(observation) if args.checkpoint else torch.zeros((raw.num_envs, width), device=raw.device)
                if action.shape != (raw.num_envs, width) or not torch.isfinite(action).all():
                    raise RuntimeError('Non-finite or incorrectly shaped policy action')
                if stall_ablation is not None:
                    action = stall_ablation.apply(action, measured_snapshot(raw))
                if forward_probe is not None:
                    forward_probe.before_action(action)
                capture.action = action.detach().clone()
                if args.checkpoint:
                    observation, reward, done, _ = wrapper.step(action)
                    runner.alg.policy.reset(done)
                else:
                    observation, reward, terminated, truncated, _ = env.step(action)
                    done = terminated | truncated
                if stall_ablation is not None:
                    stall_ablation.reset(done)
                if forward_probe is not None:
                    forward_probe.reset(done)
                if not torch.isfinite(reward).all():
                    raise RuntimeError('Non-finite reward')
                steps = step+1
                if args.real_time:
                    time.sleep(max(0., tick_started+raw.step_dt-time.monotonic()))
                if args.stop_after_episodes and int(capture.completed.sum()) >= args.stop_after_episodes:
                    break
        if stall_ablation is not None:
            report['diagnostic_stall_residual_fade'] = {**stall_ablation.metadata(),
                'module_sha256': sha256(Path(__file__).with_name('diagnostic_loaded_walk_stall.py'))}
        report.update(status='completed', steps=steps, simulated_seconds=steps*raw.step_dt,
            completed_attempts_per_env=capture.completed, clean_successes_per_env=capture.successes,
            clean_successes=int(capture.successes.sum()), completed_attempts=int(capture.completed.sum()),
            termination_counts=capture.counts, last_physical_sample=capture.last, physical_trace_records=steps,
            video_frames=capture.frames,
            unfinished_positive_exposure_attempts=sum(not flag for flag in capture.last['done']) if capture.last else 0,
            checkpoint_sha256_after=sha256(args.checkpoint) if args.checkpoint else None)
    except BaseException as error:
        report.update(status='failed', exception=repr(error), traceback=traceback.format_exc(), steps=steps)
        raise
    finally:
        if capture is not None:
            if getattr(capture, 'forward_start_probe', None) is not None:
                report['diagnostic_stall_forward_speeds'] = capture.forward_start_probe.metadata()
                capture.forward_start_probe.close()
            if getattr(capture, 'stall_ablation', None) is not None:
                report['diagnostic_stall_residual_fade'] = {**capture.stall_ablation.metadata(),
                    'module_sha256': sha256(Path(__file__).with_name('diagnostic_loaded_walk_stall.py'))}
            report.update(video_frames=capture.frames, termination_counts=capture.counts,
                completed_attempts_per_env=capture.completed, clean_successes_per_env=capture.successes)
            capture.close()
        if writer is not None:
            writer.close()
        if cutaway is not None:
            cutaway.close()
        if original_grasp_reset is not None:
            env.unwrapped.right_controller.reset = original_grasp_reset
        if env is not None:
            if report.get('frozen_upper_runtime_state_before') is not None:
                report['frozen_upper_runtime_state_after'] = frozen_upper_runtime_state(env.unwrapped)
                report['frozen_upper_runtime_state_unchanged'] = (
                    report['frozen_upper_runtime_state_before'] == report['frozen_upper_runtime_state_after'])
            env.close()
        report.update(wall_seconds=time.monotonic()-started, completed_utc=datetime.now(timezone.utc).isoformat())
        write_json(args.output_dir/'preview_report.json', report)
        if args.live_view:
            state_path = args.output_dir/'live_state.json'
            state = json.loads(state_path.read_text()) if state_path.exists() else {}
            state.update(status=report['status'], completed_utc=report['completed_utc'])
            state_tmp = args.output_dir/'live_state.tmp.json'
            write_json(state_tmp, state)
            state_tmp.replace(state_path)
        print('RIGHT_BOTTLE_RESULT', json.dumps({k: json_values(report[k]) for k in (
            'status', 'steps', 'zero_residual_baseline', 'checkpoint', 'video_path', 'termination_counts') if k in report}), flush=True)


def main():
    from train_task import configure_local_logging
    configure_local_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--zero_residual', action='store_true')
    mode.add_argument('--checkpoint', type=Path)
    parser.add_argument('--task', choices=TASKS)
    parser.add_argument('--num_envs', type=int, choices=(1, 4), default=1)
    parser.add_argument('--steps', type=int, default=2500)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--loaded_walk_curriculum_level', type=int, choices=(0, 1, 2),
        help='Fix loaded-walk evaluation difficulty; same restore semantics as production play_task.py')
    parser.add_argument('--record_video', action='store_true')
    parser.add_argument('--live_view', action='store_true', help='Atomically publish native JPEG frames without requiring MP4')
    parser.add_argument('--real_time', action='store_true', help='Pace playback to control dt when simulation is faster than real time')
    parser.add_argument('--diagnostic_left_hip_contact', action='store_true',
        help='Add passive left-hip vs left wrist/thumb/palm contact reporting after strict config restore')
    parser.add_argument('--diagnostic_right_compact_x', type=float,
        help='Evaluation control-goal override: compact target x in [0.25, 0.40] m after strict config restore')
    parser.add_argument('--diagnostic_grasp_depths_mm', nargs='+', type=float,
        help='Explicit diagnostic pregrasp palm-depth goal: one or num_envs values in [0, 10] mm')
    parser.add_argument('--diagnostic_raw_bottle_velocity', action='store_true',
        help='Read independently cloned cached/native right bottle velocity, transform and COM pose before reset')
    parser.add_argument('--diagnostic_leg_motion', action='store_true',
        help='Read actual leg12 joints/targets/efforts, feet and existing contacts every control step; default off')
    parser.add_argument('--diagnostic_stall_residual_fade', action='store_true',
        help='Evaluation only: after10s actual corridor standstill, fade only leg residual12 to zero over0.5s; default off')
    parser.add_argument('--diagnostic_stall_fade_envs', nargs='+', type=int,
        help='Indices receiving the stall fade; unselected environments remain matched controls (default: all)')
    parser.add_argument('--diagnostic_dls_tracking', action='store_true',
        help='Read-only DLS/target/motor/effort traces; default off')
    parser.add_argument('--diagnostic_stall_forward_speeds', nargs='+', type=float,
        help='Evaluation-only per-env positive body-forward speed after measured wp6 stall; zero is control')
    parser.add_argument('--diagnostic_dls_gain', type=float, choices=(1.5, 3.), default=1.5,
        help='Explicit evaluation-only nominal DLS gain; requires --diagnostic_dls_tracking')
    parser.add_argument('--capture_stride', type=int, default=5)
    parser.add_argument('--progress_interval', type=int, default=100)
    parser.add_argument('--stop_after_episodes', type=int, default=0)
    parser.add_argument('--video_env', type=int, default=0)
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--height', type=int, default=640)
    parser.add_argument('--camera_eye', nargs=3, type=float, default=(2.9, 1.4, 3.2))
    parser.add_argument('--camera_lookat', nargs=3, type=float, default=(.65, 0., 1.))
    parser.add_argument('--output_dir', type=Path, default=TRAINING_DIR/'logs/right_bottle_preview'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(device='cpu')
    args = parser.parse_args()
    try:
        args.diagnostic_grasp_depths_mm = validate_grasp_depths_mm(args.diagnostic_grasp_depths_mm, args.num_envs)
    except ValueError as error:
        parser.error(str(error))
    if args.diagnostic_dls_gain != 1.5 and not args.diagnostic_dls_tracking:
        parser.error('--diagnostic_dls_gain override requires --diagnostic_dls_tracking')
    if args.diagnostic_stall_fade_envs is not None and not args.diagnostic_stall_residual_fade:
        parser.error('--diagnostic_stall_fade_envs requires --diagnostic_stall_residual_fade')
    if args.diagnostic_stall_forward_speeds is not None:
        speeds = args.diagnostic_stall_forward_speeds
        if (not args.checkpoint or len(speeds) != args.num_envs or
                any(not math.isfinite(v) or not 0. <= v <= .35 for v in speeds) or not any(speeds)):
            parser.error('Forward startup probe requires saved policy and one finite[0,.35] speed per env')
        if args.diagnostic_stall_residual_fade or args.diagnostic_grasp_depths_mm is not None or args.diagnostic_right_compact_x is not None or args.diagnostic_dls_gain != 1.5:
            parser.error('Forward startup probe is single-factor; cannot combine other control overrides')
    if args.diagnostic_stall_residual_fade:
        if not args.checkpoint:
            parser.error('Stall fade requires an actual saved checkpoint')
        if args.diagnostic_grasp_depths_mm is not None or args.diagnostic_right_compact_x is not None or args.diagnostic_dls_gain != 1.5:
            parser.error('Stall fade is a single-factor diagnostic; do not combine other control-goal/gain overrides')
        ids = args.diagnostic_stall_fade_envs
        if ids is not None and (len(set(ids)) != len(ids) or any(i < 0 or i >= args.num_envs for i in ids)):
            parser.error('Stall fade environment indices must be unique and valid')
    if args.diagnostic_right_compact_x is not None and not .25 <= args.diagnostic_right_compact_x <= .40:
        parser.error('--diagnostic_right_compact_x must be between 0.25 and 0.40 m')
    if min(args.steps, args.capture_stride, args.progress_interval, args.width, args.height) < 1:
        parser.error('Steps, stride, cadence and image sizes must be positive')
    if not 0 <= args.video_env < args.num_envs or args.stop_after_episodes < 0:
        parser.error('Invalid video environment or episode budget')
    if args.zero_residual and args.task is None:
        parser.error('--zero_residual requires an explicit --task')
    args.stage = None;args.hardware_bounds = True
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if args.record_video or args.live_view:
        args.enable_cameras = True
    launcher = AppLauncher(args)
    try:
        playback(args, launcher.app)
    except BaseException as error:
        # App shutdown can terminate the process before Python prints an
        # outstanding exception, including failures before preview_report exists.
        failure = {'status': 'failed', 'exception': repr(error), 'traceback': traceback.format_exc(),
                   'task': args.task, 'output_dir': str(args.output_dir)}
        write_json(args.output_dir/'bootstrap_failure.json', failure)
        print(failure['traceback'], file=sys.stderr, flush=True)
        raise
    finally:
        launcher.app.close()


if __name__ == '__main__':
    main()
