"""Vectorized motion-reference commands; success always comes from physics.

Only ``reset_motion_state`` writes articulation/object state, and is registered
exclusively as an episode reset event. Reference progression, observations,
rewards and action composition never write a root or rigid-object pose.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


def inspect_raw_output(arrays, declared_frames):
    """Check actual ONNX token count against padded output, not its capacity."""
    import numpy as np
    if 'pred_num_tokens' not in arrays or 'pred_qpos' not in arrays:
        raise ValueError('Raw MotionBricks evidence is missing official token/pose outputs')
    tokens_array = np.asarray(arrays['pred_num_tokens'])
    qpos = np.asarray(arrays['pred_qpos'])
    if tokens_array.size != 1 or tokens_array.dtype.kind not in 'iu':
        raise ValueError('Official single-clip token count must be one integer')
    tokens = int(tokens_array.reshape(-1)[0])
    valid_frames = tokens * 4
    if tokens <= 0 or valid_frames != declared_frames:
        raise ValueError('Declared raw generated frames differ from the actual ONNX token count')
    if qpos.ndim != 3 or qpos.shape[0] != 1 or qpos.shape[2] != 36 or qpos.shape[1] < valid_frames:
        raise ValueError('Official G1 padded qpos output cannot contain the declared valid frames')
    if not np.isfinite(qpos[0, :valid_frames]).all():
        raise ValueError('Actual valid ONNX-generated frames contain nonfinite poses')
    return {'tokens': tokens, 'valid_raw_frames': valid_frames, 'padded_output_frames': qpos.shape[1],
            'unused_padding_frames': qpos.shape[1] - valid_frames}


def load_reference(path):
    """Load a real generated clip on CPU without importing Isaac or Torch."""
    import numpy as np
    path = Path(path).expanduser().resolve(strict=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path = path.with_suffix('.manifest.json')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema_version') != 1 or manifest.get('npz_sha256') != digest:
        raise ValueError('Motion reference schema/SHA does not match its provenance manifest')
    if manifest.get('contains_generated_motion') is not True:
        raise ValueError('Motion tracking requires an actually generated MotionBricks reference')
    if manifest.get('full_delivery_success') is not False:
        raise ValueError('A kinematic reference must not claim physical full-delivery success')
    generation = manifest.get('generation', {})
    if not str(generation.get('backend', '')).startswith('motionbricks_onnx'):
        raise ValueError('Reference lacks actual MotionBricks ONNX generation provenance')
    def valid_sha(value):
        return isinstance(value, str) and len(value) == 64 and all(character in '0123456789abcdef' for character in value)
    commit = generation.get('repository_commit', '')
    if len(commit) != 40 or any(character not in '0123456789abcdef' for character in commit):
        raise ValueError('MotionBricks source commit is missing or invalid')
    models = generation.get('model_files', [])
    if not models or any(not valid_sha(item.get('sha256')) or item.get('size_bytes', 0) <= 0 for item in models):
        raise ValueError('MotionBricks model SHA/size provenance is incomplete')
    if generation.get('generated_frame_count', 0) <= 0:
        raise ValueError('Reference has no actually generated frames')
    raw_outputs = generation.get('raw_output_files', [])
    if not raw_outputs or not generation.get('raw_input_files'):
        raise ValueError('MotionBricks generation must retain actual raw input and output evidence')
    actual_frames = 0
    padding_info = []
    for key in ('raw_input_files', 'raw_output_files'):
        for item in generation[key]:
            relative = Path(item['path'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Raw generation evidence must be a safe path relative to the clip')
            evidence = path.parent / relative
            if not valid_sha(item.get('sha256')) or hashlib.sha256(evidence.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError(f'MotionBricks raw generation evidence SHA mismatch: {relative}')
            if key == 'raw_output_files':
                actual_frames += int(item.get('generated_frame_count', 0))
                with np.load(evidence, allow_pickle=False) as generated:
                    padding_info.append({'path': str(relative), **inspect_raw_output(generated, int(item.get('generated_frame_count', 0)))})
    if actual_frames != int(generation['generated_frame_count']):
        raise ValueError('Generated-frame count differs from the retained raw ONNX outputs')
    with np.load(path, allow_pickle=False) as stream:
        data = {name: stream[name].copy() for name in stream.files}
    required = ('fps', 'joint_names', 'joint_pos', 'joint_vel', 'root_state_local',
                'bottle_states_local', 'upper_joint_names', 'upper_motor_targets', 'phase', 'segment_source')
    if any(name not in data for name in required):
        raise ValueError(f'Motion reference missing required arrays: {[name for name in required if name not in data]}')
    fps = float(data['fps'])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('Reference fps must be finite and positive')
    frames = len(data['phase'])
    shapes = {'joint_pos': (frames, 43), 'joint_vel': (frames, 43), 'root_state_local': (frames, 13),
              'bottle_states_local': (frames, 2, 13), 'upper_motor_targets': (frames, 31),
              'joint_names': (43,), 'upper_joint_names': (31,), 'phase': (frames,), 'segment_source': (frames,)}
    if 'lower_commands_normalized' in data:
        shapes['lower_commands_normalized'] = (frames, 4)
    if frames < 6:
        raise ValueError('Reference must contain all six nonempty task phases')
    for name, shape in shapes.items():
        if data[name].shape != shape:
            raise ValueError(f'Invalid reference shape {name}: {data[name].shape}, expected {shape}')
        if data[name].dtype.kind not in 'US' and not np.isfinite(data[name]).all():
            raise ValueError(f'Non-finite reference array {name}')
    if len(set(map(str, data['joint_names']))) != 43 or len(set(map(str, data['upper_joint_names']))) != 31:
        raise ValueError('Reference joint names must be unique')
    if not set(map(str, data['upper_joint_names'])).issubset(set(map(str, data['joint_names']))):
        raise ValueError('Reference upper joints must belong to its actual 43-DOF robot')
    if 'lower_commands_normalized' in data and (np.abs(data['lower_commands_normalized']) > 1. + 1.e-5).any():
        raise ValueError('Reference lower commands must be in their declared normalized hardware domain')
    phase = data['phase']
    if phase.dtype.kind not in 'iu' or set(phase.tolist()) != set(range(6)) or (np.diff(phase.astype(int)) < 0).any():
        raise ValueError('Reference phases must be ordered nonempty 0..5; no phase skipping')
    if not any('motionbricks' in str(source).lower() for source in data['segment_source']):
        raise ValueError('Reference provenance does not identify any MotionBricks-generated segment')
    for quat in (data['root_state_local'][:, 3:7], data['bottle_states_local'][..., 3:7]):
        if not np.allclose(np.linalg.norm(quat, axis=-1), 1., atol=2.e-3):
            raise ValueError('Motion reference requires normalized WXYZ quaternions')
    data['fps'] = fps
    data['manifest'] = manifest
    data['manifest_path'] = str(manifest_path)
    data['manifest_sha256'] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    data['generation_output_padding'] = padding_info
    data['phase_end'] = np.array([np.where(phase == index)[0][-1] for index in range(6)], dtype=np.int64)
    return data, digest


def _inverse_rotate(quaternion, vector):
    import torch
    xyz = quaternion[..., 1:]
    cross = 2. * torch.cross(xyz, vector, dim=-1)
    return vector - quaternion[..., :1] * cross + torch.cross(xyz, cross, dim=-1)


def _yaw(quaternion):
    import torch
    w, x, y, z = quaternion.unbind(-1)
    return torch.atan2(2. * (w * z + x * y), 1. - 2. * (y.square() + z.square()))


def _angle_difference(target, actual):
    import torch
    return torch.atan2(torch.sin(target - actual), torch.cos(target - actual))


def upper_joint_error(reference_position, actual_position, upper_joint_ids):
    """Keep the 43-wide contract while excluding all 12 AGILE leg joints."""
    error = reference_position - actual_position
    mask = error.new_zeros(error.shape[-1])
    mask[upper_joint_ids] = 1.
    return error * mask


def _cache(env):
    import torch
    if hasattr(env, '_motion_reference_cache'):
        return env._motion_reference_cache
    data, digest = load_reference(env.cfg.motion_reference_path)
    if digest != env.cfg.motion_reference_sha256 or data['manifest_sha256'] != env.cfg.motion_manifest_sha256:
        raise ValueError('Motion reference/provenance changed after configuration capture')
    robot = env.scene['robot']
    upper = env.action_manager.get_term('upper_body_joint_pos')
    joint_names = list(map(str, data['joint_names']))
    upper_names = list(map(str, data['upper_joint_names']))
    if set(joint_names) != set(robot.joint_names) or set(upper_names) != set(upper._joint_names):
        raise ValueError('Generated reference names do not match actual 43/31 robot/action joints')
    joint_order = [joint_names.index(name) for name in robot.joint_names]
    upper_order = [upper_names.index(name) for name in upper._joint_names]
    arrays = {}
    for name in ('joint_pos', 'joint_vel', 'root_state_local', 'bottle_states_local', 'upper_motor_targets', 'lower_commands_normalized'):
        if name not in data:
            continue
        value = data[name]
        if name in ('joint_pos', 'joint_vel'):
            value = value[:, joint_order]
        elif name == 'upper_motor_targets':
            value = value[:, upper_order]
        arrays[name] = torch.as_tensor(value, dtype=torch.float32, device=env.device)
    arrays.update(phase=torch.as_tensor(data['phase'], dtype=torch.long, device=env.device),
                  phase_end=torch.as_tensor(data['phase_end'], dtype=torch.long, device=env.device),
                  fps=data['fps'], frames=len(data['phase']), joint_names=list(robot.joint_names),
                  upper_joint_names=list(upper._joint_names), segment_source=data['segment_source'].tolist())
    env._motion_reference_cache = arrays
    return arrays


def _state(env):
    import torch
    if not hasattr(env, '_motion_tracking_state'):
        env._motion_tracking_state = {'frame': torch.zeros(env.num_envs, device=env.device),
            'blocked_seconds': torch.zeros(env.num_envs, device=env.device),
            'lift_seconds': torch.zeros(env.num_envs, device=env.device),
            'placed_seconds': torch.zeros(env.num_envs, device=env.device),
            'standing_seconds': torch.zeros(env.num_envs, device=env.device),
            'payload_lost_seconds': torch.zeros(env.num_envs, device=env.device),
            'blocked': torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
            'last_tick': int(env.common_step_counter)}
    return env._motion_tracking_state


def reset_motion_state(env, env_ids):
    """Reset-only natural clip start; never used to advance a running episode."""
    import torch
    from . import mdp
    data, state = _cache(env), _state(env)
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    if ids.numel() == 0:
        return
    robot = env.scene['robot']
    root = data['root_state_local'][0].expand(len(ids), -1).clone()
    root[:, :3] += env.scene.env_origins[ids]
    robot.write_root_state_to_sim(root, env_ids=ids)
    robot.write_joint_state_to_sim(data['joint_pos'][0].expand(len(ids), -1), data['joint_vel'][0].expand(len(ids), -1), env_ids=ids)
    upper = env.action_manager.get_term('upper_body_joint_pos')
    robot.set_joint_position_target(data['upper_motor_targets'][0].expand(len(ids), -1), joint_ids=upper._joint_ids, env_ids=ids)
    for index, side in enumerate(('left', 'right')):
        bottle = data['bottle_states_local'][0, index].expand(len(ids), -1).clone()
        bottle[:, :3] += env.scene.env_origins[ids]
        env.scene['bottle_' + side].write_root_state_to_sim(bottle, env_ids=ids)
    for name in ('frame', 'blocked_seconds', 'lift_seconds', 'placed_seconds', 'standing_seconds', 'payload_lost_seconds', 'blocked'):
        state[name][ids] = 0
    # A subset reset in the same simulation tick must not advance other clocks.
    state['last_tick'] = int(env.common_step_counter)
    mdp.reset_task_state(env, ids)
    if not hasattr(env, '_rsi_frame_index'):
        env._rsi_frame_index = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
    env._rsi_frame_index[ids] = -1
    if not hasattr(env, '_motion_initial_reference_frame'):
        env._motion_initial_reference_frame = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
    env._motion_initial_reference_frame[ids] = -1
    for name in ('_continuation_tip_last_tick', '_continuation_release_last_tick', '_continuation_carry_last_tick'):
        if hasattr(env, name):
            setattr(env, name, int(env.common_step_counter))


def update_reference(env):
    """Advance a per-clone cursor; physical events gate every phase boundary."""
    import torch
    from . import mdp, rsi_mdp
    cache, state = _cache(env), _state(env)
    tick = int(env.common_step_counter)
    if state['last_tick'] == tick:
        return state
    state['last_tick'] = tick
    physical = mdp.update(env)
    frame = state['frame'].long().clamp(0, cache['frames'] - 1)
    phase = cache['phase'][frame]
    robot, position, quaternion, _lin, _ang, _grasp, forces, goals = mdp.tensors(env)
    grasped = mdp.reward_helpers.assigned_bottle_grasp_flags(forces).all(-1)
    unsupported = ~mdp.table_support(env).any(-1)
    lifted = (position[..., 2] - env.scene.env_origins[:, None, 2] >= env.cfg.bottle_rest_z + .10).all(-1)
    carry_lifted = (position[..., 2] - env.scene.env_origins[:, None, 2] >= env.cfg.bottle_rest_z + env.cfg.motion_carry_min_lift_m).all(-1)
    upright = (1. - 2. * (quaternion[..., 1].square() + quaternion[..., 2].square()) > .94).all(-1)
    state['lift_seconds'][:] = torch.where(grasped & unsupported & lifted & upright, state['lift_seconds'] + env.step_dt, 0.)
    placed = (torch.linalg.vector_norm(position[..., :2] - goals[..., :2], dim=-1) < .06).all(-1)
    placed &= ((position[..., 2] - goals[..., 2]).abs() < .035).all(-1) & mdp.table_support(env).all(-1) & upright
    state['placed_seconds'][:] = torch.where(placed, state['placed_seconds'] + env.step_dt, 0.)
    speed = torch.linalg.vector_norm(robot.data.root_lin_vel_w[:, :2], dim=-1)
    yaw_rate = robot.data.root_ang_vel_w[:, 2].abs()
    # Initial lift remains >=10cm for0.5s. During locomotion a separate8cm
    # floor tolerates ordinary root-height oscillation without rewarding loss.
    carry_valid = physical['route_done'] & grasped & carry_lifted & upright & unsupported
    payload_lost = (phase == 3) & (~carry_lifted | ~unsupported)
    state['payload_lost_seconds'][:] = torch.where(payload_lost, state['payload_lost_seconds'] + env.step_dt, 0.)
    standing = carry_valid & (speed < env.cfg.motion_stationary_xy_speed_m_s) & (yaw_rate < env.cfg.motion_stationary_yaw_rate_rad_s)
    state['standing_seconds'][:] = torch.where(standing, state['standing_seconds'] + env.step_dt, 0.)
    gates = torch.stack((physical['phase'] >= 1, physical['phase'] >= 2,
                         state['lift_seconds'] >= .5,
                         carry_valid & (state['standing_seconds'] >= env.cfg.motion_stationary_hold_s),
                         state['placed_seconds'] >= .2, rsi_mdp.continuation_success(env)), -1)
    phase_end = cache['phase_end'][phase]
    target_root = cache['root_state_local'][frame, :3] + env.scene.env_origins
    lag = torch.linalg.vector_norm(target_root[:, :2] - robot.data.root_pos_w[:, :2], dim=-1)
    # Slow only the reference clock when real locomotion lags; no pose correction.
    speed = ((env.cfg.motion_root_lag_stop_m - lag) / max(env.cfg.motion_root_lag_stop_m - env.cfg.motion_root_lag_slow_m, 1.e-6)).clamp(0., 1.)
    speed = torch.where(phase == 3, speed, torch.ones_like(speed))
    # The measured route may complete before its reference cursor. Stop actual
    # walking and let the reference clock catch up while the robot settles.
    speed = torch.where((phase == 3) & physical['route_done'], torch.ones_like(speed), speed)
    candidate = state['frame'] + env.step_dt * cache['fps'] * speed
    crossing = candidate > phase_end.float()
    gate = gates.gather(1, phase[:, None]).squeeze(1)
    boundary_blocked = crossing & ~gate
    candidate = torch.where(boundary_blocked, phase_end.float(), candidate)
    # Never jump over an unchecked second boundary, even for slow-control tests.
    candidate = torch.minimum(candidate, phase_end.float() + gate.float())
    state['frame'][:] = candidate.clamp(max=cache['frames'] - 1)
    stalled = boundary_blocked | ((phase == 3) & (speed <= 0.))
    state['blocked'][:] = stalled
    state['blocked_seconds'][:] = torch.where(stalled, state['blocked_seconds'] + env.step_dt, 0.)
    return state


def get_tracking_reference(env):
    """Read-only batched current/future targets; does not advance the cursor."""
    import torch
    cache, state = _cache(env), _state(env)
    offsets = torch.tensor(env.cfg.motion_future_seconds, device=env.device) * cache['fps']
    frames = (state['frame'][:, None] + offsets[None]).long().clamp(0, cache['frames'] - 1)
    # Lookahead stays within the current physically gated reference phase.
    current = state['frame'].long().clamp(0, cache['frames'] - 1)
    end = cache['phase_end'][cache['phase'][current]]
    frames = torch.minimum(frames, end[:, None])
    return {'ref_frame': current, 'future_frames': frames, 'phase': cache['phase'][frames],
            'root_state_local': cache['root_state_local'][frames], 'joint_pos': cache['joint_pos'][frames],
            'joint_vel': cache['joint_vel'][frames], 'bottle_states_local': cache['bottle_states_local'][frames],
            'upper_motor_targets': cache['upper_motor_targets'][frames], 'fps': cache['fps']}


def get_visual_reference(env, env_id=0):
    """Single-environment rendering view; never advances or writes physics."""
    cache, state = _cache(env), _state(env)
    frame = int(state['frame'][env_id].item())
    root = cache['root_state_local'][frame].clone()
    root[:3] += env.scene.env_origins[env_id]
    bottles = cache['bottle_states_local'][frame, :, :7].clone()
    bottles[:, :3] += env.scene.env_origins[env_id]
    return {'frame_index': frame, 'reference_time_s': frame / cache['fps'], 'phase': int(cache['phase'][frame].item()),
            'joint_names': cache['joint_names'], 'joint_pos_rad': cache['joint_pos'][frame].clone(),
            'root_state_w': root, 'bottle_pose_w': bottles, 'upper_motor_targets': cache['upper_motor_targets'][frame].clone(),
            'segment_source': cache['segment_source'][frame]}


def observe_reference(env):
    import torch
    from . import mdp
    update_reference(env)
    reference = get_tracking_reference(env)
    robot, position, _quat, *_ = mdp.tensors(env)
    n, horizon = reference['future_frames'].shape
    root_quat = robot.data.root_quat_w[:, None].expand(-1, horizon, -1)
    root_local = robot.data.root_pos_w - env.scene.env_origins
    relative_root = _inverse_rotate(root_quat, reference['root_state_local'][..., :3] - root_local[:, None])
    yaw = _angle_difference(_yaw(reference['root_state_local'][..., 3:7]), _yaw(root_quat))
    upper = env.action_manager.get_term('upper_body_joint_pos')
    joint_error = upper_joint_error(reference['joint_pos'], robot.data.joint_pos[:, None], upper._joint_ids).clamp(-5., 5.)
    motor_error = (reference['upper_motor_targets'] - robot.data.joint_pos[:, None, upper._joint_ids]).clamp(-5., 5.)
    bottle_target = reference['bottle_states_local'][..., :3]
    root_bottle = _inverse_rotate(root_quat[:, :, None].expand(-1, -1, 2, -1), bottle_target - root_local[:, None, None])
    actual_local = position - env.scene.env_origins[:, None]
    bottle_error = _inverse_rotate(root_quat[:, :, None].expand(-1, -1, 2, -1), bottle_target - actual_local[:, None])
    phases = torch.nn.functional.one_hot(reference['phase'], 6).float()
    per_horizon = torch.cat((joint_error, motor_error, relative_root, torch.sin(yaw)[..., None], torch.cos(yaw)[..., None],
                            root_bottle.flatten(-2), bottle_error.flatten(-2), phases), -1)
    state, cache = _state(env), _cache(env)
    global_features = torch.cat((torch.nn.functional.one_hot(reference['phase'][:, 0], 6).float(),
        (state['frame'] / max(cache['frames'] - 1, 1))[:, None], state['blocked'].float()[:, None]), -1)
    return torch.cat((global_features, per_horizon.reshape(n, -1)), -1)


def root_pose_feedback_velocity(env, target_root_state):
    """Bounded pose-error feedback in physical AGILE velocity-command units."""
    import torch
    robot = env.scene['robot']
    world_error = target_root_state[:, :3] + env.scene.env_origins - robot.data.root_pos_w
    body_error = _inverse_rotate(robot.data.root_quat_w, world_error)
    yaw_error = _angle_difference(_yaw(target_root_state[:, 3:7]), _yaw(robot.data.root_quat_w))
    velocity = torch.cat((body_error[:, :2] * env.cfg.motion_root_xy_feedback_kp_s_inv,
                          (yaw_error * env.cfg.motion_root_yaw_feedback_kp_s_inv)[:, None]), -1)
    limits = velocity.new_tensor(env.cfg.motion_root_feedback_velocity_limits)
    return torch.clamp(velocity, min=-limits, max=limits)


def compose_reference_action(env, residual):
    """Reference/pose velocity tracking plus residual; never apply root forces."""
    import torch
    from . import mdp
    cache, state = _cache(env), _state(env)
    reference = get_tracking_reference(env)
    frame = reference['ref_frame']
    upper = env.action_manager.get_term('upper_body_joint_pos')
    residual = residual.clamp(-1., 1.)
    motor = cache['upper_motor_targets'][frame] + residual[:, :31] * residual.new_tensor(env.cfg.motion_upper_residual_scale_rad)
    physical_upper = (motor - upper._offset) / upper._scale
    # Preserve the real teacher's stand command; replaying its measured sway
    # velocity as a command would introduce a new unmeasured base disturbance.
    if 'lower_commands_normalized' in cache:
        feedforward = cache['lower_commands_normalized'][frame].clone()
    else:
        robot = env.scene['robot']
        velocity = _inverse_rotate(robot.data.root_quat_w, cache['root_state_local'][frame, 7:10])
        yaw_rate = cache['root_state_local'][frame, 12]
        feedforward = torch.cat((velocity[:, :2] / velocity.new_tensor([.35, .20]), (yaw_rate / .60)[:, None], torch.ones(env.num_envs, 1, device=env.device)), -1)
        feedforward[:, :3] = torch.where((cache['phase'][frame] == 3)[:, None], feedforward[:, :3], 0.)
    feedforward[:, :3] = torch.where(state['blocked'][:, None], 0., feedforward[:, :3])
    route_done = mdp.update(env)['route_done']
    moving = (cache['phase'][frame] == 3) & ~route_done
    feedback = root_pose_feedback_velocity(env, cache['root_state_local'][frame])
    feedback = torch.where(moving[:, None], feedback, 0.)
    env._motion_last_root_pose_feedback_velocity = feedback.detach().clone()
    # Add physical m/s, m/s, rad/s corrections before returning to the existing
    # normalized command contract and its final hardware-domain projection.
    feedforward[:, :3] += feedback / feedback.new_tensor([.35, .20, .60])
    physical_lower = feedforward + residual[:, 31:] * residual.new_tensor(env.cfg.motion_lower_residual_scale)
    # Manipulation never receives translational/yaw commands, including policy
    # residuals. AGILE still balances a free robot; this is not a fixed base.
    physical_lower[:, :3] = torch.where(moving[:, None], physical_lower[:, :3], 0.)
    return torch.cat((physical_upper, physical_lower), -1)


def reference_joint_reward(env):
    import torch
    update_reference(env)
    ref = get_tracking_reference(env)
    upper = env.action_manager.get_term('upper_body_joint_pos')
    error = upper_joint_error(ref['joint_pos'][:, 0], env.scene['robot'].data.joint_pos, upper._joint_ids)
    return torch.exp(-error[:, upper._joint_ids].square().mean(-1) / env.cfg.motion_joint_reward_std ** 2)


def reference_motor_reward(env):
    import torch
    update_reference(env)
    upper = env.action_manager.get_term('upper_body_joint_pos')
    error = upper._processed_actions - get_tracking_reference(env)['upper_motor_targets'][:, 0]
    return torch.exp(-error.square().mean(-1) / env.cfg.motion_motor_reward_std ** 2)


def reference_root_reward(env):
    import torch
    update_reference(env)
    robot = env.scene['robot']
    target = get_tracking_reference(env)['root_state_local'][:, 0]
    error = robot.data.root_pos_w - env.scene.env_origins - target[:, :3]
    yaw_error = _angle_difference(_yaw(target[:, 3:7]), _yaw(robot.data.root_quat_w))
    return torch.exp(-error.square().sum(-1) / .4 ** 2 - yaw_error.square() / .7 ** 2)


def reference_bottle_reward(env):
    import torch
    from . import mdp
    update_reference(env)
    actual = mdp.tensors(env)[1] - env.scene.env_origins[:, None]
    target = get_tracking_reference(env)['bottle_states_local'][:, 0, :, :3]
    return torch.exp(-(actual - target).square().sum(-1).mean(-1) / .12 ** 2)


def policy_residual_l2(env):
    """Regularize learned deviations from the feedforward, not real joint pose."""
    import torch
    residual = getattr(env, '_motion_last_bounded_residual', None)
    if residual is None:
        return torch.zeros(env.num_envs, device=env.device)
    return residual.square().sum(-1)


def reference_stalled(env):
    return update_reference(env)['blocked_seconds'] >= env.cfg.motion_gate_timeout_s


def carry_payload_lost(env):
    """Only reference carry counts payload-height/support loss, with hysteresis.

    The physical phase may enter3 before the longer initial reference lift
    hold completes. It must not activate a carry termination during that lift.
    Existing independent grip-loss, tip, drop and collision terms remain.
    """
    return update_reference(env)['payload_lost_seconds'] >= env.cfg.carry_payload_loss_grace_s
