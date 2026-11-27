"""Offline pickup prior from validated physical state/action pairs.

Only the actor is fitted. The recorded stage0 grasp/lift is not evidence of
compact-arm pickup, walking, placement, or complete delivery. No animation
clip or reference clock is loaded, and this helper never executes physics.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from manipulation.observations import relative_bottle_features


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _mapping_digest(mapping):
    return hashlib.sha256(json.dumps(mapping, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _convert(data, cfg):
    """Retain real pre-action sensors, replacing changed task/action semantics."""
    if cfg.skill_name != 'pick':
        raise ValueError('The physical demonstration supplies a pickup prior only')
    if data['report'].get('num_envs') != 1 or data['report'].get('observation_timing') != 'pre_action':
        raise ValueError('Pickup conversion requires the validated single-environment pre-action trace')
    if data['scope_checks'].get('demonstration_scope', data['scope_checks'].get('scope')) not in (None, 'stage0_grasp_lift'):
        raise ValueError('Only the physical grasp/lift demonstration scope is accepted')
    source_cfg = data['env_cfg']
    if source_cfg['stage'] != 0 or source_cfg['task_final_phase'] != 2:
        raise ValueError('Pickup prior must originate in the validated stage0 grasp/lift task')
    if source_cfg['grasp_offsets_palm_m'] != cfg.grasp_offsets_palm_m:
        # JSON/YAML tuple-vs-list representation is harmless; values are not.
        for side in ('left', 'right'):
            if not np.allclose(source_cfg['grasp_offsets_palm_m'][side], cfg.grasp_offsets_palm_m[side], atol=1.e-9):
                raise ValueError('The measured fixed palm grasp frames differ')
    with np.load(data['paths']['trace'], allow_pickle=False) as archive:
        trace = {name: archive[name].copy() for name in archive.files}
    obs = np.asarray(trace['policy_observation'], dtype=np.float32)
    old_action = np.asarray(trace['action'], dtype=np.float32)
    if obs.shape[1:] != (1, 173) or old_action.shape[1:] != (1, 35):
        raise ValueError('Expected the real 173-observation, 35-action demonstration')
    if len(obs) < 3:
        raise ValueError('The physical trace is too short for previous-state alignment')
    previous_error = float(np.abs(obs[1:, 0, -35:] - old_action[:-1, 0]).max())
    contact_error = float(np.abs(obs[1:, 0, 131:133] - trace['grasp_flags'][:-1]).max())
    if previous_error > 1.e-6 or contact_error > 1.e-6:
        raise ValueError('Trace pre-action observations do not align with the preceding physical samples')
    names = tuple(cfg.rsi_upper_joint_order)
    original_names = tuple(data['report']['upper_joint_order'])
    if len(names) != 31 or set(names) != set(original_names):
        raise ValueError('Physical upper motor ownership differs from the new pickup action mapping')
    order = [original_names.index(name) for name in names]
    offset = np.asarray([cfg.actions.upper_body_joint_pos.offset[name] for name in names], dtype=np.float32)
    scale = np.asarray([cfg.actions.upper_body_joint_pos.scale[name] for name in names], dtype=np.float32)
    if not np.isfinite(scale).all() or (scale <= 0.).any():
        raise ValueError('New pickup motor scales must be finite and positive')
    targets = np.asarray(trace['upper_target'], dtype=np.float32)[:, order]
    converted_action = np.empty((len(obs), 35), dtype=np.float32)
    converted_action[:, :31] = (targets - offset) / scale
    converted_action[:, 31:] = old_action[:, 0, 31:]
    if not np.allclose(converted_action[:, 31:], [0., 0., 0., 1.], atol=1.e-6):
        raise ValueError('This pickup prior accepts only the actual stationary AGILE height command')
    target_error = float(np.abs(converted_action[:, :31] * scale + offset - targets).max())
    if target_error > 2.e-6:
        raise ValueError('New affine actions do not reproduce the original physical motor targets')
    # Other recorded physical fields describe the state AFTER action[t]. The
    # preceding row therefore supplies the pre-state for observation/action[t].
    # Discarding pair0 avoids inventing missing initial palm/joint state data.
    previous = slice(None, -1)
    root = torch.from_numpy(trace['root_state_w'][previous])
    bottle = torch.from_numpy(trace['bottle_pose_w'][previous])
    grasp = torch.from_numpy(trace['mdp_observation_grasp_pos_w'][previous])
    lin = torch.from_numpy(trace['bottle_lin_vel_w'][previous])
    source_positions = np.asarray([source_cfg['scene']['bottle_' + side]['init_state']['pos']
                                   for side in ('left', 'right')], dtype=np.float32)
    measured_initial = np.asarray(data['report']['initial_bottle_positions_w'], dtype=np.float32)[0]
    origin_rows = measured_initial - source_positions
    if not np.allclose(origin_rows[0], origin_rows[1], atol=2.e-6):
        raise ValueError('The two physical bottle records imply inconsistent environment origins')
    origin = torch.from_numpy(origin_rows.mean(0))
    source_goals = origin + torch.as_tensor(source_cfg['place_goals'], dtype=torch.float32)
    old_features = relative_bottle_features(root[:, :3], root[:, 3:7], grasp, bottle[..., :3],
                                           bottle[..., 3:7], lin, source_goals[None].expand(len(root), -1, -1))
    feature_error = float(torch.max(torch.abs(old_features - torch.from_numpy(obs[1:, 0, 95:125]))))
    if feature_error > 2.e-5:
        raise ValueError(f'The recorded physical pre-state does not reproduce its observation: {feature_error}')
    goals = origin + torch.as_tensor(cfg.place_goals, dtype=torch.float32)
    features = relative_bottle_features(root[:, :3], root[:, 3:7], grasp, bottle[..., :3],
                                       bottle[..., 3:7], lin, goals[None].expand(len(root), -1, -1))
    contacts = np.asarray(trace['grasp_flags'][previous], dtype=bool)
    near = np.linalg.norm(trace['mdp_observation_grasp_pos_w'][previous]
                          - trace['bottle_pose_w'][previous, :, :3], axis=-1).max(1) < .08
    height = trace['bottle_pose_w'][previous, :, 2] - origin.numpy()[2]
    lifted = (height >= cfg.bottle_rest_z + .10).all(1)
    q = trace['bottle_pose_w'][previous, :, 3:7]
    upright = (1. - 2. * (q[..., 1]**2 + q[..., 2]**2) > .94).all(1)
    unsupported = ~np.asarray(trace['table_support'][previous], dtype=bool).any(1)
    phases = np.zeros(len(root), dtype=np.int64)
    phase = 0
    for index in range(len(root)):
        if phase == 0 and near[index] and contacts[index].all():
            phase = 1
        if phase == 1 and contacts[index].all() and lifted[index] and unsupported[index] and upright[index]:
            phase = 2
        phases[index] = phase
    converted_obs = obs[1:, 0].copy()
    converted_obs[:, 95:125] = features.numpy()
    converted_obs[:, 125:131] = np.eye(6, dtype=np.float32)[phases]
    converted_obs[:, 131:133] = contacts.astype(np.float32)
    converted_obs[:, 133:138] = 0.
    converted_obs[:, -35:] = converted_action[:-1]
    action = converted_action[1:]
    if not np.isfinite(converted_obs).all() or not np.isfinite(action).all():
        raise ValueError('Derived pickup data contain non-finite values')
    return converted_obs, action, phases, scale, {
        'source_pairs': len(obs), 'converted_pairs': len(root), 'discarded_initial_pairs': 1,
        'pre_action_to_previous_physical_row_offset': -1,
        'previous_action_alignment_max_abs_error': previous_error,
        'contact_alignment_max_abs_error': contact_error,
        'original_relative_features_reconstruction_max_abs_error': feature_error,
        'affine_motor_reconstruction_max_abs_error_rad': target_error,
        'phase_counts': {str(p): int((phases == p).sum()) for p in range(3)},
        'conversion': ['upper motor targets inverted through the new affine map',
                       'last-action observations replaced using the preceding converted executed action',
                       'task features rebuilt from the preceding actual physical state and new place goals',
                       'pickup phase recomputed from real assigned contacts, lift, support and upright state',
                       'navigation features zero for stationary pickup'],
        'synthetic_physical_states': 0,
    }


def initialize_pick_from_physical_demo(runner, cfg, demonstration_report_path):
    """Fit a fresh pickup actor; preserve critic, PPO optimizer and noise std."""
    from pretrain_bc import validate_demonstration

    started = time.monotonic()
    report_path = Path(demonstration_report_path).expanduser().resolve(strict=True)
    data = validate_demonstration(report_path)
    observations, actions, phases, scales, conversion = _convert(data, cfg)
    device = torch.device(runner.device)
    observation = torch.as_tensor(observations, device=device)
    target = torch.as_tensor(actions, device=device)
    policy = runner.alg.policy
    # The source contains no compact-arm success. BC guides real reaching,
    # closing and initial lifting; PPO remains free to learn retraction after
    # phase2 instead of being penalized for departing the extended teacher.
    eligible = torch.as_tensor(np.flatnonzero(phases < 2), device=device)
    if len(eligible) < 20:
        raise ValueError('Insufficient real pre-lift pickup pairs for an actor prior')
    validation = eligible[::10]
    mask = torch.ones(len(eligible), dtype=torch.bool, device=device)
    mask[::10] = False
    training = eligible[mask]
    epochs = int(getattr(cfg, 'skill_bc_epochs', 800))
    batch_size = int(getattr(cfg, 'skill_bc_batch_size', 256))
    if epochs < 1 or batch_size < 1:
        raise ValueError('Positive offline actor epochs and minibatch size are required')
    actor = policy.actor
    critic_before = {k: v.detach().clone() for k, v in policy.critic.state_dict().items()}
    noise_key = 'std' if hasattr(policy, 'std') else 'log_std' if hasattr(policy, 'log_std') else None
    if noise_key is None:
        raise ValueError('Physical pickup prior requires unchanged scalar/log action noise')
    noise_before = getattr(policy, noise_key).detach().clone()
    optimizer_states_before = len(runner.alg.optimizer.state)
    normalizer = runner.obs_normalizer
    with torch.no_grad():
        if not all(hasattr(normalizer, key) for key in ('_mean', '_var', '_std', 'count')):
            raise ValueError('The real AGILE empirical normalizer is required for the pickup prior')
        normalizer._mean.zero_(); normalizer._var.fill_(1.); normalizer._std.fill_(1.); normalizer.count.zero_()
        normalizer.train()
        normalizer(observation[training])
        normalizer.eval()
        runner.privileged_obs_normalizer.load_state_dict(normalizer.state_dict())
        runner.privileged_obs_normalizer.eval()
        normalized = normalizer(observation).detach()
    optimizer = torch.optim.Adam(actor.parameters(), lr=3.e-4)
    previous_actor_mode = actor.training
    original_threads = torch.get_num_threads()
    if device.type == 'cpu':
        torch.set_num_threads(min(4, original_threads))
    actor.train()
    def mse(indices):
        return (actor(normalized[indices]) - target[indices]).square().mean()
    with torch.no_grad():
        initial_training_loss = float(mse(training))
        initial_validation_loss = float(mse(validation))
    best_loss, best_parameters = float('inf'), None
    try:
        with torch.enable_grad():
            for epoch in range(epochs):
                order = training[torch.randperm(len(training), device=device)]
                for indices in order.split(batch_size):
                    loss = mse(indices)
                    if not torch.isfinite(loss):
                        raise RuntimeError('Non-finite physical pickup actor loss')
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
                    optimizer.step()
                if epoch % 25 == 0 or epoch == epochs - 1:
                    with torch.no_grad():
                        candidate = float(mse(validation))
                    if candidate < best_loss:
                        best_loss = candidate
                        best_parameters = copy.deepcopy(actor.state_dict())
        actor.load_state_dict(best_parameters)
        with torch.no_grad():
            final_training_loss = float(mse(training))
            final_validation_loss = float(mse(validation))
            predicted = actor(normalized[validation])
            motor_error = ((predicted[:, :31] - target[validation, :31])
                           * torch.as_tensor(scales, device=device))
            motor_mae = float(motor_error.abs().mean())
            motor_max = float(motor_error.abs().max())
    finally:
        actor.train(previous_actor_mode)
        if device.type == 'cpu':
            torch.set_num_threads(original_threads)
    if not torch.equal(getattr(policy, noise_key).detach(), noise_before):
        raise RuntimeError('Actor fitting changed the configured PPO action noise')
    if any(not torch.equal(policy.critic.state_dict()[key], value) for key, value in critic_before.items()):
        raise RuntimeError('Offline actor fitting modified the critic')
    if len(runner.alg.optimizer.state) != optimizer_states_before:
        raise RuntimeError('Offline actor fitting changed PPO optimizer state')
    return {
        'applied': True, 'method': 'offline actor-only behavior cloning of validated real physical pairs',
        'source_report': str(report_path), 'source_report_sha256': _digest(report_path),
        'source_trace': str(data['paths']['trace']), 'source_trace_sha256': _digest(data['paths']['trace']),
        'source_scope': 'stage0_grasp_lift', 'target_scope': 'partial pickup prior before compact-arm retraction',
        'target_action_mapping_sha256': _mapping_digest(cfg.skill_action_mapping),
        'target_observation_layout_sha256': _mapping_digest(cfg.skill_observation_layout),
        'conversion': conversion, 'epochs': epochs, 'batch_size': batch_size,
        'training_pairs': len(training), 'validation_pairs': len(validation),
        'excluded_post_lift_pairs': int((phases >= 2).sum()),
        'initial_training_action_mse': initial_training_loss,
        'initial_validation_action_mse': initial_validation_loss,
        'final_training_action_mse': final_training_loss,
        'final_validation_action_mse': final_validation_loss,
        'validation_upper_motor_mae_rad': motor_mae, 'validation_upper_motor_max_abs_error_rad': motor_max,
        'validation_scope': 'within-one-real-trajectory holdout; correlated samples; not a generalization or closed-loop evaluation',
        'normalizer_refitted': True, 'critic_trained': False, 'ppo_optimizer_modified': False,
        'configured_exploration_std_preserved': True, 'animation_reference_enabled': False,
        'physical_rollouts': 0, 'compact_pickup_success_claim': False, 'full_delivery_success_claim': False,
        'elapsed_seconds': time.monotonic() - started,
    }
