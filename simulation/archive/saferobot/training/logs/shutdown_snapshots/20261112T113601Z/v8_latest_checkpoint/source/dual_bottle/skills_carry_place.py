"""Physical predicates for independent carry and placement policies.

The held-object reset distribution is installed by a separate reset event.
This module never writes robot or object states and never loads a motion clip.
All success timers use fresh contact, pose and velocity measurements.
"""
from __future__ import annotations

import torch

from manipulation.observations import quat_inverse_apply_wxyz
from . import mdp


def _skill_state(env):
    if not hasattr(env, '_independent_skill_state'):
        n, device = env.num_envs, env.device
        env._independent_skill_state = {
            'last_tick': -1,
            'success_time': torch.zeros(n, device=device),
            'loss_time': torch.zeros(n, device=device),
            'ready_time': torch.zeros(n, device=device),
            'success': torch.zeros(n, dtype=torch.bool, device=device),
            'previous_place_distance': torch.zeros(n, device=device),
            'place_progress': torch.zeros(n, device=device),
        }
    return env._independent_skill_state


def reset_skill_state(env, env_ids):
    """Reset-only bookkeeping, after any held-state reset has been applied."""
    state = _skill_state(env)
    ids = slice(None) if env_ids is None else env_ids
    for name, value in state.items():
        if isinstance(value, torch.Tensor):
            value[ids] = 0
    # Subset reset must not advance the other clones' timers twice this tick.
    state['last_tick'] = int(env.common_step_counter)
    common = mdp._state(env)
    common['phase'][ids] = {'pick': 0, 'carry': 3, 'place': 4}[env.cfg.skill_name]
    common['success'][ids] = False
    common['stable'][ids] = 0.


def _arm_joint_values(env):
    robot = env.scene['robot']
    if not hasattr(env, '_skill_arm_joint_ids'):
        names = ['left_elbow_joint', 'right_elbow_joint',
                 'left_shoulder_roll_joint', 'right_shoulder_roll_joint']
        ids, actual = robot.find_joints(names, preserve_order=True)
        if tuple(actual) != tuple(names):
            raise ValueError('Independent skills require both G1 elbows and shoulder rolls')
        env._skill_arm_joint_ids = ids
    return robot.data.joint_pos[:, env._skill_arm_joint_ids]


def physical_masks(env):
    """Measured aggregate masks shared by training and the policy supervisor.

    Compactness describes a broad reachable region, not a recorded pose. Both
    bottle centres must be in front of the torso, elbows bent, and shoulders
    close enough to the body. Placement is allowed to reach forward again.
    """
    robot, pos, quat, lin, ang, grasp, forces, goals = mdp.tensors(env)
    flags = mdp.reward_helpers.assigned_bottle_grasp_flags(forces)
    relative = quat_inverse_apply_wxyz(
        robot.data.root_quat_w[:, None, :], pos - robot.data.root_pos_w[:, None, :])
    joints = _arm_joint_values(env)
    side_y = relative[..., 1] * relative.new_tensor([1., -1.])
    position_compact = ((relative[..., 0] >= .12) & (relative[..., 0] <= .43)
                        & (side_y >= .08) & (side_y <= .35)
                        & (relative[..., 2] >= .13) & (relative[..., 2] <= .48)).all(1)
    compact = position_compact & (joints[:, :2] >= .85).all(1) & (joints[:, 2:].abs() <= .65).all(1)
    upright = (1. - 2. * (quat[..., 1].square() + quat[..., 2].square()) > .94).all(1)
    local_height = pos[..., 2] - env.scene.env_origins[:, None, 2]
    lifted = (local_height >= env.cfg.bottle_rest_z + .10).all(1)
    lifted_carry = (local_height >= env.cfg.bottle_rest_z + .08).all(1)
    unsupported = ~mdp.table_support(env).any(1)
    standing = ((torch.linalg.vector_norm(robot.data.root_lin_vel_w[:, :2], dim=-1) < .05)
                & (robot.data.root_ang_vel_w[:, 2].abs() < .10))
    finite = (torch.isfinite(robot.data.root_state_w).all(1)
              & torch.isfinite(robot.data.joint_pos).all(1)
              & torch.isfinite(pos).all((1, 2)) & torch.isfinite(quat).all((1, 2)))
    invalid = ~finite | mdp.base_fallen(env) | mdp.bottle_dropped(env)
    grasped = flags.all(1)
    return {'grasped': grasped, 'flags': flags, 'unsupported': unsupported,
            'upright': upright, 'lifted': lifted, 'lifted_carry': lifted_carry,
            'compact': compact, 'standing': standing, 'invalid': invalid,
            'bottle_relative': relative,
            'payload_valid': grasped & unsupported & upright & lifted_carry & ~invalid}


def placement_masks(env):
    """Actual table support and release, independent of any policy phase flag."""
    robot, pos, quat, lin, ang, grasp, forces, goals = mdp.tensors(env)
    flags = mdp.reward_helpers.assigned_bottle_grasp_flags(forces)
    support = mdp.table_support(env)
    nearby = ((torch.linalg.vector_norm(pos[..., :2] - goals[..., :2], dim=-1) < .07)
              & ((pos[..., 2] - goals[..., 2]).abs() < .025)).all(1)
    released = mdp.reward_helpers.dual_place_success(
        pos, quat, lin, ang, goals, flags, table_contact_flags=support)
    retreat = (torch.linalg.vector_norm(grasp - pos, dim=-1)
               > getattr(env.cfg, 'release_hand_clearance_m', .08)).all(1)
    return {'nearby': nearby, 'supported': support.all(1),
            'support_flags': support, 'grasp_flags': flags,
            'released': released, 'hand_retreat': retreat,
            'placed_released': released & retreat}


def update_skill(env):
    """Carry/place event state; no clock or animation reference is consulted."""
    if env.cfg.skill_name not in ('carry', 'place'):
        raise ValueError('The pick policy owns its separate grasp/lift update')
    state = _skill_state(env)
    tick = int(env.common_step_counter)
    common = mdp._state(env)
    if state['last_tick'] == tick:
        return common
    state['last_tick'] = tick
    common['phase_bonus'].zero_()
    common['progress'].zero_()
    masks = physical_masks(env)
    valid = masks['payload_valid']
    ready = valid & masks['compact']
    state['ready_time'][:] = torch.where(ready, state['ready_time'] + env.step_dt, 0.)
    if env.cfg.skill_name == 'carry':
        common['phase'][:] = 3
        mdp.navigation_state(env, common, env.scene['robot'], ready)
        succeeded = (common['route_done'] & ready & masks['standing'])
        bad = ~valid
        required = .5
    else:
        placed = placement_masks(env)
        # Begin release only after both bottles actually reach the destination
        # and the desk supports their weight. Reaching by hand alone cannot
        # advance this phase.
        release = (common['phase'] == 4) & placed['nearby'] & placed['supported'] & masks['upright']
        common['phase'][release] = 5
        common['phase_bonus'][release] = 1.
        succeeded = placed['placed_released'] & masks['standing'] & ~masks['invalid']
        # Either hand may finish a little earlier. A correctly supported and
        # released first bottle must not count as losing the still-held second.
        bad = ((common['phase'] == 4)
               & (~placed['grasp_flags'] & ~placed['support_flags']).any(1))
        required = 2.
        pos, goals = mdp.tensors(env)[1], mdp.tensors(env)[-1]
        distance = torch.linalg.vector_norm(pos - goals, dim=-1).mean(1)
        previous = state['previous_place_distance']
        state['place_progress'][:] = torch.where(
            previous > 0., (previous - distance).clamp(-.025, .025), 0.)
        state['previous_place_distance'][:] = distance
    state['loss_time'][:] = torch.where(bad, state['loss_time'] + env.step_dt, 0.)
    state['success_time'][:] = torch.where(succeeded, state['success_time'] + env.step_dt, 0.)
    state['success'][:] = state['success_time'] >= required
    common['stable'][:] = state['success_time']
    common['success'][:] = state['success']
    return common


def compact_arm_reward(env):
    """Prefer relaxed bent arms while holding, rather than a straight reach."""
    masks = physical_masks(env)
    target = masks['bottle_relative'].new_tensor([[.30, .18, .27], [.30, -.18, .27]])
    error = (masks['bottle_relative'] - target).square().sum(-1).mean(1)
    joints = _arm_joint_values(env)
    bent = torch.exp(-((joints[:, :2] - 1.15) / .50).square().mean(1))
    shoulder = torch.exp(-(torch.relu(joints[:, 2:].abs() - .45) / .20).square().mean(1))
    # Contact remains mandatory: bringing empty palms toward the body earns no
    # compactness credit. Reaching forward to place is shaped by place_reward.
    active = masks['grasped'] & masks['unsupported']
    if env.cfg.skill_name == 'place':
        active &= False
    return torch.exp(-error / .18**2) * bent * shoulder * active


def carry_hold_reward(env):
    masks = physical_masks(env)
    _, pos, quat, _, _, grasp, forces, _ = mdp.tensors(env)
    retained = torch.exp(-torch.linalg.vector_norm(grasp - pos, dim=-1).square() / .05**2).mean(1)
    return retained * masks['payload_valid'].float()


def carry_navigation_reward(env):
    state = update_skill(env)
    masks = physical_masks(env)
    return ((state['progress'] / max(env.step_dt, 1.e-6)
             + state['route_bonus'] / max(env.step_dt, 1.e-6))
            * masks['payload_valid'] * masks['compact'])


def place_reward(env):
    update_skill(env)
    robot, pos, quat, lin, ang, grasp, forces, goals = mdp.tensors(env)
    masks = placement_masks(env)
    near = mdp.reward_helpers.dual_place_reward(pos, goals, std=.15)
    supported = masks['nearby'] & masks['supported']
    released = masks['released'].float()
    retreat_distance = torch.linalg.vector_norm(grasp - pos, dim=-1).amin(1)
    retreat = (retreat_distance / .10).clamp(0., 1.) * released
    progress = _skill_state(env)['place_progress'] / max(env.step_dt, 1.e-6)
    return near + .25 * progress + .5 * supported + released + .5 * retreat


def stationary_penalty(env):
    robot = env.scene['robot']
    return (robot.data.root_lin_vel_w[:, :2].square().sum(1)
            + .25 * robot.data.root_ang_vel_w[:, 2].square())


def payload_lost(env):
    update_skill(env)
    return _skill_state(env)['loss_time'] >= getattr(env.cfg, 'carry_payload_loss_grace_s', .30)


def success(env):
    return update_skill(env)['success']


def success_reward(env):
    return success(env).float() / max(env.step_dt, 1.e-6)


def carry_ready(env):
    update_skill(env)
    return _skill_state(env)['ready_time'] >= .30
