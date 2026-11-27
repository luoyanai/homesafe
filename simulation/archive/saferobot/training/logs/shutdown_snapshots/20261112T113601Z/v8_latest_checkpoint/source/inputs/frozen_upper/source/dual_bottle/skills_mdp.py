"""Independent manipulation skills driven only by measured physical state.

There is no animation clock, future pose, or trajectory target in this module.
The measured held-pose dataset is used by reset events only.
"""
import torch

from . import mdp
from . import skills_carry_place as cp


def reset_pick_state(env, env_ids):
    """Clear skill counters; never move the robot or either bottle."""
    ids = slice(None) if env_ids is None else env_ids
    s = mdp._state(env)
    if 'skill_pick_valid_s' not in s:
        s['skill_pick_valid_s'] = torch.zeros(env.num_envs, device=env.device)
        s['skill_grip_lost_s'] = torch.zeros(env.num_envs, device=env.device)
    s['skill_pick_valid_s'][ids] = 0.
    s['skill_grip_lost_s'][ids] = 0.
    s['phase'][ids] = 0
    s['success'][ids] = False
    s['last_tick'] = int(env.common_step_counter)


def update(env):
    if env.cfg.skill_name != 'pick':
        return cp.update_skill(env)
    s = mdp._state(env)
    if 'skill_pick_valid_s' not in s:
        reset_pick_state(env, None)
    tick = int(env.common_step_counter)
    if s['last_tick'] == tick:
        return s
    s['last_tick'] = tick
    s['phase_bonus'].zero_()
    s['progress'].zero_()
    s['route_bonus'].zero_()
    s['nav_observation'].zero_()
    robot, pos, _, _, _, grasp, _, _ = mdp.tensors(env)
    masks = cp.physical_masks(env)
    near = (torch.linalg.vector_norm(grasp - pos, dim=-1) < .08).all(1)
    new_grasp = (s['phase'] == 0) & near & masks['grasped']
    s['phase'][new_grasp] = 1
    new_lift = (s['phase'] == 1) & masks['grasped'] & masks['lifted'] & masks['unsupported'] & masks['upright']
    s['phase'][new_lift] = 2
    s['phase_bonus'][new_grasp | new_lift] = 1.
    valid = masks['grasped'] & masks['lifted'] & masks['unsupported'] & masks['upright'] & masks['compact'] & masks['standing'] & ~masks['invalid']
    s['skill_pick_valid_s'][:] = torch.where(valid, s['skill_pick_valid_s'] + env.step_dt, 0.)
    s['skill_grip_lost_s'][:] = torch.where((s['phase'] >= 2) & ~masks['grasped'], s['skill_grip_lost_s'] + env.step_dt, 0.)
    s['grip_lost_s'][:] = s['skill_grip_lost_s']
    s['stable'][:] = s['skill_pick_valid_s']
    s['success'][:] = s['skill_pick_valid_s'] >= .50
    return s


def observe_task(env):
    """Same 173-wide policy contract for pick, carry, and place policies."""
    robot, pos, quat, lin, _, grasp, forces, goals = mdp.tensors(env)
    s = update(env)
    features = mdp.relative_bottle_features(robot.data.root_pos_w, robot.data.root_quat_w, grasp, pos, quat, lin, goals)
    phase = torch.nn.functional.one_hot(s['phase'], 6).float()
    contact = mdp.reward_helpers.assigned_bottle_grasp_flags(forces).float()
    return torch.cat([features, phase, contact, s['nav_observation']], dim=-1)


def reach(env):
    _, pos, quat, _, _, grasp, _, _ = mdp.tensors(env)
    up = 1. - 2. * (quat[..., 1].square() + quat[..., 2].square())
    return mdp.reward_helpers.dual_reach_reward(grasp, pos, std=.22) * (up > .94).all(1) * (update(env)['phase'] < 2)


def lift(env):
    _, pos, _, _, _, _, forces, _ = mdp.tensors(env)
    height = pos[..., 2] - env.scene.env_origins[:, None, 2] - env.cfg.bottle_rest_z
    flags = mdp.reward_helpers.assigned_bottle_grasp_flags(forces).float()
    return (height.clamp(0., .15) / .15 * flags).mean(1)


def phase_progress(env):
    return update(env)['phase_bonus'] / env.step_dt


def success(env):
    return update(env)['success']


def success_reward(env):
    return success(env).float() / env.step_dt


def grip_lost(env):
    if env.cfg.skill_name == 'pick':
        return update(env)['skill_grip_lost_s'] > .30
    return cp.payload_lost(env)


def stand_reward(env):
    robot = env.scene['robot']
    speed = robot.data.root_lin_vel_w[:, :2].square().sum(1)
    yaw = robot.data.root_ang_vel_w[:, 2].square()
    return torch.exp(-speed / .05**2 - yaw / .10**2)


def reset_motor_filter(env, env_ids):
    """Initialize only filter memory from the actual reset motor preload."""
    upper = env.action_manager.get_term('upper_body_joint_pos')
    motor = env.scene['robot'].data.joint_pos_target[:, upper._joint_ids]
    if not hasattr(env, '_skill_motor_previous'):
        env._skill_motor_previous = motor.detach().clone()
    ids = slice(None) if env_ids is None else env_ids
    env._skill_motor_previous[ids] = motor[ids]


def reset_action_history(env, env_ids):
    """Describe the real reset motor target in observation/history buffers.

    Called after the managers clear their buffers. It does not process an
    action, set a motor target, or write any physics state.
    """
    upper = env.action_manager.get_term('upper_body_joint_pos')
    motor = env.scene['robot'].data.joint_pos_target[:, upper._joint_ids]
    scale = torch.as_tensor(upper._scale, device=env.device).expand(env.num_envs, 31)
    offset = torch.as_tensor(upper._offset, device=env.device).expand(env.num_envs, 31)
    history = motor.new_zeros((env.num_envs, 35))
    history[:, :31] = (motor - offset) / scale
    history[:, 34] = 1.
    ids = slice(None) if env_ids is None else env_ids
    env.action_manager.action[ids] = history[ids]
    env.action_manager.prev_action[ids] = history[ids]


def limit_upper_motor_rate(env, action):
    """Bound physical target speed; no pose sequence or state write is used."""
    if not hasattr(env, '_skill_motor_previous'):
        reset_motor_filter(env, None)
    if not hasattr(env, '_skill_motor_filter_parameters'):
        upper = env.action_manager.get_term('upper_body_joint_pos')
        scale = torch.as_tensor(upper._scale, device=env.device).expand(env.num_envs, 31)
        offset = torch.as_tensor(upper._offset, device=env.device).expand(env.num_envs, 31)
        rate = action.new_tensor([env.cfg.skill_finger_motor_rate_rad_s if '_hand_' in name
                                 else env.cfg.skill_upper_motor_rate_rad_s for name in upper._joint_names])
        env._skill_motor_filter_parameters = scale, offset, rate * env.step_dt
    scale, offset, delta = env._skill_motor_filter_parameters
    desired = action[:, :31] * scale + offset
    previous = env._skill_motor_previous
    filtered = previous + (desired - previous).clamp(min=-delta, max=delta)
    previous.copy_(filtered.detach())
    result = action.clone()
    result[:, :31] = (filtered - offset) / scale
    return result


def standing_action(env, action):
    """Absolute upper targets plus velocity actions; stand skills zero vx/vy/wz."""
    if not torch.isfinite(action).all():
        raise RuntimeError('Nonfinite independent-skill action')
    result = action.clone()
    result[:, 31:] = result[:, 31:].clamp(-1., 1.)
    if env.cfg.skill_name != 'carry':
        result[:, 31:34] = 0.
    else:
        stopped = update(env)['route_done'] | ~cp.carry_ready(env)
        result[stopped, 31:34] = 0.
    if env.cfg.skill_name in ('carry', 'place'):
        # Retain real closing preload while carrying or before each bottle is
        # individually supported at its actual destination. This is a contact
        # interlock, not an attachment or an object-state overwrite.
        allowed = torch.zeros((env.num_envs, 2), dtype=torch.bool, device=env.device)
        if env.cfg.skill_name == 'place':
            _, pos, _, _, _, _, _, goals = mdp.tensors(env)
            near = (torch.linalg.vector_norm(pos[..., :2] - goals[..., :2], dim=-1) < .07) & ((pos[..., 2] - goals[..., 2]).abs() < .025)
            allowed = near & mdp.table_support(env)
        offsets = env.cfg.skill_action_mapping['upper_offset_rad']
        for index, name in enumerate(env.cfg.rsi_upper_joint_order):
            if '_hand_' not in name:
                continue
            side = 0 if name.startswith('left_') else 1
            closed = float(offsets[name])
            safe = result[:, index].clamp(min=0.) if closed > 0. else result[:, index].clamp(max=0.) if closed < 0. else torch.zeros_like(result[:, index])
            result[:, index] = torch.where(allowed[:, side], result[:, index], safe)
    return result
