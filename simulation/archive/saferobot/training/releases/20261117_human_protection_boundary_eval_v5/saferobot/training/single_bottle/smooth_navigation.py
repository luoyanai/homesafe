"""Native task adapter for the opt-in measurement-driven smooth follower."""
from __future__ import annotations

import torch
from .smooth_route import SmoothRouteConfig, SmoothRouteFollower


def route_command(env, state, measured, legacy_command):
    robot = measured['robot'].data
    follower = getattr(env, '_right_smooth_follower', None)
    if follower is None:
        follower = SmoothRouteFollower(env.num_envs, env.device,
            cfg=SmoothRouteConfig(**env.cfg.right_smooth_route_config), dtype=robot.root_pos_w.dtype)
        env._right_smooth_follower = follower
    yaw_quat = measured['yaw_quat']
    yaw = 2. * torch.atan2(yaw_quat[:, 3], yaw_quat[:, 0])
    active = (state['phase'] == 4) & state['walk_allowed'] & ~state['route_done']
    output = follower.step(robot.root_pos_w[:, :2] - env.scene.env_origins[:, :2], yaw,
        robot.root_lin_vel_w[:, :2], robot.root_ang_vel_w[:, 2], active, env.step_dt,
        tick=int(env.common_step_counter))
    # Pickup uses the exact legacy navigation features of frozen Pick49.
    # The upper provider latches its last real action at physical phase4.
    use = state['phase'] >= 4
    for key, field in [('route_delta', 'route_delta_body'), ('route_yaw_error', 'route_yaw_error'),
                       ('route_progress', 'progress_delta_m'), ('waypoint', 'milestone'),
                       ('route_done', 'route_done')]:
        state[key][use] = output[field][use]
    state['route_valid'][use] = active[use]
    state['waypoint_hold'][use] = follower.stop_hold[use]
    state['previous_route_distance'][use] = (output['route_length_m'] - output['arc_progress_m'])[use]
    result = legacy_command.clone()
    result[use] = output['normalized_command'][use]
    env._right_smooth_diagnostic = output
    return result
