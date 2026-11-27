"""Right-object-only physical measurements, event transitions and rewards.

No left bottle measurement participates in a mask, reward or termination.
State writes occur only in reset_natural, an Isaac Lab reset event.
"""
from __future__ import annotations
import math
import torch
from dual_bottle.fast_controller import quat_apply, quat_inverse, quat_mul, yaw_quaternion, rotation_error
from .schema import ARM_SUFFIXES, FINGER_SUFFIXES, LEFT_REST_ARM, LEFT_REST_FINGERS

PHASE_NAMES = ("approach", "close", "lift", "retract", "carry", "stop")

# RewardManager multiplies each returned rate by step_dt exactly once.
REWARD_SEMANTICS = {
    "version": "right_single_reward_units_v2",
    "finite_returns": {"hand_progress_per_m": 80., "route_progress_per_m": 60.,
                       "phase_advance": 20., "success": 200., "failure": -200.},
    "running_costs_per_second": {"time": .10, "action_mean_square": .02,
                                 "tilt_normalized": .4, "slip_normalized": .4},
    "manager_dt_conversion": "finite_returns/step_dt + running_rates; manager multiplies by step_dt",
}


def failure_mask(loss_hold, tip_hold, fallen, forbidden):
    """A simultaneous loss/tip/contact remains one terminal failure event."""
    return (loss_hold >= .30) | (tip_hold >= .20) | fallen | forbidden


def reward_rate(progress, route_progress, phase_bonus, success, terminal_failure,
                action, tilt, slip, step_dt):
    """Finite event/distance returns plus per-second costs, in manager units."""
    finite_return = (80.*progress + 60.*route_progress + 20.*phase_bonus
                     + 200.*success.float() - 200.*terminal_failure.float())
    running_rate = (-.10 - .02*action.square().mean(-1)
                    - .4*(tilt/math.radians(30.)).clamp(0., 1.)
                    - .4*(slip.norm(dim=-1)/.02).clamp(0., 1.))
    return finite_return/step_dt + running_rate


def _state(env):
    if not hasattr(env, "_right_state"):
        n, dev = env.num_envs, env.device
        z = lambda *shape: torch.zeros((n, *shape), device=dev)
        robot = env.scene["robot"]
        palm, _ = robot.find_bodies("right_hand_palm_link")
        arm, _ = robot.find_joints([f"right_{s}_joint" for s in ARM_SUFFIXES], preserve_order=True)
        env._right_state = {"phase": z().long(), "hold": z(), "approach_ready": z().bool(),
            "anchor": env.scene["bottle_right"].data.root_pos_w.clone(), "last_tick": -1,
            "success": z().bool(), "phase_bonus": z(), "waypoint": z().long(),
            "route_done": z().bool(), "waypoint_hold": z(), "stop_hold": z(),
            "loss_hold": z(), "tip_hold": z(), "reward": z(), "walk_allowed": z().bool(),
            "previous_potential": z(), "potential_valid": z().bool(), "progress": z(),
            "route_progress": z(), "previous_route_distance": z(), "route_valid": z().bool(),
            "palm_id": palm[0], "arm_ids": arm, "capture_offset": z(3), "capture_valid": z().bool(),
            "route_delta": z(2), "route_yaw_error": z(), "lower_command": z(4),
            "compact_hold": z(), "grasp_hold": z(),
            "retract_position_history": z(5, 3), "retract_position_count": z().long(),
            "position_window_speed": z(), "position_window_speed_valid": z().bool()}
    return env._right_state


def measure(env):
    """Fresh physics view. Returned arrays are not retained as previous samples."""
    s, robot = _state(env), env.scene["robot"]
    r, b = robot.data, env.scene["bottle_right"].data
    palm, pq = r.body_pos_w[:, s["palm_id"]], r.body_quat_w[:, s["palm_id"]]
    controller = getattr(env, "right_controller", None)
    offset = (controller.active_grasp_offset if controller is not None else
              palm.new_tensor((.125, .040, 0.)).expand_as(palm))
    grasp = palm+quat_apply(pq, offset)
    force = torch.stack([env.scene[f"right_{digit}_contact"].data.force_matrix_w.sum(dim=(1, 2))
                         for digit in ("thumb", "index", "middle")], 1)
    normal = force.norm(dim=-1)
    contact = normal > .25
    grasped = contact[:, 0] & (contact[:, 1] | contact[:, 2])
    support_force = env.scene["bottle_right_support"].data.force_matrix_w.sum(dim=(1, 2))
    support_z = support_force[:, 2].clamp_min(0.)
    supported = support_z > .5
    axis = quat_apply(b.root_quat_w, palm.new_tensor((0., 0., 1.)).expand_as(palm))
    tilt = torch.acos(axis[:, 2].clamp(-1., 1.))
    yawq = yaw_quaternion(r.root_quat_w)
    bottle_b = quat_apply(quat_inverse(yawq), b.root_pos_w-r.root_pos_w)
    relative = quat_apply(quat_inverse(pq), b.root_pos_w-palm)
    slip = torch.where(s["capture_valid"][:, None], relative-s["capture_offset"], 0.)
    lift = b.root_pos_w[:, 2]-env.scene.env_origins[:, 2]-env.cfg.bottle_rest_z
    upright = tilt < math.radians(20.)
    compact = ((bottle_b[:, 0] >= .15) & (bottle_b[:, 0] <= .46)
               & (bottle_b[:, 1] <= -.08) & (bottle_b[:, 1] >= -.36)
               & (bottle_b[:, 2] >= .13) & (bottle_b[:, 2] <= .46))
    root_speed = r.root_lin_vel_w[:, :2].norm(dim=-1)
    standing = ((root_speed < .05) & (r.root_ang_vel_w[:, 2].abs() < .10)
                & (r.projected_gravity_b[:, 2] < -math.cos(math.radians(15.))))
    finite = (torch.isfinite(r.root_state_w).all(-1) & torch.isfinite(r.joint_pos).all(-1)
              & torch.isfinite(b.root_state_w).all(-1))
    retraction_target_error_m = (b.root_pos_w-compact_target(env, {
        "robot": robot, "yaw_quat": yawq, "palm": palm})).norm(dim=-1)
    payload_linear_speed = b.root_lin_vel_w.norm(dim=-1)
    retract_ready = ((retraction_target_error_m <= env.cfg.right_retract_ready_distance_m)
                     & s["position_window_speed_valid"]
                     & (s["position_window_speed"] <= env.cfg.right_retract_ready_bottle_speed_m_s))
    return {"robot": robot, "bottle": b, "palm": palm, "palm_quat": pq, "grasp": grasp,
            "yaw_quat": yawq, "bottle_heading": bottle_b, "axis_world": axis,
            "relative": relative, "slip": slip, "force_world": force, "digit_normal": normal,
            "digit_contact": contact, "grasped": grasped, "support_z": support_z,
            "supported": supported, "tilt": tilt, "upright": upright, "lift": lift,
            "compact": compact, "standing": standing, "root_speed": root_speed, "finite": finite,
            "retraction_target_error_m": retraction_target_error_m,
            "retract_ready": retract_ready, "payload_linear_speed": payload_linear_speed,
            "instant_com_speed": payload_linear_speed,
            "position_window_speed": s["position_window_speed"],
            "position_window_speed_valid": s["position_window_speed_valid"]}


def update_retract_position_speed(env, s):
    """Measure world link displacement over five actual control intervals.

    The first five samples only populate history; no initial zero is evidence
    of stability. Called once per common step by update, never by diagnostics.
    """
    if (env.cfg.right_retract_speed_estimator != "world_link_position_fd"
            or abs(env.cfg.right_retract_speed_window_s-5*env.step_dt) > 1.e-8):
        raise ValueError("Retract speed requires a five-control-interval world link position window")
    position = env.scene["bottle_right"].data.root_link_pos_w
    history = s["retract_position_history"]
    valid = s["retract_position_count"] >= 5
    speed = (position-history[:, 0]).norm(dim=-1)/env.cfg.right_retract_speed_window_s
    s["position_window_speed"][:] = torch.where(valid, speed, 0.)
    s["position_window_speed_valid"].copy_(valid)
    history[:, :-1].copy_(history[:, 1:].clone())
    history[:, -1].copy_(position.detach())
    s["retract_position_count"].add_(1).clamp_max_(5)


def compact_target(env, m):
    target = m["robot"].data.root_pos_w + quat_apply(m["yaw_quat"],
        m["palm"].new_tensor(env.cfg.right_compact_target_heading).expand_as(m["palm"]))
    target[:, 2] = torch.maximum(target[:, 2], env.scene.env_origins[:, 2]+env.cfg.bottle_rest_z+.13)
    return target


def hand_target(env, s, m):
    target = s["anchor"].clone()
    pre = target+quat_apply(m["yaw_quat"], target.new_tensor((-.06, 0., .08)).expand_as(target))
    target = torch.where(((s["phase"] == 0) & ~s["approach_ready"])[:, None], pre, target)
    lifted = s["anchor"].clone(); lifted[:, 2] = torch.maximum(
        lifted[:, 2], env.scene.env_origins[:, 2]+env.cfg.bottle_rest_z+.14)
    target = torch.where((s["phase"] == 2)[:, None], lifted, target)
    return torch.where((s["phase"] >= 3)[:, None], compact_target(env, m), target)


def route_command(env, s, m):
    if getattr(env.cfg, 'right_route_mode', 'waypoints') == 'continuous_arc_v1':
        # Frozen pickup observations keep their original route features, while
        # the old waypoint FSM must never mutate the continuous carry state.
        keys = ('route_delta', 'route_yaw_error', 'route_done', 'waypoint', 'waypoint_hold',
                'route_progress', 'previous_route_distance', 'route_valid')
        legacy_state = {**s, **{key: s[key].clone() for key in keys}}
        legacy = waypoint_route_command(env, legacy_state, m)
        pickup = s['phase'] < 4
        for key in keys:
            s[key][pickup] = legacy_state[key][pickup]
        from .smooth_navigation import route_command as smooth_command
        return smooth_command(env, s, m, legacy)
    return waypoint_route_command(env, s, m)


def waypoint_route_command(env, s, m):
    """Geometric navigation only; no actor action can cancel this command."""
    root = m["robot"].data.root_pos_w
    route = root.new_tensor(env.cfg.right_route_waypoints)
    idx = s["waypoint"].clamp_max(len(route)-1)
    target = route[idx]
    delta_world = target[:, :2]+env.scene.env_origins[:, :2]-root[:, :2]
    delta3 = torch.cat((delta_world, torch.zeros_like(delta_world[:, :1])), -1)
    delta = quat_apply(quat_inverse(m["yaw_quat"]), delta3)[:, :2]
    yaw = 2.*torch.atan2(m["yaw_quat"][:, 3], m["yaw_quat"][:, 0])
    yaw_error = torch.atan2(torch.sin(target[:, 2]-yaw), torch.cos(target[:, 2]-yaw))
    distance = delta.norm(dim=-1)
    s["route_delta"].copy_(delta); s["route_yaw_error"].copy_(yaw_error)
    active = (s["phase"] == 4) & s["walk_allowed"] & ~s["route_done"]
    # Original measured-room defaults remain15mm. Audited expanded-room
    # revisions may specify wider route tolerances while keeping final-stop
    # predicates and all physical contact/failure checks unchanged.
    corridor = (idx == 5) | (idx == 6)
    corridor_position_tolerance = float(getattr(env.cfg, "right_corridor_position_tolerance_m", .015))
    corridor_alignment_tolerance = float(getattr(env.cfg, "right_corridor_alignment_tolerance_m", .015))
    tolerance = torch.where(corridor, corridor_position_tolerance, .085)
    yaw_tol = torch.where(corridor, .05, .20)
    turning = yaw_error.abs() > .30
    planar = delta*2.5
    norm = planar.norm(dim=-1, keepdim=True).clamp_min(1.e-8)
    planar = planar/norm*torch.minimum(norm, norm.new_full(norm.shape, .15))
    min_correction = (distance > tolerance) & ~corridor & ~turning
    speed = planar.norm(dim=-1)
    planar = torch.where((min_correction & (speed < .10))[:, None],
                         planar/speed[:, None].clamp_min(1.e-8)*.10, planar)
    planar[:, 0] = torch.where(turning, 0., planar[:, 0])
    planar[:, 1] = torch.where(turning, torch.sign(yaw_error)*.10, planar[:, 1])
    wz = (yaw_error*2.).clamp(-.60, .60)
    # Corridor correction is in world XY to avoid yaw-coupled sign errors.
    lateral_error = env.cfg.right_corridor_center_y+env.scene.env_origins[:, 1]-root[:, 1]
    signed_alignment = getattr(env.cfg, "right_corridor_signed_alignment", False)
    corridor_speed = float(getattr(env.cfg, "right_corridor_speed_max_m_s", .08)) if signed_alignment else .08
    vy_world = (4.*lateral_error-.75*m["robot"].data.root_lin_vel_w[:, 1]).clamp(-corridor_speed, corridor_speed)
    aligned = (lateral_error.abs() <= corridor_alignment_tolerance) & (yaw_error.abs() <= .08)
    if signed_alignment:
        minimum = env.cfg.right_corridor_correction_min_m_s
        # Command corrective steps outside the declared physical envelope,
        # including backward recovery after overshoot.
        velocity_world = m["robot"].data.root_lin_vel_w
        lateral_step = ((lateral_error.abs() > max(.04, corridor_alignment_tolerance)) & (vy_world.abs() < minimum)
                        & (vy_world*lateral_error >= 0.) & (velocity_world[:, 1].abs() < minimum*.8))
        vy_world = torch.where(lateral_step, lateral_error.sign()*minimum, vy_world)
        vx_correction = (delta_world[:, 0]*2.5).clamp(-corridor_speed, corridor_speed)
        x_step = ((delta_world[:, 0].abs() > corridor_position_tolerance) & (vx_correction.abs() < minimum)
                  & (velocity_world[:, 0].abs() < minimum*.8))
        vx_correction = torch.where(x_step, delta_world[:, 0].sign()*minimum, vx_correction)
        vx_world = torch.where(aligned, vx_correction, 0.)
    else:
        vx_world = torch.where(aligned, torch.minimum(delta_world[:, 0].clamp_min(0.)*2.5,
                                                     delta_world.new_full((env.num_envs,), .10)), 0.)
    corr_world = torch.stack((vx_world, vy_world, torch.zeros_like(vx_world)), -1)
    corr_body = quat_apply(quat_inverse(m["yaw_quat"]), corr_world)[:, :2]
    planar = torch.where(corridor[:, None], corr_body, planar)
    command = root.new_zeros((env.num_envs, 4)); command[:, 3] = 1.
    command[:, :2] = planar/root.new_tensor((.35, .20))
    command[:, 2] = wz/.60
    command[~active, :3] = 0.
    reached = active & (distance < tolerance) & (yaw_error.abs() < yaw_tol)
    s["waypoint_hold"][:] = torch.where(reached, s["waypoint_hold"]+env.step_dt, 0.)
    advance = s["waypoint_hold"] >= .12
    final = advance & (idx == len(route)-1)
    s["route_done"] |= final
    s["waypoint"][advance & ~final] += 1
    s["waypoint_hold"][advance] = 0.
    s["route_progress"][:] = torch.where(s["route_valid"] & active,
        (s["previous_route_distance"]-distance).clamp(-.025, .025), 0.)
    s["previous_route_distance"][:] = distance
    s["route_valid"][:] = active & ~advance
    return command.clamp(-1., 1.)


def update(env):
    s = _state(env)
    if s["last_tick"] == int(env.common_step_counter):
        return s
    s["last_tick"] = int(env.common_step_counter)
    s["phase_bonus"].zero_(); s["progress"].zero_(); s["route_progress"].zero_()
    update_retract_position_speed(env, s)
    m = measure(env); phase = s["phase"].clone()
    controller = getattr(env, "right_controller", None)
    preload = (controller.closed_preload_ready if controller is not None else torch.zeros_like(s["success"]))
    pre = s["anchor"]+quat_apply(m["yaw_quat"], s["anchor"].new_tensor((-.06, 0., .08)).expand_as(s["anchor"]))
    oriented = rotation_error(m["yaw_quat"], m["palm_quat"]).norm(dim=-1) < math.radians(12.)
    pre_ready = ((m["grasp"]-pre).norm(dim=-1) < .02) & oriented & m["upright"]
    s["approach_ready"] |= (phase == 0) & pre_ready
    near = (m["grasp"]-s["anchor"]).norm(dim=-1) < .012
    retained = m["grasped"] & m["upright"] & m["finite"]
    payload = retained & ~m["supported"] & (m["lift"] >= .08)
    enclosed = torch.ones_like(retained)
    if getattr(env.cfg, "right_require_three_digit_preload", False):
        enclosed = (m["digit_normal"] > env.cfg.right_preload_contact_min_n).all(-1)
    conditions = torch.stack((s["approach_ready"] & near & oriented & m["upright"],
        retained & preload & enclosed, payload & (m["lift"] >= .12),
        payload & m["compact"] & m["standing"] & m["retract_ready"] & enclosed, payload & m["compact"],
        payload & m["compact"] & m["standing"]), -1)
    condition = conditions.gather(1, phase[:, None]).squeeze(1)
    s["hold"][:] = torch.where(condition, s["hold"]+env.step_dt, 0.)
    required = s["hold"].new_tensor((.08, .30, .30, .50, .30, 1.))[phase]
    advance = condition & (s["hold"] >= required) & (phase < 4)
    start_lift = advance & (phase == 1)
    s["anchor"][start_lift] = m["bottle"].root_pos_w[start_lift].detach()
    s["capture_offset"][start_lift] = m["relative"][start_lift].detach()
    s["capture_valid"] |= start_lift
    s["phase"][advance] += 1; s["phase_bonus"][advance] = 1.
    s["hold"][advance] = 0.
    s["compact_hold"][:] = torch.where(payload & m["compact"], s["compact_hold"]+env.step_dt, 0.)
    s["walk_allowed"][:] = (s["phase"] == 4) & payload & m["compact"] & (s["compact_hold"] >= .30)
    s["lower_command"].copy_(route_command(env, s, m))
    done_route = (s["phase"] == 4) & s["route_done"]
    s["phase"][done_route] = 5; s["hold"][done_route] = 0.
    s["lower_command"][done_route, :3] = 0.
    pick_success = (s["phase"] >= 4) & payload & m["compact"] & m["standing"]
    full_success = (s["phase"] == 5) & condition & (s["hold"] >= 1.)
    s["success"][:] = pick_success if env.cfg.right_pick_only else full_success
    if env.cfg.right_pick_only:
        s["lower_command"][:, :3] = 0.
        s["walk_allowed"].zero_()
    loss = ((phase == 2) & ~retained) | ((phase >= 3) & ~payload)
    s["loss_hold"][:] = torch.where(loss, s["loss_hold"]+env.step_dt, 0.)
    s["tip_hold"][:] = torch.where(m["tilt"] > math.radians(30.), s["tip_hold"]+env.step_dt, 0.)
    distance = (hand_target(env, s, m)-m["grasp"]).norm(dim=-1)
    valid_potential = s["potential_valid"] & ~advance & (s["phase"] < 4)
    s["progress"][:] = torch.where(valid_potential,
        (s["previous_potential"]-distance).clamp(-.02, .02), 0.)
    s["previous_potential"][:] = distance; s["potential_valid"][:] = ~advance
    action = getattr(env, "_right_last_policy_action", distance.new_zeros((env.num_envs, 8)))
    terminal_failure = failure_mask(s["loss_hold"], s["tip_hold"],
                                    fallen_or_invalid(env), forbidden_contact(env))
    s["reward"][:] = reward_rate(s["progress"], s["route_progress"], s["phase_bonus"],
        s["success"], terminal_failure, action, m["tilt"], m["slip"], env.step_dt)
    return s


def get_targets(env):
    s, m = update(env), measure(env)
    return {"hand_target_world": hand_target(env, s, m), "phase": s["phase"],
            "grip_prior": (s["phase"] >= 1).float(),
            "latch_allowed": (s["phase"] >= 2) & m["grasped"] & m["upright"],
            "lower_command_normalized": s["lower_command"].clone()}


def reset_natural(env, env_ids):
    """Reset-only neutral stance and untouched tabletop bottles; no held bank."""
    import isaaclab.envs.mdp as base_mdp
    if getattr(env.cfg,"right_pick_reset_randomization_enabled",False):
        from .pick_reset_randomization import get_randomizer
        with get_randomizer(env).templates(env_ids):
            base_mdp.reset_scene_to_default(env, env_ids, reset_joint_targets=True)
    else:
        base_mdp.reset_scene_to_default(env, env_ids, reset_joint_targets=True)
    robot = env.scene["robot"]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    values = {f"left_{s}_joint": q for s, q in zip(ARM_SUFFIXES, LEFT_REST_ARM)}
    values.update({f"left_hand_{s}_joint": q for s, q in zip(FINGER_SUFFIXES, LEFT_REST_FINGERS)})
    values.update({f"right_hand_{s}_joint": 0. for s in FINGER_SUFFIXES})
    ids, names = robot.find_joints(list(values), preserve_order=True)
    q = torch.tensor([values[x] for x in names], device=env.device).expand(len(env_ids), -1)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=ids, env_ids=env_ids)
    robot.set_joint_position_target(q, joint_ids=ids, env_ids=env_ids)
    s = _state(env)
    excluded = {"last_tick", "palm_id", "arm_ids"}
    for key, value in s.items():
        if key not in excluded:
            value[env_ids] = 0
    s["anchor"][env_ids] = env.scene["bottle_right"].data.root_pos_w[env_ids].clone()
    s["lower_command"][env_ids, 3] = 1.
    s["last_tick"] = int(env.common_step_counter)
    follower = getattr(env, '_right_smooth_follower', None)
    if follower is not None:
        follower.reset(env_ids)


def reward(env): return update(env)["reward"]
def success(env): return update(env)["success"]
def lost_payload(env): return update(env)["loss_hold"] >= .30
def tipped(env): return update(env)["tip_hold"] >= .20


def fallen_or_invalid(env):
    m = measure(env); r = m["robot"].data
    return ((r.root_pos_w[:, 2]-env.scene.env_origins[:, 2] < .45)
            | (r.projected_gravity_b[:, 2] > -math.cos(math.radians(55.)))
            | (m["bottle"].root_pos_w[:, 2]-env.scene.env_origins[:, 2] < .35) | ~m["finite"])


def forbidden_contact(env):
    sensor = env.scene["body_contacts"]
    ids = [i for i, name in enumerate(sensor.body_names) if "ankle" not in name and "hand" not in name]
    return sensor.data.net_forces_w[:, ids].norm(dim=-1).amax(-1) > 40.


def last_policy_action(env):
    return getattr(env, "_right_last_policy_action", torch.zeros((env.num_envs, 8), device=env.device))


def observe_task(env):
    s, m = update(env), measure(env)
    inv = quat_inverse(m["yaw_quat"])
    r, b = m["robot"].data, m["bottle"]
    controller = getattr(env, "right_controller", None)
    error = (controller.last_orientation_error if controller is not None else torch.zeros_like(m["palm"]))
    effort = r.applied_torque[:, s["arm_ids"]]/r.joint_effort_limits.expand(env.num_envs, -1)[:, s["arm_ids"]].clamp_min(1.e-6)
    features = (m["bottle_heading"], quat_apply(inv, m["axis_world"]),
        quat_apply(inv, b.root_lin_vel_w), quat_apply(inv, b.root_ang_vel_w),
        quat_apply(inv, b.root_pos_w-m["grasp"]), quat_apply(inv, error),
        m["digit_normal"].clamp_max(100.)*.1, m["support_z"][:, None].clamp_max(100.)*.1,
        m["lift"][:, None], m["slip"], torch.nn.functional.one_hot(s["phase"], 6).float(),
        s["route_delta"], torch.stack((s["route_yaw_error"].sin(), s["route_yaw_error"].cos()), -1),
        torch.stack((m["grasped"], m["upright"], m["compact"], s["walk_allowed"]), -1).float(),
        effort.clamp(-2., 2.), b.root_ang_vel_w.norm(dim=-1, keepdim=True))
    result = torch.cat(features, -1)
    if result.shape[-1] != 48:
        raise RuntimeError("Single bottle task schema requires exactly48 features")
    return result


def diagnostic_state(env):
    """Read-only view; never calls update or alters event/controller memory."""
    s, m = _state(env), measure(env)
    r = m["robot"].data
    result = {k: s[k] for k in ("phase", "hold", "success", "waypoint", "route_done", "walk_allowed",
        "loss_hold", "tip_hold", "lower_command", "route_delta", "route_yaw_error", "compact_hold")}
    result.update({k: m[k] for k in ("grasp", "palm", "palm_quat", "digit_normal", "digit_contact",
        "grasped", "support_z", "supported", "tilt", "lift", "compact", "standing", "slip",
        "retraction_target_error_m", "retract_ready", "payload_linear_speed",
        "instant_com_speed", "position_window_speed", "position_window_speed_valid")})
    result["right_bottle_pose"] = env.scene["bottle_right"].data.root_state_w
    result["left_bottle_pose_diagnostic_only"] = env.scene["bottle_left"].data.root_state_w
    feet, _ = m["robot"].find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
    result["feet_link_pose"] = r.body_link_state_w[:, feet, :7]
    result["feet_link_twist"] = r.body_link_vel_w[:, feet]
    return result
