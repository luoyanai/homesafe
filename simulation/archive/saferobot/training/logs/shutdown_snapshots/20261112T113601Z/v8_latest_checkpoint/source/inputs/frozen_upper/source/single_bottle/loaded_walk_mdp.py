"""Measured payload/base locomotion rewards for the independent leg learner.

The existing natural pickup and geometric route FSM remains the authority.
Only reset_natural may write physical state. Rollout functions read sensors and
update task/filter memory; they never reposition a robot or payload.
"""
from __future__ import annotations
import math
import torch
from dual_bottle.fast_controller import quat_apply, quat_inverse
from . import mdp as right_mdp

REWARD_SEMANTICS = {
    "version": "right_loaded_walk_reward_units_v2_roll_stability",
    "finite_returns": {"route_progress_per_m": 60., "yaw_progress_per_rad": 15.,
                       "waypoint": 10., "success": 500., "physical_failure": -2000.},
    "maximum_running_cost_per_s": 12., "episode_horizon_s": 150.,
    "manager_dt_conversion": "finite_returns/step_dt + running_rates; manager multiplies once",
    "early_failure_bound": "2000 > 150*12; avoidable bounded running costs cannot pay for physical failure",
    "torso_roll_target_scale_deg": 6., "torso_roll_rate_scale_rad_s": .3,
    "lateral_stability_change": "Additional bounded torso roll and roll-rate costs; actual route-progress reward retained so standing is not task completion",
    "standing_reward": 0., "upper_source": "fixed pretrained upper policy or explicit analytic ablation",
}
# Every cost below is nonnegative and clipped to1 before applying its weight.
COST_WEIGHTS = {"tracking": 2., "root_tilt": 2., "root_angular": 1.,
    "torso_tilt": 1., "torso_angular": 1., "torso_roll": .5, "torso_roll_rate": .5, "palm_acceleration": .5,
    "bottle_acceleration": .5, "slip": 1., "bottle_tilt": 1.,
    "foot_slip": .5, "residual": .1, "residual_rate": .1, "effort": .2}
assert .1+sum(COST_WEIGHTS.values()) <= REWARD_SEMANTICS["maximum_running_cost_per_s"]


def reward_rate(route_progress, yaw_progress, waypoint_event, success, failure,
                costs, step_dt):
    finite = (60.*torch.nan_to_num(route_progress)+15.*torch.nan_to_num(yaw_progress)+10.*waypoint_event.float()
              +500.*success.float()-2000.*failure.float())
    running = torch.full_like(route_progress, -.1)
    for name, weight in COST_WEIGHTS.items():
        running -= weight*torch.nan_to_num(costs[name], nan=1., posinf=1., neginf=1.).clamp(0., 1.)
    return finite/step_dt+running


def _lower(env):
    return env.action_manager.get_term("lower_body_joint_pos")


def _state(env):
    if not hasattr(env, "_loaded_walk_state"):
        z = lambda *shape: torch.zeros((env.num_envs, *shape), device=env.device)
        robot = env.scene["robot"]
        torso, _ = robot.find_bodies("torso_link")
        feet, _ = robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
        sensor = env.scene["body_contacts"]
        contact_ids = [sensor.body_names.index(robot.body_names[i]) for i in feet]
        env._loaded_walk_state = {"last_tick": -1, "torso_id": torso[0], "feet_ids": feet,
            "foot_contact_ids": contact_ids, "valid": z().bool(), "palm_velocity": z(3),
            "bottle_velocity": z(3), "yaw_error": z(), "waypoint": z().long(),
            "walk_entered": z().bool(), "locomotion_latched": z().bool(), "hard_failure": z().bool(), "reward": z(), "yaw_progress": z(), "waypoint_event": z().bool(),
            "palm_acceleration": z(3), "bottle_acceleration": z(3), "active": z().bool()}
    return env._loaded_walk_state


def physical_ready(env, s=None, m=None):
    s = right_mdp.update(env) if s is None else s
    m = right_mdp.measure(env) if m is None else m
    return ((s["phase"] >= 4) & m["grasped"] & m["upright"] & m["compact"]
            & ~m["supported"] & (m["lift"] >= .08) & m["finite"])



def locomotion_enabled(env):
    """Latch verified handoff until confirmed failure or episode reset.

    A single missed digit contact or a brief upright/compact threshold crossing
    still affects real FSM measurements and rewards, but cannot abruptly remove
    an already executing leg residual. Existing termination hold times apply.
    """
    s, m, w = right_mdp.update(env), right_mdp.measure(env), _state(env)
    failure = right_mdp.failure_mask(s["loss_hold"], s["tip_hold"],
        right_mdp.fallen_or_invalid(env), right_mdp.forbidden_contact(env))
    w["hard_failure"].copy_(failure)
    w["locomotion_latched"] |= physical_ready(env, s, m)
    w["locomotion_latched"] &= (s["phase"] >= 4) & ~failure
    return w["locomotion_latched"]


def prepare_navigation(env):
    """Enter the backoff waypoint directly, avoiding an origin correction lurch.

    Called before the controller consumes route targets. This is a new family
    navigation rule, not an alteration of existing V2 task semantics.
    """
    s, m, w = right_mdp.update(env), right_mdp.measure(env), _state(env)
    enter = physical_ready(env, s, m) & ~w["walk_entered"]
    if getattr(env.cfg, 'right_route_mode', 'waypoints') == 'continuous_arc_v1':
        # The continuous follower owns measured progress and never jumps to
        # a new target on handoff. Its command was computed once in update().
        w['walk_entered'] |= enter
        w['valid'][enter] = False
        return s
    if enter.any():
        s["waypoint"][enter] = min(1, len(env.cfg.right_route_waypoints)-1)
        s["waypoint_hold"][enter] = 0.
        s["route_valid"][enter] = False
        # route_command evaluates every clone. Preserve non-entering FSM and
        # progress buffers so asynchronous transitions cannot advance others.
        keys = ("route_delta", "route_yaw_error", "waypoint_hold", "route_done", "waypoint",
                "route_progress", "previous_route_distance", "route_valid")
        saved = {key: s[key].clone() for key in keys}
        command = right_mdp.route_command(env, s, m)
        for key, value in saved.items():
            s[key][~enter] = value[~enter]
        s["lower_command"][enter] = command[enter]
        w["walk_entered"][enter] = True
        w["valid"][enter] = False
    return s


def update(env):
    w = _state(env)
    if w["last_tick"] == int(env.common_step_counter):
        return w
    w["last_tick"] = int(env.common_step_counter)
    s, m = right_mdp.update(env), right_mdp.measure(env)
    r, b = m["robot"].data, m["bottle"]
    lower, dt = _lower(env), env.step_dt
    mem = lower.residual
    active = s["phase"] >= 4
    w["active"].copy_(active)
    pv = r.body_link_vel_w[:, s["palm_id"], :3]
    bv = b.root_link_lin_vel_w
    valid = w["valid"] & active
    w["palm_acceleration"].copy_(torch.where(valid[:, None], (pv-w["palm_velocity"])/dt, 0.))
    w["bottle_acceleration"].copy_(torch.where(valid[:, None], (bv-w["bottle_velocity"])/dt, 0.))
    same_waypoint = w["waypoint"] == s["waypoint"]
    w["yaw_progress"].copy_(torch.where(valid & same_waypoint,
        (w["yaw_error"]-s["route_yaw_error"].abs()).clamp(-.1, .1), 0.))
    w["waypoint_event"].copy_(valid & (s["waypoint"] > w["waypoint"]))
    torso_q = r.body_quat_w[:, w["torso_id"]]
    gravity = quat_apply(quat_inverse(torso_q), pv.new_tensor((0., 0., -1.)).expand_as(pv))
    torso_omega = quat_apply(quat_inverse(torso_q), r.body_link_vel_w[:, w["torso_id"], 3:])
    root_omega = quat_apply(quat_inverse(r.root_quat_w), r.root_ang_vel_w)
    # Track physical command actually sent to the frozen teacher this interval.
    command = mem.command
    velocity_h = quat_apply(quat_inverse(m["yaw_quat"]), r.root_lin_vel_w)
    error = torch.cat(((velocity_h[:, :2]-command[:, :2])/pv.new_tensor((.15, .15)),
                       ((root_omega[:, 2]-command[:, 2])/.6)[:, None]), -1)
    foot_force = env.scene["body_contacts"].data.net_forces_w[:, w["foot_contact_ids"]]
    foot_contact = foot_force[..., 2] > 5.
    foot_speed2 = r.body_link_vel_w[:, w["feet_ids"], :2].square().sum(-1)/(.15**2)
    foot_slip = (foot_speed2.clamp_max(1.)*foot_contact).sum(-1)/foot_contact.sum(-1).clamp_min(1)
    effort = r.applied_torque[:, lower._joint_ids]/r.joint_effort_limits.expand(env.num_envs, -1)[:, lower._joint_ids].clamp_min(1.e-6)
    costs = {"tracking": error.square().mean(-1),
        "root_tilt": r.projected_gravity_b[:, :2].square().sum(-1)/(math.sin(math.radians(15.))**2),
        "root_angular": root_omega[:, :2].square().sum(-1)/(.6**2),
        "torso_tilt": gravity[:, :2].square().sum(-1)/(math.sin(math.radians(15.))**2),
        "torso_angular": torso_omega[:, :2].square().sum(-1)/(.6**2),
        "torso_roll": gravity[:, 1].square()/(math.sin(math.radians(6.))**2),
        "torso_roll_rate": torso_omega[:, 0].square()/(.3**2),
        "palm_acceleration": w["palm_acceleration"].square().sum(-1)/4.,
        "bottle_acceleration": w["bottle_acceleration"].square().sum(-1)/4.,
        "slip": m["slip"].square().sum(-1)/(.02**2),
        "bottle_tilt": (m["tilt"]/math.radians(30.)).square(), "foot_slip": foot_slip,
        "residual": (mem.executed/mem.bound).square().mean(-1),
        "residual_rate": ((mem.executed-mem.previous_executed)/(dt*mem.slew)).square().mean(-1),
        "effort": effort.square().mean(-1)}
    # Leg learner has no intervention during pickup. No stability reward is
    # accumulated for standing; after handoff all bounded costs apply at stop.
    costs = {name: torch.where(active, value, 0.) for name, value in costs.items()}
    failure = right_mdp.failure_mask(s["loss_hold"], s["tip_hold"],
        right_mdp.fallen_or_invalid(env), right_mdp.forbidden_contact(env))
    w["reward"].copy_(reward_rate(s["route_progress"], w["yaw_progress"], w["waypoint_event"],
        s["success"], failure, costs, dt))
    curriculum = getattr(env, "loaded_walk_curriculum", None)
    if curriculum is not None:
        terminal = failure | s["success"] | (env.episode_length_buf >= env.max_episode_length)
        curriculum.observe(s["waypoint"], m["grasped"] & m["upright"] & m["finite"],
                           s["route_progress"], terminal, failure)
    w["palm_velocity"].copy_(pv.detach()); w["bottle_velocity"].copy_(bv.detach())
    w["yaw_error"].copy_(s["route_yaw_error"].abs()); w["waypoint"].copy_(s["waypoint"])
    w["valid"].copy_(active)
    return w


def reward(env):
    return update(env)["reward"] * float(getattr(env.cfg, "loaded_walk_reward_scale", 1.))


def physical_teacher_command(env):
    return _lower(env).residual.command


def previous_leg_residual(env):
    lower = _lower(env)
    # Observation and actor use canonical joint names, independent of native
    # articulation ordering. Teacher history retains its native ordering.
    from .loaded_walk_schema import ACTION_NAMES
    order = [lower._joint_names.index(name) for name in ACTION_NAMES]
    return lower.residual.executed[:, order]


def observe_payload(env):
    s, m = right_mdp.update(env), right_mdp.measure(env)
    r, b, inv = m["robot"].data, m["bottle"], quat_inverse(m["yaw_quat"])
    effort = r.applied_torque[:, s["arm_ids"]]/r.joint_effort_limits.expand(env.num_envs, -1)[:, s["arm_ids"]].clamp_min(1.e-6)
    result = torch.cat((m["bottle_heading"], quat_apply(inv, m["axis_world"]),
        quat_apply(inv, b.root_lin_vel_w), quat_apply(inv, b.root_ang_vel_w),
        quat_apply(inv, b.root_pos_w-m["grasp"]), m["slip"], m["digit_normal"].clamp_max(100.)*.1,
        effort.clamp(-2., 2.), m["compact"][:, None].float(), m["upright"][:, None].float(),
        m["supported"][:, None].float(), m["lift"][:, None]), -1)
    if result.shape != (env.num_envs, 32):
        raise RuntimeError("Loaded payload schema requires32 physical measurements")
    return result


def reset_natural(env, env_ids):
    right_mdp.reset_natural(env, env_ids)
    if hasattr(env, "_loaded_walk_state"):
        ids = slice(None) if env_ids is None else env_ids
        for key, value in env._loaded_walk_state.items():
            if isinstance(value, torch.Tensor):
                value[ids] = 0


def reset_conditional_unavailable(env, env_ids):
    raise RuntimeError("Conditional LoadedWalk is unavailable: a provenance-checked right-only natural grasp bank and post-reset controller restoration must be implemented first. Use PickLoadedWalk for natural tabletop starts.")



def diagnostic_state(env):
    """Read-only trace supplement; never advances FSM or command filters."""
    lower = _lower(env)
    mem, filt = lower.residual, lower.command_filter
    result = {"leg_joint_names_native": tuple(lower._joint_names),
        "policy_leg_request_canonical": env._loaded_walk_last_policy_action,
        "teacher_raw12": lower.raw_actions, "teacher_affine_target_rad": mem.teacher_target,
        "teacher_clipped_baseline_rad": mem.teacher_baseline,
        "leg_residual_requested_rad": mem.requested,
        "leg_residual_slew_limited_rad": mem.slew_limited,
        "leg_residual_executed_rad": mem.executed,
        "leg_target_final_rad": mem.final_target, "leg_residual_blend": mem.blend,
        "leg_residual_enabled_latched": mem.enabled,
        "leg_residual_confirmed_failure": mem.hard_failure,
        "teacher_command_requested_physical": filt.requested,
        "teacher_command_filtered_preclip_physical": filt.filtered_preclip,
        "teacher_command_hard_clipped": filt.clipped,
        "teacher_command_emergency_stop": filt.emergency_stop,
        "teacher_command_executed_physical": mem.command,
        "teacher_command_acceleration": filt.acceleration,
        "teacher_command_acceleration_scale": filt.acceleration_scale}
    if hasattr(env, "_loaded_walk_state"):
        result.update({key: env._loaded_walk_state[key] for key in (
            "palm_acceleration", "bottle_acceleration", "yaw_progress", "waypoint_event", "active")})
    curriculum = getattr(env, "loaded_walk_curriculum", None)
    if curriculum is not None:
        result["curriculum"] = {"level": curriculum.level, "settle_elapsed_s": curriculum.elapsed,
            "corner_passes": curriculum.corner_passes, "corner_failures": curriculum.corner_failures}
    if hasattr(env, '_right_smooth_diagnostic'):
        result['smooth_route'] = env._right_smooth_diagnostic
    waist = getattr(getattr(env, "right_controller", None), "waist_balance", None)
    if waist is not None:
        result["waist_balance"] = waist.telemetry
    return result
