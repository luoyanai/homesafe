"""CPU geometry/command checks for the opt-in continuous route candidate.

Run: PYTHONPATH=training training/.venv/bin/python -m single_bottle.smooth_route_check_cpu
Synthetic path following is a controller interface test, not PhysX or AGILE
locomotion evidence. Native USD collision auditing is a separate required step.
"""
from __future__ import annotations

import json
import math
import torch
from .smooth_route import SmoothRoute, SmoothRouteFollower, wrap_angle
from .loaded_walk_actions import PhysicalCommandFilter


def check_geometry():
    route = SmoothRoute(dtype=torch.float64)
    eps = 1.e-6
    for knot in range(1, route.segment_count):
        left = route.evaluate_parameter(torch.tensor(knot-eps, dtype=torch.float64))
        right = route.evaluate_parameter(torch.tensor(knot+eps, dtype=torch.float64))
        assert (left["position"]-right["position"]).norm() < 2.e-6
        assert (left["d1"]-right["d1"]).norm() < 1.e-7
        assert (left["d2"]-right["d2"]).norm() < 2.e-4
    s = torch.linspace(0., route.length, 10001, dtype=torch.float64)
    sample = route.sample(s)
    assert torch.isfinite(torch.cat((sample["position"], sample["tangent"]), -1)).all()
    assert (sample["tangent"].norm(dim=-1)-1.).abs().max() < 1.e-10
    assert (route.arc_table[1:]-route.arc_table[:-1] > 0.).all()
    assert torch.equal(sample["heading"][s <= route.backoff_s], torch.zeros_like(s[s <= route.backoff_s]))
    entry = (s > route.backoff_s) & (s < route.heading_blend_end_s)
    assert (sample["heading"][entry][1:]-sample["heading"][entry][:-1] >= 0.).all()
    assert (sample["heading"][1:]-sample["heading"][:-1]).abs().max() < .01
    assert abs(float(sample["heading"][-1])+math.pi) < 1.e-10
    assert (sample["position"][0]-s.new_tensor((0., 0.))).norm() < 1.e-10
    assert (sample["position"][-1]-s.new_tensor((1.72, 0.))).norm() < 1.e-10
    # Heading meets tangent only after the deliberate reverse-to-forward entry.
    after = s >= route.heading_blend_end_s
    tangent_yaw = torch.atan2(sample["tangent"][:, 1], sample["tangent"][:, 0])
    assert wrap_angle(sample["heading"][after]-tangent_yaw[after]).abs().max() < 1.e-10
    legacy_xy = s.new_tensor(((0., 0.), (-.19, 0.), (-.35, .17), (-.35, 1.14364),
        (-.18, .97364), (-.18, .97364), (2.10, .97364), (1.93, .805),
        (1.93, 0.), (1.76, .17), (1.72, 0.)))
    legacy_distance = float((legacy_xy[1:]-legacy_xy[:-1]).norm(dim=-1).sum())
    assert route.length < legacy_distance
    return {"position_C2": True, "heading_unwrapped": True, "retreat_heading_zero": True,
        "entry_heading_monotone": True, "candidate_length_m": route.length,
        "legacy_waypoint_chord_length_m": legacy_distance,
        "native_collision_certificate": False}


def check_tracking_and_final_gate():
    follower = SmoothRouteFollower(4, dtype=torch.float64)
    route, dt = follower.route, .02
    zero = torch.zeros(4, dtype=torch.float64)
    active = torch.ones(4, dtype=torch.bool)
    previous_progress = zero.clone()
    previous_milestone = torch.ones(4, dtype=torch.long)
    previous_position = torch.zeros(4, 2, dtype=torch.float64)
    # Feed true positions along the reference at 0.12m/s. This exercises measured
    # projection, angle unwrap and stopping predicates, without a dynamics model.
    for tick in range(math.ceil(route.length/(.12*dt))+1):
        arc = min(tick*.12*dt, route.length)
        at = route.sample(zero.new_full((4,), arc))
        velocity = at["tangent"]*.12
        output = follower.step(at["position"], at["heading"], velocity,
            at["heading_s"]*.12, active, dt, tick=tick)
        assert (output["arc_progress_m"] >= previous_progress).all()
        assert (output["milestone"] >= previous_milestone).all()
        assert (output["progress_delta_m"] <= (at["position"]-previous_position).norm(dim=-1)+1.e-10).all()
        assert output["physical_command"][:, :2].abs().max() <= .200001
        assert output["physical_command"][:, 2].abs().max() <= .600001
        assert not output["route_done"].any()  # moving is never stable stopping
        repeated = follower.step(at["position"]+1., zero, velocity, zero, active, dt, tick=tick)
        assert repeated is output
        previous_progress, previous_milestone = output["arc_progress_m"], output["milestone"]
        previous_position = at["position"].clone()
    assert (route.length-follower.progress).max() < .002
    at_goal = zero.new_tensor(route.cfg.anchors[-1]).expand(4, -1).clone()
    final_yaw = zero.new_full((4,), route.cfg.final_yaw_rad)
    # Position, final heading, true planar speed and true yaw rate each fail
    # independently. Passing one does not paper over another physical gate.
    bad_pos = at_goal.clone(); bad_pos[0, 1] += .086
    bad_yaw = final_yaw.clone(); bad_yaw[1] += .201
    speed = torch.zeros(4, 2, dtype=torch.float64); speed[2, 0] = .051
    omega = zero.clone(); omega[3] = .101
    for tick in range(10):
        output = follower.step(bad_pos, bad_yaw, speed, omega, active, dt)
        assert not output["route_done"].any()
    for tick in range(7):
        output = follower.step(at_goal, final_yaw, torch.zeros_like(speed), zero, active, dt)
    assert output["route_done"].all()
    assert torch.equal(output["physical_command"], torch.zeros_like(speed.new_zeros((4, 3))))
    # Partial resets and an inactive clone cannot change another clone's progress.
    saved = follower.progress.clone()
    follower.reset(torch.tensor([1, 3]))
    assert torch.equal(follower.progress[::2], saved[::2])
    assert follower.progress[1::2].eq(0.).all()
    assert not follower.done[1::2].any()
    # Goal orientation must not depend on consuming the final centimetres of
    # path progress: a root that already reached the goal must still align.
    recovery = SmoothRouteFollower(1, dtype=torch.float64)
    recovery.progress.fill_(recovery.route.length-.20)
    recovery.initialized.fill_(True)
    recovery.previous_active.fill_(True)
    recovery.previous_position.copy_(at_goal[:1])
    terminal = recovery.step(at_goal[:1], final_yaw[:1]+.40,
        torch.zeros(1, 2, dtype=torch.float64), zero[:1], active[:1], dt)
    assert terminal["physical_command"][0, :2].abs().max() < 1.e-9
    assert terminal["physical_command"][0, 2] < 0.
    assert terminal["heading_goal_rad"][0] == final_yaw[0]
    assert terminal["heading_reference_rate_rad_s"][0].abs() <= .500001
    assert not terminal["route_done"].any()
    for _ in range(100):
        terminal = recovery.step(at_goal[:1], final_yaw[:1]+.40,
            torch.zeros(1, 2, dtype=torch.float64), zero[:1], active[:1], dt)
    assert terminal["physical_command"][0, 2] < -.1
    return {"measured_progress_monotone": True, "milestones_1_to_10": True,
        "once_per_tick": True, "real_final_pose_velocity_gates": True,
        "subset_reset": True, "final_orientation_with_short_progress": True,
        "synthetic_reference_only": True}


def check_filtered_command_continuity():
    n, dt = 8, .02
    follower = SmoothRouteFollower(n)
    route = follower.route
    physical_filter = PhysicalCommandFilter(n, "cpu", dt)
    zero = torch.zeros(n)
    active = torch.ones(n, dtype=torch.bool)
    previous_command = physical_filter.command[:, :3].clone()
    previous_acceleration = physical_filter.acceleration.clone()
    max_acceleration = torch.zeros(3)
    max_jerk = torch.zeros(3)
    last_desired = torch.zeros(n, 3)
    max_desired_step = torch.zeros(3)
    # Drive the real filter with route requests through every join, a transient
    # inactive gate, curriculum settle and a wrapped +/-pi measured heading.
    count = math.ceil(route.length/(.15*dt))+1
    for tick in range(count+200):
        arc = min(tick*.15*dt, route.length)
        at = route.sample(zero.new_full((n,), arc))
        moving = tick < count-1
        velocity = at["tangent"]*(.15 if moving else 0.)
        omega = at["heading_s"]*(.15 if moving else 0.)
        enabled = active.clone()
        enabled[1] = not 100 <= tick < 105
        settle = torch.zeros_like(active); settle[2] = 200 <= tick < 210
        output = follower.step(at["position"], wrap_angle(at["heading"]), velocity,
            omega, enabled, dt, tick=tick, settle=settle)
        requested = torch.cat((output["physical_command"], zero.new_full((n, 1), .72)), -1)
        actual = physical_filter.process(requested)[:, :3]
        acceleration = (actual-previous_command)/dt
        jerk = (physical_filter.acceleration-previous_acceleration)/dt
        assert (acceleration.abs() <= physical_filter.acceleration_limit+2.e-5).all()
        assert (jerk.abs() <= physical_filter.jerk_limit+2.e-5).all()
        assert not physical_filter.clipped.any()
        max_acceleration = torch.maximum(max_acceleration, acceleration.abs().max(0).values)
        max_jerk = torch.maximum(max_jerk, jerk.abs().max(0).values)
        max_desired_step = torch.maximum(max_desired_step,
            (output["physical_command"]-last_desired).abs().max(0).values)
        previous_command, previous_acceleration = actual.clone(), physical_filter.acceleration.clone()
        last_desired = output["physical_command"].clone()
    # A confirmed failure intentionally overrides continuity in the one filter.
    failure = torch.zeros_like(active); failure[0] = True
    physical_filter.process(physical_filter.requested, failure)
    assert physical_filter.command[0, :3].eq(0.).all()
    assert physical_filter.acceleration[0].eq(0.).all()
    return {"single_existing_physical_filter": True,
        "maximum_executed_acceleration": max_acceleration.tolist(),
        "maximum_executed_jerk": max_jerk.tolist(),
        "maximum_desired_command_step_with_gate_transients": max_desired_step.tolist(),
        "confirmed_failure_override_explicit": True, "physical_rollout": False}


def check_parallel_projection():
    n, dt = 4096, .02
    follower = SmoothRouteFollower(n)
    zero = torch.zeros(n)
    positions = torch.zeros(n, 2)
    active = torch.ones(n, dtype=torch.bool)
    follower.step(positions, zero, positions, zero, active, dt)
    positions[:, 0] -= .003
    output = follower.step(positions, zero, positions*0., zero, active, dt)
    assert output["progress_delta_m"].min() > .00299
    frozen = follower.progress.clone()
    for _ in range(3):
        output = follower.step(positions, zero, positions*0., zero, active, dt)
        assert output["progress_delta_m"].eq(0.).all()
    assert torch.equal(frozen, follower.progress)
    # Teleporting off the route must not earn arc progress or finish the route.
    positions.fill_(10.)
    output = follower.step(positions, zero, positions*0., zero, active, dt)
    assert output["progress_delta_m"].eq(0.).all()
    assert not output["route_done"].any()
    assert output["normalized_command"].shape == (4096, 4)
    return {"parallel_envs": n, "stationary_progress_zero": True,
        "off_path_no_progress": True, "no_clone_loop": True}


def check_static_entry_governor():
    """Reproduce candidate01's measured stall without any XY integration."""
    dt = .02
    follower = SmoothRouteFollower(2)
    physical_filter = PhysicalCommandFilter(2, "cpu", dt)
    position = torch.tensor(((-.293, .025), (-.293, .025)))
    yaw = torch.full((2,), .10)
    zero = torch.zeros(2)
    active = torch.ones(2, dtype=torch.bool)
    # Navigation memory measured immediately before the known stalled tick.
    arc, _ = follower.route.project(position, zero)
    follower.progress.copy_(arc)
    follower.initialized.fill_(True)
    follower.previous_active.fill_(True)
    follower.previous_position.copy_(position)
    previous_reference = yaw.clone()
    initial_arc = follower.progress.clone()
    first_yaw_request = None
    max_actual_yaw = .1
    max_fixed_yaw_request = 0.
    previous_reference_rate = zero.clone()
    for tick in range(600):
        omega = physical_filter.command[:, 2].clone()
        output = follower.step(position, yaw, torch.zeros_like(position), omega,
            active, dt, tick=tick)
        if first_yaw_request is None:
            first_yaw_request = float(output["physical_command"][0, 2])
        assert ((output["target_heading_rad"]-previous_reference).abs() <= .50*dt+1.e-6).all()
        reference_rate = output["heading_reference_rate_rad_s"]
        assert ((reference_rate-previous_reference_rate).abs() <= .30*dt+1.e-6).all()
        previous_reference_rate = reference_rate.clone()
        previous_reference = output["target_heading_rad"].clone()
        assert output["progress_delta_m"].eq(0.).all()
        assert torch.equal(follower.progress, initial_arc)
        # Clone zero deliberately refuses ALL motion. The reference still
        # reaches north and the command continues requesting positive yaw.
        assert output["physical_command"][0, :2].eq(0.).all()
        max_fixed_yaw_request = max(max_fixed_yaw_request, float(output["physical_command"][0, 2]))
        if tick > 500:
            assert abs(float(output["target_heading_rad"][0])-math.pi/2) < .001
            assert output["physical_command"][0, 2] > .59
        request = torch.cat((output["physical_command"], zero.new_full((2, 1), .72)), -1)
        actual = physical_filter.process(request)
        # Clone one follows only the filtered angular command; its XY is
        # held fixed, so no path-progress feedback can aid the turn.
        yaw[1] += actual[1, 2]*dt
        max_actual_yaw = max(max_actual_yaw, float(yaw[1]))
        if abs(float(yaw[1])-math.pi/2) > .40:
            assert output["physical_command"][1, :2].abs().max() < 1.e-6
        co, si = yaw.cos(), yaw.sin()
        world_vx = co*output["physical_command"][:, 0]-si*output["physical_command"][:, 1]
        assert world_vx.max() < .003  # one angular integration interval of slack
    assert first_yaw_request > 0.
    assert max_fixed_yaw_request > .59
    assert abs(float(yaw[1])-math.pi/2) < .01
    assert max_actual_yaw > 1.5
    assert output["physical_command"][1, 0] > .19
    # No pose short of the measured retreat may begin the northward governor.
    unsafe = SmoothRouteFollower(1)
    p = torch.tensor(((-.18, .0),))
    for tick in range(300):
        output_unsafe = unsafe.step(p, zero[:1], torch.zeros_like(p), zero[:1], active[:1], dt)
        assert not output_unsafe["entry_turn_started"].any()
        assert output_unsafe["target_heading_rad"].eq(0.).all()
        assert output_unsafe["physical_command"][0, 1:].eq(0.).all()
    return {"frozen_position_m": [-.293, .025], "initial_yaw_rad": .10,
        "initial_yaw_request_rad_s": first_yaw_request,
        "maximum_fixed_yaw_request_rad_s": max_fixed_yaw_request,
        "fixed_yaw_reference_reaches_north": True,
        "angular_only_filtered_mock_final_yaw_rad": float(yaw[1]),
        "translation_suppressed_until_real_alignment": True,
        "actual_retreat_required": True, "progress_during_static_mock_m": 0.,
        "native_collision_or_locomotion_evidence": False}


def check_angular_braking_regression():
    """Frozen candidate02 formula versus candidate03, through the SAME filter.

    This preserves the old command law as an explicit numerical audit baseline.
    A second gain=1.3 mock probes excess measured yaw response; neither mock is
    an articulated robot or a replacement for native validation.
    """
    dt, n = .02, 2
    response_gain = torch.tensor((1., 1.3))
    position = torch.tensor(((-.293, .025), (-.293, .025)))
    active = torch.ones(n, dtype=torch.bool)
    zero = torch.zeros(n)
    baseline_filter = PhysicalCommandFilter(n, "cpu", dt)
    candidate_filter = PhysicalCommandFilter(n, "cpu", dt)
    candidate = SmoothRouteFollower(n)
    baseline_yaw = torch.full((n,), .1)
    candidate_yaw = baseline_yaw.clone()
    baseline_reference = baseline_yaw.clone()
    baseline_rate = zero.clone()
    candidate_rate = zero.clone()
    goal = torch.full((n,), math.pi/2)
    baseline_peak, candidate_peak = baseline_yaw.clone(), candidate_yaw.clone()
    baseline_min_request, candidate_min_request = zero.clone(), zero.clone()
    baseline_min_rate, candidate_min_rate = zero.clone(), zero.clone()
    baseline_settle, candidate_settle = torch.full((n,), -1.), torch.full((n,), -1.)
    candidate_reference_old_rate = zero.clone()
    max_reference_acceleration = 0.
    for tick in range(1000):
        # Candidate02 exactly: one constant-rate .5rad/s angle step, followed
        # by velocity feedforward + P1.8, with no measured-rate damping.
        old_step = wrap_angle(goal-baseline_reference).clamp(-.5*dt, .5*dt)
        baseline_reference += old_step
        old_request = (old_step/dt+1.8*wrap_angle(baseline_reference-baseline_yaw)).clamp(-.6, .6)
        old_actual = baseline_filter.process(torch.stack((zero, zero, old_request,
            zero.new_full((n,), .72)), -1))[:, 2]
        baseline_rate = old_actual*response_gain
        baseline_yaw += baseline_rate*dt
        output = candidate.step(position, candidate_yaw, torch.zeros_like(position),
            candidate_rate, active, dt, tick=tick)
        new_request = output["physical_command"][:, 2]
        new_actual = candidate_filter.process(torch.cat((output["physical_command"],
            zero.new_full((n, 1), .72)), -1))[:, 2]
        candidate_rate = new_actual*response_gain
        candidate_yaw += candidate_rate*dt
        baseline_peak = torch.maximum(baseline_peak, baseline_yaw)
        candidate_peak = torch.maximum(candidate_peak, candidate_yaw)
        baseline_min_request = torch.minimum(baseline_min_request, old_request)
        candidate_min_request = torch.minimum(candidate_min_request, new_request)
        baseline_min_rate = torch.minimum(baseline_min_rate, baseline_rate)
        candidate_min_rate = torch.minimum(candidate_min_rate, candidate_rate)
        ref_rate = output["heading_reference_rate_rad_s"]
        max_reference_acceleration = max(max_reference_acceleration,
            float((ref_rate-candidate_reference_old_rate).abs().max())/dt)
        candidate_reference_old_rate = ref_rate.clone()
        if tick > 150:
            old_ready = ((baseline_yaw-goal).abs() < .02) & (baseline_rate.abs() < .03)
            new_ready = ((candidate_yaw-goal).abs() < .02) & (candidate_rate.abs() < .03)
            baseline_settle = torch.where(old_ready & (baseline_settle < 0.), tick*dt, baseline_settle)
            candidate_settle = torch.where(new_ready & (candidate_settle < 0.), tick*dt, candidate_settle)
    baseline_overshoot = (baseline_peak-goal).clamp_min(0.)
    candidate_overshoot = (candidate_peak-goal).clamp_min(0.)
    assert baseline_overshoot[0] > math.radians(15.)
    assert baseline_min_request[0] < -.45 and baseline_min_rate[0] < -.28
    assert (candidate_overshoot < baseline_overshoot*.10).all()
    assert (candidate_min_request.abs() < baseline_min_request.abs()*.10).all()
    assert (candidate_min_rate.abs() < baseline_min_rate.abs()*.10).all()
    assert (candidate_settle > 0.).all() and (candidate_settle < 7.).all()
    assert (candidate_yaw-goal).abs().max() < .001
    assert max_reference_acceleration <= .30001
    def metrics(peak, minimum_request, minimum_rate, settled):
        return {"peak_yaw_rad": peak.tolist(),
            "overshoot_deg": ((peak-goal).clamp_min(0.)*180./math.pi).tolist(),
            "minimum_yaw_request_rad_s": minimum_request.tolist(),
            "minimum_actual_yaw_rate_rad_s": minimum_rate.tolist(),
            "first_stable_time_s": settled.tolist()}
    return {"scope": "ideal angular integration after the one unchanged PhysicalCommandFilter",
        "response_gains": response_gain.tolist(),
        "candidate02_frozen_formula": metrics(baseline_peak, baseline_min_request, baseline_min_rate, baseline_settle),
        "candidate03": metrics(candidate_peak, candidate_min_request, candidate_min_rate, candidate_settle),
        "maximum_reference_acceleration_rad_s2": max_reference_acceleration,
        "native_robot_evidence": False}


def check_kinematic_feedback(initial_position=(0., 0.)):
    """Exercise time-domain feedback with ideal velocity integration only."""
    follower = SmoothRouteFollower(1)
    physical_filter = PhysicalCommandFilter(1, "cpu", .02)
    position = torch.tensor((initial_position,))
    yaw = torch.zeros(1)
    velocity = torch.zeros(1, 2)
    omega = torch.zeros(1)
    active = torch.ones(1, dtype=torch.bool)
    max_cross_track, final_time = 0., None
    min_entry_heading_step, max_later_heading_step = 0., 0.
    clockwise_started = False
    previous_heading = 0.
    forward_distance, moving_distance = 0., 0.
    for tick in range(5000):
        output = follower.step(position, yaw, velocity, omega, active, .02, tick=tick)
        if tick == 0:
            assert output["progress_delta_m"].eq(0.).all()
            assert abs(float(follower.progress[0])+initial_position[0]) < 1.e-6
        heading = float(output["target_heading_rad"][0])
        step = heading-previous_heading
        if follower.progress[0] <= follower.route.heading_blend_end_s:
            min_entry_heading_step = min(min_entry_heading_step, step)
        elif step < -1.e-6:
            clockwise_started = True
        if clockwise_started:
            max_later_heading_step = max(max_later_heading_step, step)
        previous_heading = heading
        requested = torch.cat((output["physical_command"], yaw.new_full((1, 1), .72)), -1)
        command = physical_filter.process(requested)
        co, si = yaw.cos(), yaw.sin()
        velocity = torch.stack((co*command[:, 0]-si*command[:, 1],
                                si*command[:, 0]+co*command[:, 1]), -1)
        omega = command[:, 2].clone()
        # Prefix commands cannot start moving north before measured retreat.
        if not follower.entry_turn_started[0]:
            assert output["physical_command"][0, 1].abs() < 1.e-6
            assert output["target_heading_rad"][0].abs() < 1.e-6
        position += velocity*.02
        yaw += omega*.02
        max_cross_track = max(max_cross_track, float(output["cross_track_error_m"][0]))
        if follower.progress[0] >= follower.route.heading_blend_end_s:
            distance = float(velocity.norm())*.02
            moving_distance += distance
            if command[0, 0] > command[0, 1].abs():
                forward_distance += distance
        if output["route_done"].all():
            final_time = tick*.02
            break
    assert final_time is not None
    candidate02_cross_track = .060920268297195435 if initial_position == (0., 0.) else .06122872233390808
    assert max_cross_track <= candidate02_cross_track+1.e-4
    assert min_entry_heading_step >= -1.e-6
    assert max_later_heading_step <= 1.e-5
    assert forward_distance/moving_distance > .95
    return {"model": "ideal integration of filtered velocity, no robot or contact dynamics",
        "initial_position_m": list(initial_position),
        "route_completion_time_s": final_time, "maximum_cross_track_m": max_cross_track,
        "candidate02_cross_track_m": candidate02_cross_track,
        "post_entry_forward_distance_fraction": forward_distance/moving_distance,
        "reference_heading_no_direction_reversals": True,
        "physical_or_AGILE_success": False}


def main():
    # Small tensor workloads should not launch the machine's full thread pool.
    torch.set_num_threads(1)
    print(json.dumps({"scope": "CPU curve and command contracts; no Kit, GPU or physical success claim",
        "geometry": check_geometry(), "tracking": check_tracking_and_final_gate(),
        "command_continuity": check_filtered_command_continuity(),
        "parallel": check_parallel_projection(),
        "static_entry_governor": check_static_entry_governor(),
        "angular_braking_regression": check_angular_braking_regression(),
        "kinematic_feedback": {"origin": check_kinematic_feedback(),
            "natural_pickup_offset": check_kinematic_feedback((-.042, -.003))}}, indent=2))


if __name__ == "__main__":
    main()
