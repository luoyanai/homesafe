"""Opt-in continuous route geometry and a batched, measurement-driven follower.

This module imports only torch and the standard library. It never writes a
robot, bottle, scene, contact predicate, policy action or success state. Local
XY means world XY minus the clone's environment origin. Commands are DESIRED
body velocities: the existing PhysicalCommandFilter remains the sole physical
acceleration/jerk limiter immediately before the frozen AGILE teacher.

The default anchors are a candidate for the unchanged aisle_plus45_v1 scene,
not a collision certificate or evidence of locomotion success. Audit the full
loaded robot envelope against native USD collision bounds before enabling it.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch


def wrap_angle(angle):
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _smoothstep(t):
    return t*t*t*(10. + t*(-15. + 6.*t))


@dataclass(frozen=True)
class SmoothRouteConfig:
    # Retain the tabletop retreat, remove the old repeated alignment target,
    # and join the aisle without the old overshoot-and-return dogleg.
    anchors: tuple = ((0., 0.), (-.19, 0.), (-.35, .24), (-.35, .65),
                      (-.03, .97364), (1.61, .97364), (1.93, .65),
                      (1.93, .31), (1.72, 0.))
    tangents: tuple = ((-.19, 0.), (-.19, 0.), (0., .32), (0., .36),
                       (.42, 0.), (.42, 0.), (0., -.36), (0., -.32), (-.26, 0.))
    final_yaw_rad: float = -math.pi
    # Parameters in the piecewise-polynomial domain. Only bookkeeping changes
    # at these marks: the geometry and command law do not switch controllers.
    milestone_parameters: tuple = (1., 2., 2.5, 3., 3.5, 5., 6., 7., 7.5)
    backoff_parameter: float = 1.
    heading_blend_end_parameter: float = 3.
    samples_per_segment: int = 128
    projection_spacing_m: float = .01
    projection_back_m: float = .08
    projection_forward_m: float = .40
    max_tracking_error_m: float = .20
    max_progress_speed_m_s: float = .40
    initial_projection_radius_m: float = .12
    lookahead_m: float = .12
    cruise_speed_m_s: float = .20
    lateral_command_max_m_s: float = .08
    yaw_command_max_rad_s: float = .60
    heading_feedforward_max_rad_s: float = .50
    lateral_acceleration_m_s2: float = .18
    cross_track_gain_per_s: float = 1.5
    yaw_tracking_gain_per_s: float = 1.8
    heading_reference_rate_max_rad_s: float = .50
    heading_reference_goal_gain_per_s: float = 1.0
    heading_reference_acceleration_max_rad_s2: float = .30
    yaw_rate_damping_gain: float = .80
    entry_turn_lateral_window_m: float = .15
    entry_translation_start_yaw_error_rad: float = .40
    entry_translation_full_yaw_error_rad: float = .10
    final_approach_m: float = .25
    stop_request_position_m: float = .085
    stop_request_yaw_rad: float = .20
    # Original final pose and standing thresholds; no widened success gate.
    final_position_tolerance_m: float = .085
    final_yaw_tolerance_rad: float = .20
    final_speed_tolerance_m_s: float = .05
    final_yaw_rate_tolerance_rad_s: float = .10
    final_hold_s: float = .12


class SmoothRoute:
    """Piecewise quintic Hermite path with shared first/second derivatives.

    Each knot has the configured first derivative and zero second derivative,
    so position is C2 across every join. A dense monotone arc-length lookup
    maps metres to polynomial parameter; exact polynomials supply geometry,
    tangents and curvature. Heading stays zero for the safe retreat, then
    smoothly meets the path tangent and follows its unwrapped angle.
    """
    def __init__(self, cfg=None, device="cpu", dtype=torch.float32):
        self.cfg = cfg or SmoothRouteConfig()
        self.device, self.dtype = torch.device(device), dtype
        c = self.cfg
        if (len(c.anchors) != len(c.tangents) or len(c.anchors) < 3
                or c.samples_per_segment < 16 or c.projection_spacing_m <= 0.
                or not 0. <= c.backoff_parameter < c.heading_blend_end_parameter <= len(c.anchors)-1):
            raise ValueError("Invalid smooth-route geometry or sampling configuration")
        p = torch.tensor(c.anchors, device=device, dtype=dtype)
        v = torch.tensor(c.tangents, device=device, dtype=dtype)
        if p.shape != v.shape or p.shape[1] != 2 or not torch.isfinite(p).all() or not torch.isfinite(v).all():
            raise ValueError("Route anchors and tangents must be finite XY pairs")
        if ((p[1:]-p[:-1]).norm(dim=-1) <= 1.e-5).any() or (v.norm(dim=-1) <= 1.e-5).any():
            raise ValueError("Repeated anchors and zero tangents are not regular path knots")
        delta = p[1:]-p[:-1]
        # p(u)=a0+a1*u+...+a5*u^5; both endpoint accelerations are zero.
        self.coefficients = torch.stack((p[:-1], v[:-1], torch.zeros_like(delta),
            10.*delta-6.*v[:-1]-4.*v[1:], -15.*delta+8.*v[:-1]+7.*v[1:],
            6.*delta-3.*v[:-1]-3.*v[1:]), 1)
        self.segment_count = len(c.anchors)-1
        parameter = torch.linspace(0., float(self.segment_count),
            self.segment_count*c.samples_per_segment+1, device=device, dtype=dtype)
        raw = self.evaluate_parameter(parameter)
        if raw["d1"].norm(dim=-1).min() <= 1.e-5:
            raise ValueError("Smooth route contains a stationary/cusped polynomial segment")
        self.parameter_table = parameter
        self.arc_table = torch.cat((parameter.new_zeros(1),
            (raw["position"][1:]-raw["position"][:-1]).norm(dim=-1).cumsum(0)))
        self.length = float(self.arc_table[-1])
        angle = torch.atan2(raw["d1"][:, 1], raw["d1"][:, 0])
        # The first tangent is west (+pi); subsequent turns remain unwrapped.
        self.tangent_yaw_table = torch.cat((angle[:1], angle[:1]+wrap_angle(angle[1:]-angle[:-1]).cumsum(0)))
        self.backoff_s = self.arc_at_parameter(parameter.new_tensor(c.backoff_parameter))
        self.heading_blend_end_s = self.arc_at_parameter(parameter.new_tensor(c.heading_blend_end_parameter))
        self.entry_merge_s = self.arc_at_parameter(parameter.new_tensor(2.))
        blend_end_index = round(c.heading_blend_end_parameter*c.samples_per_segment)
        self.entry_heading = self.tangent_yaw_table[blend_end_index]
        self.milestone_s = self.arc_at_parameter(parameter.new_tensor(c.milestone_parameters))
        if (self.milestone_s[1:] <= self.milestone_s[:-1]).any():
            raise ValueError("Milestones must be strictly increasing")
        count = max(2, math.ceil(self.length/c.projection_spacing_m)+1)
        self.projection_s = torch.linspace(0., self.length, count, device=device, dtype=dtype)
        self.projection_xy = self.sample(self.projection_s)["position"]
        self.projection_spacing = self.length/(count-1)
        self.projection_offsets = torch.arange(-math.ceil(c.projection_back_m/self.projection_spacing),
            math.ceil(c.projection_forward_m/self.projection_spacing)+1, device=device)

    def evaluate_parameter(self, parameter):
        """Exact position and u derivatives; useful for independent C1/C2 QA."""
        parameter = torch.as_tensor(parameter, device=self.device, dtype=self.dtype)
        bounded = parameter.clamp(0., float(self.segment_count))
        index = bounded.floor().long().clamp_max(self.segment_count-1)
        u = (bounded-index).unsqueeze(-1)
        a = self.coefficients[index]
        p = ((((a[..., 5, :]*u+a[..., 4, :])*u+a[..., 3, :])*u+a[..., 2, :])*u+a[..., 1, :])*u+a[..., 0, :]
        d1 = (((5.*a[..., 5, :]*u+4.*a[..., 4, :])*u+3.*a[..., 3, :])*u+2.*a[..., 2, :])*u+a[..., 1, :]
        d2 = ((20.*a[..., 5, :]*u+12.*a[..., 4, :])*u+6.*a[..., 3, :])*u+2.*a[..., 2, :]
        return {"position": p, "d1": d1, "d2": d2}

    def arc_at_parameter(self, parameter):
        parameter = torch.as_tensor(parameter, device=self.device, dtype=self.dtype)
        f = parameter.clamp(0., float(self.segment_count))*self.cfg.samples_per_segment
        index = f.floor().long().clamp_max(self.arc_table.numel()-2)
        t = f-index
        return self.arc_table[index]+t*(self.arc_table[index+1]-self.arc_table[index])

    def sample(self, arc_length):
        s = torch.as_tensor(arc_length, device=self.device, dtype=self.dtype).clamp(0., self.length)
        index = (torch.searchsorted(self.arc_table, s.contiguous(), right=True)-1).clamp(0, self.arc_table.numel()-2)
        f = (s-self.arc_table[index])/(self.arc_table[index+1]-self.arc_table[index]).clamp_min(1.e-9)
        parameter = self.parameter_table[index]+f*(self.parameter_table[index+1]-self.parameter_table[index])
        raw = self.evaluate_parameter(parameter)
        speed = raw["d1"].norm(dim=-1).clamp_min(1.e-9)
        tangent = raw["d1"]/speed.unsqueeze(-1)
        curvature = (raw["d1"][..., 0]*raw["d2"][..., 1]-raw["d1"][..., 1]*raw["d2"][..., 0])/speed.pow(3)
        reference_yaw = self.tangent_yaw_table[index]
        tangent_yaw = reference_yaw+wrap_angle(torch.atan2(tangent[..., 1], tangent[..., 0])-reference_yaw)
        span = (self.heading_blend_end_s-self.backoff_s).clamp_min(1.e-8)
        t = ((s-self.backoff_s)/span).clamp(0., 1.)
        blend = _smoothstep(t)
        blend_s = 30.*t.square()*(1.-t).square()/span
        # Do not interpolate an angle through the westward retreat tangent:
        # the body stays at zero, then turns monotonically toward north once.
        # The merge occurs at a zero-curvature knot on the entry straight.
        entry = s <= self.heading_blend_end_s
        heading = torch.where(entry, self.entry_heading*blend, tangent_yaw)
        heading_s = torch.where(entry, self.entry_heading*blend_s, curvature)
        return {"position": raw["position"], "tangent": tangent, "curvature": curvature,
                "heading": heading, "heading_s": heading_s, "parameter": parameter}

    def project(self, position, progress):
        """Nearest local polyline point, without jumping to a later path branch."""
        index = torch.floor(progress/self.projection_spacing).long()
        ids = (index[:, None]+self.projection_offsets).clamp(0, self.projection_s.numel()-2)
        p0, p1 = self.projection_xy[ids], self.projection_xy[ids+1]
        segment = p1-p0
        t = ((position[:, None]-p0)*segment).sum(-1)/segment.square().sum(-1).clamp_min(1.e-12)
        t = t.clamp(0., 1.)
        point = p0+t[..., None]*segment
        distance2 = (position[:, None]-point).square().sum(-1)
        choice = distance2.argmin(-1, keepdim=True)
        candidate_s = self.projection_s[ids]+t*self.projection_spacing
        return (candidate_s.gather(1, choice).squeeze(1),
                distance2.gather(1, choice).squeeze(1).sqrt())


class SmoothRouteFollower:
    """Batched desired-command generator, with optional once-per-tick caching.

    ``step`` returns a dict of N-row tensors. ``milestone`` is the legacy 1..10
    bookkeeping coordinate for reward/curriculum, not a discrete motion mode.
    ``progress_delta_m`` is measured monotone arc advance, never a clock-based
    phase. Set ``active`` only after the existing physical carry gate. Retained
    payload, contacts, tilt and the final one-second standing success FSM stay
    authoritative in the caller. Call reset(env_ids) during real episode reset.
    """
    def __init__(self, num_envs, device="cpu", *, cfg=None, dtype=torch.float32):
        self.route = SmoothRoute(cfg, device, dtype)
        self.cfg, self.num_envs = self.route.cfg, num_envs
        z = lambda *shape: torch.zeros((num_envs, *shape), device=device, dtype=dtype)
        self.progress = z()
        self.previous_position = z(2)
        self.previous_active = z().bool()
        self.initialized = z().bool()
        self.stop_hold = z()
        self.done = z().bool()
        self.heading_reference = z()
        self.heading_reference_rate = z()
        self.heading_reference_valid = z().bool()
        self.entry_turn_started = z().bool()
        self._tick, self._output = None, None

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for name in ("progress", "previous_position", "previous_active", "initialized", "stop_hold", "done",
                     "heading_reference", "heading_reference_rate", "heading_reference_valid", "entry_turn_started"):
            getattr(self, name)[ids] = 0
        self._tick, self._output = None, None

    def step(self, position_xy, yaw, linear_velocity_xy, yaw_rate, active, dt,
             *, tick=None, hard_stop=None, linear_scale=None, yaw_scale=None, settle=None):
        if tick is not None and tick == self._tick and self._output is not None:
            return self._output
        if dt <= 0. or position_xy.shape != (self.num_envs, 2) or yaw.shape != self.progress.shape:
            raise ValueError("Follower requires positive dt, local XY[N,2] and yaw[N]")
        c, route = self.cfg, self.route
        hard_stop = torch.zeros_like(active) if hard_stop is None else hard_stop
        enabled = active & ~hard_stop & ~self.done
        measured_motion = (position_xy-self.previous_position).norm(dim=-1)
        candidate_s, cross_track = route.project(position_xy, self.progress)
        # Natural pickup moves the pelvis a few centimetres. Locate that real
        # pose on the retreat at first activation, without rewarding the offset
        # or accumulating a permanent progress lag behind the measured robot.
        start_distance = (position_xy-position_xy.new_tensor(c.anchors[0])).norm(dim=-1)
        initial_projection = (enabled & ~self.initialized
            & (start_distance <= c.initial_projection_radius_m)
            & (cross_track <= c.max_tracking_error_m))
        self.progress.copy_(torch.where(initial_projection,
            torch.minimum(candidate_s, route.backoff_s), self.progress))
        eligible = (enabled & self.previous_active & self.initialized
                    & (cross_track <= c.max_tracking_error_m))
        advance = torch.minimum((candidate_s-self.progress).clamp_min(0.),
                                measured_motion.clamp_max(c.max_progress_speed_m_s*dt))
        progress_delta = torch.where(eligible, advance, 0.)
        self.progress.add_(progress_delta).clamp_max_(route.length)
        current = route.sample(self.progress)
        # Safe retreat is confirmed from the measured root position, not from
        # elapsed time or a reference pose. A stalled root at the first bend
        # must still be allowed to finish the northward orientation request.
        backoff = position_xy.new_tensor(c.anchors[round(c.backoff_parameter)])
        safe_to_turn = ((position_xy[:, 0] <= backoff[0])
            & ((position_xy[:, 1]-backoff[1]).abs() <= c.entry_turn_lateral_window_m))
        self.entry_turn_started |= enabled & safe_to_turn & (self.progress < route.heading_blend_end_s)
        prefix = ~self.entry_turn_started & (self.progress < route.entry_merge_s)
        entry = self.entry_turn_started & (self.progress < route.entry_merge_s)
        # Sight must not cut away from the table before the mandatory retreat.
        # Grow it smoothly after that boundary rather than suddenly asking for
        # a side step when the retreat endpoint is crossed.
        sight_blend = _smoothstep(((self.progress-route.backoff_s)/c.lookahead_m).clamp(0., 1.))
        sight_length = (c.lookahead_m*sight_blend).clamp_min(1.e-4)
        ahead_s = torch.where(prefix, torch.minimum(self.progress+c.lookahead_m, route.backoff_s),
                              self.progress+sight_length)
        ahead = route.sample(ahead_s.clamp_max(route.length))
        goal = position_xy.new_tensor(c.anchors[-1])
        goal_delta = goal-position_xy
        goal_distance = goal_delta.norm(dim=-1)
        remaining = route.length-self.progress
        final_error = wrap_angle(yaw.new_tensor(c.final_yaw_rad)-yaw)
        near_final = remaining <= c.final_approach_m
        terminal_blend = _smoothstep((1.-goal_distance/c.final_approach_m).clamp(0., 1.))*near_final
        # Lookahead gives a smooth travel direction. A bounded path-normal
        # feedback corrects drift; there is no minimum lateral step command.
        sight_delta = ahead["position"]-position_xy
        sight_distance = sight_delta.norm(dim=-1, keepdim=True)
        travel = torch.where(sight_distance > 1.e-7,
            sight_delta/sight_distance.clamp_min(1.e-8), current["tangent"])
        travel = torch.where(prefix[:, None], current["tangent"], travel)
        curvature = torch.maximum(current["curvature"].abs(), ahead["curvature"].abs())
        heading_rate_per_m = torch.maximum(current["heading_s"].abs(), ahead["heading_s"].abs())
        cruise = self.progress.new_full(self.progress.shape, c.cruise_speed_m_s)
        speed = torch.minimum(cruise, torch.sqrt(c.lateral_acceleration_m_s2/curvature.clamp_min(1.e-6)))
        speed = torch.minimum(speed, c.heading_feedforward_max_rad_s/heading_rate_per_m.clamp_min(1.e-6))
        speed *= torch.where(near_final, (goal_distance/c.final_approach_m).clamp(0., 1.), 1.)
        if linear_scale is not None:
            speed *= linear_scale
        normal = torch.stack((-current["tangent"][:, 1], current["tangent"][:, 0]), -1)
        correction = ((current["position"]-position_xy)*normal).sum(-1)*c.cross_track_gain_per_s
        correction = correction.clamp(-c.lateral_command_max_m_s, c.lateral_command_max_m_s)
        correction = torch.where(prefix, 0., correction)
        velocity_world = travel*speed[:, None]+normal*correction[:, None]
        goal_velocity = goal_delta*(c.cruise_speed_m_s/c.final_approach_m)
        velocity_world = ((1.-terminal_blend[:, None])*velocity_world
                          +terminal_blend[:, None]*goal_velocity)
        # At the endpoint the lookahead is the physical goal, so recovery after
        # a small overshoot remains possible without reversing route progress.
        cosine, sine = yaw.cos(), yaw.sin()
        vx = cosine*velocity_world[:, 0]+sine*velocity_world[:, 1]
        vy = -sine*velocity_world[:, 0]+cosine*velocity_world[:, 1]
        # Near the actual goal, converge on the configured final orientation
        # even if accumulated tracking error leaves arc progress slightly short.
        # Otherwise a stationary root at the goal could retain an earlier path
        # heading forever because measured translation has ceased.
        heading_goal = current["heading"]+terminal_blend*wrap_angle(
            yaw.new_tensor(c.final_yaw_rad)-current["heading"])
        heading_goal = torch.where(prefix, 0., heading_goal)
        heading_goal = torch.where(self.entry_turn_started & (self.progress < route.heading_blend_end_s),
            route.entry_heading, heading_goal)
        self.heading_reference.copy_(torch.where(enabled & ~self.heading_reference_valid,
            yaw, self.heading_reference))
        running = enabled if settle is None else enabled & ~settle
        # Brake the angular reference before reaching its goal. The old
        # constant-rate step fell from .5 to zero in one tick, while the sole
        # physical filter was still carrying positive angular acceleration.
        # This governor shapes a navigation angle; it is not a second filter
        # on the physical velocity command entering the teacher.
        desired_reference_rate = (c.heading_reference_goal_gain_per_s
            *wrap_angle(heading_goal-self.heading_reference)).clamp(
                -c.heading_reference_rate_max_rad_s, c.heading_reference_rate_max_rad_s)
        reference_rate_delta = (desired_reference_rate-self.heading_reference_rate).clamp(
            -c.heading_reference_acceleration_max_rad_s2*dt,
             c.heading_reference_acceleration_max_rad_s2*dt)
        self.heading_reference_rate.add_(torch.where(running, reference_rate_delta, 0.))
        reference_step = torch.where(running, self.heading_reference_rate*dt, 0.)
        self.heading_reference.add_(reference_step)
        self.heading_reference_valid |= enabled
        target_heading = self.heading_reference.clone()
        heading_error = wrap_angle(target_heading-yaw)
        yaw_target = (reference_step/dt+c.yaw_tracking_gain_per_s*heading_error
            +c.yaw_rate_damping_gain*(reference_step/dt-yaw_rate))
        # Rotate on the cleared apron first. Translational release depends on
        # actual body yaw, never on the governor having reached its target.
        north_error = wrap_angle(route.entry_heading-yaw).abs()
        release = _smoothstep(((c.entry_translation_start_yaw_error_rad-north_error)
            /(c.entry_translation_start_yaw_error_rad-c.entry_translation_full_yaw_error_rad)).clamp(0., 1.))
        merge = position_xy.new_tensor(c.anchors[2]).expand_as(position_xy)
        entry_delta = merge-position_xy
        entry_vy = (-sine*entry_delta[:, 0]+cosine*entry_delta[:, 1])*c.cross_track_gain_per_s
        entry_vy = entry_vy.clamp(-c.lateral_command_max_m_s, c.lateral_command_max_m_s)
        entry_vx = cruise if linear_scale is None else cruise*linear_scale
        entry_world = torch.stack((cosine*entry_vx-sine*entry_vy,
                                   sine*entry_vx+cosine*entry_vy), -1)*release[:, None]
        # Before joining the northbound straight, no desired world velocity
        # may point toward the table's positive-X collision face. Existing
        # filtered motion still decelerates under the original physical limits.
        entry_world[:, 0].clamp_max_(0.)
        entry_world[:, 1].clamp_min_(0.)
        entry_body_x = cosine*entry_world[:, 0]+sine*entry_world[:, 1]
        entry_body_y = -sine*entry_world[:, 0]+cosine*entry_world[:, 1]
        vx = torch.where(entry, entry_body_x, vx)
        vy = torch.where(entry, entry_body_y, vy)
        if yaw_scale is not None:
            yaw_target *= yaw_scale
        yaw_target = yaw_target.clamp(-c.yaw_command_max_rad_s, c.yaw_command_max_rad_s)
        # Clip only desired velocity, never the actual filter's acceleration.
        command = torch.stack((vx.clamp(-c.cruise_speed_m_s, c.cruise_speed_m_s),
            vy.clamp(-c.lateral_command_max_m_s, c.lateral_command_max_m_s), yaw_target), -1)
        stop_request = near_final & (goal_distance <= c.stop_request_position_m) & (final_error.abs() <= c.stop_request_yaw_rad)
        command[stop_request | ~enabled] = 0.
        if settle is not None:
            command[settle] = 0.
        # This is a route-completion gate, not task success. The caller still
        # requires physical standing with a held upright bottle for one second.
        stop_ready = (enabled & near_final & stop_request
            & (goal_distance < c.final_position_tolerance_m) & (final_error.abs() < c.final_yaw_tolerance_rad)
            & (linear_velocity_xy.norm(dim=-1) < c.final_speed_tolerance_m_s)
            & (yaw_rate.abs() < c.final_yaw_rate_tolerance_rad_s))
        self.stop_hold.copy_(torch.where(stop_ready, self.stop_hold+dt, 0.))
        self.done |= self.stop_hold >= c.final_hold_s
        command[self.done] = 0.
        normalized = command.new_ones((self.num_envs, 4))
        normalized[:, :3] = command/command.new_tensor((.35, .20, .60))
        delta = ahead["position"]-position_xy
        delta_body = torch.stack((cosine*delta[:, 0]+sine*delta[:, 1],
                                 -sine*delta[:, 0]+cosine*delta[:, 1]), -1)
        milestone = 1+(self.progress[:, None] >= route.milestone_s).sum(-1)
        self.previous_position.copy_(position_xy)
        self.initialized |= enabled
        self.previous_active.copy_(enabled)
        output = {"physical_command": command, "normalized_command": normalized,
            "progress_delta_m": progress_delta, "arc_progress_m": self.progress.clone(),
            "route_length_m": self.progress.new_full(self.progress.shape, route.length),
            "milestone": milestone, "route_delta_body": delta_body,
            "route_yaw_error": heading_error, "route_done": self.done.clone(),
            "stop_ready": stop_ready, "goal_distance_m": goal_distance,
            "final_yaw_error_rad": final_error, "cross_track_error_m": cross_track,
            "target_heading_rad": target_heading, "heading_goal_rad": heading_goal,
            "heading_reference_rate_rad_s": reference_step/dt,
            "entry_turn_started": self.entry_turn_started.clone(),
            "entry_turn_pending": entry & (release < 1.),
            "entry_translation_release": release, "desired_speed_m_s": speed}
        self._tick, self._output = tick, output
        return output
