"""Opt-in bounded real waist-roll feedback; no simulator state writes.

Actual projected gravity and body-frame angular velocity are measurements.
The upper policy, teacher action history and observation normalization stay
unchanged. This controller is an experiment, not evidence of better stability.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch


def body_roll_feedback_inputs(quaternion_world_wxyz, angular_velocity_world_rad_s):
    """Read link gravity and roll rate in that link's body frame."""
    if (quaternion_world_wxyz.ndim != 2 or quaternion_world_wxyz.shape[1] != 4
            or angular_velocity_world_rad_s.shape != (quaternion_world_wxyz.shape[0], 3)):
        raise ValueError("Waist body feedback requires quaternion[N,4] and world angular velocity[N,3]")
    inverse_xyz = -quaternion_world_wxyz[:, 1:]

    def inverse_rotate(vector):
        twice = 2.*torch.cross(inverse_xyz, vector, dim=-1)
        return vector + quaternion_world_wxyz[:, :1]*twice + torch.cross(inverse_xyz, twice, dim=-1)

    gravity = inverse_rotate(quaternion_world_wxyz.new_tensor((0., 0., -1.)).expand_as(
        angular_velocity_world_rad_s))
    omega = inverse_rotate(angular_velocity_world_rad_s)
    return gravity, omega[:, 0]


@dataclass(frozen=True)
class WaistBalanceConfig:
    enabled: bool = False
    gain: float = .25
    rate_gain_s: float = .025
    limit_rad: float = .035
    lpf_tau_s: float = .10
    blend_s: float = 1.
    slew_rad_s: float = .20
    translation_gate_enabled: bool = False
    translation_gate_min_m_s: float = .05
    translation_gate_full_m_s: float = .15
    forward_gait_gate_enabled: bool = False
    forward_gait_request_min_m_s: float = .05
    forward_gait_measured_min_m_s: float = .05
    forward_gait_window_s: float = .10
    forward_gait_hold_s: float = .30
    forward_gait_blend_s: float = 1.
    feedback_frame: str = "root"

    @classmethod
    def from_env(cls, cfg):
        return cls(**{name: getattr(cfg, "loaded_walk_waist_balance_"+name, field.default)
                      for name, field in cls.__dataclass_fields__.items()})

    @property
    def effective(self):
        return self.enabled and self.limit_rad > 0. and (self.gain != 0. or self.rate_gain_s != 0.)

    def validate(self):
        if self.feedback_frame not in ("root", "torso"):
            raise ValueError("Waist balance feedback frame must be root or torso")
        values = (self.gain, self.rate_gain_s, self.limit_rad, self.lpf_tau_s, self.blend_s, self.slew_rad_s)
        if not all(math.isfinite(v) and v >= 0. for v in values):
            raise ValueError("Waist balance parameters must be finite and nonnegative")
        if self.limit_rad > .035 or self.slew_rad_s > .20:
            raise ValueError("Waist balance experiment is limited to .035rad and .20rad/s")
        if self.effective and (self.blend_s <= 0. or self.slew_rad_s <= 0.):
            raise ValueError("Active waist balance requires positive blend and slew durations")
        if not (math.isfinite(self.translation_gate_min_m_s)
                and math.isfinite(self.translation_gate_full_m_s)
                and 0. <= self.translation_gate_min_m_s < self.translation_gate_full_m_s):
            raise ValueError("Waist translation gate requires finite ordered physical speed thresholds")
        values = (self.forward_gait_request_min_m_s, self.forward_gait_measured_min_m_s,
                  self.forward_gait_window_s, self.forward_gait_hold_s, self.forward_gait_blend_s)
        if not all(math.isfinite(v) and v > 0. for v in values):
            raise ValueError("Forward gait readiness requires finite positive thresholds and durations")


class ForwardGaitReadiness:
    """Actual root displacement qualifies feedback; it never gates locomotion."""
    def __init__(self, n, device, dt, config):
        self.dt, self.config = dt, config
        intervals = round(config.forward_gait_window_s/dt)
        if intervals < 1 or abs(intervals*dt-config.forward_gait_window_s) > 1.e-7:
            raise ValueError("Forward gait position window must span whole physical control intervals")
        self.history = torch.zeros((n, intervals+1, 2), device=device)
        self.required_samples = math.ceil(config.forward_gait_hold_s/dt-1.e-9)+1
        z = torch.zeros(n, device=device)
        self.telemetry = {"requested_forward_speed_m_s": z.clone(),
            "forward_gait_speed_m_s": z.clone(), "forward_gait_hold_s": z.clone(),
            "forward_gait_blend": z.clone(),
            "forward_gait_pose_samples": z.long(), "forward_gait_qualifying_samples": z.long(),
            "forward_gait_speed_valid": z.bool(), "forward_gait_qualified": z.bool(),
            "forward_gait_ready": z.bool(), "forward_gait_ever_ready": z.bool()}

    def reset(self, ids):
        self.history[ids] = 0.

    def step(self, position, yaw, requested_vx, phase, leg_enabled, hard_failure, fresh):
        t, c = self.telemetry, self.config
        if position is None or yaw is None or requested_vx is None:
            raise ValueError("Forward gait readiness requires actual root pose/yaw and current requested body vx")
        if position.shape != (len(fresh), 3) or yaw.shape != fresh.shape or requested_vx.shape != fresh.shape:
            raise ValueError("Forward gait readiness requires root[N,3], yaw[N], requested vx[N]")
        finite = torch.isfinite(position).all(-1) & torch.isfinite(yaw) & torch.isfinite(requested_vx)
        self.history[fresh, :-1] = self.history[fresh, 1:].clone()
        self.history[fresh, -1] = torch.where(finite[:, None], position[:, :2], 0.)[fresh]
        samples = torch.where(finite, (t["forward_gait_pose_samples"]+1).clamp_max(self.history.shape[1]), 0)
        valid = finite & (samples >= self.history.shape[1])
        delta = self.history[:, -1]-self.history[:, 0]
        heading = torch.stack((torch.cos(yaw), torch.sin(yaw)), -1)
        speed = torch.where(valid, (delta*heading).sum(-1)/c.forward_gait_window_s, 0.)
        qualified = (valid & (requested_vx > c.forward_gait_request_min_m_s)
            & (speed > c.forward_gait_measured_min_m_s) & (phase >= 4) & leg_enabled & ~hard_failure)
        count = torch.where(qualified, t["forward_gait_qualifying_samples"]+1, 0)
        # The first qualifying sample starts a timer; .30s requires a full
        # .30s between qualifying samples, not an invented preceding interval.
        ready = ((t["forward_gait_ready"] | (count >= self.required_samples))
                 & ~hard_failure & (phase >= 4))
        ever_ready = (t["forward_gait_ever_ready"] | ready) & (phase >= 4)
        blend = (t["forward_gait_blend"]+torch.where(ready,
            self.dt/c.forward_gait_blend_s, -self.dt/c.forward_gait_blend_s)).clamp(0., 1.)
        for name, value in (("requested_forward_speed_m_s", requested_vx),
                ("forward_gait_speed_m_s", speed), ("forward_gait_speed_valid", valid),
                ("forward_gait_pose_samples", samples), ("forward_gait_qualified", qualified),
                ("forward_gait_qualifying_samples", count),
                ("forward_gait_hold_s", ((count-1).clamp_min(0)*self.dt).clamp_max(c.forward_gait_hold_s)),
                ("forward_gait_ready", ready), ("forward_gait_ever_ready", ever_ready),
                ("forward_gait_blend", blend)):
            t[name][fresh] = value[fresh]
        return t["forward_gait_blend"]


class WaistRollBalance:
    def __init__(self, n, device, dt, config):
        config.validate()
        if not math.isfinite(dt) or dt <= 0.:
            raise ValueError("Waist balance requires a positive physical control dt")
        self.config, self.dt = config, float(dt)
        self.filtered = torch.zeros(n, device=device)
        self.blend = torch.zeros_like(self.filtered)
        self.offset = torch.zeros_like(self.filtered)
        self.last_tick = torch.full((n,), -1, dtype=torch.long, device=device)
        self.telemetry = {name: torch.zeros_like(self.filtered) for name in (
            "body_roll_rad", "body_roll_rate_rad_s", "requested_offset_rad",
            "requested_translation_speed_m_s", "requested_translation_gain",
            "joint_target_rad", "motor_raw", "actual_joint_rad_at_command",
            "actual_joint_rate_rad_s_at_command", "actual_effort_Nm_at_command")}
        self.telemetry.update(filtered_offset_rad=self.filtered, blend=self.blend,
            issued_offset_rad=self.offset, command_tick=self.last_tick,
            engaged=torch.zeros(n, dtype=torch.bool, device=device),
            waiting_for_neutral_target=torch.zeros(n, dtype=torch.bool, device=device),
            previous_joint_target_rad=torch.zeros(n, device=device),
            active=torch.zeros(n, dtype=torch.bool, device=device),
            sensor_finite=torch.zeros(n, dtype=torch.bool, device=device))
        self.forward_gait = None
        if config.forward_gait_gate_enabled:
            self.forward_gait = ForwardGaitReadiness(n, device, self.dt, config)
            self.telemetry.update(self.forward_gait.telemetry)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for value in self.telemetry.values():
            value[ids] = 0
        self.last_tick[ids] = -1
        if self.forward_gait is not None:
            self.forward_gait.reset(ids)

    def step(self, gravity_body, roll_rate_body, phase, leg_enabled, hard_failure, tick,
             requested_translation_speed_m_s=None, requested_forward_speed_m_s=None,
             root_position_world_m=None, root_yaw_rad=None):
        """Advance once per physical tick, including across phase4 -> phase5."""
        fresh = self.last_tick != int(tick)
        finite = torch.isfinite(gravity_body).all(-1) & torch.isfinite(roll_rate_body)
        roll = torch.atan2(-gravity_body[:, 1], -gravity_body[:, 2])
        roll = torch.where(finite, roll, 0.)
        rate = torch.where(finite, roll_rate_body, 0.)
        active = (phase >= 4) & leg_enabled & ~hard_failure & finite
        c = self.config
        desired = (-c.gain*roll-c.rate_gain_s*rate).clamp(-c.limit_rad, c.limit_rad)
        speed = torch.zeros_like(self.offset) if requested_translation_speed_m_s is None else requested_translation_speed_m_s
        if speed.shape != self.offset.shape or not torch.isfinite(speed).all() or (speed < 0.).any():
            raise ValueError("Requested waist translation speed must be finite nonnegative [num_envs] m/s")
        translation_gain = torch.ones_like(speed)
        if c.translation_gate_enabled:
            if requested_translation_speed_m_s is None:
                raise ValueError("Enabled waist translation gate requires the current physical speed request")
            fraction = ((speed-c.translation_gate_min_m_s)/
                        (c.translation_gate_full_m_s-c.translation_gate_min_m_s)).clamp(0., 1.)
            translation_gain = fraction.square()*(3.-2.*fraction)
            # Requested translation, before the existing acceleration/jerk
            # filter. Never use measured speed to decide whether to start.
            desired = desired*translation_gain
        if self.forward_gait is not None:
            gait_gain = self.forward_gait.step(root_position_world_m, root_yaw_rad,
                requested_forward_speed_m_s, phase, leg_enabled, hard_failure, fresh)
            desired = desired*gait_gain
        desired = torch.where(active, desired, 0.)
        alpha = 1. if c.lpf_tau_s == 0. else -math.expm1(-self.dt/c.lpf_tau_s)
        filtered = self.filtered + alpha*(desired-self.filtered)
        blend = (self.blend + torch.where(active, self.dt/c.blend_s, -self.dt/c.blend_s)).clamp(0., 1.)
        offset = self.offset + (filtered*blend-self.offset).clamp(-c.slew_rad_s*self.dt, c.slew_rad_s*self.dt)
        # A true episode reset is authoritative. Pickup rows never receive a
        # waist override, even if a caller presents stale carry measurements.
        pickup = phase < 4
        self.telemetry["engaged"][fresh & pickup] = False
        for dest, value in ((self.filtered, filtered), (self.blend, blend), (self.offset, offset)):
            dest[fresh] = torch.where(pickup, 0., value)[fresh]
        for name, value in (("body_roll_rad", roll), ("body_roll_rate_rad_s", rate),
                            ("requested_translation_speed_m_s", speed),
                            ("requested_translation_gain", translation_gain),
                            ("requested_offset_rad", desired), ("active", active), ("sensor_finite", finite)):
            self.telemetry[name][fresh] = value[fresh]
        self.last_tick[fresh] = int(tick)
        return self.offset
