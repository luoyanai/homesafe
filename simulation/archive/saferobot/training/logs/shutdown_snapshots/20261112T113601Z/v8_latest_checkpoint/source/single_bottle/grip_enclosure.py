"""Opt-in right-finger target experiment; no simulator imports or state writes.

This prototype does not establish that a closer palm offset is safe. Feed actual
right-only contact measurements and native joint bounds; leave the arm, palm
reference, materials, drives and left hand unchanged. Native response calibration
must establish that a positive closing trim increases that digit's normal load.
The normal-load ratio is a proxy, not a friction wrench or grasp-closure proof.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch


FINGER_NAMES = tuple("right_hand_" + name + "_joint" for name in
                    ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"))
CLOSED_RAD = (0., -1.0471965, -.85, .48, .90, .48, .90)
DIGIT_INDEX = (0, 0, 0, 1, 1, 2, 2)


@dataclass(frozen=True)
class GripEnclosureCfg:
    enabled: bool = False
    maximum_trim_rad: float = .03
    trim_rate_rad_s: float = .03
    feedback_gain_rad_s: float = .10
    motor_rate_rad_s: float = .5
    effort_fraction_stop: float = .90
    minimum_contact_N: float = .5
    ratio_deadband: float = .03
    baseline_hold_s: float = .20
    minimum_phase: int = 4
    # Optional independent closing preloads, not a force command. All default0.
    preload_rad: tuple[float, float, float] = (0., 0., 0.)

    def __post_init__(self):
        positive = (self.maximum_trim_rad, self.trim_rate_rad_s,
                    self.feedback_gain_rad_s, self.motor_rate_rad_s,
                    self.minimum_contact_N, self.baseline_hold_s)
        if any(not math.isfinite(x) or x <= 0 for x in positive):
            raise ValueError("Grip trim/rate/contact/hold values must be finite and positive")
        if self.maximum_trim_rad > .03 or self.motor_rate_rad_s > .5:
            raise ValueError("Prototype preserves <=.03rad trim and <=.5rad/s finger speed")
        if not 0 < self.effort_fraction_stop <= 1 or not 0 <= self.ratio_deadband < .5:
            raise ValueError("Invalid effort guard or ratio deadband")
        if len(self.preload_rad) != 3 or any(not math.isfinite(x) or abs(x) > self.maximum_trim_rad for x in self.preload_rad):
            raise ValueError("Three independent preloads must fit the trim bound")


def contact_height_ratio(heights_m, contact_valid, minimum_span_m=.01):
    """Ratio NI/(NI+NM) aligning opposing normal heights with the thumb.

    Heights must be actual contact-point axial heights about the bottle COM in
    thumb/index/middle order, not link origins or assumed finger geometry.
    Invalid geometry returns an explicitly invalid zero, never an invented0.5.
    This ignores friction moments and is only an optional experiment target.
    """
    if heights_m.ndim != 2 or heights_m.shape[1] != 3 or contact_valid.shape != heights_m.shape:
        raise ValueError("Actual heights and contact validity must be[N,3]")
    if not math.isfinite(minimum_span_m) or minimum_span_m <= 0:
        raise ValueError("Contact axial span must be positive")
    h = torch.nan_to_num(heights_m)
    span = h[:, 1] - h[:, 2]
    valid = torch.isfinite(heights_m).all(-1) & contact_valid.all(-1) & (span.abs() >= minimum_span_m)
    denominator = torch.where(valid, span, torch.ones_like(span))
    ratio = (h[:, 0] - h[:, 2]) / denominator
    valid &= (ratio >= .25) & (ratio <= .75)
    return torch.where(valid, ratio, 0.), valid


class GripEnclosure:
    """Return right-finger motor targets plus explicit measurement diagnostics.

    Call once immediately after the existing per-digit synergy target is built,
    before its hardware clamp/affine conversion. Pass the previous *executed*
    seven physical targets, not measured compressed joint angles. Existing
    controller history/preload checks must consume the returned executed targets.
    Call reset with exactly the environments reset by the task.
    """
    def __init__(self, num_envs, device, dt, cfg=None, dtype=torch.float32):
        self.cfg = cfg or GripEnclosureCfg()
        if num_envs < 1 or not math.isfinite(dt) or dt <= 0:
            raise ValueError("Positive environment count and control dt required")
        self.dt = float(dt)
        self.trim = torch.zeros(num_envs, 3, device=device, dtype=dtype)
        self.hold = torch.zeros(num_envs, device=device, dtype=dtype)
        self.target_ratio = self.hold.clone()
        self.target_valid = torch.zeros(num_envs, device=device, dtype=torch.bool)
        closed = self.trim.new_tensor(CLOSED_RAD)
        group = self.trim.new_tensor((max(abs(x) for x in CLOSED_RAD[:3]), .90, .90))
        self.direction = closed / group[self.trim.new_tensor(DIGIT_INDEX, dtype=torch.long)]
        self.selector = torch.tensor(DIGIT_INDEX, device=device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.trim[ids] = 0.
        self.hold[ids] = 0.
        self.target_ratio[ids] = 0.
        self.target_valid[ids] = False

    def step(self, base_target_rad, previous_executed_rad, low_rad, high_rad,
             normal_N, applied_torque_Nm, effort_limit_Nm, phase,
             grasped, settled, response_calibrated, *, geometric_ratio=None,
             geometric_ratio_valid=None):
        cfg = self.cfg
        # Exact legacy path: no target arithmetic or feedback-memory mutation.
        if not cfg.enabled:
            return base_target_rad, {"enabled": False}
        n = self.trim.shape[0]
        for x in (base_target_rad, previous_executed_rad, low_rad, high_rad,
                  applied_torque_Nm, effort_limit_Nm):
            if x.shape != (n, 7) or not torch.isfinite(x).all():
                raise ValueError("Physical right-finger arrays must be finite[N,7]")
        if (low_rad >= high_rad).any() or (effort_limit_Nm <= 0).any():
            raise ValueError("Valid native hard bounds and effort limits required")
        if ((previous_executed_rad < low_rad-1.e-6) | (previous_executed_rad > high_rad+1.e-6)).any():
            raise ValueError("Previous executed target must be within native bounds")
        if normal_N.shape != (n, 3):
            raise ValueError("Measured distal normal magnitudes must be[N,3]")
        for x in (phase, grasped, settled, response_calibrated):
            if x.shape != (n,):
                raise ValueError("Grip phase/gates must be[N]")
        normals_valid = torch.isfinite(normal_N).all(-1) & (normal_N > cfg.minimum_contact_N).all(-1)
        normal = torch.nan_to_num(normal_N).clamp_min(0.)
        ratio = normal[:, 1] / (normal[:, 1] + normal[:, 2]).clamp_min(1.e-8)
        secure = normals_valid & grasped & settled & (phase >= cfg.minimum_phase)
        self.hold.copy_(torch.where(secure, self.hold+self.dt, 0.))
        capture = secure & (self.hold >= cfg.baseline_hold_s) & ~self.target_valid & (ratio >= .25) & (ratio <= .75)
        self.target_ratio[capture] = ratio[capture].detach()
        self.target_valid |= capture
        target = self.target_ratio.clone()
        target_valid = self.target_valid.clone()
        if (geometric_ratio is None) != (geometric_ratio_valid is None):
            raise ValueError("Geometry target requires its actual-data validity mask")
        if geometric_ratio is not None:
            if geometric_ratio.shape != (n,) or geometric_ratio_valid.shape != (n,):
                raise ValueError("Geometry ratio and validity must be[N]")
            valid = geometric_ratio_valid & torch.isfinite(geometric_ratio) & (geometric_ratio >= .25) & (geometric_ratio <= .75)
            target = torch.where(valid, torch.nan_to_num(geometric_ratio), target)
            target_valid |= valid
        feedback = secure & target_valid & response_calibrated
        error = target-ratio
        error = torch.where(error.abs() > cfg.ratio_deadband, error, 0.)
        velocity = (cfg.feedback_gain_rad_s*error).clamp(-cfg.trim_rate_rad_s, cfg.trim_rate_rad_s)
        increment = torch.stack((torch.zeros_like(velocity), velocity, -velocity), -1)*self.dt
        desired = self.trim + torch.where(feedback[:, None], increment, 0.)
        preload = self.trim.new_tensor(cfg.preload_rad)
        # Preload is separately opt-in and requires the same calibrated gate.
        desired += torch.where(feedback[:, None], (preload-self.trim).clamp(-cfg.trim_rate_rad_s*self.dt,
                                    cfg.trim_rate_rad_s*self.dt), 0.) if any(cfg.preload_rad) else 0.
        desired.clamp_(-cfg.maximum_trim_rad, cfg.maximum_trim_rad)
        closing_saturated = ((applied_torque_Nm*self.direction > 0.) &
                             (applied_torque_Nm.abs() >= cfg.effort_fraction_stop*effort_limit_Nm))
        candidate = base_target_rad+desired[:, self.selector]*self.direction
        closing_increment = (desired-self.trim)[:, self.selector]*self.direction
        closing_position_block = ((closing_increment*self.direction > 0.) &
                                  ((candidate < low_rad) | (candidate > high_rad)))
        blocked_joint = closing_saturated | closing_position_block
        group_block = torch.stack([blocked_joint[:, indices].any(-1)
                                   for indices in ((0, 1, 2), (3, 4), (5, 6))], -1)
        # If either member cannot close, freeze the paired redistribution;
        # never silently release only the other member of a coupled pair.
        paired_block = ((desired[:, 1:] > self.trim[:, 1:]) & group_block[:, 1:]).any(-1)
        desired[:, 1:] = torch.where(paired_block[:, None], self.trim[:, 1:], desired[:, 1:])
        desired[:, 0] = torch.where((desired[:, 0] > self.trim[:, 0]) & group_block[:, 0], self.trim[:, 0], desired[:, 0])
        requested = base_target_rad+desired[:, self.selector]*self.direction
        bounded = torch.maximum(torch.minimum(requested, high_rad), low_rad)
        step = cfg.motor_rate_rad_s*self.dt
        executed = torch.maximum(torch.minimum(bounded, previous_executed_rad+step), previous_executed_rad-step)
        executed = torch.maximum(torch.minimum(executed, high_rad), low_rad)
        # Trim anti-windup: retain only the component reachable around this
        # interval's base target after actual hard/rate bounds, not a hidden
        # accumulated request against a hard stop.
        effective = (executed-base_target_rad)*self.direction
        for i, indices in enumerate(((1, 2), (3, 4), (5, 6))):
            denom = self.direction[list(indices)].square().sum()
            reached = effective[:, list(indices)].sum(-1)/denom
            same_sign = reached*desired[:, i] >= 0.
            self.trim[:, i] = torch.where(same_sign, reached.clamp(-desired[:, i].abs(), desired[:, i].abs()), 0.)
        return executed, {"enabled": True, "feedback_active": feedback,
            "measured_normal_ratio": ratio, "target_ratio": target,
            "target_valid": target_valid, "secure_hold_s": self.hold.clone(),
            "trim_rad": self.trim.clone(), "closing_effort_block": closing_saturated,
            "closing_position_block": closing_position_block,
            "paired_block": paired_block, "normal_valid": normals_valid,
            "hardware_clip": requested != bounded,
            "slew_clip": bounded != executed}
