"""Bounded leg residual core and native action adapter, with no state forcing.

This module is CPU importable. The factory binds the native AGILE superclass
only after Kit is running. Raw teacher12 always remains the teacher history;
clipping or residuals affect only the twelve physical leg targets.
"""
from __future__ import annotations
import torch
from .loaded_walk_schema import (ACTION_DIM, ACTION_NAMES, RESIDUAL_BOUND_RAD,
    RESIDUAL_SLEW_RAD_S, RESIDUAL_BLEND_S)


def physical_command(normalized):
    result = normalized.clamp(-1., 1.).clone()
    result[:, :3] *= result.new_tensor((.35, .20, .60))
    result[:, 3] = .70+.02*result[:, 3]
    return result


class PhysicalCommandFilter:
    """Physical velocity command filter; height is not a motion degree of freedom.

    Acceleration limits: (.20,.20,.50) m/s²,m/s²,rad/s². Per-axis
    acceleration jerk limits: (1.,1.,2.) m/s³,m/s³,rad/s³. The initial
    configuration deliberately uses the same limits for both planar axes.
    Hard command bounds and confirmed terminal emergency stops take priority
    over acceleration/jerk continuity; these exceptions are traced explicitly.
    """
    def __init__(self, num_envs, device, dt):
        self.dt = float(dt)
        self.command = torch.zeros(num_envs, 4, device=device)
        self.command[:, 3] = .72
        self.requested = self.command.clone()
        self.filtered_preclip = self.command.clone()
        self.clipped = torch.zeros_like(self.command, dtype=torch.bool)
        self.emergency_stop = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.lower = self.command.new_tensor((-.35, -.20, -.60, .68))
        self.upper = self.command.new_tensor((.35, .20, .60, .72))
        self.acceleration = torch.zeros(num_envs, 3, device=device)
        self.acceleration_scale = torch.ones(num_envs, 3, device=device)
        self.acceleration_limit = self.command.new_tensor((.20, .20, .50))
        self.jerk_limit = self.command.new_tensor((1., 1., 2.))

    def process(self, requested, emergency_stop=None):
        if requested.shape != self.command.shape or not torch.isfinite(requested).all():
            raise ValueError("Physical teacher command must be finite [num_envs,4]")
        if (self.acceleration_scale.shape != self.acceleration.shape
                or not torch.isfinite(self.acceleration_scale).all()
                or not ((self.acceleration_scale > 0.) & (self.acceleration_scale <= 1.)).all()):
            raise ValueError("Physical acceleration scale must be finite [num_envs,3] in (0,1]")
        self.requested.copy_(requested)
        acceleration_limit = self.acceleration_limit*self.acceleration_scale
        jerk_limit = self.jerk_limit*self.acceleration_scale
        desired_acceleration = ((requested[:, :3]-self.command[:, :3])*3.).clamp(
            -acceleration_limit, acceleration_limit)
        self.acceleration.add_((desired_acceleration-self.acceleration).clamp(
            -jerk_limit*self.dt, jerk_limit*self.dt))
        self.command[:, :3].add_(self.acceleration*self.dt)
        self.command[:, 3].copy_(requested[:, 3])
        self.filtered_preclip.copy_(self.command)
        bounded = torch.maximum(torch.minimum(self.command, self.upper), self.lower)
        self.clipped.copy_(bounded != self.command)
        self.command.copy_(bounded)
        # Avoid retaining outward acceleration against an active hard bound.
        self.acceleration.masked_fill_(self.clipped[:, :3], 0.)
        self.emergency_stop.zero_()
        if emergency_stop is not None:
            self.emergency_stop.copy_(emergency_stop)
            self.command[emergency_stop, :3] = 0.
            self.acceleration[emergency_stop] = 0.
        return self.command

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.command[ids] = 0.; self.command[ids, 3] = .72
        self.requested[ids] = self.command[ids]
        self.acceleration[ids] = 0.
        self.acceleration_scale[ids] = 1.
        self.filtered_preclip[ids] = self.command[ids]
        self.clipped[ids] = False
        self.emergency_stop[ids] = False


class LegResidualState:
    """Per-environment residual memory; slew is on delta, never teacher gait."""
    def __init__(self, num_envs, device, dt, bound=RESIDUAL_BOUND_RAD,
                 slew=RESIDUAL_SLEW_RAD_S, blend_s=RESIDUAL_BLEND_S):
        if not (dt > 0. and bound > 0. and slew > 0. and blend_s > 0.):
            raise ValueError("Residual bounds and time constants must be positive")
        self.dt, self.bound, self.slew, self.blend_s = float(dt), bound, slew, blend_s
        self.action = torch.zeros(num_envs, ACTION_DIM, device=device)
        self.requested = torch.zeros_like(self.action)
        self.slew_limited = torch.zeros_like(self.action)
        self.executed = torch.zeros_like(self.action)
        self.previous_executed = torch.zeros_like(self.action)
        self.teacher_target = torch.zeros_like(self.action)
        self.teacher_baseline = torch.zeros_like(self.action)
        self.final_target = torch.zeros_like(self.action)
        self.blend = torch.zeros(num_envs, device=device)
        self.enabled = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.hard_failure = torch.zeros_like(self.enabled)
        self.command = torch.zeros(num_envs, 4, device=device)
        self.command[:, 3] = .72

    def stage(self, action, enabled, hard_failure=None):
        if action.shape != self.action.shape or not torch.isfinite(action).all():
            raise ValueError("Loaded walking actor must supply finite [num_envs,12]")
        if enabled.shape != self.enabled.shape:
            raise ValueError("Physical-ready gate must have shape [num_envs]")
        self.action.copy_(action.clamp(-1., 1.))
        self.enabled.copy_(enabled)
        self.hard_failure.zero_()
        if hard_failure is not None:
            self.hard_failure.copy_(hard_failure)

    def compose(self, teacher_target, lower, upper):
        """Return clipped teacher + bounded, faded and rate limited delta.

        Executed residual is relative to the *clipped* teacher-only baseline.
        The unclipped teacher target is retained separately, making hardware
        clipping distinguishable from learned residual intervention.
        """
        if teacher_target.shape != self.action.shape or not torch.isfinite(teacher_target).all():
            raise ValueError("Teacher must produce twelve finite leg targets")
        if not (torch.isfinite(lower).all() and torch.isfinite(upper).all() and (lower < upper).all()):
            raise ValueError("Leg hardware limits must be finite and ordered")
        self.previous_executed.copy_(self.executed)
        self.teacher_target.copy_(teacher_target)
        self.teacher_baseline.copy_(torch.maximum(torch.minimum(teacher_target, upper), lower))
        self.blend.copy_(torch.where(self.enabled,
            (self.blend+self.dt/self.blend_s).clamp_max(1.), 0.))
        self.requested.copy_(self.action*self.bound)
        desired = self.requested*self.blend[:, None]
        delta = (desired-self.slew_limited).clamp(-self.slew*self.dt, self.slew*self.dt)
        self.slew_limited.add_(delta)
        # Enabled is latched through brief contact/tilt transients. It clears
        # only before handoff, at reset, or on confirmed terminal failure.
        self.slew_limited[~self.enabled] = 0.
        target = self.teacher_baseline+self.slew_limited
        self.final_target.copy_(torch.maximum(torch.minimum(target, upper), lower))
        self.executed.copy_(self.final_target-self.teacher_baseline)
        return self.final_target

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for value in vars(self).values():
            if isinstance(value, torch.Tensor):
                value[ids] = 0
        self.command[ids, 3] = .72

    def summary(self):
        return {"kind": "right_bottle_loaded_leg_residual_v1", "raw_lower": [-1.]*12,
            "raw_upper": [1.]*12, "action_order": list(ACTION_NAMES),
            "residual_bound_rad": self.bound, "residual_slew_rad_s": self.slew,
            "residual_blend_s": self.blend_s, "hardware_bounds_enabled": True,
            "executed_residual_reference": "hard-clipped teacher-only target"}


def make_loaded_walk_action_type(normalized_agile_action):
    """Bind to the existing normalized 4-command teacher; manager stays35D."""
    class LoadedWalkAgileAction(normalized_agile_action):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            # Teacher affine scales/history use native order. Residual is
            # separately permuted from the canonical actor order into it.
            if len(self._joint_names) != 12 or set(self._joint_names) != set(ACTION_NAMES):
                raise ValueError("Loaded residual requires exactly the twelve native leg joints")
            self._residual_order = [ACTION_NAMES.index(name) for name in self._joint_names]
            self.residual = LegResidualState(env.num_envs, env.device, env.step_dt,
                env.cfg.loaded_walk_residual_bound_rad, env.cfg.loaded_walk_residual_slew_rad_s,
                env.cfg.loaded_walk_residual_blend_s)
            limits = self._asset.data.joint_pos_limits.expand(env.num_envs, -1, -1)
            self._leg_lower = limits[:, self._joint_ids, 0].clone()
            self._leg_upper = limits[:, self._joint_ids, 1].clone()
            self.command_filter = PhysicalCommandFilter(env.num_envs, env.device, env.step_dt)
            self._policy.eval()
            for parameter in self._policy.parameters():
                parameter.requires_grad_(False)

        def stage_residual(self, action, enabled, hard_failure=None):
            self.residual.stage(action[:, self._residual_order], enabled, hard_failure)

        def process_actions(self, actions):
            requested = physical_command(actions)
            command = self.command_filter.process(requested, self.residual.hard_failure)
            normalized = command.clone()
            normalized[:, :3] /= normalized.new_tensor((.35, .20, .60))
            normalized[:, 3] = (normalized[:, 3]-.70)/.02
            # Mirror the exact normalization and teacher-side physical clip.
            # Observation/reward use the command really entering teacher83,
            # including floating-point effects of the affine round trip.
            actual = physical_command(normalized)
            if self.cfg.clip is not None:
                actual = actual.clamp(min=self._clip[:, :, 0], max=self._clip[:, :, 1])
            self.residual.command.copy_(actual)
            self.command_filter.command.copy_(actual)
            super().process_actions(normalized)
            # super leaves raw_actions exactly as the frozen teacher output.
            self._processed_actions = self.residual.compose(
                self._processed_actions, self._leg_lower, self._leg_upper)

        def reset(self, env_ids=None):
            ids = slice(None) if env_ids is None else env_ids
            self._raw_actions[ids] = 0.
            self._processed_actions[ids] = self._policy_output_offset[ids]
            if hasattr(self, "residual"):
                self.residual.reset(env_ids)
                self.command_filter.reset(env_ids)

    LoadedWalkAgileAction.__name__ = "LoadedWalkAgileAction"
    LoadedWalkAgileAction.__qualname__ = "LoadedWalkAgileAction"
    globals()["LoadedWalkAgileAction"] = LoadedWalkAgileAction
    return LoadedWalkAgileAction


class LoadedWalkPolicyActionDomain:
    """Actor-space hardware contract, separate from internal motor35 domain."""
    def __init__(self, env):
        self.lower = torch.full((env.num_envs, 12), -1., device=env.device)
        self.upper = -self.lower
        self.domain = {"kind": "right_bottle_loaded_leg_residual_v1",
            "action_order": list(ACTION_NAMES), "raw_lower": [-1.]*12, "raw_upper": [1.]*12,
            "residual_bound_rad": env.cfg.loaded_walk_residual_bound_rad,
            "residual_slew_rad_s": env.cfg.loaded_walk_residual_slew_rad_s,
            "residual_blend_s": env.cfg.loaded_walk_residual_blend_s}

    def apply(self, action):
        if action.shape != self.lower.shape or not torch.isfinite(action).all():
            raise ValueError("Loaded walking actor requires finite [num_envs,12] actions")
        return action.clamp(-1., 1.)

    def summary(self):
        return {"hardware_bounds_enabled": True, "hardware_action_domain": self.domain,
                "motor_hardware_domain_is_separate": True}
