"""Bounded measured-endpoint feedback for physical motor-target demonstrations.

This controller changes an IK reference only. It creates no constraints, object
motion, external wrench, or base pose updates. The robot's unchanged joint
motors and torque limits still determine the actual motion.
"""
from __future__ import annotations

import numpy as np


def limit_vectors(vectors, maximum):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors * np.minimum(1., maximum / np.maximum(lengths, 1.e-12))


class CartesianPI:
    def __init__(self, kp=.25, ki=.8, integral_limit_m=.06,
                 correction_limit_m=.08, error_limit_m=.10):
        self.kp = float(kp)
        self.ki = float(ki)
        self.integral_limit_m = float(integral_limit_m)
        self.correction_limit_m = float(correction_limit_m)
        self.error_limit_m = float(error_limit_m)
        self.integral = np.zeros((2, 3))
        self.previous_integral = self.integral.copy()
        self.error = np.zeros((2, 3))
        self.correction = np.zeros((2, 3))

    def update(self, desired_world, measured_world, dt):
        desired = np.asarray(desired_world)
        self.error = desired - np.asarray(measured_world)
        bounded_error = limit_vectors(self.error, self.error_limit_m)
        self.previous_integral = self.integral.copy()
        self.integral = limit_vectors(self.integral + self.ki * bounded_error * dt, self.integral_limit_m)
        self.correction = limit_vectors(self.kp * bounded_error + self.integral, self.correction_limit_m)
        return desired + self.correction

    def reject_unreachable(self, reachable):
        """Do not integrate further into a failed IK target."""
        unreachable = ~np.asarray(reachable, dtype=bool)
        self.integral[unreachable] = self.previous_integral[unreachable]

    def parameters(self):
        return dict(type='measured-endpoint PI reference compensation, unchanged physical motors',
                    kp=self.kp, ki_per_s=self.ki,
                    integral_limit_m=self.integral_limit_m,
                    correction_limit_m=self.correction_limit_m,
                    error_limit_m=self.error_limit_m,
                    anti_windup='roll back integral on unsuccessful IK; vector-norm limits',
                    compensated_joints='14 arm joints through IK only; no finger or waist strength changes')


class ApproachBottleTracker:
    """Optional slow reference update while the bottles remain safely on table.

    An upright, slowly moving bottle within a small region around its starting
    position may update its own hand's target. Stable opposing contact locks the
    reference before lifting. The tracker never changes object physics states.
    """
    def __init__(self, starting_centers, speed_limit_m_s=.015, maximum_shift_m=.05,
                 contact_lock_s=.30):
        self.anchor = np.asarray(starting_centers, dtype=float).copy()
        self.centers = self.anchor.copy()
        self.locked = np.zeros(2, dtype=bool)
        self.stable_s = np.zeros(2)
        self.speed_limit = float(speed_limit_m_s)
        self.maximum_shift = float(maximum_shift_m)
        self.contact_lock_s = float(contact_lock_s)

    def update(self, measured_centers, velocities, up_cos, contact_flags, table_support, dt):
        measured = np.asarray(measured_centers)
        speed = np.linalg.norm(velocities, axis=-1)
        difference = measured - self.anchor
        valid = ((np.linalg.norm(difference[:, :2], axis=-1) < .06)
                 & (abs(difference[:, 2]) < .02) & (np.asarray(up_cos) > .95)
                 & (speed < .20) & np.asarray(table_support, dtype=bool))
        tracking = valid & ~self.locked
        delta = limit_vectors(measured - self.centers, self.speed_limit * dt)
        self.centers[tracking] += delta[tracking]
        self.centers = self.anchor + limit_vectors(self.centers - self.anchor, self.maximum_shift)
        stable = valid & np.asarray(contact_flags, dtype=bool) & (speed < .005)
        self.stable_s = np.where(stable, self.stable_s + dt, 0.)
        self.locked |= self.stable_s >= self.contact_lock_s
        return self.centers.copy()


class JointServoIntegral:
    """Position-target bias for unchanged physical arm PD motors.

    The nominal target is the current IK solution. The integrator uses nominal
    minus measured joint angle, not motor-target minus angle, so a constant
    gravity-loaded PD offset can converge without integrating its own bias.
    """
    def __init__(self, names, lower_limits, upper_limits, ki=1.,
                 bias_limit_rad=.15, rate_limit_rad_s=.10, error_limit_rad=.20):
        self.names = tuple(names)
        self.lower = np.asarray(lower_limits, dtype=float)
        self.upper = np.asarray(upper_limits, dtype=float)
        self.ki = float(ki)
        self.bias_limit_rad = float(bias_limit_rad)
        self.rate_limit_rad_s = float(rate_limit_rad_s)
        self.error_limit_rad = float(error_limit_rad)
        size = len(self.names)
        if self.lower.shape != (size,) or self.upper.shape != (size,) or (self.lower >= self.upper).any():
            raise ValueError('Joint integral requires one valid physical limit pair per named joint')
        self.bias = np.zeros(size)
        self.error = np.zeros(size)
        self.nominal = np.zeros(size)
        self.command = np.zeros(size)
        self.torque_blocked = np.zeros(size, dtype=bool)
        self.hard_limit_clipped = np.zeros(size, dtype=bool)

    def update(self, nominal, measured, dt, applied_torque=None, effort_limits=None, enabled=None):
        self.nominal = np.asarray(nominal, dtype=float).copy()
        self.error = self.nominal - np.asarray(measured, dtype=float)
        delta = self.ki * dt * np.clip(self.error, -self.error_limit_rad, self.error_limit_rad)
        delta = np.clip(delta, -self.rate_limit_rad_s * dt, self.rate_limit_rad_s * dt)
        if enabled is not None:delta = np.where(enabled, delta, 0.)
        self.torque_blocked[:] = False
        if applied_torque is not None and effort_limits is not None:
            torque, limits = np.asarray(applied_torque), np.asarray(effort_limits)
            self.torque_blocked = (abs(torque) >= .98 * limits) & (delta * torque > 0.)
            delta = np.where(self.torque_blocked, 0., delta)
        proposed_bias = np.clip(self.bias + delta, -self.bias_limit_rad, self.bias_limit_rad)
        proposed_command = self.nominal + proposed_bias
        self.command = np.clip(proposed_command, self.lower, self.upper)
        self.hard_limit_clipped = abs(self.command - proposed_command) > 1.e-10
        # Back-calculation keeps the stored bias feasible at joint limits.
        self.bias = self.command - self.nominal
        return self.command.copy()

    def parameters(self):
        return dict(type='integral bias on physical arm position targets', joint_names=list(self.names),
                    error='nominal IK target minus measured physical joint angle',
                    ki_per_s=self.ki, bias_limit_rad=self.bias_limit_rad,
                    rate_limit_rad_s=self.rate_limit_rad_s, error_limit_rad=self.error_limit_rad,
                    anti_windup='hard-limit back-calculation; freeze increments pushing into effort saturation or failed IK',
                    torque_feedback='Isaac Lab implicit-actuator clipped PD estimate; not a measured full contact wrench',
                    changes_motor_stiffness=False, changes_motor_damping=False, changes_torque_limits=False)
