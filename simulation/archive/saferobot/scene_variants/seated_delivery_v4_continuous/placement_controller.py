"""Evaluation-only right-hand placement through the existing physical motors.

Carry is the original saved policy. Placement is an explicit analytic adapter,
not a learned policy: real DLS targets, table load transfer, finger unloading,
opening and retreat. No simulator/root/object/joint state setters are used.
"""
from __future__ import annotations

import math
import torch
from dual_bottle.fast_controller import quat_apply, quat_inverse, quat_mul, yaw_quaternion


class PlacementController:
    def __init__(self, raw, target_center):
        from single_bottle import mdp
        if raw.num_envs != 1:
            raise ValueError("Seated delivery placement is explicitly single-environment")
        self.raw, self.controller, self.mdp = raw, raw.right_controller, mdp
        self.dt = float(raw.step_dt)
        self.target = torch.as_tensor(target_center, device=raw.device, dtype=torch.float32).reshape(1, 3)
        if not torch.isfinite(self.target).all():
            raise ValueError("Finite env-local bottle-center target required")
        # This adapter is specific to the audited, unchanged Table1 collider.
        if not (.356 < float(self.target[0, 0]) < 1.364 and -1.641 < float(self.target[0, 1]) < .514):
            raise ValueError("Placement target must lie inside the audited desk with 5cm margin")
        height = float(raw.cfg.scene.bottle_right.spawn.height)
        expected_z = .776895954 + height/2.
        if abs(float(self.target[0, 2])-expected_z) > .006:
            raise ValueError("Bottle center must use actual cylinder half-height above Table1")
        self.target = self.target + raw.scene.env_origins
        masses = raw.scene['bottle_right'].root_physx_view.get_masses().reshape(1, -1).sum(1)
        self.weight_N = float(masses[0]) * abs(float(raw.cfg.sim.gravity[2]))
        if not math.isfinite(self.weight_N) or self.weight_N <= 0.:
            raise ValueError("Actual positive bottle mass and gravity required")
        self.stage = 'carry'
        self.release_started = self.success = False
        self.failure_reason = None
        self.started_time = self.stage_started_time = None
        self.hold = self.unplanned_loss_hold = 0.
        self.last_physics_tick = self.last_command_tick = -1
        self.installed = False
        self.last_metrics = {}
        self.last_result = None
        self.open_fingers = self.controller.static_motor[:, self.controller.finger_upper_ids].clone()

    def install(self):
        if self.installed:
            return self
        self.original_command = self.controller.command
        self.controller.command = self._command
        self.installed = True
        return self

    def _read(self):
        m = self.mdp.measure(self.raw)  # actual cached-free physics measurements
        data = self.raw.scene['robot'].data
        bottle = self.raw.scene['bottle_right'].data
        force = self.raw.scene['bottle_right_support'].data.force_matrix_w.sum(dim=(1, 2))
        fields = (bottle.root_pos_w, bottle.root_quat_w, bottle.root_lin_vel_w,
                  bottle.root_ang_vel_w, force, m['digit_normal'], data.root_pos_w,
                  data.root_quat_w, data.joint_pos)
        if not all(torch.isfinite(value).all() for value in fields):
            raise ValueError("Nonfinite native placement measurement")
        up = bottle.root_pos_w.new_tensor([[0., 0., 1.]])
        axis = quat_apply(bottle.root_quat_w, up)
        self.last_metrics = {
            'bottle_center_world_m': bottle.root_pos_w[0].detach().cpu().tolist(),
            'goal_center_world_m': self.target[0].detach().cpu().tolist(),
            'xy_error_m': float((bottle.root_pos_w[:, :2]-self.target[:, :2]).norm()),
            'z_error_m': float((bottle.root_pos_w-self.target)[0, 2]),
            'bottle_speed_m_s': float(bottle.root_lin_vel_w.norm()),
            'bottle_angular_speed_rad_s': float(bottle.root_ang_vel_w.norm()),
            'bottle_up_cos': float(axis[0, 2]),
            'table_upward_force_N': float(force[0, 2]),
            'required_table_load_N': .8*self.weight_N,
            'digit_normal_N': m['digit_normal'][0].detach().cpu().tolist(),
            'grasped': bool(m['grasped'][0]), 'standing': bool(m['standing'][0]),
            'hand_grasp_point_clearance_m': float((m['grasp']-bottle.root_pos_w).norm()),
            'root_XY_speed_m_s': float(data.root_lin_vel_w[:, :2].norm()),
            'root_abs_yawrate_rad_s': abs(float(data.root_ang_vel_w[0, 2])),
            'original_fallen_or_invalid': bool(self.mdp.fallen_or_invalid(self.raw)[0]),
            'original_forbidden_contact': bool(self.mdp.forbidden_contact(self.raw)[0]),
        }
        return m, data, bottle

    def _enter(self, stage):
        self.stage = stage
        self.stage_started_time = int(self.raw.common_step_counter)*self.dt
        self.hold = 0.

    def start(self):
        if self.stage != 'carry':
            return
        if not self.installed:
            raise RuntimeError("Install placement command hook before start")
        m, data, bottle = self._read()
        c = self.controller
        palmq = data.body_quat_w[:, c.palm_id]
        bottle_in_palm = quat_mul(quat_inverse(palmq), bottle.root_quat_w)
        upright_bottle = yaw_quaternion(bottle.root_quat_w)
        self.orientation_goal = quat_mul(upright_bottle, quat_inverse(bottle_in_palm)).detach().clone()
        self.goal = bottle.root_pos_w.detach().clone()
        self.fingers = c.previous_motor[:, c.finger_upper_ids].detach().clone()
        self.started_time = int(self.raw.common_step_counter)*self.dt
        if not bool(m['grasped'][0]) or not bool(m['standing'][0]) or not bool(c.grasp_latched[0]):
            self.failure_reason = 'carry_handoff_requires_held_standing_calibrated_grasp'
            self._enter('failed')
            return
        self._enter('align')

    def _command(self, policy_action):
        if self.stage == 'carry':
            # Before handoff the original function/action/memory path is exact.
            return self.original_command(policy_action)
        tick = int(self.raw.common_step_counter)
        if tick == self.last_command_tick:
            return self.last_result.clone()
        c = self.controller
        original_targets = self.mdp.get_targets
        def placement_targets(env):
            if env is not self.raw:
                raise RuntimeError("Single-environment target adapter cannot affect another environment")
            lower = self.goal.new_zeros((1, 4)); lower[:, 3] = 1.  # unchanged .72m teacher height
            return {'hand_target_world': self.goal, 'phase': torch.full((1,), 5, device=self.goal.device, dtype=torch.long),
                    'grip_prior': self.goal.new_ones(1),
                    'latch_allowed': torch.zeros(1, device=self.goal.device, dtype=torch.bool),
                    'lower_command_normalized': lower}
        # The original controller has no command_from_targets entry. Adapt only
        # this synchronous call; restore the original function even on failure.
        # Original DLS/filters/integral/arm limits and real motor domain execute.
        data = self.raw.scene['robot'].data
        c.palm_quat_heading.copy_(quat_mul(quat_inverse(yaw_quaternion(data.root_quat_w)), self.orientation_goal))
        previous = c.previous_motor[:, c.finger_upper_ids].detach().clone()
        self.mdp.get_targets = placement_targets
        try:
            result = self.original_command(torch.zeros_like(policy_action))
        finally:
            self.mdp.get_targets = original_targets
        if self.stage == 'unload':
            measured = data.joint_pos[:, c.finger_ids]
            delta = measured-previous
            fraction = (.5*self.dt/delta.abs().amax(-1).clamp_min(1.e-9)).clamp_max(1.)
            proposed = previous + fraction[:, None]*delta
        elif self.stage in ('open', 'retreat', 'verify', 'success'):
            span = self.release_fingers-self.open_fingers
            self.release_alpha = max(0., self.release_alpha-.5*self.dt/max(float(span.abs().max()), 1.e-6))
            proposed = self.open_fingers + self.release_alpha*span
        else:
            proposed = self.fingers
        fingers = previous+(proposed-previous).clamp(-.5*self.dt, .5*self.dt)
        fingers = fingers.clamp(min=c.low[:, c.finger_upper_ids], max=c.high[:, c.finger_upper_ids])
        result[:, c.finger_upper_ids] = (fingers-c.offset[:, c.finger_upper_ids])/c.scale[:, c.finger_upper_ids]
        result = c.motor_domain.apply(result)
        executed = result[:, :31]*c.scale+c.offset
        c.previous_motor[:, c.finger_upper_ids] = executed[:, c.finger_upper_ids].detach()
        c.last_command.copy_(result.detach())
        if self.release_started:
            c.closed_preload_ready.fill_(False)
        self.fingers = executed[:, c.finger_upper_ids].detach().clone()
        self.last_command_tick, self.last_result = tick, result.detach().clone()
        return result

    def after_physics(self):
        tick = int(self.raw.common_step_counter)
        if self.stage == 'carry' or tick == self.last_physics_tick:
            return
        self.last_physics_tick = tick
        m, data, bottle = self._read()
        z = self.last_metrics
        if self.failure_reason is not None or self.success:
            return
        upright = z['bottle_up_cos'] > math.cos(math.radians(8.))
        quiet = z['bottle_speed_m_s'] < .04 and z['bottle_angular_speed_rad_s'] < .3
        near = z['xy_error_m'] < .035 and abs(z['z_error_m']) < .025
        weight_supported = z['table_upward_force_N'] >= z['required_table_load_N']
        elapsed = tick*self.dt-self.started_time
        if elapsed > 100.:
            self.failure_reason = 'placement_timeout'
        elif float(bottle.root_pos_w[0, 2]) < float(self.target[0, 2])-.08:
            self.failure_reason = 'bottle_below_table_goal'
        unplanned = not self.release_started and not z['grasped'] and not weight_supported
        self.unplanned_loss_hold = self.unplanned_loss_hold+self.dt if unplanned else 0.
        if self.unplanned_loss_hold >= .30:
            self.failure_reason = 'unplanned_unsupported_payload_loss'
        if self.failure_reason:
            self._enter('failed')
            return
        if self.stage == 'align':
            self.hold = self.hold+self.dt if upright and quiet else 0.
            if self.hold+1.e-9 >= .20:
                self.goal = self.target.clone(); self.goal[:, 2] += .05
                self._enter('hover')
        elif self.stage == 'hover':
            ready = float((bottle.root_pos_w-self.goal).norm()) < .02 and upright
            self.hold = self.hold+self.dt if ready else 0.
            if self.hold+1.e-9 >= .20:
                self._enter('descend')
        elif self.stage == 'descend':
            # Slow Cartesian goal descent and bounded compliant load transfer.
            # The bottle is never repositioned; contact provides all support.
            self.goal[:, 2] = torch.maximum(self.goal[:, 2]-.008*self.dt, self.target[:, 2]-.006)
            self.hold = self.hold+self.dt if near and weight_supported and upright and quiet else 0.
            if self.hold+1.e-9 >= .20:
                self.orientation_goal = data.body_quat_w[:, self.controller.palm_id].detach().clone()
                self.release_started = True
                self._enter('unload')
        elif self.stage == 'unload':
            error = float((self.fingers-data.joint_pos[:, self.controller.finger_ids]).abs().max())
            unloaded = error <= .005 and max(z['digit_normal_N']) < 1. and weight_supported
            self.hold = self.hold+self.dt if unloaded else 0.
            if self.hold+1.e-9 >= .10:
                self.release_fingers = self.fingers.clone(); self.release_alpha = 1.
                self._enter('open')
        elif self.stage == 'open':
            motor_open = float((self.fingers-self.open_fingers).abs().max()) <= .03
            actual_open = float((data.joint_pos[:, self.controller.finger_ids]-self.open_fingers).abs().max()) <= .08
            ready = motor_open and actual_open and not z['grasped'] and max(z['digit_normal_N']) < 1. and weight_supported
            self.hold = self.hold+self.dt if ready else 0.
            if self.hold+1.e-9 >= .10:
                # Withdraw on the robot's right side. Pulling directly toward
                # the pelvis pinched the shoulder against the torso in the
                # previous native trial, despite an already stable bottle.
                right_local = self.target.new_tensor([[0., -1., 0.]])
                direction = quat_apply(yaw_quaternion(data.root_quat_w), right_local)[:, :2]
                self.goal = self.target.clone(); self.goal[:, :2] += .10*direction; self.goal[:, 2] += .06
                self._enter('retreat')
        elif self.stage in ('retreat', 'verify'):
            if z['hand_grasp_point_clearance_m'] > .08:
                self.stage = 'verify'
            placed = (self.stage == 'verify' and near and z['bottle_up_cos'] > .95 and quiet
                      and weight_supported and not z['grasped'] and z['standing']
                      and z['hand_grasp_point_clearance_m'] > .08
                      and not z['original_fallen_or_invalid'] and not z['original_forbidden_contact']
                      and z['root_XY_speed_m_s'] < .05 and z['root_abs_yawrate_rad_s'] < .10)
            self.hold = self.hold+self.dt if placed else 0.
            if self.hold+1.e-9 >= 2.:
                self.success = True
                self.stage = 'success'
                self.stage_started_time = tick*self.dt

    def status(self):
        z = self.last_metrics
        support_transfer = (self.stage in ('descend', 'unload', 'open', 'retreat', 'verify', 'success')
                            and z.get('table_upward_force_N', 0.) > .5
                            and z.get('xy_error_m', 1.) < .07 and abs(z.get('z_error_m', 1.)) < .03
                            and z.get('bottle_up_cos', 0.) > .95)
        return {'stage': self.stage, 'release_started': self.release_started, 'success': self.success,
                'failed': self.failure_reason is not None, 'failure_reason': self.failure_reason,
                'intentional_support_transfer': support_transfer, 'hold_s': self.hold,
                'started_time_s': self.started_time, 'stage_started_time_s': self.stage_started_time,
                'command_tick': self.last_command_tick, 'placement_is_learned': False,
                'simulation_state_writes': False, **z}
