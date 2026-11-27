"""Right-only Cartesian feedback and bounded real motor commands.

The left arm has a fixed anatomical posture, not a bottle goal. Root/objects/
joints are never repositioned by this controller. All eight learned actions
operate the right hand; the frozen AGILE teacher receives geometric navigation.
"""
from __future__ import annotations
import torch
from dual_bottle.fast_controller import (quat_mul, quat_apply, quat_inverse,
    rotation_error, yaw_quaternion, quaternion_from_rotvec, quaternion_step,
    limited_vector, grasp_point_jacobian, damped_step)
from .schema import (ACTION_NAMES, ARM_SUFFIXES, FINGER_SUFFIXES, LEFT_REST_ARM,
                     LEFT_REST_FINGERS, RIGHT_CLOSED, RIGHT_COMPACT_POSTURE)


def finger_synergy(closure, balance, closed):
    """Differential opposing fingers; total requested opposing fraction preserved."""
    fractions = torch.stack((closure, closure + .15*balance, closure - .15*balance), -1).clamp(0., 1.15)
    selector = torch.tensor((0, 0, 0, 1, 1, 2, 2), device=closure.device)
    return fractions[..., selector]*closed, fractions


class RightPolicyActionDomain:
    def __init__(self, env):
        self.lower = torch.full((env.num_envs, 8), -1., device=env.device)
        self.upper = -self.lower
        self.domain = {"kind": "right_bottle_residual_v1", "action_order": list(ACTION_NAMES),
                       "raw_lower": [-1.]*8, "raw_upper": [1.]*8,
                       "semantics": "8 bounded right manipulation inputs; actual motor35 domain is separate"}

    def apply(self, action):
        if action.shape != self.lower.shape or not torch.isfinite(action).all():
            raise ValueError("Right bottle actor requires finite [num_envs,8] actions")
        return action.clamp(-1., 1.)

    def summary(self):
        return {"hardware_bounds_enabled": True, "hardware_action_domain": self.domain,
                "motor_hardware_domain_is_separate": True}


class RightBottleController:
    def __init__(self, env):
        from play_task import HardwareActionDomain
        self.env, self.robot = env, env.scene["robot"]
        self.n, self.device, self.dt = env.num_envs, env.device, float(env.step_dt)
        if self.robot.is_fixed_base:
            raise ValueError("Right bottle task requires a physically free-base robot")
        m = env.action_manager
        if list(m.active_terms) != ["upper_body_joint_pos", "lower_body_joint_pos"] or list(m.action_term_dim) != [31, 4]:
            raise ValueError("Expected upper31/frozen-AGILE4 physical manager")
        self.upper = m.get_term("upper_body_joint_pos")
        self.upper_ids = torch.as_tensor(self.upper._joint_ids, device=self.device)
        self.names = list(self.upper._joint_names)
        joint = dict((name, i) for i, name in enumerate(self.robot.joint_names))
        up = dict((name, i) for i, name in enumerate(self.names))
        self.arm_names = [f"right_{s}_joint" for s in ARM_SUFFIXES]
        finger_names = [f"right_hand_{s}_joint" for s in FINGER_SUFFIXES]
        self.arm_ids = torch.tensor([joint[x] for x in self.arm_names], device=self.device)
        self.arm_upper_ids = torch.tensor([up[x] for x in self.arm_names], device=self.device)
        self.finger_ids = torch.tensor([joint[x] for x in finger_names], device=self.device)
        self.finger_upper_ids = torch.tensor([up[x] for x in finger_names], device=self.device)
        palm, _ = self.robot.find_bodies("right_hand_palm_link")
        if len(palm) != 1:
            raise ValueError("A unique actual right palm is required")
        self.palm_id = palm[0]
        limits = self.robot.data.joint_pos_limits.expand(self.n, -1, -1)
        self.low, self.high = limits[:, self.upper_ids, 0].clone(), limits[:, self.upper_ids, 1].clone()
        self.scale = torch.as_tensor(self.upper._scale, device=self.device).expand(self.n, 31).clone()
        self.offset = torch.as_tensor(self.upper._offset, device=self.device).expand(self.n, 31).clone()
        if (self.scale.abs() < 1.e-8).any():
            raise ValueError("Upper affine scales must be nonzero")
        self.static_motor = torch.zeros((self.n, 31), device=self.device)
        for suffix, q in zip(ARM_SUFFIXES, LEFT_REST_ARM):
            self.static_motor[:, up[f"left_{suffix}_joint"]] = q
        for suffix, q in zip(FINGER_SUFFIXES, LEFT_REST_FINGERS):
            self.static_motor[:, up[f"left_hand_{suffix}_joint"]] = q
        self.closed = torch.tensor(RIGHT_CLOSED, device=self.device)
        self.group_amplitude = torch.stack((self.closed[:3].abs().max(),
            self.closed[3:5].abs().max(), self.closed[5:].abs().max()))
        self.posture = torch.tensor(RIGHT_COMPACT_POSTURE, device=self.device)
        self.nominal_offset = torch.tensor((.125, .040, 0.), device=self.device)
        depth = float(getattr(env.cfg, "right_pregrasp_depth_m", 0.))
        if not 0. <= depth <= .002:
            raise ValueError("Validated pregrasp palm-depth adjustment is limited to0..2mm")
        if depth:
            normal = self.nominal_offset.new_tensor(env.cfg.right_pregrasp_surface_normal)
            if normal.shape != (3,) or not torch.isfinite(normal).all() or normal.norm() < 1.e-6:
                raise ValueError("Pregrasp surface normal must be a finite nonzero3vector")
            self.nominal_offset -= depth * normal / normal.norm()
        self.active_grasp_offset = self.nominal_offset.expand(self.n, 3).clone()
        self.grasp_latched = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.palm_quat_heading = torch.zeros((self.n, 4), device=self.device); self.palm_quat_heading[:, 0] = 1.
        self.previous_motor = self.static_motor.clone()
        self.integral_bias = torch.zeros((self.n, 7), device=self.device)
        self.filtered_target_heading = torch.zeros((self.n, 3), device=self.device)
        self.filtered_quat_heading = self.palm_quat_heading.clone()
        self.filter_valid = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.finger_fraction = torch.zeros((self.n, 3), device=self.device)
        self.closed_preload_ready = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.last_grasp_error = torch.zeros((self.n, 3), device=self.device)
        self.last_orientation_error = torch.zeros_like(self.last_grasp_error)
        self.last_command = torch.zeros((self.n, 35), device=self.device)
        self.last_target_world = torch.zeros_like(self.last_grasp_error)
        # Evaluation-only switches, set explicitly by the preview after strict
        # configuration restore. Ordinary training retains the original gain.
        self.diagnostic_tracking = False
        self.diagnostic_dls_gain = 1.5
        self.last_tracking_diagnostic = None
        self.motor_domain = HardwareActionDomain(env)
        self.policy_domain = RightPolicyActionDomain(env)
        self.waist_balance = None
        from .waist_balance import WaistBalanceConfig, WaistRollBalance
        balance_cfg = WaistBalanceConfig.from_env(env.cfg)
        balance_cfg.validate()
        if balance_cfg.effective:
            name = "waist_roll_joint"
            if self.names.count(name) != 1 or list(self.robot.joint_names).count(name) != 1:
                raise ValueError("Waist balance requires a unique real waist_roll_joint")
            self.waist_upper_id, self.waist_joint_id = self.names.index(name), joint[name]
            if int(self.upper_ids[self.waist_upper_id]) != self.waist_joint_id:
                raise ValueError("Waist upper31/native joint mapping is inconsistent")
            if balance_cfg.feedback_frame == "torso":
                torso, torso_names = self.robot.find_bodies("torso_link")
                if len(torso) != 1 or list(torso_names) != ["torso_link"]:
                    raise ValueError("Torso waist feedback requires a unique actual torso_link")
                self.waist_torso_id = torso[0]
            self.waist_balance = WaistRollBalance(self.n, self.device, self.dt, balance_cfg)
        self.reset()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        motor = self.robot.data.joint_pos_target[:, self.upper_ids]
        self.previous_motor[ids] = motor[ids]
        self.integral_bias[ids] = 0.
        self.active_grasp_offset[ids] = self.nominal_offset
        self.grasp_latched[ids] = False
        self.filter_valid[ids] = False
        self.palm_quat_heading[ids] = self.palm_quat_heading.new_tensor((1., 0., 0., 0.))
        self.finger_fraction[ids] = 0.
        self.closed_preload_ready[ids] = False
        self.last_grasp_error[ids] = self.last_orientation_error[ids] = 0.
        self.last_command[ids] = 0.
        if self.waist_balance is not None:
            self.waist_balance.reset(env_ids)

    def apply_waist_balance(self, command, phase, leg_enabled, hard_failure, tick,
                           requested_translation_speed_m_s=None, requested_forward_speed_m_s=None):
        """Loaded-step hook after the original locomotion latch is evaluated.

        Only real waist roll is changed. Arm IK still tracks the original
        actual world hand goal; neither policy nor teacher histories are edited.
        """
        balance = self.waist_balance
        if balance is None:
            return command
        data = self.robot.data
        i, j = self.waist_upper_id, self.waist_joint_id
        prior_offset = balance.telemetry["previous_joint_target_rad"]-self.static_motor[:, i]
        engaged = balance.telemetry["engaged"]
        balance.telemetry["waiting_for_neutral_target"].copy_(
            (phase >= 4) & leg_enabled & ~hard_failure & ~engaged
            & (~torch.isfinite(prior_offset) | (prior_offset.abs() > balance.config.limit_rad)))
        start = (~engaged & (balance.last_tick != int(tick)) & (phase >= 4)
                 & leg_enabled & ~hard_failure & torch.isfinite(prior_offset)
                 & (prior_offset.abs() <= balance.config.limit_rad))
        # Join the actual previously issued target, rather than assuming zero.
        # If outside the experimental range, retain the original controller
        # until it enters the range; never snap a nonneutral target to zero.
        balance.offset[start] = prior_offset[start]
        engaged[start] = True
        position = yaw = None
        if balance.forward_gait is not None:
            position, q = data.root_pos_w, data.root_quat_w
            yaw = torch.atan2(2.*(q[:, 0]*q[:, 3]+q[:, 1]*q[:, 2]),
                              1.-2.*(q[:, 2].square()+q[:, 3].square()))
        gravity, roll_rate = data.projected_gravity_b, data.root_ang_vel_b[:, 0]
        if balance.config.feedback_frame == "torso":
            from .waist_balance import body_roll_feedback_inputs
            gravity, roll_rate = body_roll_feedback_inputs(
                data.body_quat_w[:, self.waist_torso_id],
                data.body_link_vel_w[:, self.waist_torso_id, 3:])
        offset = balance.step(gravity, roll_rate,
                              phase, leg_enabled & engaged, hard_failure, tick,
                              requested_translation_speed_m_s, requested_forward_speed_m_s,
                              position, yaw)
        carry = (phase >= 4) & engaged
        if balance.forward_gait is not None:
            # Unqualified startup follows the exact original motor path. Keep
            # a once-started override during failure withdrawal for LP/slew.
            carry = carry & balance.telemetry["forward_gait_ever_ready"]
        if not carry.any():
            return command
        target = (self.static_motor[:, i]+offset).clamp(min=self.low[:, i], max=self.high[:, i])
        proposed = command.clone()
        proposed[carry, i] = ((target-self.offset[:, i])/self.scale[:, i])[carry]
        bounded = self.motor_domain.apply(proposed)
        result = command.clone()
        result[carry, i] = bounded[carry, i]
        executed = result[:, i]*self.scale[:, i]+self.offset[:, i]
        self.previous_motor[carry, i] = executed[carry].detach()
        self.last_command[carry, i] = result[carry, i].detach()
        for name, value in (("joint_target_rad", executed), ("motor_raw", result[:, i]),
                ("actual_joint_rad_at_command", data.joint_pos[:, j]),
                ("actual_joint_rate_rad_s_at_command", data.joint_vel[:, j]),
                ("actual_effort_Nm_at_command", data.applied_torque[:, j])):
            balance.telemetry[name].copy_(value.detach())
        return result

    def command(self, policy_action):
        from . import mdp
        if self.waist_balance is not None:
            self.waist_balance.telemetry["previous_joint_target_rad"].copy_(
                self.previous_motor[:, self.waist_upper_id])
        a = self.policy_domain.apply(policy_action)
        targets = mdp.get_targets(self.env)
        data = self.robot.data
        palm, palmq = data.body_pos_w[:, self.palm_id], data.body_quat_w[:, self.palm_id]
        root, yawq = data.root_pos_w, yaw_quaternion(data.root_quat_w)
        current = palm + quat_apply(palmq, self.active_grasp_offset)
        new = targets["latch_allowed"] & ~self.grasp_latched
        if new.any():
            bottle = self.env.scene["bottle_right"].data.root_pos_w
            measured = quat_apply(quat_inverse(palmq), bottle-palm)
            self.active_grasp_offset[new] = measured[new].detach()
            self.palm_quat_heading[new] = quat_mul(quat_inverse(yawq), palmq)[new].detach()
            self.grasp_latched[new] = True
            current = palm + quat_apply(palmq, self.active_grasp_offset)
            self.filtered_target_heading[new] = quat_apply(quat_inverse(yawq), current-root)[new]
            self.filtered_quat_heading[new] = self.palm_quat_heading[new]
        desired = targets["hand_target_world"] + quat_apply(yawq, a[:, :3]*self.env.cfg.right_xyz_residual_m)
        desired_b = quat_apply(quat_inverse(yawq), desired-root)
        initial_b = quat_apply(quat_inverse(yawq), current-root)
        self.filtered_target_heading[~self.filter_valid] = initial_b[~self.filter_valid]
        self.filtered_quat_heading[~self.filter_valid] = quat_mul(quat_inverse(yawq), palmq)[~self.filter_valid]
        self.filter_valid[:] = True
        self.filtered_target_heading += limited_vector(desired_b-self.filtered_target_heading,
                                                       self.env.cfg.right_cartesian_speed_m_s*self.dt)
        target = root + quat_apply(yawq, self.filtered_target_heading)
        base_q = torch.where(self.grasp_latched[:, None], self.palm_quat_heading,
                             self.palm_quat_heading.new_tensor((1., 0., 0., 0.)))
        desired_q_b = quat_mul(quaternion_from_rotvec(a[:, 3:6]*self.env.cfg.right_rotation_residual_rad), base_q)
        self.filtered_quat_heading = quaternion_step(self.filtered_quat_heading, desired_q_b,
                                                     self.env.cfg.right_orientation_speed_rad_s*self.dt)
        target_q = quat_mul(yawq, self.filtered_quat_heading)
        pos_error, rot_error = target-current, rotation_error(target_q, palmq)
        pos_control = torch.where((pos_error.norm(dim=-1) > .00005)[:, None], pos_error, 0.)
        rot_control = torch.where((rot_error.norm(dim=-1) > .00001)[:, None], rot_error, 0.)
        raw_j = self.robot.root_physx_view.get_jacobians()[:, self.palm_id]
        # Native verified Jacobian rows refer to palm COM, not link origin.
        j = grasp_point_jacobian(raw_j, current-data.body_com_pos_w[:, self.palm_id])[:, :, self.arm_ids+6]
        j = j.clone(); j[:, 3:] *= .15
        error = torch.cat((limited_vector(pos_control, .08), .15*limited_vector(rot_control, .25)), -1)
        measured = data.joint_pos[:, self.arm_ids]
        active = (pos_control.norm(dim=-1) > 0.) | (rot_control.norm(dim=-1) > 0.)
        preferred = torch.where((targets["phase"] >= 3)[:, None], self.posture, measured)
        raw_dq = damped_step(j, error, (preferred-measured)*active[:, None], damping=.04)
        dq = raw_dq.clamp(-.25, .25)
        previous_arm = self.previous_motor[:, self.arm_upper_ids]
        anchor = previous_arm-self.integral_bias
        nominal = anchor + dq*(self.diagnostic_dls_gain*self.dt)
        span = torch.maximum((anchor-measured).abs(), measured.new_full(measured.shape, .25))
        nominal = nominal.clamp(min=measured-span, max=measured+span)
        arm_low, arm_high = self.low[:, self.arm_upper_ids], self.high[:, self.arm_upper_ids]
        nominal = nominal.clamp(min=arm_low, max=arm_high)
        delta_bias = (dq.clamp(-.20, .20)*self.dt).clamp(-.10*self.dt, .10*self.dt)
        torque = data.applied_torque[:, self.arm_ids]
        effort = data.joint_effort_limits.expand(self.n, -1)[:, self.arm_ids]
        blocked = (torque.abs() >= .98*effort) & (delta_bias*torque > 0.)
        delta_bias = torch.where(blocked, 0., delta_bias)
        proposed = (self.integral_bias+delta_bias).clamp(-.15, .15)
        arm = (nominal+proposed).clamp(min=arm_low, max=arm_high)
        blocked_rate = ((arm-previous_arm).abs() > self.dt) & (delta_bias*(arm-previous_arm) > 0.)
        proposed = torch.where(blocked_rate, self.integral_bias, proposed)
        arm = (nominal+proposed).clamp(min=arm_low, max=arm_high)
        self.integral_bias.copy_((arm-nominal).clamp(-.15, .15).detach())
        if self.diagnostic_tracking:
            # Copies precede previous_motor mutation; no simulation state writes.
            previous_motor = self.previous_motor.detach().clone()
            requested_arm = arm.detach().clone()
        motor = self.static_motor.clone(); motor[:, self.arm_upper_ids] = arm
        motor = self.previous_motor + (motor-self.previous_motor).clamp(-self.dt, self.dt)
        closure = (targets["grip_prior"]+.15*a[:, 6]).clamp(0., 1.15)
        closure = torch.where(targets["phase"] >= 2, closure.clamp_min(.85), closure)
        _, requested_fraction = finger_synergy(closure, a[:, 7], self.closed)
        fraction_step = .5*self.dt/self.group_amplitude.clamp_min(1.e-6)
        self.finger_fraction += (requested_fraction-self.finger_fraction).clamp(min=-fraction_step, max=fraction_step)
        selector = torch.tensor((0, 0, 0, 1, 1, 2, 2), device=self.device)
        motor[:, self.finger_upper_ids] = self.finger_fraction[:, selector]*self.closed
        motor = motor.clamp(min=self.low, max=self.high)
        command = motor.new_zeros((self.n, 35)); command[:, :31] = (motor-self.offset)/self.scale
        command[:, 31:] = targets["lower_command_normalized"]
        command = self.motor_domain.apply(command)
        executed = command[:, :31]*self.scale+self.offset
        if self.diagnostic_tracking:
            singular = torch.linalg.svdvals(j)
            self.last_tracking_diagnostic = {key: value.detach().clone() for key, value in {
                'command_tick': measured.new_full((self.n,), self.env.common_step_counter),
                'raw_dq_rad': raw_dq, 'clipped_dq_rad': dq,
                'dq_clip': raw_dq.abs() > .25,
                'weighted_jacobian_singular_values': singular,
                'weighted_jacobian_condition': singular[:, 0]/singular[:, -1].clamp_min(1.e-12),
                'nominal_unconstrained_increment_rad': dq*(self.diagnostic_dls_gain*self.dt),
                'nominal_arm_rad': nominal, 'anchor_arm_rad': anchor,
                'nominal_tracking_span_clip': (anchor+dq*(self.diagnostic_dls_gain*self.dt)-measured).abs() > span,
                'nominal_position_clip': ((nominal <= arm_low+1.e-7) | (nominal >= arm_high-1.e-7)),
                'integral_bias_rad': self.integral_bias,
                'integral_effort_block': blocked, 'integral_slew_block': blocked_rate,
                'arm_measured_at_command_rad': measured,
                'arm_velocity_at_command_rad_s': data.joint_vel[:, self.arm_ids],
                'arm_applied_torque_at_command_Nm': torque, 'arm_effort_limit_Nm': effort,
                'arm_previous_motor_rad': previous_motor[:, self.arm_upper_ids],
                'arm_requested_motor_rad': requested_arm,
                'arm_requested_delta_rad': requested_arm-previous_motor[:, self.arm_upper_ids],
                'arm_executed_motor_rad': executed[:, self.arm_upper_ids],
                'arm_executed_delta_rad': executed[:, self.arm_upper_ids]-previous_motor[:, self.arm_upper_ids],
                'arm_slew_clip': (requested_arm-previous_motor[:, self.arm_upper_ids]).abs() > self.dt,
                'arm_hardware_clip': (executed[:, self.arm_upper_ids]-motor[:, self.arm_upper_ids]).abs() > 1.e-7,
                'arm_final_position_clip': ((executed[:, self.arm_upper_ids] <= arm_low+1.e-7) | (executed[:, self.arm_upper_ids] >= arm_high-1.e-7)),
                'arm_low_rad': arm_low, 'arm_high_rad': arm_high,
                'raw_target_world_m': desired, 'raw_target_heading_m': desired_b,
                'filtered_target_world_m': target, 'filtered_target_heading_m': self.filtered_target_heading,
                'raw_target_heading_wxyz': desired_q_b, 'filtered_target_world_wxyz': target_q,
                'filtered_target_heading_wxyz': self.filtered_quat_heading,
                'grasp_world_at_command_m': current, 'palm_world_at_command_m': palm,
                'palm_world_at_command_wxyz': palmq, 'root_world_at_command_m': root,
                'root_world_at_command_wxyz': data.root_quat_w,
                'position_error_at_command_m': pos_error, 'rotation_error_at_command_rad': rot_error,
            }.items()}
        self.previous_motor.copy_(executed.detach())
        progress = executed[:, self.finger_upper_ids]/torch.where(self.closed.abs() > 1.e-6, self.closed, 1.)
        self.closed_preload_ready.copy_((progress[:, 1:].amin(-1) >= .95))
        self.last_command.copy_(command.detach()); self.last_target_world.copy_(target.detach())
        self.last_grasp_error.copy_(pos_error.detach()); self.last_orientation_error.copy_(rot_error.detach())
        return command

    def summary(self):
        result = {"kind": "right_only_physical_DLS_frozen_AGILE", "policy_actions": list(ACTION_NAMES),
                "left_rest_arm_rad": list(LEFT_REST_ARM), "motor_speed_max_rad_s": 1.,
                "finger_speed_max_rad_s": .5, "simulation_state_writes": False,
                "navigation_is_learned": False, "animation_reference": False,
                "motor_hardware_domain": self.motor_domain.summary()}
        if self.waist_balance is not None:
            frame = self.waist_balance.config.feedback_frame
            result["waist_feedback_measurement"] = {
                "feedback_frame": frame,
                "body": "torso_link" if frame == "torso" else "articulation_root",
                "body_index": self.waist_torso_id if frame == "torso" else None,
                "gravity_source": "inverse torso quaternion applied to world gravity" if frame == "torso" else "projected_gravity_b",
                "rate_source": "body_link_vel_w angular velocity inverse-rotated into torso" if frame == "torso" else "root_ang_vel_b",
                "telemetry_fields": {"body_roll_rad": f"{frame} body roll from gravity",
                                     "body_roll_rate_rad_s": f"{frame} body-X angular velocity"},
                "forward_gait_readiness_frame": "root position and root heading",
                "policy_observation_and_teacher_frames_changed": False}
        return result
