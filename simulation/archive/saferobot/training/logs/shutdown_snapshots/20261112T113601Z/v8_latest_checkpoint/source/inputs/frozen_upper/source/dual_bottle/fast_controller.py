"""Batched physical Cartesian controller for three residual-learning skills.

The twelve-dimensional policy corrects measured task goals. Differential IK,
the arm PD integral, finger synergies and AGILE commands produce the existing
31-upper/4-lower motor action. This is a hybrid feedback controller, not a
learned-only policy or an animation player. No function writes simulation state.
"""
from __future__ import annotations

import torch

from manipulation.joint_mapping import ARM_SUFFIXES, FINGER_SUFFIXES, SIDES


# Static upright grasp orientation measured in the successful physical source.
# RSI frame_index837 is source_control_step838 / trace row837. No trajectory is
# loaded or advanced. Source trace SHA256:
# 48f5421a011949e171f0c332c267e2aeb1533231e615ff12c5146ff3f295a881
CANONICAL_PALM_QUAT_B = (
    (.9995855024702424, -.004615319345981825, .02762424086903149, -.006665087775674296),
    (.9995780474281074, .005302028262020052, .0278212578578493, .006449279597607744),
)


def quat_mul(a, b):
    """Hamilton product for broadcast WXYZ tensors."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw*bw-ax*bx-ay*by-az*bz,
                        aw*bx+ax*bw+ay*bz-az*by,
                        aw*by-ax*bz+ay*bw+az*bx,
                        aw*bz+ax*by-ay*bx+az*bw), -1)


def quat_apply(q, vector):
    xyz = q[..., 1:]
    twice = 2. * torch.cross(xyz, vector, dim=-1)
    return vector + q[..., :1] * twice + torch.cross(xyz, twice, dim=-1)


def quat_inverse(q):
    return q * q.new_tensor((1., -1., -1., -1.))


def rotation_error(target, actual):
    error = quat_mul(target, quat_inverse(actual))
    error = torch.where(error[..., :1] < 0., -error, error)
    length = error[..., 1:].norm(dim=-1, keepdim=True)
    angle = 2. * torch.atan2(length, error[..., :1].clamp_min(0.))
    return error[..., 1:] * angle / length.clamp_min(1.e-9)


def yaw_quaternion(quaternion):
    w, x, y, z = quaternion.unbind(-1)
    yaw = torch.atan2(2.*(w*z+x*y), 1.-2.*(y.square()+z.square()))
    zero = torch.zeros_like(yaw)
    return torch.stack((torch.cos(yaw/2.), zero, zero, torch.sin(yaw/2.)), -1)


def heading_rate_world(quaternion, angular_velocity_world):
    """Derivative of pelvis heading, using world angular velocity, not omegaZ."""
    w, x, y, z = quaternion.unbind(-1)
    ax = 1.-2.*(y.square()+z.square())
    ay = 2.*(x*y+w*z)
    az = 2.*(x*z-w*y)
    horizontal_squared = ax.square()+ay.square()
    rate = (angular_velocity_world[..., 2]
            -az*(ax*angular_velocity_world[..., 0]+ay*angular_velocity_world[..., 1])
            /horizontal_squared.clamp_min(1.e-4))
    return rate, horizontal_squared > .05


def heading_reference_twist(root_quaternion, root_link_twist, reference_b, reference_velocity_b):
    """World grasp twist of a root-LINK-origin, heading-only local reference."""
    heading_q = yaw_quaternion(root_quaternion)
    rate, valid = heading_rate_world(root_quaternion, root_link_twist[..., 3:])
    omega = torch.zeros_like(root_link_twist[..., 3:]); omega[..., 2] = rate
    velocity = (root_link_twist[..., :3]
                +torch.cross(omega, quat_apply(heading_q, reference_b), dim=-1)
                +quat_apply(heading_q, reference_velocity_b))
    return torch.cat((velocity, omega), -1), valid


def quaternion_step(current, target, maximum_angle):
    """Shortest-arc quaternion target slew, independent of simulation state."""
    vector = limited_vector(rotation_error(target, current), maximum_angle)
    angle = vector.norm(dim=-1, keepdim=True)
    delta = torch.cat((torch.cos(angle/2.), vector*torch.sin(angle/2.)/angle.clamp_min(1.e-9)), -1)
    value = quat_mul(delta, current)
    return value/value.norm(dim=-1, keepdim=True).clamp_min(1.e-9)


def quaternion_from_rotvec(vector):
    angle = vector.norm(dim=-1, keepdim=True)
    return torch.cat((torch.cos(angle/2.), vector*torch.sin(angle/2.)/angle.clamp_min(1.e-9)), -1)


def measured_object_in_palm(palm_pos, palm_q, palm_link_twist, bottle_pos, bottle_q, bottle_link_twist):
    """True relative pose/twist; common rigid motion and cylinder spin cancel."""
    inverse = quat_inverse(palm_q)
    lever = bottle_pos-palm_pos
    relative_position = quat_apply(inverse, lever)
    relative_q = quat_mul(inverse, bottle_q)
    up = torch.zeros_like(bottle_pos); up[..., 2] = 1.
    axis_world = quat_apply(bottle_q, up)
    axis_world = axis_world/axis_world.norm(dim=-1, keepdim=True).clamp_min(1.e-9)
    axis_palm = quat_apply(inverse, axis_world)
    axis_palm = axis_palm/axis_palm.norm(dim=-1, keepdim=True).clamp_min(1.e-9)
    relative_linear_world = (bottle_link_twist[..., :3]-palm_link_twist[..., :3]
                            -torch.cross(palm_link_twist[..., 3:], lever, dim=-1))
    relative_omega_world = bottle_link_twist[..., 3:]-palm_link_twist[..., 3:]
    relative_omega_world -= (relative_omega_world*axis_world).sum(-1, keepdim=True)*axis_world
    return {'relative_position_palm': relative_position, 'relative_quat_palm': relative_q,
            'axis_world': axis_world, 'axis_palm': axis_palm,
            'relative_linear_velocity_palm': quat_apply(inverse, relative_linear_world),
            'relative_axis_angular_velocity_palm': quat_apply(inverse, relative_omega_world),
            'tilt_rad': torch.atan2(axis_world[..., :2].norm(dim=-1), axis_world[..., 2])}


def limited_vector(vector, maximum):
    return vector * (float(maximum) / vector.norm(dim=-1, keepdim=True).clamp_min(1.e-9)).clamp_max(1.)


def skew(vector):
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(*vector.shape[:-1], 3, 3)


def grasp_point_jacobian(palm_jacobian, offset_world):
    """Translate a world-space palm-origin Jacobian to its grasp point."""
    translated = palm_jacobian.clone()
    translated[..., :3, :] -= skew(offset_world) @ palm_jacobian[..., 3:, :]
    return translated


def damped_step(jacobian, error, posture_delta=None, damping=.04, null_gain=.05):
    """N-by-two independent 6x7 damped least-squares problems, without SciPy."""
    transpose = jacobian.transpose(-1, -2)
    identity = torch.eye(6, device=jacobian.device, dtype=jacobian.dtype)
    matrix = jacobian @ transpose + float(damping)**2 * identity
    solution = torch.linalg.solve(matrix, error.unsqueeze(-1))
    step = (transpose @ solution).squeeze(-1)
    if posture_delta is not None and null_gain:
        preferred = float(null_gain) * posture_delta
        projected = transpose @ torch.linalg.solve(matrix, (jacobian @ preferred.unsqueeze(-1)))
        step += preferred - projected.squeeze(-1)
    return step


class FastPolicyActionDomain:
    """The policy's bounded twelve-dimensional residual space, not motor35."""
    action_names = ('left_dx', 'left_dy', 'left_dz', 'right_dx', 'right_dy', 'right_dz',
                    'left_grip', 'right_grip', 'vx', 'vy', 'yaw_rate', 'height')

    def __init__(self, env):
        self.lower = torch.full((env.num_envs, 12), -1., device=env.device)
        self.upper = -self.lower
        self.last_applied = None
        self.clipped_values = torch.zeros((), dtype=torch.long, device=env.device)
        self.domain = {'kind': 'policy_residual12', 'action_order': list(self.action_names),
                       'raw_lower': [-1.]*12, 'raw_upper': [1.]*12,
                       'semantics': 'Residual bounds only. Actual 35 motor bounds are applied separately.'}

    def apply(self, action):
        if action.shape != self.lower.shape or not torch.isfinite(action).all():
            raise ValueError('Fast policy commands must be finite [num_envs,12]')
        bounded = action.clamp(min=self.lower, max=self.upper)
        self.clipped_values += (bounded != action).sum()
        self.last_applied = bounded.detach().clone()
        return bounded

    def summary(self):
        return {'hardware_bounds_enabled': True, 'hardware_action_domain': self.domain,
                'policy_action_domain': self.domain,
                'policy_clipped_action_values': int(self.clipped_values),
                'motor_hardware_domain_is_separate': True}


class FastController:
    """Measured grasp-point DLS, bounded PD compensation and finger synergies."""

    @property
    def place_release_enabled(self):
        # Continuous skill switching reuses this controller and its physical
        # preload/calibration memories; initialization must not freeze phase.
        return getattr(self.env.cfg, 'skill_name', '') == 'place'

    @property
    def carry_control_mode(self):
        mode = getattr(self.env.cfg, 'fast_carry_control_experiment_mode', 'legacy')
        if mode not in ('legacy', 'com_shift', 'base_ff', 'object_feedback'):
            raise ValueError('Unknown carry control experiment mode')
        return mode if getattr(self.env.cfg, 'skill_name', '') == 'carry' else 'legacy'

    def __init__(self, env):
        from play_task import HardwareActionDomain
        from .rsi_mdp import load_reference

        self.env, self.robot = env, env.scene['robot']
        self.n, self.device, self.dt = env.num_envs, env.device, float(env.step_dt)
        requested_carry_mode = getattr(env.cfg, 'fast_carry_control_experiment_mode', 'legacy')
        if requested_carry_mode not in ('legacy', 'com_shift', 'base_ff', 'object_feedback'):
            raise ValueError('Unknown carry control experiment mode')
        self.carry_ff_gain = float(getattr(env.cfg, 'fast_carry_base_twist_ff_gain', 1.))
        self.carry_ff_joint_speed = float(getattr(env.cfg, 'fast_carry_base_twist_ff_joint_speed_rad_s', .5))
        if not (0. <= self.carry_ff_gain <= 1. and 0. < self.carry_ff_joint_speed <= .5):
            raise ValueError('Carry feedforward gain and joint velocity cap exceed experimental bounds')
        if self.robot.is_fixed_base:
            raise ValueError('Fast skills require a physically free-base G1')
        manager = env.action_manager
        if list(manager.active_terms) != ['upper_body_joint_pos', 'lower_body_joint_pos'] or list(manager.action_term_dim) != [31, 4]:
            raise ValueError('Fast controller requires the actual existing upper31/lower4 motor manager')
        self.upper = manager.get_term('upper_body_joint_pos')
        self.upper_names = list(self.upper._joint_names)
        self.upper_ids = torch.as_tensor(self.upper._joint_ids, device=self.device, dtype=torch.long)
        self.scale = torch.as_tensor(self.upper._scale, device=self.device).expand(self.n, 31).clone()
        self.offset = torch.as_tensor(self.upper._offset, device=self.device).expand(self.n, 31).clone()
        if not torch.isfinite(self.scale).all() or (self.scale.abs() < 1.e-8).any():
            raise ValueError('Finite nonzero physical upper action scales are required')
        self.motor_domain = HardwareActionDomain(env)
        self.policy_domain = FastPolicyActionDomain(env)
        joint_lookup = {name: index for index, name in enumerate(self.robot.joint_names)}
        upper_lookup = {name: index for index, name in enumerate(self.upper_names)}
        arm_names = [[f'{side}_{part}_joint' for part in ARM_SUFFIXES] for side in SIDES]
        finger_names = [[f'{side}_hand_{part}_joint' for part in FINGER_SUFFIXES] for side in SIDES]
        self.arm_ids = torch.tensor([[joint_lookup[name] for name in names] for names in arm_names], device=self.device)
        self.finger_ids = torch.tensor([[joint_lookup[name] for name in names] for names in finger_names], device=self.device)
        self.arm_upper_ids = torch.tensor([[upper_lookup[name] for name in names] for names in arm_names], device=self.device)
        self.finger_upper_ids = torch.tensor([[upper_lookup[name] for name in names] for names in finger_names], device=self.device)
        self.palm_ids = []
        for side in SIDES:
            indices, names = self.robot.find_bodies(f'{side}_hand_palm_link')
            if len(indices) != 1:
                raise ValueError(f'Missing or ambiguous {side} palm body')
            self.palm_ids.append(indices[0])
        self.palm_ids = torch.tensor(self.palm_ids, device=self.device)
        self.jacobian_columns = self.arm_ids + 6
        limits = self.robot.data.joint_pos_limits.expand(self.n, -1, -1)
        self.arm_low, self.arm_high = limits[:, self.arm_ids, 0].clone(), limits[:, self.arm_ids, 1].clone()
        self.upper_low, self.upper_high = limits[:, self.upper_ids, 0].clone(), limits[:, self.upper_ids, 1].clone()
        self.grasp_offsets = torch.tensor([env.cfg.grasp_offsets_palm_m[side] for side in SIDES], device=self.device)
        data, digest = load_reference(env.cfg.rsi_reference_path)
        if digest != env.cfg.rsi_reference_sha256:
            raise ValueError('Physical static controller seed data SHA mismatch')
        close = next(s for s in data['states'] if s['frame_index'] == 699)
        held = next(s for s in data['states'] if s['frame_index'] == 837)
        self.closed_fingers = torch.tensor([[close['upper_motor_target_rad'][name] for name in names]
                                           for names in finger_names], device=self.device)
        # The verified geometric approach preset has all finger targets zero,
        # except 1e-6 clearance inside the one-sided finger hard stops.
        self.open_fingers = torch.tensor([[0., 0., 1.e-6, -1.e-6, -1.e-6, -1.e-6, -1.e-6],
                                         [0., 0., -1.e-6, 1.e-6, 1.e-6, 1.e-6, 1.e-6]], device=self.device)
        self.posture_arm = torch.tensor([[held['joint_position_rad'][name] for name in names]
                                         for names in arm_names], device=self.device)
        env._fast_canonical_palm_quat_b = torch.tensor(CANONICAL_PALM_QUAT_B, device=self.device).expand(self.n, 2, 4).clone()
        upper_rate = float(getattr(env.cfg, 'skill_upper_motor_rate_rad_s', 1.))
        finger_rate = float(getattr(env.cfg, 'fast_finger_motor_rate_rad_s',
                                    getattr(env.cfg, 'skill_finger_motor_rate_rad_s', 2.)))
        if not (0. < upper_rate <= 1. and 0. < finger_rate <= 2.):
            raise ValueError('Fast motor slew limits must preserve upper<=1 and fingers<=2 rad/s')
        self.rate = torch.tensor([finger_rate if '_hand_' in name else upper_rate for name in self.upper_names], device=self.device)
        self.finger_scalar_rate = finger_rate/(self.closed_fingers-self.open_fingers).abs().amax(-1)
        self.translation_scale = float(getattr(env.cfg, 'fast_xyz_residual_scale_m', .03))
        self.grip_scale = float(getattr(env.cfg, 'fast_grip_residual_scale', .15))
        self.velocity_scale = float(getattr(env.cfg, 'fast_velocity_residual_scale', .30))
        self.height_scale = float(getattr(env.cfg, 'fast_height_residual_scale', .50))
        self.cartesian_speed = float(getattr(env.cfg, 'fast_cartesian_speed_m_s', .035))
        scales = torch.tensor((self.translation_scale, self.grip_scale, self.velocity_scale, self.height_scale))
        if not torch.isfinite(scales).all() or (scales < 0.).any():
            raise ValueError('Fast residual scales must be finite and nonnegative')
        if not (0. < self.cartesian_speed <= .10):
            raise ValueError('Cartesian target slew must be positive and <=0.10m/s in the yaw-local frame')
        self.damping = float(getattr(env.cfg, 'fast_ik_damping', .04))
        self.ik_gain = float(getattr(env.cfg, 'fast_ik_gain_per_s', 1.5))
        if self.damping <= 0. or not (0. < self.ik_gain <= 5.):
            raise ValueError('Positive DLS damping and bounded resolved-rate gain are required')
        self.previous_motor = torch.zeros((self.n, 31), device=self.device)
        self.integral_bias = torch.zeros((self.n, 2, 7), device=self.device)
        self.last_nominal_arm = torch.zeros_like(self.integral_bias)
        self.last_motor = self.previous_motor.clone()
        self.last_policy_action = torch.zeros((self.n, 12), device=self.device)
        self.last_command = torch.zeros((self.n, 35), device=self.device)
        self.last_grasp_error = torch.zeros((self.n, 2, 3), device=self.device)
        self.last_orientation_error = torch.zeros_like(self.last_grasp_error)
        self.last_torque_blocked = torch.zeros_like(self.integral_bias, dtype=torch.bool)
        self.last_rate_blocked = torch.zeros_like(self.last_torque_blocked)
        self.last_closure = torch.zeros((self.n, 2), device=self.device)
        self.active_grasp_offsets = self.grasp_offsets[None].expand(self.n, -1, -1).clone()
        self.grasp_latched = torch.zeros((self.n, 2), dtype=torch.bool, device=self.device)
        self.latched_palm_quat_b = env._fast_canonical_palm_quat_b.clone()
        self.filtered_hand_targets_b = torch.zeros((self.n, 2, 3), device=self.device)
        self.filtered_target_valid = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.last_raw_hand_target_world = torch.zeros_like(self.filtered_hand_targets_b)
        self.last_filtered_hand_target_world = torch.zeros_like(self.filtered_hand_targets_b)
        self.closed_preload_progress = torch.zeros((self.n, 2, 7), device=self.device)
        self.closed_preload_ready_per_hand = torch.zeros((self.n, 2), dtype=torch.bool, device=self.device)
        self.closed_preload_ready = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.finger_closure_fraction = torch.zeros((self.n, 2), device=self.device)
        self.open_preload_ready_per_hand = torch.zeros((self.n, 2), dtype=torch.bool, device=self.device)
        self.open_preload_ready = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.finger_rate = finger_rate
        self.release_stage = torch.zeros((self.n, 2), dtype=torch.long, device=self.device)
        self.release_unload_hold_s = torch.zeros((self.n, 2), device=self.device)
        self.release_start_fingers = torch.zeros((self.n, 2, 7), device=self.device)
        self.release_alpha = torch.ones((self.n, 2), device=self.device)
        self.release_tracking_error_rad = torch.zeros((self.n, 2), device=self.device)
        self.release_digit_force_max_N = torch.zeros((self.n, 2), device=self.device)
        identity_q = torch.zeros((self.n, 2, 4), device=self.device); identity_q[..., 0] = 1.
        self.latched_bottle_quat_palm = identity_q.clone()
        self.latched_bottle_yaw_b = identity_q.clone()
        self.bottle_orientation_valid = torch.zeros((self.n, 2), dtype=torch.bool, device=self.device)
        self.place_filtered_palm_quat_b = identity_q.clone()
        self.place_orientation_active = torch.zeros((self.n, 2), dtype=torch.bool, device=self.device)
        self.place_hold_palm_quat_world = identity_q.clone()
        self.place_orientation_hold_active = torch.zeros((self.n, 2), dtype=torch.bool, device=self.device)
        self.last_palm_target_quat_world = identity_q.clone()
        self.place_orientation_speed = .20
        self.last_reference_twist_world = torch.zeros((self.n, 2, 6), device=self.device)
        self.last_base_induced_twist_world = torch.zeros_like(self.last_reference_twist_world)
        self.last_uncontrolled_joint_twist_world = torch.zeros_like(self.last_reference_twist_world)
        self.last_ff_task_twist_world = torch.zeros_like(self.last_reference_twist_world)
        self.last_ff_joint_velocity_rad_s = torch.zeros((self.n, 2, 7), device=self.device)
        self.last_jacobian_grasp_offset_world = torch.zeros((self.n, 2, 3), device=self.device)
        self.object_orientation_rate = float(getattr(env.cfg, 'fast_carry_object_orientation_speed_rad_s', .10))
        self.object_orientation_bound = float(getattr(env.cfg, 'fast_carry_object_max_orientation_offset_rad', .30))
        self.object_recenter_speed = float(getattr(env.cfg, 'fast_carry_object_recenter_speed_m_s', .01))
        self.object_shift_bound = float(getattr(env.cfg, 'fast_carry_object_max_relative_shift_m', .02))
        self.object_recenter_deadband = float(getattr(env.cfg, 'fast_carry_object_recenter_deadband_m', .003))
        self.object_minimum_lift = float(getattr(env.cfg, 'fast_carry_object_minimum_lift_m', .08))
        self.object_velocity_filter_s = float(getattr(env.cfg, 'fast_carry_object_velocity_filter_s', .10))
        if not (0. < self.object_orientation_rate <= .20 and 0. < self.object_orientation_bound <= .35
                and 0. < self.object_recenter_speed <= .02 and .005 <= self.object_shift_bound <= .025
                and 0. <= self.object_recenter_deadband < self.object_shift_bound
                and self.object_minimum_lift >= .08 and self.object_velocity_filter_s > 0.):
            raise ValueError('Object feedback exceeds bounded experimental recovery workspace')
        self.object_axis_reference_palm = torch.zeros((self.n, 2, 3), device=self.device)
        self.object_axis_reference_palm[..., 2] = 1.
        self.object_capture_offset_palm = self.grasp_offsets[None].expand(self.n, -1, -1).clone()
        self.object_filtered_palm_quat_b = identity_q.clone()
        self.object_orientation_active = torch.zeros((self.n, 2), dtype=torch.bool, device=self.device)
        self.object_filtered_linear_velocity_palm = torch.zeros((self.n, 2, 3), device=self.device)
        self.object_filtered_angular_velocity_palm = torch.zeros_like(self.object_filtered_linear_velocity_palm)
        self.object_filter_valid = torch.zeros((self.n, 2), dtype=torch.bool, device=self.device)
        self.object_previous_relative_position_palm = torch.zeros((self.n, 2, 3), device=self.device)
        self.object_previous_axis_palm = torch.zeros((self.n, 2, 3), device=self.device)
        self.object_previous_axis_palm[..., 2] = 1.
        self.object_sample_tick = torch.full((self.n,), -1, dtype=torch.long, device=self.device)
        self.object_feedback_metrics = None
        self.last_object_orientation_bound_active = torch.zeros((self.n, 2), dtype=torch.bool, device=self.device)
        self.last_object_recenter_active = torch.zeros_like(self.last_object_orientation_bound_active)
        self.object_recovery_was_active = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.object_recovery_anchor_b = torch.zeros((self.n, 2, 3), device=self.device)
        self.last_object_recalibrated = torch.zeros_like(self.last_object_orientation_bound_active)
        self.last_object_calibration_shift_m = torch.zeros((self.n, 2, 3), device=self.device)
        self.previous_lower_velocity_physical = torch.zeros((self.n, 3), device=self.device)
        self.reset(None)
        self.metadata = {'controller': 'measured Cartesian DLS + bounded arm PD integral + finger synergy + frozen AGILE legs',
            'policy_role': 'twelve-dimensional learned residual; zero residual still invokes analytic feedback, not learned-only execution',
            'input_policy_dimension': 12, 'output_physical_motor_dimension': 35,
            'arm_joint_order': arm_names, 'upper_joint_order': self.upper_names,
            'jacobian': 'world palm Jacobian shifted to grasp point, floating-base columns6+joint_index',
            'translation_residual_m': self.translation_scale, 'translation_residual_frame': 'pelvis yaw aligned, world vertical',
            'grip_residual_fraction': self.grip_scale, 'lower_velocity_residual_normalized': self.velocity_scale,
            'height_residual_m': .02*self.height_scale, 'physical_height_domain_m': [.68, .72],
            'cartesian_target_slew_m_s': self.cartesian_speed,
            'cartesian_target_slew_frame': 'pelvis-yaw local; walking root translation/yaw is transported without world-space lag',
            'grasp_frame_latch': 'only explicit latch_allowed and closed prior; measured bottle-in-palm offset plus palm orientation relative to root yaw; calibration persists during opening and clears only on reset or explicit unlatch_allowed after hand retreat',
            'gripper_release_interlock': 'release_allowed permits finger opening independently of grasp-frame calibration; retaining calibration is not an attachment',
            'latch_transition': 'refresh filtered reference from actual bottle centre on latch, or current nominal grasp point on explicit frame clear; no simulation-state change',
            'explicit_reference_reanchor': 'physical-event target_filter_reset may reanchor the point filter to the current active grasp point; motor anchor, integral, calibration and simulation state remain untouched',
            'pose_numerical_deadband': {'position_m': .00005, 'orientation_rad': .00001},
            'diagnostic_target_override': 'target_slew_enabled=False bypasses only the reference-speed filter; absent latch_allowed never creates a latch',
            'dls_damping': self.damping, 'maximum_joint_correction_rad': .25,
            'ik_gain_per_s': self.ik_gain,
            'position_control': 'persistent motor-target anchor plus resolved-rate Cartesian correction; zero pose error preserves support preload',
            'arm_integral_bias_limit_rad': .15, 'arm_integral_rate_limit_rad_s': .10,
            'upper_slew_rad_s': upper_rate, 'finger_slew_rad_s': finger_rate,
            'finger_slew_method': 'one persistent closure fraction per hand, rate=joint_speed/max(abs(closed-open)); interpolate seven targets together, with no second per-joint slew',
            'finger_scalar_rate_per_s': self.finger_scalar_rate.cpu().tolist(),
            'finger_scalar_reset': 'median actual reset motor progress over nonzero synergy joints; true closed preload initializes1',
            'finger_saturation': 'physical hard limits may saturate individual joints when a residual requests fraction>1; effort/stiffness/friction unchanged',
            'carry_grip_relaxation': 'independent fast_carry_allow_grip_relaxation=False by default; when explicitly enabled only current Carry permits grip residual down to1-grip_scale(.85); zero remains canonical1, positive maximum1.15. Pick/Place retain original floor/interlock. Motor, torque, K and slew limits unchanged.',
            'closed_preload_ready': 'each nonzero finger synergy reaches>=95% of commanded open-to-closed target progress, both hands; not actual joint compression',
            'open_preload_ready': 'persistent closure fraction<=5% and actual bounded motor progress<=5%, consistent with that scalar within1e-4 over nonzero synergy joints; commanded opening only, not a physical release claim',
            'place_release': 'only after explicit per-bottle release authorization: proportional rate-bounded motor-to-live-measured-q preload unloading; <=5mrad error and each assigned digit force<1N for0.1s; capture this unloaded motor target within5mrad of actual q, then one alpha from that pose to open. No joint/object state writes.',
            'place_release_open_ready': 'release alpha<=5% and every actual bounded finger motor within0.03rad of open, independent of canonical closed synergy progress',
            'place_upright_alignment': 'only explicit place_align_bottle_upright: at secure real grasp capture bottle-in-palm quaternion and body-relative bottle yaw; command upright bottle yaw times inverse grasp quaternion, overriding static latched palm orientation. Target slew0.20rad/s; no physical state writes.',
            'place_orientation_hold': 'explicit place_hold_palm_orientation captures actual world palm quaternion at load handoff; no bottle-axis chasing during finger unloading/opening',
            'carry_control_experiment_mode': self.carry_control_mode,
            'carry_com_shift': 'default legacy retained; com_shift/base_ff use actual grasp world point minus measured palm COM world position for all floating-base Jacobian columns; pick/place unchanged',
            'carry_base_twist_ff': {'enabled': self.carry_control_mode == 'base_ff',
                'gain': self.carry_ff_gain, 'maximum_ff_joint_velocity_rad_s': self.carry_ff_joint_speed,
                'formula': 'heading-local desired twist minus COM-based base-induced twist and measured non-arm joint twist; DLS velocity is added once to motor anchor, never multiplied by pose gain or added to integral',
                'velocity_frames': 'rootCOM generalized base input; rootLINK origin velocity for reference; world [linear,angular] rows; exact heading derivative from full world omega',
                'scope': 'explicit carry-only physical controller experiment, not a trained policy or adopted production control'},
            'continuous_skill_switch': 'phase behavior reads current cfg.skill_name; any secure Pick/Carry/Place latch captures real bottle/palm quaternion, without resetting motor, integral or grasp memory at switches',
            'carry_object_feedback': {'enabled': self.carry_control_mode == 'object_feedback',
                'orientation_target': 'every physical tick actual bottle upright yaw times inverse actual current bottle-in-palm quaternion; bounded heading-local reference, no fixed-relative-pose blind tracking',
                'orientation_speed_rad_s': self.object_orientation_rate, 'orientation_offset_bound_rad': self.object_orientation_bound,
                'recenter_speed_m_s': self.object_recenter_speed, 'relative_shift_capture_limit_m': self.object_shift_bound,
                'minimum_lift_m': self.object_minimum_lift, 'relative_velocity_filter_s': self.object_velocity_filter_s,
                'slip_velocity_measurement': 'per-clone physical tick differences of actual palm-relative position and unit bottle axis, short arc ignoring cylinder yaw; first sample/reset zero, same-tick calls cached. Analytic twist retained as separate diagnostic, not assumed integrable.',
                'contact_semantics': 'assigned opposing normal-contact flags only; no inference of total frictional holding force',
                'recovery': 'only paused, still physically held/unsupported/high bottle within2cm capture volume: slowly bring calibrated hand grasp point to measured bottle centre, then return compact. Lost/dropped bottles are not chased.',
                'recovery_total_excursion_bound_m': self.object_shift_bound,
                'stable_sensor_recalibration': 'actual unsupported contacts/axis<=8deg; measured relative speed<3mm/s and relative axis speed<.05rad/s permit memory-only position calibration. Original capture volume NEVER changes; motor/integral/physics not reset; reference point reanchored continuously.',
                'post_residual_lower_limits': 'component/planar physical caps plus physical command acceleration limits, emergency stand0 overrides slew and final command is remembered',
                'grip_changed': False, 'base_twist_ff_enabled': False},
            'motor_stiffness_damping_or_effort_limits_changed': False,
            'closed_finger_source_frame': 699, 'posture_source_frame': 837,
            'static_seed_sha256': digest, 'canonical_palm_quat_b': CANONICAL_PALM_QUAT_B,
            'animation_clock_or_future_reference': False, 'simulation_state_writes': False}

    def reset(self, env_ids=None):
        """Initialize controller memory from actual reset motor preload only."""
        ids = slice(None) if env_ids is None else env_ids
        motor = self.robot.data.joint_pos_target[:, self.upper_ids]
        measured = self.robot.data.joint_pos[:, self.arm_ids]
        self.previous_motor[ids] = motor[ids]
        self.last_motor[ids] = motor[ids]
        self.last_nominal_arm[ids] = measured[ids]
        self.integral_bias[ids] = (motor[:, self.arm_upper_ids] - measured).clamp(-.15, .15)[ids]
        self.last_policy_action[ids] = 0.
        self.last_command[ids] = 0.
        self.last_command[ids, :31] = ((motor - self.offset) / self.scale)[ids]
        self.last_command[ids, 34] = 1.
        self.last_grasp_error[ids] = 0.; self.last_orientation_error[ids] = 0.
        self.last_torque_blocked[ids] = False; self.last_rate_blocked[ids] = False
        self.last_closure[ids] = 0.
        self.release_stage[ids] = 0
        self.release_unload_hold_s[ids] = 0.
        self.release_start_fingers[ids] = 0.
        self.release_alpha[ids] = 1.
        self.release_tracking_error_rad[ids] = 0.
        self.release_digit_force_max_N[ids] = 0.
        self.latched_bottle_quat_palm[ids] = self.latched_bottle_yaw_b[ids] = self.env._fast_canonical_palm_quat_b[ids].new_tensor((1., 0., 0., 0.))
        self.bottle_orientation_valid[ids] = False
        self.place_filtered_palm_quat_b[ids] = self.env._fast_canonical_palm_quat_b[ids]
        self.place_orientation_active[ids] = False
        self.place_hold_palm_quat_world[ids] = self.env._fast_canonical_palm_quat_b[ids]
        self.place_orientation_hold_active[ids] = False
        self.last_palm_target_quat_world[ids] = self.env._fast_canonical_palm_quat_b[ids]
        self.last_reference_twist_world[ids] = 0.
        self.last_base_induced_twist_world[ids] = 0.
        self.last_uncontrolled_joint_twist_world[ids] = 0.
        self.last_ff_task_twist_world[ids] = 0.
        self.last_ff_joint_velocity_rad_s[ids] = 0.
        self.last_jacobian_grasp_offset_world[ids] = 0.
        self.object_axis_reference_palm[ids] = self.object_axis_reference_palm.new_tensor((0., 0., 1.))
        self.object_capture_offset_palm[ids] = self.grasp_offsets
        self.object_filtered_palm_quat_b[ids] = self.env._fast_canonical_palm_quat_b[ids]
        self.object_orientation_active[ids] = False
        self.object_filtered_linear_velocity_palm[ids] = 0.
        self.object_filtered_angular_velocity_palm[ids] = 0.
        self.object_filter_valid[ids] = False
        self.object_previous_relative_position_palm[ids] = 0.
        self.object_previous_axis_palm[ids] = self.object_previous_axis_palm.new_tensor((0., 0., 1.))
        self.object_sample_tick[ids] = -1
        self.last_object_orientation_bound_active[ids] = False
        self.last_object_recenter_active[ids] = False
        self.object_recovery_was_active[ids] = False
        self.object_recovery_anchor_b[ids] = 0.
        self.last_object_recalibrated[ids] = False
        self.last_object_calibration_shift_m[ids] = 0.
        self.previous_lower_velocity_physical[ids] = 0.
        self.active_grasp_offsets[ids] = self.grasp_offsets
        self.grasp_latched[ids] = False
        self.latched_palm_quat_b[ids] = self.env._fast_canonical_palm_quat_b[ids]
        # Body kinematics may not yet have been forwarded inside a reset
        # event. Initialize this memory lazily on the first physical command.
        self.filtered_target_valid[ids] = False
        self.filtered_hand_targets_b[ids] = 0.
        self.last_raw_hand_target_world[ids] = 0.
        self.last_filtered_hand_target_world[ids] = 0.
        self._update_closed_preload(motor, env_ids)
        span_nonzero = (self.closed_fingers-self.open_fingers).abs() > 1.e-6
        progress = self.closed_preload_progress.masked_fill(~span_nonzero[None], float('nan'))
        fraction = progress.nanmedian(dim=-1).values.clamp(0., 1.+self.grip_scale)
        self.finger_closure_fraction[ids] = fraction[ids]
        self._update_open_preload(motor, env_ids)

    def _update_closed_preload(self, motor, env_ids=None):
        """Track executed motor preload, not contact-compressed finger q."""
        ids = slice(None) if env_ids is None else env_ids
        span = self.closed_fingers-self.open_fingers
        nonzero = span.abs() > 1.e-6
        denominator = torch.where(nonzero, span, 1.)
        progress = (motor[:, self.finger_upper_ids]-self.open_fingers[None])/denominator[None]
        progress = torch.where(nonzero[None], progress, 1.)
        self.closed_preload_progress[ids] = progress.detach()[ids]
        per_hand = (progress >= .95).all(-1)
        self.closed_preload_ready_per_hand[ids] = per_hand[ids]
        self.closed_preload_ready[ids] = per_hand.all(-1)[ids]

    def _update_open_preload(self, motor, env_ids=None):
        """Measure fully-open commanded synergy without consulting actual q."""
        ids = slice(None) if env_ids is None else env_ids
        span = self.closed_fingers-self.open_fingers
        nonzero = span.abs() > 1.e-6
        denominator = torch.where(nonzero, span, 1.)
        progress = (motor[:, self.finger_upper_ids]-self.open_fingers[None])/denominator[None]
        fraction = self.finger_closure_fraction
        matching = ((progress-fraction[..., None]).abs() <= 1.e-4) | ~nonzero[None]
        near_open = (progress.abs() <= .0501) | ~nonzero[None]
        ready = (fraction <= .050001) & matching.all(-1) & near_open.all(-1)
        if self.place_release_enabled:
            actual_near_open = (motor[:, self.finger_upper_ids]-self.open_fingers[None]).abs().amax(-1) <= .03
            release_ready = (self.release_stage == 2) & (self.release_alpha <= .050001) & actual_near_open
            ready = torch.where(self.release_stage > 0, release_ready, ready)
        self.open_preload_ready_per_hand[ids] = ready[ids]
        self.open_preload_ready[ids] = ready.all(-1)[ids]

    def _place_release_fingers(self, fingers, closure, prior, allowed, targets):
        """Unload real contact compression before opening from that measured pose.

        A canonical closed motor target may be far beyond actual contact-q.
        Interpolating it to zero can keep the thumb closing while opposing
        fingers open. First proportionally remove that PD preload, with every
        target still limited to the physical finger motor speed.
        """
        start = (self.release_stage == 0) & allowed & (prior < .5)
        self.release_stage[start] = 1
        active = self.release_stage > 0
        if not active.any():
            return fingers
        forces = targets.get('release_finger_forces_world')
        if forces is None or forces.shape != (self.n, 2, 3, 3) or not torch.isfinite(forces).all():
            raise ValueError('Place preload release needs actual assigned digit forces [num_envs,2,3,3]')
        previous = self.previous_motor[:, self.finger_upper_ids]
        measured = self.robot.data.joint_pos[:, self.finger_ids]
        difference = measured-previous
        fraction = (self.finger_rate*self.dt/difference.abs().amax(-1).clamp_min(1.e-9)).clamp_max(1.)
        unloaded = previous+fraction[..., None]*difference
        error = (unloaded-measured).abs().amax(-1)
        force = forces.norm(dim=-1).amax(-1)
        unloading = self.release_stage == 1
        quiet = unloading & (error <= .005) & (force < 1.)
        self.release_unload_hold_s.copy_(torch.where(quiet, self.release_unload_hold_s+self.dt, 0.))
        transition = unloading & (self.release_unload_hold_s >= .1)
        # The captured motor target is within5mrad of actual measured q, and
        # equals the preceding target. Thus the opening path has no jump.
        self.release_start_fingers[transition] = unloaded[transition].detach()
        opening = self.release_stage == 2
        span = self.release_start_fingers-self.open_fingers[None]
        rate = self.finger_rate/span.abs().amax(-1).clamp_min(1.e-6)
        delta = (closure.clamp(0., 1.)-self.release_alpha).clamp(
            min=-rate*self.dt, max=rate*self.dt)
        self.release_alpha.copy_(torch.where(opening, self.release_alpha+delta, self.release_alpha).detach())
        open_targets = self.open_fingers[None]+self.release_alpha[..., None]*span
        result = torch.where(unloading[..., None], unloaded, fingers)
        result = torch.where(opening[..., None], open_targets, result)
        self.release_stage[transition] = 2
        self.release_tracking_error_rad.copy_(torch.where(active, error, 0.).detach())
        self.release_digit_force_max_N.copy_(torch.where(active, force, 0.).detach())
        return result

    def command(self, policy_action):
        from .fast_mdp import get_targets
        return self.command_from_targets(policy_action, get_targets(self.env))

    def measure_object_feedback(self):
        """Fresh measured relative pose/twist, cached per clone/physics tick.

        Normal-only assigned contact readings establish opposing contact, not
        frictional load capacity. This method never changes physical state.
        """
        from manipulation.rewards import assigned_bottle_grasp_flags, table_support_flags
        tick = int(getattr(self.env, 'common_step_counter', 0))
        update = self.object_sample_tick != tick
        if self.object_feedback_metrics is not None and not update.any():
            return self.object_feedback_metrics
        scene = self.env.scene
        bodies = [scene['bottle_'+side].data for side in SIDES]
        bottle_pos = torch.stack([body.root_pos_w for body in bodies], 1)
        bottle_q = torch.stack([body.root_quat_w for body in bodies], 1)
        bottle_twist = torch.stack([body.root_link_vel_w for body in bodies], 1)
        palm_pos = self.robot.data.body_pos_w[:, self.palm_ids]
        palm_q = self.robot.data.body_quat_w[:, self.palm_ids]
        palm_twist = self.robot.data.body_link_vel_w[:, self.palm_ids]
        relative = measured_object_in_palm(palm_pos, palm_q, palm_twist, bottle_pos, bottle_q, bottle_twist)
        sample_dt = (tick-self.object_sample_tick).clamp_min(1).to(bottle_pos.dtype)*self.dt
        alpha = (sample_dt/(self.object_velocity_filter_s+sample_dt))[:, None, None]
        fresh = ~self.object_filter_valid[..., None]
        # Contact/TGS velocity reports need not integrate to observed relative
        # poses. Native09 showed a persistent~12mm/s analytic estimate while
        # actual rHB changed only micrometres. Use measured pose differences
        # for the slip guard and retain analytic twists as diagnostics.
        raw_linear = torch.nan_to_num((relative['relative_position_palm']-self.object_previous_relative_position_palm)/sample_dt[:, None, None])
        cross_axis = torch.cross(self.object_previous_axis_palm, relative['axis_palm'], dim=-1)
        cross_norm = cross_axis.norm(dim=-1, keepdim=True)
        axis_dot = (self.object_previous_axis_palm*relative['axis_palm']).sum(-1, keepdim=True)
        axis_angle = torch.atan2(cross_norm, axis_dot)
        raw_angular = torch.nan_to_num(cross_axis*axis_angle/cross_norm.clamp_min(1.e-9)/sample_dt[:, None, None])
        raw_linear = torch.where(fresh, 0., raw_linear)
        raw_angular = torch.where(fresh, 0., raw_angular)
        linear = torch.where(fresh, raw_linear, self.object_filtered_linear_velocity_palm+alpha*(raw_linear-self.object_filtered_linear_velocity_palm))
        angular = torch.where(fresh, raw_angular, self.object_filtered_angular_velocity_palm+alpha*(raw_angular-self.object_filtered_angular_velocity_palm))
        self.object_filtered_linear_velocity_palm[update] = linear[update].detach()
        self.object_filtered_angular_velocity_palm[update] = angular[update].detach()
        self.object_filter_valid[update] = True
        self.object_previous_relative_position_palm[update] = relative['relative_position_palm'][update].detach()
        self.object_previous_axis_palm[update] = relative['axis_palm'][update].detach()
        contact = torch.stack([torch.stack([
            scene[f'{side}_{digit}_contact'].data.force_matrix_w.sum(dim=(1, 2))
            for digit in ('thumb', 'index', 'middle')], 1) for side in SIDES], 1)
        support_force = torch.stack([scene[f'bottle_{side}_support'].data.force_matrix_w.sum(dim=(1, 2)) for side in SIDES], 1)
        assigned = assigned_bottle_grasp_flags(contact)
        normal_magnitudes = contact.norm(dim=-1)
        finite = (torch.isfinite(bottle_pos).all(-1)&torch.isfinite(bottle_q).all(-1)
                  &torch.isfinite(bottle_twist).all(-1)&torch.isfinite(palm_twist).all(-1))
        valid = assigned&self.grasp_latched&self.bottle_orientation_valid&finite
        relative_error = relative['relative_position_palm']-self.active_grasp_offsets
        cross = torch.cross(self.object_axis_reference_palm, relative['axis_palm'], dim=-1)
        dot = (self.object_axis_reference_palm*relative['axis_palm']).sum(-1)
        axis_error = torch.atan2(cross.norm(dim=-1), dot)
        axis_error_vector = cross*axis_error[..., None]/cross.norm(dim=-1, keepdim=True).clamp_min(1.e-9)
        world_up = torch.zeros_like(relative['axis_world']); world_up[..., 2] = 1.
        upright_cross = torch.cross(relative['axis_world'], world_up, dim=-1)
        upright_angle = torch.atan2(upright_cross.norm(dim=-1), relative['axis_world'][..., 2])
        upright_world = upright_cross*upright_angle[..., None]/upright_cross.norm(dim=-1, keepdim=True).clamp_min(1.e-9)
        lift = bottle_pos[..., 2]-scene.env_origins[:, None, 2]-self.env.cfg.bottle_rest_z
        capture_error = relative['relative_position_palm']-self.object_capture_offset_palm
        safe = (valid&~table_support_flags(support_force)&(lift >= self.object_minimum_lift)
                &(capture_error.norm(dim=-1) <= self.object_shift_bound)
                &(relative['tilt_rad'] < .436333))  # stop chasing beyond25deg.
        values = {'valid_grasp': valid, 'feedback_safe': safe,
                  'digit_contact_flags': normal_magnitudes > .25,
                  'digit_normal_magnitudes_N': normal_magnitudes,
                  'tilt_rad': relative['tilt_rad'], 'relative_position_error_m': relative_error,
                  'capture_position_error_m': capture_error,
                  'relative_tilt_error_rad': axis_error,
                  'relative_axis_error_palm_rad': axis_error_vector,
                  'upright_axis_error_palm_rad': quat_apply(quat_inverse(palm_q), upright_world),
                  'relative_linear_speed_m_s': linear.norm(dim=-1),
                  'relative_angular_speed_rad_s': angular.norm(dim=-1),
                  'relative_linear_velocity_palm_m_s': linear,
                  'relative_axis_angular_velocity_palm_rad_s': angular,
                  'kinematic_relative_linear_speed_m_s': relative['relative_linear_velocity_palm'].norm(dim=-1),
                  'kinematic_relative_angular_speed_rad_s': relative['relative_axis_angular_velocity_palm'].norm(dim=-1),
                  'pose_difference_linear_velocity_palm_m_s': raw_linear,
                  'pose_difference_axis_angular_velocity_palm_rad_s': raw_angular,
                  'relative_position_palm': relative['relative_position_palm'],
                  'relative_quat_palm': relative['relative_quat_palm'],
                  'relative_axis_palm': relative['axis_palm'],
                  'bottle_pos_world': bottle_pos, 'bottle_quat_world': bottle_q,
                  'bottle_twist_world': bottle_twist, 'bottle_axis_world': relative['axis_world']}
        if self.object_feedback_metrics is None:
            self.object_feedback_metrics = {name: value.detach().clone() for name, value in values.items()}
        else:
            for name, value in values.items():
                self.object_feedback_metrics[name][update] = value[update].detach()
        self.object_sample_tick[update] = tick
        return self.object_feedback_metrics

    def _object_feedback_palm_target(self, target, palm_q, yaw_hands, targets, metrics):
        safe = metrics['feedback_safe']
        initialize = self.grasp_latched&~self.object_orientation_active
        actual_b = quat_mul(quat_inverse(yaw_hands), palm_q)
        self.object_filtered_palm_quat_b[initialize] = actual_b[initialize].detach()
        self.object_orientation_active |= self.grasp_latched
        # Recompute the measured grasp rotation every tick. A bottle slipping
        # inside its palm is observable and can be corrected without a policy
        # rotation action or any rigid attachment assumption.
        desired_world = quat_mul(yaw_quaternion(metrics['bottle_quat_world']),
                                 quat_inverse(metrics['relative_quat_palm']))
        axis = metrics['bottle_axis_world']
        omega = metrics['bottle_twist_world'][..., 3:]
        transverse = omega-(omega*axis).sum(-1, keepdim=True)*axis
        damping = limited_vector(-.15*transverse, .04)
        desired_world = quat_mul(quaternion_from_rotvec(damping), desired_world)
        desired_b = quat_mul(quat_inverse(yaw_hands), desired_world)
        offset = rotation_error(desired_b, self.latched_palm_quat_b)
        self.last_object_orientation_bound_active.copy_(offset.norm(dim=-1) > self.object_orientation_bound)
        bounded_b = quat_mul(quaternion_from_rotvec(limited_vector(offset, self.object_orientation_bound)), self.latched_palm_quat_b)
        bounded_b = torch.where(safe[..., None], bounded_b, self.object_filtered_palm_quat_b)
        filtered_b = quaternion_step(self.object_filtered_palm_quat_b, bounded_b, self.object_orientation_rate*self.dt)
        self.object_filtered_palm_quat_b.copy_(filtered_b.detach())
        return torch.where(self.object_orientation_active[..., None], quat_mul(yaw_hands, filtered_b), target)

    def _object_feedback_rebaseline(self, targets, metrics, yaw_hands):
        rebaseline = targets.get('object_feedback_rebaseline', torch.zeros(self.n, dtype=torch.bool, device=self.device))
        if rebaseline.shape != (self.n,) or rebaseline.dtype != torch.bool:
            raise ValueError('object_feedback_rebaseline must be bool[num_envs]')
        stable = (metrics['feedback_safe']&(metrics['tilt_rad'] <= .139627)
                  &(metrics['relative_linear_speed_m_s'] <= .015)&(metrics['relative_angular_speed_rad_s'] <= .20))
        capture = rebaseline[:, None]&stable
        self.object_axis_reference_palm[capture] = metrics['relative_axis_palm'][capture].detach()
        # Position may be calibrated only after an especially quiet, real
        # unsupported grasp. The original capture volume is NEVER moved, so
        # repeated calibration cannot hide a bottle sliding out of the hand.
        position_capture = capture&(metrics['relative_linear_speed_m_s'] < .003)&(metrics['relative_angular_speed_rad_s'] < .05)
        shift = metrics['relative_position_palm']-self.active_grasp_offsets
        self.last_object_recalibrated.copy_(position_capture)
        self.last_object_calibration_shift_m.copy_(torch.where(position_capture[..., None], shift, 0.))
        self.active_grasp_offsets[position_capture] = metrics['relative_position_palm'][position_capture].detach()
        self.latched_bottle_quat_palm[capture] = metrics['relative_quat_palm'][capture].detach()
        yaw_b = quat_mul(quat_inverse(yaw_hands), yaw_quaternion(metrics['bottle_quat_world']))
        self.latched_bottle_yaw_b[capture] = yaw_b[capture].detach()
        metrics['relative_position_error_m'][position_capture] = 0.
        metrics['relative_tilt_error_rad'][capture] = 0.
        metrics['relative_axis_error_palm_rad'][capture] = 0.
        return position_capture

    def _bounded_carry_lower(self, lower, walk_allowed, targets):
        """Apply physical caps after actor residuals; emergency pause wins slew."""
        scale = lower.new_tensor((.35, .20, .60))
        velocity = lower[:, :3]*scale
        limits = targets.get('lower_velocity_limits', lower.new_tensor((.15, .10, .60)).expand(self.n, -1))
        planar = targets.get('lower_planar_speed_limit', lower.new_full((self.n,), .15))
        acceleration = targets.get('lower_acceleration_limits', lower.new_tensor((.10, .10, .40)).expand(self.n, -1))
        for name, value, shape in (('lower_velocity_limits', limits, (self.n, 3)),
                                   ('lower_planar_speed_limit', planar, (self.n,)),
                                   ('lower_acceleration_limits', acceleration, (self.n, 3))):
            if value.shape != shape or not torch.isfinite(value).all() or (value <= 0.).any():
                raise ValueError(name+' must be positive finite physical limits')
        velocity = self.previous_lower_velocity_physical+(velocity-self.previous_lower_velocity_physical).clamp(
            min=-acceleration*self.dt, max=acceleration*self.dt)
        velocity = velocity.clamp(min=-limits, max=limits)
        velocity[:, :2] *= (planar/velocity[:, :2].norm(dim=-1).clamp_min(1.e-9)).clamp_max(1.)[:, None]
        velocity[~walk_allowed] = 0.
        lower[:, :3] = velocity/scale
        return lower

    def _place_palm_target(self, target, palm_quat, yaw_hands, targets):
        align = targets.get('place_align_bottle_upright', torch.zeros_like(self.grasp_latched))
        hold = targets.get('place_hold_palm_orientation', torch.zeros_like(self.grasp_latched))
        for name, value in (('place_align_bottle_upright', align), ('place_hold_palm_orientation', hold)):
            if value.shape != (self.n, 2) or value.dtype != torch.bool:
                raise ValueError(name+' must be bool[num_envs,2]')
        align = align & self.bottle_orientation_valid
        initialize = (align | hold) & ~self.place_orientation_active
        actual_b = quat_mul(quat_inverse(yaw_hands), palm_quat)
        self.place_filtered_palm_quat_b[initialize] = actual_b[initialize].detach()
        new_hold = hold & ~self.place_orientation_hold_active
        self.place_hold_palm_quat_world[new_hold] = palm_quat[new_hold].detach()
        self.place_filtered_palm_quat_b[new_hold] = actual_b[new_hold].detach()
        self.place_orientation_hold_active |= hold
        self.place_orientation_active |= align | hold
        upright_palm_b = quat_mul(self.latched_bottle_yaw_b, quat_inverse(self.latched_bottle_quat_palm))
        desired_b = torch.where(align[..., None], upright_palm_b, self.place_filtered_palm_quat_b)
        hold_b = quat_mul(quat_inverse(yaw_hands), self.place_hold_palm_quat_world)
        desired_b = torch.where(hold[..., None], hold_b, desired_b)
        filtered_b = quaternion_step(self.place_filtered_palm_quat_b, desired_b,
                                     self.place_orientation_speed*self.dt)
        # A world-fixed load-handoff hold must not lag a changing pelvis yaw.
        # Its first target is actual q, then the same world q at every tick.
        filtered_b = torch.where(hold[..., None], hold_b, filtered_b)
        self.place_filtered_palm_quat_b.copy_(filtered_b.detach())
        # If alignment permission is removed on tabletop contact, retain the
        # aligned reference rather than reverting to the original latched q.
        return torch.where(self.place_orientation_active[..., None], quat_mul(yaw_hands, filtered_b), target)

    def command_from_targets(self, policy_action, targets):
        """Public target injection is useful for tensor checks, never state writes."""
        action = self.policy_domain.apply(policy_action)
        expected = {'hand_targets_world': (self.n, 2, 3), 'palm_quat_world': (self.n, 2, 4),
                    'grip_prior': (self.n, 2), 'lower_command_normalized': (self.n, 4)}
        for name, shape in expected.items():
            if name not in targets or targets[name].shape != shape or not torch.isfinite(targets[name]).all():
                raise ValueError(f'Invalid physical target {name}; expected finite {shape}')
        robot = self.robot
        palms = robot.data.body_pos_w[:, self.palm_ids]
        palm_quat = robot.data.body_quat_w[:, self.palm_ids]
        root_q = robot.data.root_quat_w
        yaw = torch.atan2(2.*(root_q[:, 0]*root_q[:, 3]+root_q[:, 1]*root_q[:, 2]),
                          1.-2.*(root_q[:, 2].square()+root_q[:, 3].square()))
        yaw_q = torch.zeros_like(root_q); yaw_q[:, 0] = torch.cos(yaw/2.); yaw_q[:, 3] = torch.sin(yaw/2.)
        yaw_hands = yaw_q[:, None, :].expand(-1, 2, -1)
        prior = targets['grip_prior'].clamp(0., 1.)
        allowed = targets.get('release_allowed', torch.zeros((self.n, 2), dtype=torch.bool, device=self.device))
        if allowed.shape != (self.n, 2) or allowed.dtype != torch.bool:
            raise ValueError('Per-bottle release_allowed must be bool[num_envs,2]')
        latch_allowed = targets.get('latch_allowed', torch.zeros_like(self.grasp_latched))
        if latch_allowed.shape != (self.n, 2) or latch_allowed.dtype != torch.bool:
            raise ValueError('latch_allowed must be bool[num_envs,2]')
        # Opening fingers is separate from changing the control coordinate
        # frame. Changing the measured offset while fingers still surround a
        # supported bottle would make the hand chase a ~2cm geometric shift.
        # The producer may explicitly clear calibration after physical retreat.
        unlatch_allowed = targets.get('unlatch_allowed', torch.zeros_like(self.grasp_latched))
        if unlatch_allowed.shape != (self.n, 2) or unlatch_allowed.dtype != torch.bool:
            raise ValueError('unlatch_allowed must be bool[num_envs,2]')
        frame_cleared = self.grasp_latched & unlatch_allowed
        if frame_cleared.any():
            self.grasp_latched[frame_cleared] = False
            self.bottle_orientation_valid[frame_cleared] = False
            self.active_grasp_offsets[frame_cleared] = self.grasp_offsets[None].expand(self.n, -1, -1)[frame_cleared]
        newly_latched = latch_allowed & ~self.grasp_latched & ~unlatch_allowed & (prior >= .5)
        if newly_latched.any():
            bottles = torch.stack([self.env.scene['bottle_'+side].data.root_pos_w for side in SIDES], 1)
            if not torch.isfinite(bottles).all():
                raise RuntimeError('A grasp frame cannot be latched from non-finite bottle measurements')
            measured_offset = quat_apply(quat_inverse(palm_quat), bottles-palms)
            measured_quat_b = quat_mul(quat_inverse(yaw_hands), palm_quat)
            self.active_grasp_offsets[newly_latched] = measured_offset[newly_latched].detach()
            self.latched_palm_quat_b[newly_latched] = measured_quat_b[newly_latched].detach()
            self.grasp_latched[newly_latched] = True
            # Capture orientation at any genuinely secure grasp, including
            # natural Pick. Carry/Place later reuse it without a physics reset.
            bottle_quat = torch.stack([self.env.scene['bottle_'+side].data.root_quat_w for side in SIDES], 1)
            if not torch.isfinite(bottle_quat).all():
                raise RuntimeError('Cannot calibrate bottle orientation from non-finite measurements')
            relative_q = quat_mul(quat_inverse(palm_quat), bottle_quat)
            relative_yaw = quat_mul(quat_inverse(yaw_hands), yaw_quaternion(bottle_quat))
            self.latched_bottle_quat_palm[newly_latched] = relative_q[newly_latched].detach()
            self.latched_bottle_yaw_b[newly_latched] = relative_yaw[newly_latched].detach()
            self.bottle_orientation_valid[newly_latched] = True
            up = torch.zeros_like(bottles); up[..., 2] = 1.
            self.object_axis_reference_palm[newly_latched] = quat_apply(relative_q, up)[newly_latched].detach()
            self.object_capture_offset_palm[newly_latched] = measured_offset[newly_latched].detach()
            self.object_filter_valid[newly_latched] = False
        object_metrics = None
        object_recalibrated = torch.zeros_like(self.grasp_latched)
        if self.carry_control_mode == 'object_feedback':
            object_metrics = self.measure_object_feedback()
            object_recalibrated = self._object_feedback_rebaseline(targets, object_metrics, yaw_hands)
        offset_world = quat_apply(palm_quat, self.active_grasp_offsets)
        current_grasp = palms + offset_world
        root_pos = robot.data.root_pos_w[:, None, :]
        measured_point_b = quat_apply(quat_inverse(yaw_hands), current_grasp-root_pos)
        reference_reset = targets.get('target_filter_reset', torch.zeros_like(self.grasp_latched))
        if reference_reset.shape != (self.n, 2) or reference_reset.dtype != torch.bool:
            raise ValueError('target_filter_reset must be bool[num_envs,2]')
        initialize = ~self.filtered_target_valid[:, None] | newly_latched | frame_cleared | reference_reset | object_recalibrated
        self.filtered_hand_targets_b.copy_(torch.where(initialize[..., None], measured_point_b, self.filtered_hand_targets_b).detach())
        self.filtered_target_valid[:] = True
        previous_reference_b = self.filtered_hand_targets_b.clone() if self.carry_control_mode == 'base_ff' else None
        residual = quat_apply(yaw_hands, action[:, :6].reshape(self.n, 2, 3)*self.translation_scale)
        requested = targets['hand_targets_world'] + residual
        recentering = torch.zeros_like(self.grasp_latched)
        if self.carry_control_mode == 'object_feedback':
            recovery = targets.get('object_feedback_recovery', torch.zeros(self.n, dtype=torch.bool, device=self.device))
            if recovery.shape != (self.n,) or recovery.dtype != torch.bool:
                raise ValueError('object_feedback_recovery must be bool[num_envs]')
            entering = recovery&~self.object_recovery_was_active
            self.object_recovery_anchor_b[entering] = measured_point_b[entering].detach()
            self.object_recovery_was_active.copy_(recovery)
            recentering = (recovery[:, None]&object_metrics['feedback_safe']
                           &(object_metrics['relative_position_error_m'].norm(dim=-1) > self.object_recenter_deadband))
            bottle_b = quat_apply(quat_inverse(yaw_hands), object_metrics['bottle_pos_world']-root_pos)
            bounded_b = self.object_recovery_anchor_b+limited_vector(bottle_b-self.object_recovery_anchor_b, self.object_shift_bound)
            recovery_target = root_pos+quat_apply(yaw_hands, bounded_b)
            requested = torch.where(recentering[..., None], recovery_target, requested)
            self.last_object_recenter_active.copy_(recentering)
        requested_b = quat_apply(quat_inverse(yaw_hands), requested-root_pos)
        delta_b = limited_vector(requested_b-self.filtered_hand_targets_b, self.cartesian_speed*self.dt)
        if self.carry_control_mode == 'object_feedback':
            slow_delta = limited_vector(requested_b-self.filtered_hand_targets_b, self.object_recenter_speed*self.dt)
            delta_b = torch.where(recentering[..., None], slow_delta, delta_b)
        filtered_b = self.filtered_hand_targets_b+delta_b
        slew_enabled = torch.as_tensor(targets.get('target_slew_enabled', True), device=self.device)
        if slew_enabled.dtype != torch.bool:
            raise ValueError('target_slew_enabled must be boolean')
        if slew_enabled.ndim == 0:
            slew_enabled = slew_enabled.expand(self.n)
        if slew_enabled.shape != (self.n,):
            raise ValueError('target_slew_enabled must be bool or bool[num_envs]')
        filtered_b = torch.where(slew_enabled[:, None, None], filtered_b, requested_b)
        self.filtered_hand_targets_b.copy_(filtered_b.detach())
        desired = root_pos+quat_apply(yaw_hands, filtered_b)
        target_quat = targets['palm_quat_world']
        target_quat = torch.where(self.grasp_latched[..., None], quat_mul(yaw_hands, self.latched_palm_quat_b), target_quat)
        if self.place_release_enabled:
            target_quat = self._place_palm_target(target_quat, palm_quat, yaw_hands, targets)
        elif self.carry_control_mode == 'object_feedback':
            target_quat = self._object_feedback_palm_target(target_quat, palm_quat, yaw_hands, targets, object_metrics)
        norms = target_quat.norm(dim=-1, keepdim=True)
        if (norms < 1.e-6).any():
            raise ValueError('A zero quaternion cannot define a physical palm orientation')
        target_quat = target_quat / norms
        position_error = desired - current_grasp
        angular_error = rotation_error(target_quat, palm_quat)
        jac_all = robot.root_physx_view.get_jacobians()
        if jac_all.ndim != 4 or jac_all.shape[-1] != robot.num_joints+6:
            raise ValueError('Expected floating-base world Jacobian with six base columns')
        if jac_all.shape[1] != robot.num_bodies:
            raise ValueError('Floating-base Jacobian must include all body rows')
        palm_jac = jac_all[:, self.palm_ids]
        columns = self.jacobian_columns[None, :, None, :].expand(self.n, -1, 6, -1)
        if self.carry_control_mode == 'legacy':
            arm_jac = torch.gather(palm_jac, -1, columns)
            jac = grasp_point_jacobian(arm_jac, offset_world)
            jacobian_offset = offset_world
        else:
            jacobian_offset = current_grasp-robot.data.body_com_pos_w[:, self.palm_ids]
            grasp_jac_all = grasp_point_jacobian(palm_jac, jacobian_offset)
            jac = torch.gather(grasp_jac_all, -1, columns)
        self.last_jacobian_grasp_offset_world.copy_(jacobian_offset.detach())
        # Metres and radians share a physically explicit orientation weight.
        weighted = jac.clone(); weighted[..., 3:, :] *= .15
        control_position_error = torch.where((position_error.norm(dim=-1) > .00005)[..., None], position_error, 0.)
        control_angular_error = torch.where((angular_error.norm(dim=-1) > .00001)[..., None], angular_error, 0.)
        error = torch.cat((limited_vector(control_position_error, .08), .15*limited_vector(control_angular_error, .25)), -1)
        measured = robot.data.joint_pos[:, self.arm_ids]
        posture = targets.get('arm_posture_rad', self.posture_arm.expand(self.n, -1, -1))
        if posture.shape != measured.shape or not torch.isfinite(posture).all() or not torch.isfinite(weighted).all():
            raise ValueError('Non-finite Jacobian or invalid arm posture target')
        # Keep the target preload which supports gravity/contact. Rebuilding
        # nominal=measured+IKdelta each step silently removes that support at
        # small pose error. Integrate a bounded Cartesian correction instead.
        pose_active = ((control_position_error.norm(dim=-1) > 0.)
                       | (control_angular_error.norm(dim=-1) > 0.))
        posture_delta = (posture-measured) * pose_active[..., None]
        correction = damped_step(weighted, error, posture_delta, damping=self.damping).clamp(-.25, .25)
        ff_velocity = torch.zeros_like(correction)
        if self.carry_control_mode == 'base_ff':
            reference_velocity_b = (filtered_b-previous_reference_b)/self.dt
            reference_velocity_b = torch.where(initialize[..., None], 0., reference_velocity_b)
            root_link_twist = robot.data.root_link_vel_w[:, None, :].expand(-1, 2, -1)
            reference_twist, heading_valid = heading_reference_twist(
                root_q[:, None, :].expand(-1, 2, -1), root_link_twist, filtered_b, reference_velocity_b)
            base_twist = (grasp_jac_all[..., :6]@robot.data.root_com_vel_w[:, None, :, None]).squeeze(-1)
            joint_twist = (grasp_jac_all[..., 6:]@robot.data.joint_vel[:, None, :, None]).squeeze(-1)
            arm_twist = (jac@robot.data.joint_vel[:, self.arm_ids, None]).squeeze(-1)
            other_twist = joint_twist-arm_twist
            ff_task = reference_twist-base_twist-other_twist
            permitted = targets.get('carry_base_twist_ff_allowed', torch.ones(self.n, dtype=torch.bool, device=self.device))
            if permitted.shape != (self.n,) or permitted.dtype != torch.bool:
                raise ValueError('carry_base_twist_ff_allowed must be bool[num_envs]')
            enabled = permitted[:, None]&self.grasp_latched&heading_valid&~initialize
            ff_task = torch.where(enabled[..., None], ff_task, 0.)
            weighted_ff = ff_task.clone(); weighted_ff[..., 3:] *= .15
            ff_velocity = (damped_step(weighted, weighted_ff, damping=self.damping)
                           *self.carry_ff_gain).clamp(-self.carry_ff_joint_speed, self.carry_ff_joint_speed)
            if not torch.isfinite(ff_velocity).all():
                raise ValueError('Non-finite measured carry base-twist feedforward')
            self.last_reference_twist_world.copy_(reference_twist.detach())
            self.last_base_induced_twist_world.copy_(base_twist.detach())
            self.last_uncontrolled_joint_twist_world.copy_(other_twist.detach())
            self.last_ff_task_twist_world.copy_(ff_task.detach())
            self.last_ff_joint_velocity_rad_s.copy_(ff_velocity.detach())
        previous_arm = self.previous_motor[:, self.arm_upper_ids]
        nominal_anchor = previous_arm-self.integral_bias
        nominal = nominal_anchor+correction*(self.ik_gain*self.dt)+ff_velocity*self.dt
        # Limit feedback displacement relative to measured q, while preserving
        # a larger already-existing static reset preload if one was declared.
        relative_span = torch.maximum((nominal_anchor-measured).abs(), torch.full_like(measured, .25))
        nominal = nominal.clamp(min=measured-relative_span, max=measured+relative_span)
        nominal = nominal.clamp(min=self.arm_low, max=self.arm_high)
        torque = robot.data.applied_torque[:, self.arm_ids]
        effort = robot.data.joint_effort_limits.expand(self.n, -1)[:, self.arm_ids]
        if not torch.isfinite(torque).all() or not torch.isfinite(effort).all() or (effort <= 0.).any():
            raise ValueError('Finite physical applied torque and positive effort limits are required')
        # Integrate only the remaining Cartesian correction, never the
        # already-present PD tracking error/preload. Thus zero pose error also
        # freezes this integral instead of adding the gravity bias twice.
        delta_bias = (correction.clamp(-.20, .20)*self.dt).clamp(-.10*self.dt, .10*self.dt)
        torque_blocked = (torque.abs() >= .98*effort) & (delta_bias*torque > 0.)
        delta_bias = torch.where(torque_blocked, 0., delta_bias)
        proposed_bias = (self.integral_bias+delta_bias).clamp(-.15, .15)
        arm_motor = (nominal+proposed_bias).clamp(min=self.arm_low, max=self.arm_high)
        arm_rate_delta = self.rate[self.arm_upper_ids]*self.dt
        rate_blocked = ((arm_motor-previous_arm).abs() > arm_rate_delta) & (delta_bias*(arm_motor-previous_arm) > 0.)
        proposed_bias = torch.where(rate_blocked, self.integral_bias, proposed_bias)
        arm_motor = (nominal+proposed_bias).clamp(min=self.arm_low, max=self.arm_high)
        self.integral_bias.copy_((arm_motor-nominal).clamp(-.15, .15).detach())
        motor = torch.zeros_like(self.previous_motor)  # waist three targets remain physical zero.
        motor[:, self.arm_upper_ids] = arm_motor
        closure = (prior+action[:, 6:8]*self.grip_scale).clamp(0., 1.+self.grip_scale)
        carry_relaxation = (getattr(self.env.cfg, 'skill_name', '') == 'carry'
                            and bool(getattr(self.env.cfg, 'fast_carry_allow_grip_relaxation', False)))
        preload_floor = 1.-self.grip_scale if carry_relaxation else 1.
        closure = torch.where((prior >= .999) & ~allowed, closure.clamp_min(preload_floor), closure)
        closure_step = (closure-self.finger_closure_fraction).clamp(
            min=-self.finger_scalar_rate*self.dt, max=self.finger_scalar_rate*self.dt)
        filtered_closure = self.finger_closure_fraction+closure_step
        fingers = self.open_fingers[None] + filtered_closure[..., None]*(self.closed_fingers-self.open_fingers)[None]
        if self.place_release_enabled:
            fingers = self._place_release_fingers(fingers, closure, prior, allowed, targets)
            filtered_closure = torch.where(self.release_stage > 0, self.release_alpha, filtered_closure)
        motor[:, self.finger_upper_ids] = fingers
        motor = motor.clamp(min=self.upper_low, max=self.upper_high)
        delta = self.rate*self.dt
        motor = self.previous_motor+(motor-self.previous_motor).clamp(min=-delta, max=delta)
        # The scalar limiter already bounds every finger's angular velocity.
        # Applying the same rad/s limit independently a second time changes
        # the thumb/index sequence and destroys the intended grasp synergy.
        motor[:, self.finger_upper_ids] = fingers.clamp(
            min=self.upper_low[:, self.finger_upper_ids], max=self.upper_high[:, self.finger_upper_ids])
        motor = motor.clamp(min=self.upper_low, max=self.upper_high)
        command = torch.zeros((self.n, 35), device=self.device)
        command[:, :31] = (motor-self.offset)/self.scale
        lower = targets['lower_command_normalized'].clone()
        lower[:, :3] += action[:, 8:11]*self.velocity_scale
        lower[:, 3] += action[:, 11]*self.height_scale
        lower.clamp_(-1., 1.)
        walk_allowed = targets.get('walk_allowed', torch.zeros(self.n, dtype=torch.bool, device=self.device))
        if walk_allowed.shape != (self.n,) or walk_allowed.dtype != torch.bool:
            raise ValueError('walk_allowed must be bool[num_envs]')
        lower[~walk_allowed, :3] = 0.
        if self.carry_control_mode == 'object_feedback':
            lower = self._bounded_carry_lower(lower, walk_allowed, targets)
        command[:, 31:] = lower
        command = self.motor_domain.apply(command)
        self.previous_lower_velocity_physical.copy_(command[:, 31:34]*command.new_tensor((.35, .20, .60)))
        if not torch.isfinite(command).all():
            raise RuntimeError('Reject non-finite physical motor targets')
        executed_motor = command[:, :31]*self.scale+self.offset
        self.previous_motor.copy_(executed_motor.detach()); self.last_motor.copy_(executed_motor.detach())
        self._update_closed_preload(executed_motor)
        self.finger_closure_fraction.copy_(filtered_closure.detach())
        self._update_open_preload(executed_motor)
        self.last_nominal_arm.copy_(nominal.detach()); self.last_command.copy_(command.detach())
        self.last_policy_action.copy_(action.detach()); self.last_grasp_error.copy_(position_error.detach())
        self.last_orientation_error.copy_(angular_error.detach()); self.last_closure.copy_(closure.detach())
        self.last_palm_target_quat_world.copy_(target_quat.detach())
        self.last_raw_hand_target_world.copy_(requested.detach())
        self.last_filtered_hand_target_world.copy_(desired.detach())
        self.last_torque_blocked.copy_(torque_blocked); self.last_rate_blocked.copy_(rate_blocked)
        return command

    def summary(self):
        metadata = dict(self.metadata)
        metadata['current_skill'] = getattr(self.env.cfg, 'skill_name', '')
        metadata['carry_control_experiment_mode'] = self.carry_control_mode
        metadata['carry_grip_relaxation_enabled'] = (getattr(self.env.cfg, 'skill_name', '') == 'carry'
                                                    and bool(getattr(self.env.cfg, 'fast_carry_allow_grip_relaxation', False)))
        metadata['carry_base_twist_ff'] = dict(metadata['carry_base_twist_ff'], enabled=self.carry_control_mode == 'base_ff')
        metadata['carry_object_feedback'] = dict(metadata['carry_object_feedback'], enabled=self.carry_control_mode == 'object_feedback')
        return {'fast_controller': metadata, 'policy_domain': self.policy_domain.summary(),
                'motor_domain': self.motor_domain.summary(), 'simulation_state_writes': 0}
