"""Versioned policy interface; no dual-bottle checkpoint compatibility implied."""
from manipulation.joint_mapping import ARM_SUFFIXES, FINGER_SUFFIXES

ACTION_NAMES = ("right_dx", "right_dy", "right_dz", "right_rx", "right_ry", "right_rz",
                "right_grip", "right_index_middle_balance")
LEFT_REST_ARM = (0., .20, .10, 1.30, 0., 0., 0.)
LEFT_REST_FINGERS = (0., 1., .3, 0., 0., 0., 0.)
RIGHT_CLOSED = (0., -1.0471965, -.85, .48, .90, .48, .90)
# Kinematic posture preference only. It is never written as a held reset.
RIGHT_COMPACT_POSTURE = (-.751419689, -.526188202, -.561814835, -.494497307,
                         .249652913, 1.379615861, .325833186)
OBSERVATION_TERMS = ("base_lin_vel", "base_ang_vel", "gravity", "joint_pos", "joint_vel", "task", "actions")
OBSERVATION_DIMS = (3, 3, 3, 43, 43, 48, 8)
OBSERVATION_DIM = sum(OBSERVATION_DIMS)
TASK_FEATURES = (("bottle_position_heading", 3), ("bottle_axis_heading", 3),
                 ("bottle_linear_velocity_heading", 3), ("bottle_angular_velocity_heading", 3),
                 ("grasp_error_heading", 3), ("palm_orientation_error_heading", 3),
                 ("assigned_digit_normal_N", 3), ("table_normal_z_N", 1), ("lift_m", 1),
                 ("bottle_in_palm_displacement_m", 3), ("phase_one_hot", 6),
                 ("route_delta_heading_xy", 2), ("route_yaw_sincos", 2),
                 ("grasp_upright_compact_walk_flags", 4), ("right_arm_effort_fraction", 7),
                 ("bottle_angular_speed", 1))
assert sum(d for _, d in TASK_FEATURES) == 48

