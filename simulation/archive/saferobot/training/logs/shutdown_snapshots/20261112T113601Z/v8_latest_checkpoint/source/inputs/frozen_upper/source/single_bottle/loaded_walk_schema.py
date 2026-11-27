"""Independent loaded locomotion contract; incompatible with upper-only 151/8."""
from manipulation.joint_mapping import LEGS_12

SCHEMA_VERSION = 1
SCHEMA_KIND = "right_bottle_loaded_walk_v1"
ACTION_NAMES = LEGS_12  # Requested order is checked against native term names.
ACTION_DIM = 12
OBSERVATION_TERMS = ("base_lin_vel", "base_ang_vel", "gravity", "joint_pos", "joint_vel",
                     "physical_command", "previous_leg_residual", "payload")
OBSERVATION_DIMS = (3, 3, 3, 43, 43, 4, 12, 32)
OBSERVATION_DIM = sum(OBSERVATION_DIMS)
PAYLOAD_FEATURES = (("bottle_position_heading", 3), ("bottle_axis_heading", 3),
    ("bottle_linear_velocity_heading", 3), ("bottle_angular_velocity_heading", 3),
    ("grasp_error_heading", 3), ("bottle_in_palm_slip", 3),
    ("assigned_digit_normal_N_scaled0.1", 3), ("right_arm_effort_fraction", 7),
    ("compact", 1), ("upright", 1), ("table_supported", 1), ("lift_m", 1))
assert OBSERVATION_DIM == 143 and sum(n for _, n in PAYLOAD_FEATURES) == 32
RESIDUAL_BOUND_RAD = .10
RESIDUAL_SLEW_RAD_S = .50
RESIDUAL_BLEND_S = .50


def validate_contract(observation_dim, action_dim):
    if (observation_dim, action_dim) != (OBSERVATION_DIM, ACTION_DIM):
        raise ValueError(f"Loaded walking requires143 observations/12 leg actions, got{observation_dim}/{action_dim}; no upper-policy checkpoint conversion")
