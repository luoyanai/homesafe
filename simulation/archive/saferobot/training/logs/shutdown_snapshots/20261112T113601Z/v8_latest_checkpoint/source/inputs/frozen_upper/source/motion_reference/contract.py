"""Generation-side full-clip schema shared with the vectorized tracking loader."""
SCHEMA_VERSION=1
FPS=50.
PHASE_NAMES=('approach','grasp','lift','carry','place','release')
REQUIRED_KEYS=('fps','joint_names','joint_pos','joint_vel','root_state_local','root_pos','root_quat_wxyz',
               'bottle_states_local','bottle_pos','bottle_quat_wxyz','phase','upper_motor_targets',
               'upper_joint_names','segment_source')
