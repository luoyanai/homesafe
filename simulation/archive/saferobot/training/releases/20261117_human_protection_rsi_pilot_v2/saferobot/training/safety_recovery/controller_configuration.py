"""Pure strict serialization of the six-field controller configuration contract.

Metadata without controller_configuration predates this contract and is an
exact no-op. Present dictionaries must contain all six fields and no others.
"""
import math

FIELDS = frozenset(('physics_substeps', 'position_first_support', 'support_body_target_x',
                    'chair_max_joint_velocity', 'physics_dt_s', 'decimation'))


def validate_controller_configuration(value):
    optional={'support_frame_alignment','preserve_agile_nominal','recovery_feedback','bounded_arm_reference','recovery_time_limit_s','humanlike_support_orientation','smooth_support_release','adaptive_support_recovery','support_stand_hold'}
    if not isinstance(value, dict) or not FIELDS <= set(value) or not set(value) <= FIELDS | optional:
        raise ValueError('controller_configuration requires six legacy fields and optional support_frame_alignment')
    if 'support_frame_alignment' in value and type(value['support_frame_alignment']) is not bool:
        raise ValueError('support_frame_alignment must be boolean')
    if 'preserve_agile_nominal' in value and type(value['preserve_agile_nominal']) is not bool:
        raise ValueError('preserve_agile_nominal must be boolean')
    if 'recovery_feedback' in value and type(value['recovery_feedback']) is not bool:
        raise ValueError('recovery_feedback must be boolean')
    if 'bounded_arm_reference' in value and type(value['bounded_arm_reference']) is not bool:
        raise ValueError('bounded_arm_reference must be boolean')
    if 'humanlike_support_orientation' in value and type(value['humanlike_support_orientation']) is not bool:
        raise ValueError('humanlike_support_orientation must be boolean')
    if 'smooth_support_release' in value and type(value['smooth_support_release']) is not bool:
        raise ValueError('smooth_support_release must be boolean')
    if 'adaptive_support_recovery' in value and type(value['adaptive_support_recovery']) is not bool:
        raise ValueError('adaptive_support_recovery must be boolean')
    if value.get('adaptive_support_recovery') and not value.get('smooth_support_release'):
        raise ValueError('adaptive_support_recovery requires smooth_support_release')
    if 'support_stand_hold' in value and type(value['support_stand_hold']) is not bool:
        raise ValueError('support_stand_hold must be boolean')
    if value.get('support_stand_hold') and not value.get('adaptive_support_recovery'):
        raise ValueError('support_stand_hold requires adaptive_support_recovery')
    if value.get('smooth_support_release') and not value.get('recovery_feedback'):
        raise ValueError('smooth_support_release requires recovery_feedback')
    if value.get('smooth_support_release') and not value.get('bounded_arm_reference'):
        raise ValueError('smooth_support_release requires bounded_arm_reference')
    if 'recovery_time_limit_s' in value and (type(value['recovery_time_limit_s']) not in (float,int) or not 12<=value['recovery_time_limit_s']<=30):
        raise ValueError('recovery_time_limit_s must be in[12,30]')
    steps = value['physics_substeps']
    if type(steps) is not int or steps not in (4, 8):
        raise ValueError('physics_substeps must be4 or8')
    if type(value['decimation']) is not int or value['decimation'] != steps:
        raise ValueError('decimation must equal physics_substeps')
    if type(value['position_first_support']) is not bool:
        raise ValueError('position_first_support must be boolean')
    def finite_number(x):
        return type(x) in (int, float) and math.isfinite(x)
    x = value['support_body_target_x']
    if not finite_number(x) or not -.8 <= x <= 3.8:
        raise ValueError('support_body_target_x outside finite task domain')
    cap = value['chair_max_joint_velocity']
    if cap is not None and (not finite_number(cap) or not 0 < cap <= 1000):
        raise ValueError('chair velocity must be None or finite(0,1000]rad/s')
    dt = value['physics_dt_s']
    if not finite_number(dt) or not math.isclose(dt, .02 / steps, rel_tol=0., abs_tol=1e-12):
        raise ValueError('physics dt/decimation must preserve .02s control period')
    return dict(value)


def serialize_controller_configuration(cfg):
    value=dict(
        physics_substeps=cfg.decimation, position_first_support=cfg.position_first_support,
        support_body_target_x=cfg.support_body_target_x,
        chair_max_joint_velocity=cfg.chair_joint_velocity_limit_rad_s,
        physics_dt_s=cfg.sim.dt, decimation=cfg.decimation)
    if getattr(cfg,'support_frame_alignment',False):value['support_frame_alignment']=True
    if getattr(cfg,'preserve_agile_nominal',False):value['preserve_agile_nominal']=True
    if getattr(cfg,'recovery_feedback',False):value['recovery_feedback']=True
    if getattr(cfg,'recovery_feedback',False):value['recovery_time_limit_s']=cfg.recovery_time_limit_s
    if getattr(cfg,'bounded_arm_reference',False):value['bounded_arm_reference']=True
    if getattr(cfg,'humanlike_support_orientation',False):value['humanlike_support_orientation']=True
    if getattr(cfg,'smooth_support_release',False):value['smooth_support_release']=True
    if getattr(cfg,'adaptive_support_recovery',False):value['adaptive_support_recovery']=True
    if getattr(cfg,'support_stand_hold',False):value['support_stand_hold']=True
    return validate_controller_configuration(value)


def restore_controller_configuration(cfg, metadata):
    if 'controller_configuration' not in metadata:
        return False
    value = validate_controller_configuration(metadata['controller_configuration'])
    # Validate fully before authoring any cfg value.
    cfg.decimation = value['decimation']
    cfg.sim.dt = value['physics_dt_s']
    cfg.sim.render_interval = value['physics_substeps']
    cfg.position_first_support = value['position_first_support']
    cfg.support_body_target_x = value['support_body_target_x']
    cfg.chair_joint_velocity_limit_rad_s = value['chair_max_joint_velocity']
    cfg.support_frame_alignment = value.get('support_frame_alignment',False)
    cfg.preserve_agile_nominal = value.get('preserve_agile_nominal',False)
    cfg.recovery_feedback = value.get('recovery_feedback',False)
    if 'recovery_time_limit_s' in value:cfg.recovery_time_limit_s=value['recovery_time_limit_s']
    cfg.bounded_arm_reference = value.get('bounded_arm_reference',False)
    cfg.humanlike_support_orientation = value.get('humanlike_support_orientation',False)
    cfg.smooth_support_release = value.get('smooth_support_release',False)
    cfg.adaptive_support_recovery = value.get('adaptive_support_recovery',False)
    cfg.support_stand_hold = value.get('support_stand_hold',False)
    return True
