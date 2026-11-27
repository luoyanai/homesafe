"""Pure strict serialization of the six-field controller configuration contract.

Metadata without controller_configuration predates this contract and is an
exact no-op. Present dictionaries must contain all six fields and no others.
"""
import math

FIELDS = frozenset(('physics_substeps', 'position_first_support', 'support_body_target_x',
                    'chair_max_joint_velocity', 'physics_dt_s', 'decimation'))


def validate_controller_configuration(value):
    if not isinstance(value, dict) or set(value) != FIELDS:
        raise ValueError('controller_configuration requires exactly the six known fields')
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
    return validate_controller_configuration(dict(
        physics_substeps=cfg.decimation, position_first_support=cfg.position_first_support,
        support_body_target_x=cfg.support_body_target_x,
        chair_max_joint_velocity=cfg.chair_joint_velocity_limit_rad_s,
        physics_dt_s=cfg.sim.dt, decimation=cfg.decimation))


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
    return True
