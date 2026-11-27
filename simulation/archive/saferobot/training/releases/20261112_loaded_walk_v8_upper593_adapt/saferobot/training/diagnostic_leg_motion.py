"""Passive per-control-frame leg measurements; imports no Isaac or task code."""
from __future__ import annotations


LEG_JOINT_NAMES = tuple(side + '_' + joint + '_joint'
    for side in ('left', 'right')
    for joint in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll'))
FOOT_BODY_NAMES = ('left_ankle_roll_link', 'right_ankle_roll_link')


class LegMotionTelemetry:
    """Copy physical buffers only; no sensors, actor calls or state writes."""

    def __init__(self, raw):
        self.raw, self.robot = raw, raw.scene['robot']
        names = list(self.robot.joint_names)
        if any(name not in names for name in LEG_JOINT_NAMES):
            raise ValueError('Leg motion diagnostic requires all 12 named leg joints')
        self.joint_ids = [names.index(name) for name in LEG_JOINT_NAMES]
        bodies = list(self.robot.body_names)
        self.foot_ids = [bodies.index(name) if name in bodies else None for name in FOOT_BODY_NAMES]
        self.contact_sources = [None, None]
        for sensor_name, sensor in raw.scene.sensors.items():
            sensor_bodies = list(getattr(sensor, 'body_names', []))
            for foot, name in enumerate(FOOT_BODY_NAMES):
                if self.contact_sources[foot] is None and name in sensor_bodies:
                    self.contact_sources[foot] = (sensor_name, sensor_bodies.index(name))

    def metadata(self):
        return {'enabled': True, 'passive': True,
            'timing': 'Every post-physics control step before automatic reset; no video stride or progress decimation',
            'control_dt_s': float(self.raw.step_dt), 'sample_rate_hz': 1. / self.raw.step_dt,
            'trace': 'physical_trace.jsonl -> leg_motion_diagnostic',
            'joint_order': list(LEG_JOINT_NAMES), 'native_joint_indices': self.joint_ids,
            'foot_order': list(FOOT_BODY_NAMES), 'native_foot_body_indices': self.foot_ids,
            'existing_foot_contact_sources': self.contact_sources,
            'field_shapes': {'q_rad': ['num_envs', 12], 'qdot_rad_s': ['num_envs', 12],
                'target_rad': ['num_envs', 12], 'applied_effort_Nm': ['num_envs', 12],
                'computed_effort_Nm': ['num_envs', 12], 'effort_limit_Nm': ['num_envs', 12],
                'foot_position_world_m': ['num_envs', 2, 3],
                'foot_orientation_world_wxyz': ['num_envs', 2, 4],
                'foot_linear_velocity_world_m_s': ['num_envs', 2, 3],
                'foot_angular_velocity_world_rad_s': ['num_envs', 2, 3],
                'foot_contact_force_world_N': ['num_envs', 2, 3],
                'foot_contact_above_1N': ['num_envs', 2]},
            'meaning': {'q_rad': 'Measured articulation joint positions',
                'qdot_rad_s': 'Measured articulation joint velocities',
                'target_rad': 'Articulation joint position targets used by motors',
                'applied_effort_Nm': 'Reported applied actuator joint torque',
                'computed_effort_Nm': 'Reported actuator torque before effort clipping',
                'effort_limit_Nm': 'Articulation joint effort limit',
                'feet': 'Actual ankle-link world pose/velocity; each field declares link or COM fallback',
                'foot_contact': 'Existing sensor net world force only; threshold norm>1N, not a newly added sensor or sole slip measurement'},
            'missing_fields': 'null means unavailable; partial missing foot slots contain null and availability explains them',
            'scope': 'No new sensors/collision objects, no control or physics changes; full-rate trace avoids frame sampling aliasing'}

    def sample(self, sensor_records):
        import torch
        data = self.robot.data
        out = {'availability': {'foot_bodies': [name if index is not None else 'missing body: ' + name
            for name, index in zip(FOOT_BODY_NAMES, self.foot_ids)]}}
        for key, attr in (('q_rad', 'joint_pos'), ('qdot_rad_s', 'joint_vel'),
                ('target_rad', 'joint_pos_target'), ('applied_effort_Nm', 'applied_torque'),
                ('computed_effort_Nm', 'computed_torque'), ('effort_limit_Nm', 'joint_effort_limits')):
            value = getattr(data, attr, None)
            out[key] = None if value is None else value.detach().clone().cpu().expand(self.raw.num_envs, -1)[:, self.joint_ids].clone()
            out['availability'][key] = attr if value is not None else 'missing articulation field: ' + attr
        for key, preferred, fallback, width in (
                ('foot_position_world_m', 'body_link_pos_w', 'body_pos_w', 3),
                ('foot_orientation_world_wxyz', 'body_link_quat_w', 'body_quat_w', 4),
                ('foot_linear_velocity_world_m_s', 'body_link_lin_vel_w', 'body_lin_vel_w', 3),
                ('foot_angular_velocity_world_rad_s', 'body_link_ang_vel_w', 'body_ang_vel_w', 3)):
            value = getattr(data, preferred, None)
            source = preferred
            if value is None:
                value = getattr(data, fallback, None); source = fallback
            out['availability'][key] = source if value is not None else 'missing articulation field'
            if value is None or all(index is None for index in self.foot_ids):
                out[key] = None
            else:
                feet = torch.full((self.raw.num_envs, 2, width), float('nan'))
                for foot, index in enumerate(self.foot_ids):
                    if index is not None:
                        feet[:, foot] = value[:, index].detach().clone().cpu()
                out[key] = feet
        out['foot_velocity_reference'] = ('world ankle-link actor-origin linear velocity'
            if out['availability']['foot_linear_velocity_world_m_s'] == 'body_link_lin_vel_w'
            else 'world body COM linear velocity fallback; link-origin velocity unavailable')
        forces = torch.full((self.raw.num_envs, 2, 3), float('nan'))
        contact = [[None, None] for _ in range(self.raw.num_envs)]
        available = []
        for foot, source in enumerate(self.contact_sources):
            force = None if source is None else sensor_records.get(source[0], {}).get('net_forces_w')
            if force is None:
                available.append('missing existing ankle contact sensor/net_forces_w')
                continue
            forces[:, foot] = force[:, source[1]].detach().clone().cpu()
            for env, flag in enumerate(forces[:, foot].norm(dim=-1) > 1.):
                contact[env][foot] = bool(flag) if bool(torch.isfinite(forces[env, foot]).all()) else None
            available.append({'sensor': source[0], 'body_index': source[1]})
        out['availability']['foot_contact'] = available
        out['foot_contact_force_world_N'] = forces if any(source is not None for source in self.contact_sources) and any(isinstance(item, dict) for item in available) else None
        out['foot_contact_above_1N'] = contact
        return out
