"""Read actual PhysX bodies, deform visual skin, and report physical contacts.

This module never writes a rigid body pose, velocity, joint state or force.
Skin deformation is a render-only mapping of measured rigid-body motion.
The optional bounded jaw opening is a contact-triggered expression, not a
medical pain/injury inference or a source of physical human motion.
"""
from pathlib import Path
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent


def pose_matrix(position, quaternion_wxyz):
    from scipy.spatial.transform import Rotation
    q = np.asarray(quaternion_wxyz)
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    out[:3, 3] = position
    return out


class ReactiveHuman:
    def __init__(self, raw, metadata, visual_root):
        from pxr import Usd, UsdSkel
        self.raw = raw
        self.meta = metadata
        self.skin = json.loads((HERE/'ragdoll_skin_manifest.json').read_text())
        self.data = np.load(HERE/'ragdoll_skin_data.npz')
        self.names = self.skin['joint_names']
        self.parents = self.data['parent_indices']
        self.seated = self.data['seated_joint_matrices']
        self.body_specs = self.meta['bodies']
        self.body_names = list(self.body_specs)
        self.owners = self.meta['bone_owners']
        self.skin_world = np.asarray(self.meta['skin_matrix_world'], dtype=float)
        self.inv_skin_world = np.linalg.inv(self.skin_world)
        self.rest_body_inverse = {n: np.linalg.inv(np.asarray(b['rest_world_matrix']))
                                  for n, b in self.body_specs.items()}
        self.rest_joint_world = self.skin_world[None] @ self.seated
        self.sensors = {name: raw.scene['human_contact_'+name] for name in self.body_names}
        self.sensor_audit = {}
        for name, sensor in self.sensors.items():
            d = sensor.data
            shape = list(d.force_matrix_w.shape)
            if shape[:2] != [1, 1] or shape[-1] != 3 or shape[2] < 1 or len(sensor.body_names) != 1:
                raise RuntimeError('Invalid single-human-body contact filtering: '+name+str(shape))
            self.sensor_audit[name] = {'body_names': sensor.body_names,
                'body_prim_path': sensor.cfg.prim_path,
                'filter_patterns': sensor.cfg.filter_prim_paths_expr,
                'force_matrix_shape': shape, 'filter_count': sensor.contact_physx_view.filter_count,
                'sensor_count': sensor.contact_physx_view.sensor_count,
                'force_is_sampled_normal_vector_resultant': True}
        self.anim = next(UsdSkel.Animation(p) for p in Usd.PrimRange(raw.scene.stage.GetPrimAtPath(visual_root))
                         if p.IsA(UsdSkel.Animation))
        self.anim.GetJointsAttr().Set(self.skin['usd_joint_paths'])
        self.first_contact = None
        self.peak_sampled_force = 0.
        self.initial_positions = None
        self.state = {}
        self.current_joint_local = self.seated.copy()
        self.jaw_angle = 0.
        self.chair_sensor = raw.scene['human_chair_contact']

    def after_physics(self):
        time = float(self.raw.common_step_counter*self.raw.step_dt)
        records, current = {}, {}
        max_force = 0.
        for name, sensor in self.sensors.items():
            d = sensor.data
            pos = d.pos_w[0, 0].detach().cpu().numpy().copy()
            quat = d.quat_w[0, 0].detach().cpu().numpy().copy()
            body = pose_matrix(pos, quat)
            current[name] = body
            normal = d.force_matrix_w[0, 0].detach().cpu().numpy().copy()
            # Each filter resolves one explicit physical robot body. Contact
            # vectors on that pair can still cancel; the sampled resultant is
            # neither an all-contact peak force nor an injury metric.
            norms = np.linalg.norm(normal, axis=-1)
            peak = float(norms.max(initial=0.))
            max_force = max(max_force, peak)
            v = sensor.body_physx_view.get_velocities()[0].detach().cpu().numpy().copy()
            records[name] = {'position_w_m': pos.tolist(), 'quaternion_wxyz': quat.tolist(),
                             'velocity_linear_angular': v.tolist(),
                             'robot_normal_forces_w_N': normal.tolist(),
                             'sampled_robot_normal_force_max_N': peak,
                             'net_normal_force_w_N': d.net_forces_w[0, 0].detach().cpu().tolist()}
        if self.first_contact is None and max_force > 5.:
            self.first_contact = time
        self.peak_sampled_force = max(self.peak_sampled_force, max_force)
        if self.initial_positions is None:
            self.initial_positions = {n: x[:3, 3].copy() for n, x in current.items()}
        moved = {n: float(np.linalg.norm(current[n][:3, 3]-self.initial_positions[n])) for n in current}
        delta = {n: x @ self.rest_body_inverse[n] for n, x in current.items()}
        joints_w = np.stack([delta[self.owners[n]] @ rest
                             for n, rest in zip(self.names, self.rest_joint_world)])
        joints_s = self.inv_skin_world[None] @ joints_w
        local = np.stack([joints_s[i] if p < 0 else np.linalg.inv(joints_s[p]) @ joints_s[i]
                          for i, p in enumerate(self.parents)])
        # A modest, smooth jaw response is visual expression only. It starts
        # after measured contact, never before an expected scripted collision.
        age = time-self.first_contact if self.first_contact is not None else -1.
        self.jaw_angle = math.radians(6.)*math.sin(math.pi*age/1.2)**2 if 0. <= age <= 1.2 else 0.
        if self.jaw_angle:
            from scipy.spatial.transform import Rotation
            j = self.names.index('JawRoot')
            # Rotation axis is the character's anatomical left-right axis,
            # expressed in this joint's seated local frame.
            axis = self.seated[j, :3, :3].T @ np.array([1., 0., 0.])
            local[j, :3, :3] = local[j, :3, :3] @ Rotation.from_rotvec(axis*self.jaw_angle).as_matrix()
        self.current_joint_local = local
        orientations = {}
        up_tilts = {}
        for name in current:
            rest_up = np.asarray(self.body_specs[name]['rest_world_matrix'])[:3, :3] @ np.array([0., 0., 1.])
            now_up = current[name][:3, :3] @ np.array([0., 0., 1.])
            orientations[name] = math.degrees(math.acos(float(np.clip(rest_up @ now_up, -1., 1.))))
            anatomical_up = delta[name][:3, :3] @ np.array([0., 0., 1.])
            up_tilts[name] = math.degrees(math.acos(float(np.clip(anatomical_up[2], -1., 1.))))
        cd = self.chair_sensor.data
        chair = {'position_w_m': cd.pos_w[0, 0].detach().cpu().tolist(),
                 'quaternion_wxyz': cd.quat_w[0, 0].detach().cpu().tolist(),
                 'velocity_linear_angular': self.chair_sensor.body_physx_view.get_velocities()[0].detach().cpu().tolist(),
                 'human_normal_forces_w_N': cd.force_matrix_w[0, 0].detach().cpu().tolist()}
        self.state = {'time_s': time, 'first_measured_robot_contact_s': self.first_contact,
                      'contact_event_threshold_N': 5.,
                      'peak_sampled_robot_normal_force_N': self.peak_sampled_force,
                      'sampled_robot_normal_force_N': max_force,
                      'body_displacement_from_first_sample_m': moved,
                      'body_axis_tilt_from_rest_deg': orientations, 'bodies': records,
                      'anatomical_up_tilt_from_rest_deg': up_tilts,
                      'dynamic_chair': chair,
                      'jaw_expression_degrees': math.degrees(self.jaw_angle),
                      'jaw_expression_is_visual_only_not_injury_or_pain_estimate': True,
                      'physical_motion_source': 'Free dynamic bodies, finite mass, real joint drives/limits and contacts'}
        return self.state

    def update_visual_skin(self):
        from pxr import Gf, Vt, UsdSkel
        mats = Vt.Matrix4dArray([Gf.Matrix4d(x.T.tolist()) for x in self.current_joint_local])
        translations, rotations, scales = UsdSkel.DecomposeTransforms(mats)
        self.anim.GetTranslationsAttr().Set(translations)
        self.anim.GetRotationsAttr().Set(rotations)
        self.anim.GetScalesAttr().Set(scales)

    def physical_snapshot(self):
        return {name: (sensor.body_physx_view.get_transforms().clone(),
                       sensor.body_physx_view.get_velocities().clone())
                for name, sensor in self.sensors.items()}

    def assert_visual_did_not_move_physics(self, before):
        import torch
        after = self.physical_snapshot()
        for name in before:
            if any(not torch.equal(a, b) for a, b in zip(before[name], after[name])):
                raise RuntimeError('Visual skin update altered physical human: '+name)
