"""Bounded physical attention/receiving posture for the existing seated ragdoll.

Only existing D6 DriveAPI targetPosition attributes are written, after an explicit
final-turn gate and measured proximity. No rigid-body pose, velocity, joint state,
root force, visual skin, physics gains, limits or torque caps are changed.
"""
from __future__ import annotations
import math
import numpy as np

# Character Z is upright; joint frames were authored in character XYZ.
SPEC = {
    'abdomen:rotZ': {'yaw_fraction': 8./55., 'max_deg': 8., 'rate': 8., 'acceleration': 16.},
    'chest:rotZ': {'yaw_fraction': 12./55., 'max_deg': 12., 'rate': 8., 'acceleration': 16.},
    'head:rotZ': {'yaw_fraction': 35./55., 'max_deg': 35., 'rate': 15., 'acceleration': 30.},
    'L_upperarm:rotZ': {'yaw_fraction': 4./55., 'max_deg': 4., 'rate': 5., 'acceleration': 10.},
    'R_upperarm:rotZ': {'yaw_fraction': 4./55., 'max_deg': 4., 'rate': 5., 'acceleration': 10.},
    'R_upperarm:rotY': {'receiving_deg': 30., 'max_deg': 30., 'rate': 10., 'acceleration': 20.},
    'R_forearm:rotX': {'receiving_deg': -8., 'max_deg': 8., 'rate': 4., 'acceleration': 8.},
}
SETTINGS = {'settling_seconds': 5., 'activation_distance_m': 1.15,
            'maximum_attention_yaw_deg': 55., 'ease_in_seconds': 1.5,
            'contact_freeze_threshold_N': 5., 'body_tilt_freeze_deg': 15.,
            'maximum_settled_absolute_tilt_deg': 40., 'absolute_disaster_tilt_deg': 45.,
            'settled_linear_speed_m_s': .15, 'settled_angular_speed_rad_s': .5}


def array(value):
    return np.asarray(value.detach().cpu() if hasattr(value, 'detach') else value, dtype=float)


def rotation_xyzw(q):
    x, y, z, w = np.asarray(q, dtype=float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def slew(position, velocity, goal, dt, rate, acceleration):
    """Rate/acceleration-bounded target motion, with no endpoint overshoot."""
    error = goal-position
    wanted = float(np.clip(error/.2, -rate, rate))
    velocity += float(np.clip(wanted-velocity, -acceleration*dt, acceleration*dt))
    step = velocity*dt
    if error*step >= 0. and abs(step) >= abs(error):
        return float(goal), 0.
    return float(position+step), float(velocity)


class HumanTurn:
    """Call before_physics once per control/physics tick, before sim.step.

    Construct after native sensors/ReactiveHuman initialize. `allow_attention`
    defaults False. The caller permits activation only in its measured final
    turn region, e.g. phase>=4 AND robot X>1.55 AND robot Y<.55. Once activated,
    attention is latched; contact/tilt freezes further target changes. Continue
    ReactiveHuman.after_physics and its existing native-body skinning normally.
    """
    def __init__(self, raw, human, env_prefix='/World/envs/env_0'):
        from pxr import UsdPhysics
        self.raw, self.human, self.meta = raw, human, human.meta
        self.attrs, self.binding_audit = {}, {}
        self.targets, self.velocities = {}, {}
        self.activation_time = self.freeze_time = None
        self.activation_body_rotations = None
        self.current_body_rotations = {}
        self.freeze_reason = None
        self.last_time = None
        self.last_status = {'state': 'waiting', 'drive_attribute_sets': 0}
        self.attribute_sets = 0
        self.rest_forward = np.asarray(self.meta['skin_matrix_world'])[:3, :3] @ np.array([0., -1., 0.])
        self.rest_pelvis = np.asarray(self.meta['bodies']['pelvis']['rest_world_matrix'])[:3, :3]
        for key, spec in SPEC.items():
            name, axis = key.split(':'); joint = self.meta['joints'][name]
            path = env_prefix+joint['path']
            prim = raw.scene.stage.GetPrimAtPath(path)
            drive = UsdPhysics.DriveAPI.Get(prim, axis)
            attr = drive.GetTargetPositionAttr()
            if not prim or not drive or not attr or attr.Get() is None:
                raise ValueError('Existing physical attention drive is missing: '+path+' '+axis)
            original = joint['drives'][axis]
            kp, kd, cap = (float(drive.GetStiffnessAttr().Get()), float(drive.GetDampingAttr().Get()),
                           float(drive.GetMaxForceAttr().Get()))
            if (drive.GetTypeAttr().Get() != 'force' or
                abs(kp-original['USD_kp_Nm_per_deg']) > 1.e-5 or
                abs(kd-original['USD_kd_Nms_per_deg']) > 1.e-5 or
                abs(cap-original['max_torque_per_axis_Nm']) > 1.e-5):
                raise ValueError('Attention requires original bounded human drive parameters: '+key)
            initial = float(attr.Get())
            if abs(initial) > 1.e-5:
                raise ValueError('Attention controller requires untouched seated targets: '+key)
            limits = original['limits_deg']
            if -spec['max_deg'] < limits[0] or spec['max_deg'] > limits[1]:
                raise ValueError('Attention target envelope exceeds original joint limits: '+key)
            self.attrs[key] = attr
            self.targets[key], self.velocities[key] = initial, 0.
            self.binding_audit[key] = {'joint_path': path, 'attribute': attr.GetName(),
                'initial_target_deg': initial, 'limits_deg': limits, 'USD_kp_Nm_per_deg': kp,
                'USD_kd_Nms_per_deg': kd, 'max_torque_Nm': cap,
                'gain_limit_or_cap_writes': False}
        # Constructor intentionally performs no Set, including no zero writes.

    def _measure(self):
        pelvis = self.human.sensors['pelvis'].body_physx_view
        transform = array(pelvis.get_transforms()[0])
        forward = rotation_xyzw(transform[3:7]) @ self.rest_pelvis.T @ self.rest_forward
        robot = array(self.raw.scene['robot'].data.root_pos_w[0])
        direction = robot[:2]-transform[:2]
        distance = float(np.linalg.norm(direction))
        if distance < .05:
            bearing = 0.
        else:
            a = forward[:2]/max(1.e-9, np.linalg.norm(forward[:2])); b = direction/distance
            bearing = math.degrees(math.atan2(a[0]*b[1]-a[1]*b[0], float(a@b)))
        linear, angular = [], []
        for name in ('pelvis', 'abdomen', 'chest', 'head'):
            velocity = array(self.human.sensors[name].body_physx_view.get_velocities()[0])
            linear.append(float(np.linalg.norm(velocity[:3])))
            angular.append(float(np.linalg.norm(velocity[3:])))
        response = self.human.state
        contact = float(response.get('sampled_robot_normal_force_N', 0.))
        absolute_tilts, relative_tilts, anatomical_up_vectors = {}, {}, {}
        for name in ('pelvis', 'abdomen', 'chest'):
            pose = array(self.human.sensors[name].body_physx_view.get_transforms()[0])
            current = rotation_xyzw(pose[3:7]); self.current_body_rotations[name] = current
            rest = np.asarray(self.meta['bodies'][name]['rest_world_matrix'])[:3, :3]
            delta = current @ rest.T
            up = delta @ np.array([0., 0., 1.]); anatomical_up_vectors[name] = up.tolist()
            absolute_tilts[name] = math.degrees(math.acos(float(np.clip(up[2], -1., 1.))))
            if self.activation_body_rotations is not None:
                baseline_delta = self.activation_body_rotations[name] @ rest.T
                baseline_tilt = math.degrees(math.acos(float(np.clip(baseline_delta[2, 2], -1., 1.))))
                # Compare actual anatomical inclination to its settled baseline,
                # not full orientation angle: deliberate yaw is unrestricted.
                relative_tilts[name] = abs(absolute_tilts[name]-baseline_tilt)
        tilt = max(absolute_tilts.values())
        relative_tilt = max(relative_tilts.values(), default=0.)
        return {'robot_position_w_m': robot.tolist(), 'robot_to_pelvis_xy_distance_m': distance,
                'bearing_from_actual_pelvis_deg': bearing, 'sampled_robot_contact_N': contact,
                'body_up_tilt_max_deg': tilt, 'body_absolute_up_tilt_deg': absolute_tilts, 'anatomical_up_vectors_world': anatomical_up_vectors,
                'body_tilt_from_activation_max_deg': relative_tilt,
                'body_tilt_from_activation_deg': relative_tilts,
                'settling_max_linear_speed_m_s': max(linear),
                'settling_max_angular_speed_rad_s': max(angular)}

    def before_physics(self, allow_attention=False):
        time = float(self.raw.common_step_counter*self.raw.step_dt)
        if self.last_time is not None and time == self.last_time:
            return dict(self.last_status)
        if self.last_time is not None and time < self.last_time:
            raise RuntimeError('Human attention cannot cross a task reset')
        dt = float(self.raw.step_dt) if self.last_time is None else time-self.last_time
        self.last_time = time
        measured = self._measure()
        danger = ('measured_robot_contact' if measured['sampled_robot_contact_N'] > SETTINGS['contact_freeze_threshold_N']
                  else 'measured_absolute_disaster_tilt' if measured['body_up_tilt_max_deg'] >= SETTINGS['absolute_disaster_tilt_deg'] else
                  'measured_tilt_from_settled_activation_pose' if measured['body_tilt_from_activation_max_deg'] > SETTINGS['body_tilt_freeze_deg'] else None)
        if self.freeze_time is None and danger and (self.activation_time is not None or danger == 'measured_robot_contact'):
            self.freeze_time, self.freeze_reason = time, danger
            self.velocities = {key: 0. for key in self.velocities}
        if self.activation_time is None and self.freeze_time is None:
            settled = (time >= SETTINGS['settling_seconds'] and
                       measured['settling_max_linear_speed_m_s'] <= SETTINGS['settled_linear_speed_m_s'] and
                       measured['settling_max_angular_speed_rad_s'] <= SETTINGS['settled_angular_speed_rad_s'] and
                       measured['body_up_tilt_max_deg'] < SETTINGS['maximum_settled_absolute_tilt_deg'])
            if allow_attention and settled and measured['robot_to_pelvis_xy_distance_m'] <= SETTINGS['activation_distance_m']:
                self.activation_time = time
                self.activation_body_rotations = {n: r.copy() for n, r in self.current_body_rotations.items()}
        state = 'frozen_after_contact_or_tilt' if self.freeze_time is not None else 'active' if self.activation_time is not None else 'waiting'
        if state == 'active':
            if not 0. < dt <= .1:
                raise ValueError('Call attention once per native control/physics tick (dt<=0.1s)')
            age = max(0., time-self.activation_time)
            u = float(np.clip(age/SETTINGS['ease_in_seconds'], 0., 1.))
            envelope = u*u*u*(10.+u*(-15.+6.*u))
            yaw = float(np.clip(measured['bearing_from_actual_pelvis_deg'], -55., 55.))
            # The character's right is local -X: toward canonical +Y in this room.
            receiving = float(np.clip(-measured['bearing_from_actual_pelvis_deg']/20., 0., 1.))
            for key, spec in SPEC.items():
                goal = envelope*(yaw*spec['yaw_fraction'] if 'yaw_fraction' in spec else spec['receiving_deg']*receiving)
                goal = float(np.clip(goal, -spec['max_deg'], spec['max_deg']))
                angle, speed = slew(self.targets[key], self.velocities[key], goal, dt, spec['rate'], spec['acceleration'])
                self.velocities[key] = speed
                # No Set while waiting or frozen, and no repeated unchanged Set.
                if abs(angle-self.targets[key]) > 1.e-8:
                    self.attrs[key].Set(angle)
                    self.targets[key] = angle
                    self.attribute_sets += 1
        self.last_status = {'state': state, 'time_s': time, 'activation_time_s': self.activation_time,
            'freeze_time_s': self.freeze_time, 'freeze_reason': self.freeze_reason,
            'activation_body_rotations_world': ({n: r.tolist() for n, r in self.activation_body_rotations.items()} if self.activation_body_rotations is not None else None),
            'allow_attention_gate': bool(allow_attention), 'targets_deg': dict(self.targets),
            'target_rates_deg_s': dict(self.velocities), 'drive_attribute_sets': self.attribute_sets,
            'measurements': measured, 'physical_interface': 'existing finite D6 drive targets only',
            'body_pose_velocity_force_or_visual_writes': False,
            'contact_or_displacement_is_not_guaranteed': True}
        return dict(self.last_status)


def self_test():
    """CPU/in-memory USD check only; never opens Kit or writes existing assets."""
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from pxr import Usd, Sdf, Gf
    here = Path(__file__).resolve().parent
    meta = json.loads((here.parent/'seated_delivery_v3_reactive/human_runtime_metadata.json').read_text())
    stage = Usd.Stage.Open(str(here.parent/'seated_delivery_v3_reactive/reactive_human.usda'))
    session = Sdf.Layer.CreateAnonymous(); stage = Usd.Stage.Open(stage.GetRootLayer(), session)
    stage.SetEditTarget(session)
    sensors = {}
    for name, body in meta['bodies'].items():
        matrix = np.asarray(body['rest_world_matrix']).copy()
        a=math.radians(18.505659); lean=np.array([[1.,0.,0.],[0.,math.cos(a),-math.sin(a)],[0.,math.sin(a),math.cos(a)]])
        matrix[:3,:3]=lean@matrix[:3,:3]
        q = Gf.Matrix4d(matrix.T.tolist()).ExtractRotationQuat()
        transform = np.r_[matrix[:3, 3], list(q.GetImaginary()), q.GetReal()]
        view=SimpleNamespace(transform=transform)
        view.get_transforms=lambda v=view: np.array([v.transform])
        view.get_velocities=lambda: np.zeros((1,6))
        sensors[name] = SimpleNamespace(body_physx_view=view)
    pelvis = np.asarray(meta['bodies']['pelvis']['rest_world_matrix'])[:3, 3]
    robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=np.array([pelvis+np.array([0., .7, 0.])])) )
    class Scene:
        def __getitem__(self,key):return robot
    scene=Scene();scene.stage=stage
    human=SimpleNamespace(meta=meta,sensors=sensors,state={})
    raw=SimpleNamespace(scene=scene,common_step_counter=0,step_dt=.02)
    turn=HumanTurn(raw,human,env_prefix='')
    before=session.ExportToString()
    for tick in range(0,1000):
        raw.common_step_counter=tick;turn.before_physics(allow_attention=False)
    assert turn.attribute_sets==0 and session.ExportToString()==before
    for tick in range(1000,1400):
        raw.common_step_counter=tick;turn.before_physics(allow_attention=True)
    assert turn.attribute_sets>0
    assert 18.4 < turn.last_status['measurements']['body_up_tilt_max_deg'] < 18.6
    assert turn.last_status['measurements']['body_tilt_from_activation_max_deg'] < 1.e-4
    assert 0. < turn.targets['R_upperarm:rotY'] <= 30.
    assert all(abs(turn.targets[k]) <= spec['max_deg']+1.e-9 for k,spec in SPEC.items())
    # Yaw through 55 degrees from an already leaning seated posture is not
    # a tilt event. Quaternion rotation magnitude would incorrectly freeze.
    az=math.radians(55.); yaw=np.array([[math.cos(az),-math.sin(az),0.],[math.sin(az),math.cos(az),0.],[0.,0.,1.]])
    for name in ('pelvis','abdomen','chest'):
        view=sensors[name].body_physx_view; r=yaw@rotation_xyzw(view.transform[3:7]); matrix=np.eye(4);matrix[:3,:3]=r
        q=Gf.Matrix4d(matrix.T.tolist()).ExtractRotationQuat();view.transform[3:7]=np.r_[list(q.GetImaginary()),q.GetReal()]
    raw.common_step_counter=1400
    status=turn.before_physics(allow_attention=True)
    assert status['state']=='active' and status['measurements']['body_tilt_from_activation_max_deg']<1.e-4
    # A further actual 16 degree tilt freezes targets, without drive writes.
    ax=math.radians(16.); extra=np.array([[1.,0.,0.],[0.,math.cos(ax),-math.sin(ax)],[0.,math.sin(ax),math.cos(ax)]])
    for name in ('pelvis','abdomen','chest'):
        view=sensors[name].body_physx_view;r=yaw@extra@yaw.T@rotation_xyzw(view.transform[3:7]);matrix=np.eye(4);matrix[:3,:3]=r
        q=Gf.Matrix4d(matrix.T.tolist()).ExtractRotationQuat();view.transform[3:7]=np.r_[list(q.GetImaginary()),q.GetReal()]
    before=dict(turn.targets);sets=turn.attribute_sets;raw.common_step_counter=1401
    status=turn.before_physics(allow_attention=True)
    assert status['state']=='frozen_after_contact_or_tilt' and turn.targets==before and turn.attribute_sets==sets
    human.state={'sampled_robot_normal_force_N':6.}
    before=dict(turn.targets);sets=turn.attribute_sets
    for tick in range(1402,1450):
        raw.common_step_counter=tick;turn.before_physics(allow_attention=True)
    assert turn.targets==before and turn.attribute_sets==sets
    print(json.dumps({'CPU_only':True,'pre_activation_attribute_sets':0,'active_target_limits_verified':True,
                      'contact_freeze_no_additional_sets':True,'final_targets_deg':turn.targets,
                      'native_initial_lean_deg':18.505659,'settled_lean_activation_verified':True,
                      'pure_world_yaw_55deg_does_not_freeze':True,'additional_16deg_tilt_freezes_without_writes':True,
                      'physical_simulation_or_collision_test':False},indent=2))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--self-test',action='store_true');options=parser.parse_args()
    if options.self_test:self_test()
