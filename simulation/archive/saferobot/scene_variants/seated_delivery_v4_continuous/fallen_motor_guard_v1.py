"""Default-off, motor-target-only fallen-body guard for a continuous CPU1 demo.

Install after the original action terms: FallenMotorGuard(raw, enabled=True).install().
The wrapper runs AFTER each original ActionManager.apply_action, BEFORE the
unchanged scene.write_data_to_sim. Public articulation target buffers are read;
only set_joint_position_target / set_joint_velocity_target are called. It does
not stop the actor, reset physics, change any PD/effort parameter or move bodies.
This is a new analytic emergency controller, not a learned fall response.
"""
from __future__ import annotations

import math


def smooth(u):
    u = min(1., max(0., float(u)))
    return u*u*u*(10.+u*(-15.+6.*u))


class FallenMotorGuard:
    HEIGHT_M = .35
    TILT_DEG = 60.
    CONFIRM_S = .10
    TRANSITION_S = .25
    PARAMETER_FIELDS = ('joint_stiffness', 'joint_damping', 'joint_effort_limits')

    def __init__(self, raw, enabled=False):
        self.raw, self.enabled = raw, bool(enabled)
        self.installed = False
        self.condition_since = self.trigger_time = None
        self.trigger_record = None
        self.last_time = None
        self.hook_calls = self.distinct_physics_samples = self.duplicate_time_calls = 0
        self.override_calls = 0
        self.alpha = 0.
        self.last_measurement = None
        self.parameter_invariant = True
        self.last_target = None
        self.initial_target = self.finger_mask = self.parameters = None

    def install(self):
        if not self.enabled:
            return self  # Identity: no wrapping, API reads, target calls or imports.
        if self.installed:
            raise RuntimeError('FallenMotorGuard cannot be installed twice')
        import torch
        self.torch = torch
        self.robot = self.raw.scene['robot']
        data = self.robot.data
        if data.joint_pos.shape[0] != 1:
            raise ValueError('This explicit demonstration guard requires one environment')
        if data.joint_pos_target.shape != data.joint_pos.shape or data.joint_vel_target.shape != data.joint_pos.shape:
            raise ValueError('Expected the public articulation position/velocity target buffers')
        self.joint_names = list(self.robot.joint_names)
        if len(self.joint_names) != data.joint_pos.shape[1]:
            raise ValueError('Joint-name/target-buffer order mismatch')
        self.finger_mask = torch.tensor(['_hand_' in n for n in self.joint_names], dtype=torch.bool, device=data.joint_pos.device)
        if not bool(self.finger_mask.any()):
            raise ValueError('Explicit native hand-joint names are required')
        self.parameters = {name: getattr(data, name).detach().clone() for name in self.PARAMETER_FIELDS}
        self.physics_dt = float(self.raw.sim.get_physics_dt())
        if not math.isfinite(self.physics_dt) or self.physics_dt <= 0:
            raise ValueError('A positive native physics substep is required')
        float(self.raw.sim.current_time)  # Validate the original physics clock.
        if getattr(self.raw.action_manager, '_fallen_motor_guard_v1', None) is not None:
            raise RuntimeError('ActionManager already has a fallen motor guard')
        self.original_apply = self.raw.action_manager.apply_action

        def apply_action(*args, **kwargs):
            result = self.original_apply(*args, **kwargs)
            self._after_original_apply()
            return result

        self.raw.action_manager.apply_action = apply_action
        self.raw.action_manager._fallen_motor_guard_v1 = self
        self.installed = True
        return self

    def _after_original_apply(self):
        torch, data = self.torch, self.robot.data
        t = float(self.raw.sim.current_time)
        if not math.isfinite(t) or (self.last_time is not None and t < self.last_time-1.e-9):
            raise RuntimeError('Fallen guard cannot continue across a physics clock reset')
        self.hook_calls += 1
        if self.last_time is None or t > self.last_time+1.e-10:
            self.distinct_physics_samples += 1
        else:
            self.duplicate_time_calls += 1
        self.last_time = t
        for name, before in self.parameters.items():
            if not torch.equal(before, getattr(data, name)):
                self.parameter_invariant = False
                raise RuntimeError('Original motor parameter changed: '+name)
        # Articulation root is G1 pelvis; quaternion convention is w,x,y,z.
        q = data.root_quat_w[0]
        if not bool(torch.isfinite(q).all()) or float(q.norm()) < 1.e-8:
            raise RuntimeError('Invalid measured pelvis quaternion')
        q = q/q.norm()
        up_cos = float((1.-2.*(q[1]*q[1]+q[2]*q[2])).clamp(-1., 1.))
        tilt = math.degrees(math.acos(up_cos))
        height = float(data.root_pos_w[0, 2]-self.raw.scene.env_origins[0, 2])
        if not math.isfinite(height) or not bool(torch.isfinite(data.joint_pos).all()):
            raise RuntimeError('Nonfinite measured fallen guard state')
        self.last_measurement = {'physics_time_s': t, 'pelvis_local_height_m': height,
                                 'pelvis_up_tilt_deg': tilt, 'pelvis_up_cos': up_cos}
        if self.trigger_time is None:
            condition = height < self.HEIGHT_M and tilt > self.TILT_DEG
            if not condition:
                self.condition_since = None
            elif self.condition_since is None:
                self.condition_since = t
            if condition and t-self.condition_since >= self.CONFIRM_S-1.e-9:
                target = data.joint_pos_target.detach().clone()
                if not bool(torch.isfinite(target).all()):
                    raise RuntimeError('Cannot latch nonfinite original position targets')
                self.initial_target = target
                self.trigger_time = t
                self.trigger_record = dict(self.last_measurement,
                    qualifying_since_s=self.condition_since,
                    qualifying_duration_s=t-self.condition_since,
                    root_position_world_m=data.root_pos_w.detach().cpu().tolist(),
                    root_quaternion_wxyz=data.root_quat_w.detach().cpu().tolist(),
                    original_joint_position_target_rad=target.cpu().tolist(),
                    original_joint_velocity_target_rad_s=data.joint_vel_target.detach().cpu().tolist(),
                    measured_joint_position_rad=data.joint_pos.detach().cpu().tolist(),
                    measured_joint_velocity_rad_s=data.joint_vel.detach().cpu().tolist(),
                    common_control_step=int(self.raw.common_step_counter))
        if self.trigger_time is None:
            return
        self.alpha = smooth((t-self.trigger_time)/self.TRANSITION_S)
        # At alpha=1 q_target follows actual q EVERY physics substep. Thus the
        # original position error tends to zero and existing damping remains.
        # Fingers instead hold the original latch-time target, not ongoing DLS.
        measured = data.joint_pos.detach()
        target = (1.-self.alpha)*self.initial_target+self.alpha*measured
        target[:, self.finger_mask] = self.initial_target[:, self.finger_mask]
        self.robot.set_joint_position_target(target)
        self.robot.set_joint_velocity_target(torch.zeros_like(data.joint_vel_target))
        self.last_target = target.detach().clone()
        self.override_calls += 1

    def status(self):
        result = {'revision': 'fallen_motor_guard_v1', 'enabled': self.enabled,
            'installed': self.installed, 'triggered': self.trigger_time is not None,
            'trigger_time_s': self.trigger_time, 'condition_since_s': self.condition_since,
            'trigger': self.trigger_record, 'last_measurement': self.last_measurement,
            'transition_alpha': self.alpha, 'confirmation_s': self.CONFIRM_S,
            'transition_s': self.TRANSITION_S, 'height_lt_m': self.HEIGHT_M,
            'tilt_gt_deg': self.TILT_DEG, 'hook_calls': self.hook_calls,
            'distinct_physics_samples': self.distinct_physics_samples,
            'duplicate_time_calls': self.duplicate_time_calls,
            'motor_override_calls': self.override_calls,
            'original_gain_effort_buffers_unchanged': self.parameter_invariant,
            'interface': 'after original ActionManager.apply_action, every physics substep, before scene.write_data_to_sim',
            'state_pose_force_gain_effort_or_mass_writes': False,
            'analytic_emergency_controller_not_learned': True}
        if self.installed:
            data = self.robot.data
            result.update(joint_names=self.joint_names,
                finger_joint_names=[n for n, mask in zip(self.joint_names, self.finger_mask.cpu().tolist()) if mask],
                original_motor_parameters={k: v.cpu().tolist() for k, v in self.parameters.items()},
                last_position_target_rad=self.last_target.cpu().tolist() if self.last_target is not None else None,
                feedforward_effort_target_max_Nm=float(data.joint_effort_target.detach().abs().max()),
                feedforward_effort_target_overridden=False,
                physics_dt_s=self.physics_dt)
        return result


def self_test():
    """Pure Torch CPU fake of real public target buffers and substep call order."""
    import torch
    from types import SimpleNamespace
    from pathlib import Path
    import hashlib
    import json
    cuda_before = torch.cuda.is_initialized()
    checks = []

    def fake():
        data = SimpleNamespace(joint_pos=torch.zeros(1, 4),joint_vel=torch.zeros(1, 4),
            joint_pos_target=torch.zeros(1, 4),joint_vel_target=torch.zeros(1, 4),
            joint_effort_target=torch.zeros(1, 4),joint_stiffness=torch.full((1, 4), 20.),
            joint_damping=torch.full((1, 4), 2.),joint_effort_limits=torch.full((1, 4), 50.),
            root_pos_w=torch.tensor([[0.,0.,.75]]),root_quat_w=torch.tensor([[1.,0.,0.,0.]]))
        class Robot:
            joint_names=['left_hip_pitch_joint','right_elbow_joint','right_hand_thumb_0_joint','left_hand_index_0_joint']
            position_calls=velocity_calls=0
            def set_joint_position_target(self,target):
                self.position_calls+=1;self.data.joint_pos_target.copy_(target)
            def set_joint_velocity_target(self,target):
                self.velocity_calls+=1;self.data.joint_vel_target.copy_(target)
        robot=Robot();robot.data=data
        class Scene:
            env_origins=torch.zeros(1,3)
            def __getitem__(self,n):assert n=='robot';return robot
        sim=SimpleNamespace(current_time=0.,get_physics_dt=lambda:.005)
        counter={'calls':0}
        def original():
            counter['calls']+=1
            data.joint_pos_target.fill_(.4+.001*counter['calls'])
            data.joint_vel_target.fill_(.2)
            return 'original-return'
        raw=SimpleNamespace(scene=Scene(),sim=sim,action_manager=SimpleNamespace(apply_action=original),common_step_counter=0)
        return raw,robot,counter

    raw,robot,count=fake();original=raw.action_manager.apply_action
    off=FallenMotorGuard(raw).install()
    assert raw.action_manager.apply_action is original and not off.installed
    raw.action_manager.apply_action();assert robot.position_calls==0 and robot.velocity_calls==0
    checks.append('defaultoff leaves original callback and all motor APIs untouched')
    raw,robot,count=fake();guard=FallenMotorGuard(raw,True).install();d=robot.data
    for i in range(40):
        raw.sim.current_time=i*.005;assert raw.action_manager.apply_action()=='original-return'
        assert not guard.status()['triggered'] and robot.position_calls==0
    checks.append('upright allsubsteps call original once and never override')
    d.root_pos_w[0,2]=.30;th=math.radians(70.);d.root_quat_w[0]=torch.tensor([math.cos(th/2),math.sin(th/2),0.,0.])
    for i in range(100,120):
        raw.sim.current_time=i*.005;raw.action_manager.apply_action()
        assert guard.trigger_time is None
    # A single good sample resets the continuous qualification interval.
    d.root_pos_w[0,2]=.50;raw.sim.current_time=.600;raw.action_manager.apply_action();assert guard.condition_since is None
    d.root_pos_w[0,2]=.30
    for i in range(121,141):
        raw.sim.current_time=i*.005;raw.action_manager.apply_action();assert guard.trigger_time is None
    raw.sim.current_time=.705;raw.action_manager.apply_action()
    assert abs(guard.trigger_time-.705)<1e-9 and guard.alpha==0.
    latched=guard.initial_target.clone();assert torch.equal(d.joint_pos_target,latched)
    checks.append('joint height+tilt requires100ms uninterrupted actualphysicsclock; latch is continuous')
    calls=guard.hook_calls;raw.action_manager.apply_action()
    assert guard.hook_calls==calls+1 and guard.duplicate_time_calls==1 and guard.trigger_time==.705
    checks.append('duplicatephysicsclock does not advance qualification or transition')
    for i in range(142,192):
        raw.sim.current_time=i*.005;d.joint_pos.fill_(.05+math.sin(i*.01)*.03);raw.action_manager.apply_action()
        assert torch.equal(d.joint_pos_target[:,guard.finger_mask],latched[:,guard.finger_mask])
        assert torch.equal(d.joint_vel_target,torch.zeros_like(d.joint_vel_target))
    assert guard.alpha==1. and torch.equal(d.joint_pos_target[:,~guard.finger_mask],d.joint_pos[:,~guard.finger_mask])
    assert all(torch.equal(v,getattr(d,k)) for k,v in guard.parameters.items())
    checks.append('after250ms nonfinger targets equal CURRENT q; fingers retain latchtarget despite original rewrites')
    checks.append('original stiffness damping effortlimits and effortfeedforward unchanged')
    try:
        raw.sim.current_time=.1;raw.action_manager.apply_action();raise AssertionError('clock reset accepted')
    except RuntimeError as e:assert 'clock reset' in str(e)
    checks.append('physicsclock rewind failsclosed')
    assert torch.cuda.is_initialized()==cuda_before
    out={'passed':True,'CPU_only':True,'Kit_started':False,'native_physics_validated':False,
         'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'checks':checks,'cuda_initialized_before':cuda_before,'cuda_initialized_after':torch.cuda.is_initialized(),
         'API_evidence':{'IsaacLab_apply_before_scene_write':'manager_based_rl_env.py:186–188',
            'position_target_public_buffer':'articulation.py:1057–1079',
            'velocity_target_public_buffer':'articulation.py:1081–1103',
            'native_clock':'SimulationContext.current_time (physics clock, not common controltick)'},
         'limitations':'No native step/effort/contact outcome tested. Public parameterbuffers compared, not independently sampled PhysX drives. Originalfeedforward efforttargets are NOT changed; if nonzero, alpha1 is not pure damping. Must record/subsequentlyverify actualpostfall targets/effort/stability; no assumed solvedpenetration.'}
    (Path(__file__).parent/'fallen_motor_guard_v1_cpu_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--self-test',action='store_true')
    if parser.parse_args().self_test:self_test()
