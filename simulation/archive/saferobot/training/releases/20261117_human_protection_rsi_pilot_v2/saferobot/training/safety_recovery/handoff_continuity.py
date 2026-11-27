"""Default-off pure Torch command continuity; no robot/state/teacher setters.

Commands and accelerations are body-frame SI values. Residual columns always
follow the explicit robot-native leg joint names, never teacher raw12 history.
PhysicalCommandFilter is reused directly so clipping/emergency semantics match.
"""
from __future__ import annotations
import torch
from single_bottle.loaded_walk_actions import PhysicalCommandFilter


class HandoffContinuity:
    def __init__(self,reference,robot_leg_joint_names,num_envs,device='cpu',dt=.02,*,enabled=False):
        if num_envs<1 or not dt>0:raise ValueError('Positive env count/dt required')
        self.enabled=bool(enabled);self.num_envs=int(num_envs)
        self.joint_names=tuple(robot_leg_joint_names)
        source=reference['observed_control']['loaded_walk_partial']
        original=source['leg_joint_names_native']
        if (len(original)!=12 or len(set(original))!=12 or len(self.joint_names)!=12
                or len(set(self.joint_names))!=12 or set(original)!=set(self.joint_names)):
            raise ValueError('Explicit matching12native joint names required')
        order=[original.index(n) for n in self.joint_names]
        self.filter=PhysicalCommandFilter(num_envs,device,dt)
        self.dt=float(dt)
        def row(key,width):
            value=torch.as_tensor(source[key],dtype=self.filter.command.dtype,device=device)
            if value.numel()!=width or not bool(torch.isfinite(value).all()):
                raise ValueError('Invalid observed '+key)
            return value.reshape(width).clone()
        self.initial_command=row('teacher_command_executed_physical',4)
        self.initial_acceleration=row('teacher_command_acceleration',3)
        self.initial_residual=row('leg_residual_executed_rad',12)[order]
        self.initial_scale=row('teacher_command_acceleration_scale',3)
        if bool((self.initial_command<self.filter.lower).any() or (self.initial_command>self.filter.upper).any()):
            raise ValueError('Observed command exceeds original hard limits')
        if not bool(((self.initial_scale>0)&(self.initial_scale<=1)).all()):
            raise ValueError('Invalid observed acceleration scale')
        self.elapsed=torch.zeros(num_envs,device=device)
        self.retained=torch.zeros(num_envs,12,device=device)
        self.reset()

    def reset(self,ids=None):
        ids=slice(None) if ids is None else torch.as_tensor(ids,device=self.elapsed.device,dtype=torch.long)
        self.filter.reset(ids)
        self.filter.command[ids]=self.initial_command
        self.filter.requested[ids]=self.initial_command
        self.filter.filtered_preclip[ids]=self.initial_command
        self.filter.acceleration[ids]=self.initial_acceleration
        self.filter.acceleration_scale[ids]=self.initial_scale
        self.elapsed[ids]=0.
        self.retained[ids]=self.initial_residual

    def step(self,requested,emergency_stop=None):
        if requested.shape!=(self.num_envs,4) or not bool(torch.isfinite(requested).all()):
            raise ValueError('Requested SI command must be finite[N,4]')
        if not self.enabled:
            return requested.clone(),torch.zeros_like(self.retained)
        command=self.filter.process(requested,emergency_stop).clone()
        self.elapsed.add_(self.dt)
        u=self.elapsed.clamp(0,1)
        # C2-continuous quintic fade from true executed residual, not raw teacher.
        smooth=u*u*u*(10.+u*(-15.+6.*u))
        self.retained.copy_((1.-smooth[:,None])*self.initial_residual)
        if emergency_stop is not None:self.retained[emergency_stop]=0.
        return command,self.retained.clone()

    def state_dict(self):
        return dict(schema='handoff_continuity.v1',enabled=self.enabled,dt=self.dt,
            native_joint_names=list(self.joint_names),elapsed=self.elapsed.detach().clone(),
            command=self.filter.command.detach().clone(),acceleration=self.filter.acceleration.detach().clone(),
            acceleration_scale=self.filter.acceleration_scale.detach().clone(),retained_residual=self.retained.detach().clone(),
            teacher_raw_history_modified=False)
