"""Physical controller handoff after measured natural arm withdrawal.

Keep ordinary AGILE leg motors active, smoothly retire the recovery residual,
and hold the actually issued natural arm targets. No simulated state writes.
"""
import torch


class SettledBalanceHandoff:
    def __init__(self,n,*,device='cpu',duration=1.):
        self.duration=duration
        self.active=torch.zeros(n,dtype=torch.bool,device=device)
        self.elapsed=torch.zeros(n,device=device)
        self.entry_residual=torch.zeros(n,43,device=device)
        self.held_arm_targets=torch.zeros(n,2,7,device=device)

    def reset(self,ids):
        for x in (self.active,self.elapsed,self.entry_residual,self.held_arm_targets):x[ids]=0

    def update(self,*,dt,natural_stage,rest_ready,residual,issued_arms):
        continuing=self.active&natural_stage
        self.active &= natural_stage
        self.elapsed.copy_(torch.where(continuing,self.elapsed+dt,0.))
        enter=(~self.active)&natural_stage&rest_ready
        self.entry_residual[enter]=residual[enter]
        self.held_arm_targets[enter]=issued_arms[enter]
        self.active |= enter
        u=(self.elapsed/self.duration).clamp(0.,1.)
        # C1 fade: zero initial/final slope. Actor before handoff is untouched.
        blend=u.square()*(3.-2.*u)
        fading=self.entry_residual*(1.-blend[:,None])
        return torch.where(self.active[:,None],fading,residual),self.active,blend
