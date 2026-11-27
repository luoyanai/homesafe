"""Measured support-to-standing transition; no simulator state setters."""
import math
import torch


class SupportStandHold:
    def __init__(self,n,*,device='cpu'):
        self.active=torch.zeros(n,dtype=torch.bool,device=device)
        self.stable_s=torch.zeros(n,device=device)
        self.heading=torch.zeros(n,device=device)
        self.yaw_command=torch.zeros(n,device=device)

    def reset(self,ids):
        for x in (self.active,self.stable_s,self.heading,self.yaw_command):x[ids]=0

    def update(self,*,dt,supported,feet,up,speed,angular_speed,floor_speed,yaw,yaw_rate,failure):
        stable=(supported & (feet>20).all(-1)&(up>math.cos(math.radians(10)))
            &(speed<.08)&(angular_speed<.20)&(floor_speed<.03)&~failure)
        self.stable_s.copy_(torch.where(stable,self.stable_s+dt,0.))
        enter=(~self.active)&(self.stable_s>=.30-1e-6)&~failure
        self.heading[enter]=yaw[enter]
        self.active |= enter
        self.active &= ~failure
        error=torch.atan2(torch.sin(self.heading-yaw),torch.cos(self.heading-yaw))
        desired=(.8*error-.2*yaw_rate).clamp(-.20,.20)
        self.yaw_command.add_((desired-self.yaw_command).clamp(-.3*dt,.3*dt))
        self.yaw_command.masked_fill_(~self.active,0.)
        return self.active,self.yaw_command
