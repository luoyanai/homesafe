"""Measured natural-posture latch for the arm nominal motor reference.

Actor residuals remain active. No joint/root state or effort limit is changed.
"""
import torch


class NaturalArmRest:
    def __init__(self,n,*,device='cpu'):
        self.seen=torch.zeros(n,dtype=torch.bool,device=device)
        self.reference=torch.zeros(n,2,7,device=device)

    def reset(self,ids):
        self.seen[ids]=False
        self.reference[ids]=0.

    def update(self,*,natural_stage,ready,speed,angular_speed,issued,scaled_actor):
        self.seen &= natural_stage
        enter=(~self.seen)&natural_stage&ready&(speed<.08)&(angular_speed<.20)
        # Nominal + this tick's actor equals the previous issued target exactly
        # on entry. Future actor deltas still act on the ordinary arm motors.
        self.reference[enter]=issued[enter]-scaled_actor[enter]
        self.seen |= enter
        return self.seen,self.reference
