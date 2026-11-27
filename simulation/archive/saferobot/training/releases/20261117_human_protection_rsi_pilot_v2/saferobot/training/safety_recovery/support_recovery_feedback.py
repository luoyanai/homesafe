"""Default-off measured-state phase proposal; no physics writes or success decisions.

Inputs are per-env measured tensors (forces/z: [N, 2], other values: [N]).
The caller retains collision, termination, bimanual and standing acceptance gates.
"""
import math
import torch


class SupportRecoveryFeedback:
    def __init__(self, num_envs, *, device='cpu', dtype=torch.float32, enabled=False,
                 smooth_release=False, adaptive_release=False):
        self.enabled = enabled
        self.smooth_release = smooth_release
        self.adaptive_release = adaptive_release
        self.stage = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.stable_s = torch.zeros(num_envs, device=device, dtype=dtype)
        self.clear_s = torch.zeros_like(self.stable_s)
        self.bimanual_s = torch.zeros_like(self.stable_s)
        self.support_seen = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.bimanual_seen = torch.zeros_like(self.support_seen)
        self.angular_unstable_s = torch.zeros_like(self.stable_s)
        self.foot_unstable_s = torch.zeros_like(self.stable_s)

    def reset(self, env_ids):
        """Reset only the requested episode slots, including all evidence latches."""
        for value in (self.stage, self.stable_s, self.clear_s, self.bimanual_s,
                      self.support_seen, self.bimanual_seen, self.angular_unstable_s,
                      self.foot_unstable_s):
            value[env_ids] = 0

    @torch.no_grad()
    def update(self, *, dt, foot_force_N, hand_force_N, palm_z_m, torso_up,
               base_speed_m_s, angular_speed_rad_s, floor_command_norm_m_s,
               table_top_m, failure, table_bimanual_seen=None,adaptive_clearance=None):
        """Propose 0=support, 1=vertical unload/lift, 2=natural arm posture.

        No elapsed-episode clock is used. Failure is an existing caller-owned
        terminal flag; it can only inhibit phases here, never be cleared.
        Returned lift Z is meaningful only under lift_mask; keep palm XY in
        that phase. The caller chooses its existing natural pose in stage 2.
        """
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('dt must be positive and finite')
        finite = torch.ones_like(self.support_seen)
        for value in (foot_force_N, hand_force_N, palm_z_m, torso_up,
                      base_speed_m_s, angular_speed_rad_s, floor_command_norm_m_s):
            finite &= torch.isfinite(value).reshape(self.stage.numel(), -1).all(-1)
        finite &= torch.isfinite(torch.as_tensor(table_top_m, device=self.stage.device))
        blocked = failure | ~finite
        if self.enabled:
            valid = ~blocked
            self.support_seen |= (hand_force_N >= 12).any(-1) & valid
            both = (hand_force_N >= 12).all(-1) & valid
            self.bimanual_s.copy_(torch.where(both, self.bimanual_s + dt, 0.))
            self.bimanual_seen |= self.bimanual_s >= .12 - 1e-6
            feet_loaded = (foot_force_N > 20).all(-1)
            stable = (valid & feet_loaded & (torso_up > math.cos(math.radians(10)))
                      & (base_speed_m_s < .08) & (angular_speed_rad_s < .20)
                      & (floor_command_norm_m_s < .03))
            self.stable_s.copy_(torch.where(stable, self.stable_s + dt, 0.))
            angular_unstable = angular_speed_rad_s > .4
            if self.smooth_release:
                self.angular_unstable_s.copy_(torch.where(
                    angular_unstable & valid & (self.stage > 0),
                    self.angular_unstable_s + dt, 0.))
                # Brief arm-unloading transients may exceed .4rad/s. Strong
                # rotation and every other existing danger gate stay immediate.
                angular_unstable = ((self.angular_unstable_s >= .12 - 1.e-6)
                                    | (angular_speed_rad_s > .8))
            feet_unstable=~feet_loaded
            if self.adaptive_release:
                # One20ms force sample can dip while the other foot and body
                # remain stable. Confirm only this narrow stage2 transient;
                # never debounce loss of both feet or an actual body hazard.
                calm_single=(valid & (self.stage==2)
                    & ((foot_force_N>20).sum(-1)==1)
                    & (foot_force_N.sum(-1)>120)
                    & (torso_up>math.cos(math.radians(10)))
                    & (base_speed_m_s<.08)&(angular_speed_rad_s<.20)
                    & (floor_command_norm_m_s<.03))
                self.foot_unstable_s.copy_(torch.where(
                    feet_unstable & (self.stage==2),self.foot_unstable_s+dt,0.))
                feet_unstable &= ~calm_single | (self.foot_unstable_s>=.06-1e-6)
            unstable = (blocked | feet_unstable
                        | (torso_up < math.cos(math.radians(15)))
                        | (base_speed_m_s > .18) | angular_unstable)
            fallback = (self.stage > 0) & unstable
            self.stage[fallback | blocked] = 0
            self.stable_s[fallback | blocked] = 0
            # Measure clearance only if lift was already active at this sample.
            clearance=(palm_z_m > table_top_m + .17) if adaptive_clearance is None else adaptive_clearance
            clear = ((self.stage == 1) & valid & (hand_force_N < 8).all(-1)
                     & clearance.all(-1))
            self.clear_s.copy_(torch.where(clear, self.clear_s + dt, 0.))
            self.stage[(self.stage == 1) & (self.clear_s >= .15 - 1e-6)] = 2
            enter = ((self.stage == 0) & self.support_seen & stable
                     & (self.stable_s >= .30 - 1e-6) & ~fallback)
            if self.smooth_release:
                if table_bimanual_seen is None:
                    raise ValueError('Smooth release needs measured tabletop bimanual history')
                enter &= table_bimanual_seen
            self.stage[enter] = 1
        return {'stage': self.stage.clone(),
                'support_mask': self.stage == 0,
                'lift_mask': (self.stage == 1) & ~blocked,
                'natural_mask': (self.stage == 2) & ~blocked,
                'lift_target_z_m': torch.full_like(palm_z_m, float(table_top_m) + .20),
                'support_seen': self.support_seen.clone(),
                'bimanual_seen': self.bimanual_seen.clone()}
