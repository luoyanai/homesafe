"""Preserve the decision-time safety actor mask across physics and auto reset."""
import torch


class SafetyActorMaskWrapper:
    def __init__(self, wrapped):
        self.wrapped=wrapped
        self.executed_actor_samples=0
        self.executed_prefix_samples=0

    def __getattr__(self,name):
        return getattr(self.wrapped,name)

    @property
    def episode_length_buf(self):
        return self.wrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self,value):
        self.wrapped.episode_length_buf=value

    def step(self,actions):
        env=self.wrapped.unwrapped
        mask=env.safety_active
        if not isinstance(mask,torch.Tensor) or mask.dtype!=torch.bool or mask.shape!=(self.num_envs,):
            raise ValueError('safety_active must be decision-time bool[num_envs]')
        mask=mask.detach().clone()
        obs,rewards,dones,infos=self.wrapped.step(actions)
        infos=dict(infos)
        # Authoritative copy captured before physics; may exclude a frozen RSI prefix.
        mask=infos.get('safety_actor_mask',mask).detach().clone()
        infos['loaded_walk_actor_mask']=mask
        active=int(mask.sum())
        self.executed_actor_samples+=active
        self.executed_prefix_samples+=self.num_envs-active
        return obs,rewards,dones,infos
