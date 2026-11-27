"""VecEnv-style bridge around ONE existing native ManagerBased environment.

No env/scene creation or physical state restoration. Prefix executes raw.step12
unaltered. Safety authority is a final43-target write after original action terms.
Runtime protocol is deliberately explicit; numerical/control logic stays owned by
its caller and receives the SAME raw articulation and scene.
"""
from __future__ import annotations
import torch


class NativeControlBridge:
    def __init__(self,raw,prefix_policy,runtime):
        self.raw=raw;self.prefix_policy=prefix_policy;self.runtime=runtime
        self.num_envs=raw.num_envs;self.device=raw.device
        self.num_actions=43;self.num_obs=301;self.num_privileged_obs=0
        self.max_episode_length=raw.max_episode_length
        self.active=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self.decision_mask=self.active.clone();self.handoff_count=0
        self._inside_step=False;self._measured=False
        required=('before_control','observe','measure','reward','dones',
                  'ready_to_handoff','on_handoff','after_native_reset')
        if any(not callable(getattr(runtime,k,None)) for k in required):
            raise ValueError('Incomplete native safety runtime protocol')
        if getattr(raw,'_native_control_bridge',None) is not None:
            raise RuntimeError('Native bridge already installed')
        # Refuse a shadow articulation; runtime must observe the real owner.
        if runtime.robot is not raw.scene['robot']:
            raise ValueError('Safety runtime must own the original native robot')
        self._apply=raw.action_manager.apply_action
        self._termination=raw.termination_manager.compute
        self._reward=raw.reward_manager.compute
        self._reset=raw._reset_idx
        raw.action_manager.apply_action=self._last_writer
        raw.termination_manager.compute=self._compute_termination
        raw.reward_manager.compute=self._compute_reward
        raw._reset_idx=self._native_reset
        raw._native_control_bridge=self

    @property
    def unwrapped(self):return self.raw
    @property
    def cfg(self):return self.raw.cfg
    @property
    def episode_length_buf(self):return self.raw.episode_length_buf
    @episode_length_buf.setter
    def episode_length_buf(self,value):self.raw.episode_length_buf=value

    def _last_writer(self,*args,**kwargs):
        result=self._apply(*args,**kwargs)
        if self._inside_step and bool(self.decision_mask.any()):
            ids=self.decision_mask.nonzero().flatten()
            target=self.runtime.targets[ids]
            if target.shape!=(len(ids),43) or not bool(torch.isfinite(target).all()):
                raise RuntimeError('Safety runtime must issue finite43targets')
            robot=self.runtime.robot
            robot.set_joint_position_target(target,env_ids=ids)
            robot.set_joint_velocity_target(torch.zeros_like(target),env_ids=ids)
            robot.set_joint_effort_target(torch.zeros_like(target),env_ids=ids)
        return result

    def _measure(self):
        if not self._measured:
            self.runtime.measure(self.decision_mask)
            self._measured=True

    def _compute_termination(self,*args,**kwargs):
        original=self._termination(*args,**kwargs)
        if not self._inside_step:return original
        self._measure()
        terminated,truncated=self.runtime.dones()
        for value in (terminated,truncated):
            if value.shape!=(self.num_envs,) or value.dtype!=torch.bool:
                raise ValueError('Safety dones must be bool[N]')
        manager=self.raw.termination_manager
        # These documented getters expose native manager buffers. Keep the
        # manager's returned state and subsequent reads consistent BEFORE reset.
        manager.terminated[self.decision_mask]=terminated[self.decision_mask]
        manager.time_outs[self.decision_mask]=truncated[self.decision_mask]
        return manager.terminated|manager.time_outs

    def _compute_reward(self,*args,**kwargs):
        original=self._reward(*args,**kwargs)
        if not self._inside_step:return original
        self._measure()
        safe=self.runtime.reward()
        if safe.shape!=(self.num_envs,) or not bool(torch.isfinite(safe).all()):
            raise ValueError('Safety reward must be finite[N]')
        # Keep original reward/state side effects intact, but learner's prefix
        # rewards are zero. No safe reward is computed from post-reset states.
        return torch.where(self.decision_mask,safe,torch.zeros_like(original))

    def _native_reset(self,ids):
        # Only original natural episode-start reset; never a49s cold restore.
        if ids is None:ids=torch.arange(self.num_envs,device=self.device)
        self.active[ids]=False
        result=self._reset(ids)
        self.runtime.after_native_reset(ids)
        return result

    def get_observations(self):
        obs=self.runtime.observe()
        if obs.shape!=(self.num_envs,301) or not bool(torch.isfinite(obs).all()):
            raise ValueError('Safety observation contract must be finite[N,301]')
        return obs,{'observations':{'policy':obs}}

    def reset(self):
        self.raw.reset()
        return self.get_observations()

    def step(self,actions):
        if actions.shape!=(self.num_envs,43) or not bool(torch.isfinite(actions).all()):
            raise ValueError('Safety actor action contract43 violated')
        self.decision_mask=self.active.clone()
        # Runtime may compute safe43 targets; cannot advance physics or reset it.
        self.runtime.before_control(actions,self.decision_mask)
        original_obs=self.raw.obs_buf['policy']
        with torch.inference_mode():prefix=self.prefix_policy(original_obs)
        if prefix.shape!=(self.num_envs,12) or not bool(torch.isfinite(prefix).all()):
            raise ValueError('Original frozen prefix actor requires12 finite actions')
        self._inside_step=True;self._measured=False
        try:
            _,reward,terminated,truncated,infos=self.raw.step(prefix)
        finally:self._inside_step=False
        done=terminated|truncated
        ready=self.runtime.ready_to_handoff().bool()&~self.active&~done
        if bool(ready.any()):
            ids=ready.nonzero().flatten()
            self.runtime.on_handoff(ids) # Buffer latch only, no physics reset/write.
            self.active[ids]=True;self.handoff_count+=len(ids)
        obs,extra=self.get_observations()
        infos=dict(infos);infos.update(extra)
        infos['log']={**infos.get('log',{}),**getattr(self.runtime,'extras',{}).get('log',{})}
        infos['loaded_walk_actor_mask']=self.decision_mask.clone()
        if not self.raw.cfg.is_finite_horizon:infos['time_outs']=truncated
        return obs,reward,done.long(),infos

    def seed(self,seed=-1):return self.raw.seed(seed)
    def close(self):return self.raw.close()
