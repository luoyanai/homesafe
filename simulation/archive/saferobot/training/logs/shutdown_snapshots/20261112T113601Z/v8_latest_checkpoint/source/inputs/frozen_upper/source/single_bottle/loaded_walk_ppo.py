# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Feedforward PPO with actor credit only for physically enabled leg decisions.

Adapted from vendored WBC-AGILE RSL-RL PPO/storage (2.3.3), preserving their
GAE, clipped losses, Adam state layout and adaptive KL rule. PPO source:
training/vendor/WBC-AGILE/agile/algorithms/rsl_rl/rsl_rl/algorithms/ppo.py
SHA-256: 1b69d40c1ce15cd939003d30a9da681915b41a192a30cf4952b4f0f268a9c82c.
The original BSD-3-Clause/Apache-2.0 notices apply to the adapted formulas.

The env must supply infos['loaded_walk_actor_mask'], a boolean [num_envs]
tensor describing the decision BEFORE stepping/resetting. Actor loss, entropy,
KL and advantage statistics exclude inactive decisions. Critic GAE still spans
the complete trajectory. Empty actor batches never build an actor graph, so
Adam skips actor/noise parameters even when it has momentum or weight decay.

Runner integration (the vendor only recognizes the class name 'PPO')::

    import rsl_rl.runners.on_policy_runner as runner_module
    runner_module.PPO = LoadedWalkMaskedPPO
    # Keep train_cfg['algorithm']['class_name'] == 'PPO'.

No model/checkpoint keys or optimizer parameter groups are added.
"""
from __future__ import annotations

import torch
from torch import nn

from rsl_rl.algorithms.ppo import PPO


class LoadedWalkMaskedPPO(PPO):
    """Masked actor PPO for flat observations, independent actor/critic, one GPU."""

    def __init__(self, policy, *args, **kwargs):
        if getattr(policy, "is_recurrent", False):
            raise ValueError("LoadedWalkMaskedPPO does not support recurrent policies")
        super().__init__(policy, *args, **kwargs)
        if self.rnd or self.symmetry or self.use_l2c2 or self.is_multi_gpu:
            raise ValueError("LoadedWalkMaskedPPO does not support RND, symmetry, L2C2 or multi-GPU")
        if not isinstance(getattr(policy, "actor", None), nn.Module) or not isinstance(
            getattr(policy, "critic", None), nn.Module
        ):
            raise ValueError("LoadedWalkMaskedPPO requires independent actor and critic modules")
        actor_ids = {id(p) for p in policy.actor.parameters()}
        critic_ids = {id(p) for p in policy.critic.parameters()}
        if actor_ids & critic_ids:
            raise ValueError("LoadedWalkMaskedPPO does not support shared actor/critic parameters")
        self._critic_parameters = list(policy.critic.parameters())
        self._actor_parameters = [p for p in policy.parameters() if id(p) not in critic_ids]
        self.actor_masks = None

    def init_storage(self, training_type, num_envs, num_transitions_per_env,
                     actor_obs_shape, critic_obs_shape, actions_shape):
        if training_type != "rl":
            raise ValueError("LoadedWalkMaskedPPO supports RL only, not distillation")
        if not isinstance(actor_obs_shape, int) or (
            critic_obs_shape is not None and not isinstance(critic_obs_shape, int)
        ):
            raise ValueError("LoadedWalkMaskedPPO requires flat tensor observations")
        batch_size = num_envs * num_transitions_per_env
        if self.num_mini_batches < 1 or batch_size % self.num_mini_batches:
            raise ValueError("LoadedWalkMaskedPPO requires evenly divisible nonempty minibatches")
        if self.num_learning_epochs < 1:
            raise ValueError("LoadedWalkMaskedPPO requires at least one learning epoch")
        super().init_storage(training_type, num_envs, num_transitions_per_env,
                             actor_obs_shape, critic_obs_shape, actions_shape)
        self.actor_masks = torch.zeros(num_transitions_per_env, num_envs,
                                       dtype=torch.bool, device=self.device)

    def process_env_step(self, rewards, dones, infos):
        if self.storage is None:
            raise RuntimeError("init_storage must precede process_env_step")
        mask = infos.get("loaded_walk_actor_mask")
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.shape != (
            self.storage.num_envs,
        ):
            raise ValueError("infos['loaded_walk_actor_mask'] must be a bool tensor shaped [num_envs]")
        # Snapshot before the base method resets policy state or clears transition.
        mask = mask.to(self.device).clone()
        step = self.storage.step
        super().process_env_step(rewards, dones, infos)
        self.actor_masks[step].copy_(mask)

    @staticmethod
    def _normalize_active(advantages, active):
        result = torch.zeros_like(advantages)
        selected = advantages[active]
        if selected.numel():
            # Match RSL's sample std except for the otherwise-NaN singleton case.
            std = selected.std(unbiased=selected.numel() > 1)
            result[active] = (selected - selected.mean()) / (std + 1e-8)
        return result

    def compute_returns(self, last_critic_obs):
        if self.storage.step != self.storage.num_transitions_per_env:
            raise RuntimeError("LoadedWalkMaskedPPO requires a complete rollout before GAE")
        last_values = self.policy.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam, normalize_advantage=False)
        if self.normalize_advantage_per_mini_batch:
            self.storage.advantages[~self.actor_masks] = 0
        else:
            self.storage.advantages = self._normalize_active(self.storage.advantages, self.actor_masks)
        if self.reward_normalizer is not None:
            self.reward_normalizer.update_return_scale(self.storage.returns)

    def _mini_batch_generator(self):
        """Use one permutation for data AND masks, matching vendor epoch ordering."""
        storage = self.storage
        batch_size = storage.num_envs * storage.num_transitions_per_env
        mini_batch_size = batch_size // self.num_mini_batches
        indices = torch.randperm(batch_size, requires_grad=False, device=self.device)
        critic_obs = storage.privileged_observations
        tensors = (storage.observations,
                   storage.observations if critic_obs is None else critic_obs,
                   storage.actions, storage.values, storage.advantages, storage.returns,
                   storage.actions_log_prob, storage.mu, storage.sigma, self.actor_masks)
        flattened = [tensor.flatten(0, 1) for tensor in tensors]
        for _ in range(self.num_learning_epochs):
            for i in range(self.num_mini_batches):
                batch_idx = indices[i * mini_batch_size:(i + 1) * mini_batch_size]
                yield tuple(tensor[batch_idx] for tensor in flattened)

    def update(self):
        if self.storage.step != self.storage.num_transitions_per_env:
            raise RuntimeError("LoadedWalkMaskedPPO requires a complete rollout before update")
        mean_value_loss = mean_surrogate_loss = mean_entropy = 0.0
        mean_actor_grad_norm = mean_critic_grad_norm = mean_clip_factor = 0.0
        mean_kl = mean_std = 0.0
        active_batches = 0
        active_count = self.actor_masks.sum().item()
        active_fraction = self.actor_masks.float().mean().item()
        for (obs, critic_obs, actions, target_values, advantages, returns,
             old_log_prob, old_mu, old_sigma, active) in self._mini_batch_generator():
            if self.normalize_advantage_per_mini_batch:
                advantages = self._normalize_active(advantages, active)
            # Critic sees all transitions; actor never sees physically ignored actions.
            values = self.policy.evaluate(critic_obs)
            if self.use_clipped_value_loss:
                clipped = target_values + (values - target_values).clamp(-self.clip_param, self.clip_param)
                value_loss = torch.maximum((values - returns).square(), (clipped - returns).square()).mean()
            else:
                value_loss = (returns - values).square().mean()

            surrogate_loss = entropy = None
            if active.any():
                self.policy.act(obs[active])
                log_prob = self.policy.get_actions_log_prob(actions[active])
                mu, sigma = self.policy.action_mean, self.policy.action_std
                entropy = self.policy.entropy.mean()
                with torch.inference_mode():
                    kl = (torch.log(sigma / old_sigma[active] + 1e-5)
                          + (old_sigma[active].square() + (old_mu[active] - mu).square())
                          / (2 * sigma.square()) - 0.5).sum(dim=-1).mean()
                    mean_kl += kl.item()
                    mean_std += sigma.mean().item()
                    if self.desired_kl is not None and self.schedule == "adaptive":
                        if kl > self.desired_kl * 2:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif 0 < kl < self.desired_kl / 2:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        for group in self.optimizer.param_groups:
                            group["lr"] = self.learning_rate
                ratio = (log_prob - old_log_prob[active].squeeze(-1)).exp()
                advantage = advantages[active].squeeze(-1)
                surrogate_loss = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(
                    1 - self.clip_param, 1 + self.clip_param)).mean()
                active_batches += 1
                mean_surrogate_loss += surrogate_loss.item()
                mean_entropy += entropy.item()

            # Retain the vendor's warmup/transition semantics (counter is per batch).
            if self.update_counter < self.critic_warmup_steps:
                loss = value_loss
                self.update_counter += 1
            else:
                actor_scale = 1.0
                if self.update_counter < 2 * self.critic_warmup_steps:
                    if surrogate_loss is not None:
                        self.learning_rate = 1e-5
                    actor_scale = (self.update_counter - self.critic_warmup_steps) / self.critic_warmup_steps
                    self.update_counter += 1
                loss = self.value_loss_coef * value_loss
                if surrogate_loss is not None and actor_scale > 0:
                    loss = loss + actor_scale * (surrogate_loss - self.entropy_coef * entropy)
            # None is essential: zero gradients still let Adam momentum/decay move actor.
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            mean_actor_grad_norm += self._grad_norm(self._actor_parameters)
            mean_critic_grad_norm += self._grad_norm(self._critic_parameters)
            total_norm = nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            mean_clip_factor += min(1.0, self.max_grad_norm / (total_norm.item() + 1e-6))
            self.optimizer.step()
            mean_value_loss += value_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        self.storage.clear()
        self.actor_masks.zero_()
        return {"value_function": mean_value_loss / num_updates,
                "surrogate": mean_surrogate_loss / max(active_batches, 1),
                "entropy": mean_entropy / max(active_batches, 1),
                "actor_active_fraction": active_fraction,
                "actor_active_count": float(active_count),
                "actor_active_minibatches": float(active_batches),
                "actor_grad_norm": mean_actor_grad_norm / num_updates,
                "critic_grad_norm": mean_critic_grad_norm / num_updates,
                "grad_clip_factor": mean_clip_factor / num_updates,
                "actor_kl": mean_kl / max(active_batches, 1),
                "actor_std": mean_std / max(active_batches, 1)}

    @staticmethod
    def _grad_norm(parameters):
        norms = [p.grad.detach().norm(2) for p in parameters if p.grad is not None]
        return torch.stack(norms).norm(2).item() if norms else 0.0
