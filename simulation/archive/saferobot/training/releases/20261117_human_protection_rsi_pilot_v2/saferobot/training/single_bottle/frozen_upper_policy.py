"""Verified saved pickup actor, held constant after physical walking handoff.

This provider emits only eight upper-body residuals. It cannot train a network,
write simulator state, command the base, or replace the lower policy history.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import torch

DEFAULT_UPPER_CHECKPOINT = "/home/ly/saferobot/training/logs/migrations/20261111_loaded_walk_v1/frozen_upper_teacher/model_49.pt"
DEFAULT_UPPER_SHA256 = "5f02a09a76b0e7069a1ffd03cbcf16fdda4b1b8632b0f50e14c5e9f5fc5d025e"


def load_verified_pick_actor(checkpoint, expected_sha256, device):
    """Restore the real RSL inference graph and frozen input statistics."""
    from play_task import load_saved_yaml
    from train_task import check_frozen_sources
    from policy_vec_wrapper import validate_policy_network_dimensions
    from rsl_rl.modules import ActorCritic, EmpiricalNormalization
    path = Path(checkpoint).expanduser().resolve(strict=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not expected_sha256 or digest != expected_sha256:
        raise ValueError("Frozen upper checkpoint SHA256 mismatch")
    report = json.loads((path.parent / "run_report.json").read_text())
    if (report.get("task") != "Saferobot-RightBottle-Pick-v0"
            or report.get("task_family") != "right_single_bottle"
            or report.get("observation_dimension") != 151
            or report.get("action_dimension") != 8
            or report.get("animation_reference_enabled") is not False):
        raise ValueError("Frozen upper provider requires the verified right-only151/8 Pick task")
    check_frozen_sources(path.parent / "source")
    cfg = load_saved_yaml(path.parent / "params/agent.yaml")
    saved_env = load_saved_yaml(path.parent / "params/env.yaml")
    from .schema import OBSERVATION_TERMS, OBSERVATION_DIMS, ACTION_NAMES
    layout = saved_env["right_observation_layout"]
    if (layout.get("schema_version") != 1
            or tuple(layout["term_names"]) != OBSERVATION_TERMS
            or tuple(tuple(x) for x in layout["term_dims"]) != tuple((n,) for n in OBSERVATION_DIMS)
            or tuple(layout["policy_action_names"]) != ACTION_NAMES):
        raise ValueError("Frozen upper observation/action semantics changed")
    policy_cfg = dict(cfg["policy"])
    if policy_cfg.pop("class_name") != "ActorCritic" or not cfg.get("empirical_normalization"):
        raise ValueError("Unsupported frozen upper architecture or normalizer")
    weights = torch.load(path, map_location=device, weights_only=False)
    validate_policy_network_dimensions(weights["model_state_dict"], 151, 8, weights["obs_norm_state_dict"])
    actor = ActorCritic(151, 151, 8, **policy_cfg).to(device)
    actor.load_state_dict(weights["model_state_dict"], strict=True)
    normalizer = EmpiricalNormalization(151).to(device)
    normalizer.load_state_dict(weights["obs_norm_state_dict"], strict=True)
    actor.eval().requires_grad_(False)
    normalizer.eval().requires_grad_(False)
    metadata = {"checkpoint": str(path), "checkpoint_sha256": digest,
        "source_manifest_sha256": hashlib.sha256((path.parent / "source/manifest.json").read_bytes()).hexdigest(),
        "parent_task": report["task"], "parent_iteration": int(weights["iter"]),
        "upper_observation_dimension": 151, "upper_action_dimension": 8,
        "optimizer_loaded": False, "normalization_updates_enabled": False,
        "handoff": "last executed bounded upper8 retained on first physical phase4; no action jump",
        "scope": "Frozen learned pickup actor; conditional holding controller thereafter, no complete-route claim"}
    return actor, normalizer, saved_env, metadata


def original_upper_observation(env):
    """Exact original151 feature order, using actual robot state and upper8 history."""
    from . import mdp
    r = env.scene["robot"].data
    obs = torch.cat((r.root_lin_vel_b, r.root_ang_vel_b, r.projected_gravity_b,
        r.joint_pos-r.default_joint_pos, (r.joint_vel-r.default_joint_vel)*.1,
        mdp.observe_task(env), env._right_last_policy_action), dim=-1)
    if obs.shape != (env.num_envs, 151) or not torch.isfinite(obs).all():
        raise ValueError("Frozen upper actor needs finite original151 observations")
    return obs


class FrozenUpperPolicy:
    def __init__(self, env):
        from play_task import canonical_config_json
        self.env = env
        self.actor, self.normalizer, saved, self.metadata = load_verified_pick_actor(
            env.cfg.frozen_upper_checkpoint, env.cfg.frozen_upper_checkpoint_sha256, env.device)
        if canonical_config_json(saved["actions"]["upper_body_joint_pos"]) != canonical_config_json(
                env.cfg.actions.upper_body_joint_pos.to_dict()):
            raise ValueError("Frozen upper motor mapping differs from pickup checkpoint")
        self.last = torch.zeros((env.num_envs, 8), device=env.device)
        self.latched = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.last[ids] = 0.
        self.latched[ids] = False

    def __call__(self):
        from . import mdp
        phase = mdp.update(self.env)["phase"]
        self.latched |= phase >= 4
        active = ~self.latched
        if active.any():
            observations = original_upper_observation(self.env)
            with torch.inference_mode():
                value = self.actor.act_inference(self.normalizer(observations[active])).clamp(-1., 1.)
            if not torch.isfinite(value).all():
                raise RuntimeError("Nonfinite frozen upper policy output")
            self.last[active] = value
        return self.last.clone()

    def summary(self):
        return dict(self.metadata)
