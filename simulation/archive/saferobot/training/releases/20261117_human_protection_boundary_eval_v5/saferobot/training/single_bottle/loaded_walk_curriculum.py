"""Optional physical command curriculum; never writes environment state.

The caller supplies authoritative task/PhysX measurements once per control tick.
Route goals, episode duration, success and failure predicates remain unchanged.
"""
import torch


class LoadedWalkCurriculum:
    LEVELS = ((1., .5, 1.), (1., .75, .5), (1., 1., 0.))
    STATE_SCHEMA = "loaded_walk_curriculum_difficulty"
    STATE_VERSION = 1
    PERSISTENT_FIELDS = ("level", "pass_streak", "fail_streak", "completed_episodes",
                         "corner_passes", "corner_failures")

    def __init__(self, num_envs, device="cpu", *, enabled=False, adaptive=False, initial_level=0):
        if initial_level not in range(len(self.LEVELS)):
            raise ValueError("initial_level must be 0, 1 or 2")
        self.enabled, self.adaptive = enabled, adaptive
        self.table = torch.tensor(self.LEVELS, device=device)
        self.level = torch.full((num_envs,), initial_level, dtype=torch.long, device=device)
        self.elapsed = torch.zeros(num_envs, device=device)
        self.started = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.corner = torch.zeros_like(self.started)
        self.later_progress_m = torch.zeros_like(self.elapsed)
        self.pass_streak = torch.zeros_like(self.level)
        self.fail_streak = torch.zeros_like(self.level)
        self.completed_episodes = torch.zeros_like(self.level)
        self.corner_passes = torch.zeros_like(self.level)
        self.corner_failures = torch.zeros_like(self.level)

    def command_scales(self, active_verified_handoff, waypoint, dt):
        """Return linear/yaw scales and teacher-command-zero settle mask.

        Call once per real control tick. ``active_verified_handoff`` must mean
        the frozen physical handoff gate has enabled learned leg residuals.
        Settling zeros the teacher command, not the learned residual action.
        """
        ones = torch.ones_like(self.elapsed)
        if not self.enabled:
            return ones, ones.clone(), torch.zeros_like(self.started)
        values = self.table[self.level]
        settle = active_verified_handoff & (self.elapsed + 1.e-6 < values[:, 2])
        early = active_verified_handoff & (waypoint >= 1) & (waypoint <= 2)
        linear = torch.where(early, values[:, 0], ones)
        yaw = torch.where(early, values[:, 1], ones)
        self.elapsed += active_verified_handoff.to(self.elapsed.dtype) * dt
        self.started |= active_verified_handoff
        return linear, yaw, settle

    def observe(self, waypoint, payload_held_upright, route_progress_m, done, failure):
        """Optionally adapt on completed episodes, never on a synthetic success.

        A pass requires actual waypoint >=3 with held/upright payload, at least
        0.10m net subsequent route progress, and no terminal failure. This is
        first-corner competence only, not full task success. Pickup-only failures
        and failures after demonstrated corner competence do not cause demotion.
        """
        no_event = torch.zeros_like(self.started)
        if not self.enabled:
            return {"corner_pass": no_event, "corner_failure": no_event.clone()}
        later = self.corner & (waypoint >= 3) & payload_held_upright
        self.later_progress_m += torch.where(later, route_progress_m, torch.zeros_like(route_progress_m))
        self.corner |= self.started & (waypoint >= 3) & payload_held_upright
        competent = self.corner & (self.later_progress_m >= .10)
        passed = done & self.started & competent & payload_held_upright & ~failure
        failed = done & self.started & ~competent
        self.completed_episodes += done.long()
        self.corner_passes += passed.long()
        self.corner_failures += failed.long()
        self.pass_streak = torch.where(done, torch.where(passed, self.pass_streak + 1, 0), self.pass_streak)
        self.fail_streak = torch.where(done, torch.where(failed, self.fail_streak + 1, 0), self.fail_streak)
        if self.adaptive:
            promote, demote = self.pass_streak >= 3, self.fail_streak >= 3
            self.level.add_(promote.long() - demote.long()).clamp_(0, 2)
            self.pass_streak[promote | demote] = 0
            self.fail_streak[promote | demote] = 0
        return {"corner_pass": passed, "corner_failure": failed}

    def reset(self, env_ids):
        """Reset episode-local counters; retain difficulty and lifetime stats."""
        self.elapsed[env_ids] = 0.
        self.started[env_ids] = False
        self.corner[env_ids] = False
        self.later_progress_m[env_ids] = 0.

    def state_dict(self):
        """Checkpoint persistent difficulty only; physical episodes restart."""
        return {"schema": self.STATE_SCHEMA, "version": self.STATE_VERSION,
                "num_envs": self.level.numel(), "enabled": self.enabled, "adaptive": self.adaptive,
                "levels": [list(values) for values in self.LEVELS],
                "tensors": {name: getattr(self, name).detach().cpu().clone()
                            for name in self.PERSISTENT_FIELDS}}

    def load_state_dict(self, state):
        """Strictly restore identical parallelism/mode, without remapping envs."""
        if (not isinstance(state, dict) or state.get("schema") != self.STATE_SCHEMA
                or state.get("version") != self.STATE_VERSION):
            raise ValueError("Unsupported loaded-walk curriculum difficulty schema/version")
        if set(state) != {"schema", "version", "num_envs", "enabled", "adaptive", "levels", "tensors"}:
            raise ValueError("Unexpected curriculum checkpoint state fields")
        if state.get("num_envs") != self.level.numel():
            raise ValueError("Curriculum num_envs mismatch; per-environment difficulty remapping is forbidden")
        if (state.get("enabled") != self.enabled or state.get("adaptive") != self.adaptive
                or state.get("levels") != [list(values) for values in self.LEVELS]):
            raise ValueError("Curriculum mode or difficulty table differs from the checkpoint")
        tensors = state.get("tensors")
        if not isinstance(tensors, dict) or set(tensors) != set(self.PERSISTENT_FIELDS):
            raise ValueError("Curriculum persistent tensor schema differs from the checkpoint")
        for name, tensor in tensors.items():
            if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.long
                    or tensor.shape != self.level.shape or bool((tensor < 0).any())):
                raise ValueError(f"Invalid curriculum checkpoint tensor: {name}")
        if bool((tensors["level"] >= len(self.LEVELS)).any()):
            raise ValueError("Curriculum checkpoint level is out of range")
        if bool((tensors["corner_passes"] + tensors["corner_failures"] > tensors["completed_episodes"]).any()):
            raise ValueError("Curriculum event counts exceed completed episode count")
        # Validate everything before mutating any live curriculum state.
        for name, tensor in tensors.items():
            getattr(self, name).copy_(tensor.to(self.level.device))
        self.reset(torch.arange(self.level.numel(), device=self.level.device))
        return {"restored": True, "schema": self.STATE_SCHEMA, "version": self.STATE_VERSION,
                "num_envs": self.level.numel(), "episode_local_state_reset": True}


def install_curriculum_checkpoint_save(runner, curriculum):
    """Add difficulty to RSL's checkpoint infos without changing PPO payloads."""
    original_save = runner.save

    def save_with_difficulty(path, infos=None):
        if infos is not None and not isinstance(infos, dict):
            raise ValueError("Curriculum checkpoint infos must be a mapping or None")
        merged = dict(infos or {})
        merged[LoadedWalkCurriculum.STATE_SCHEMA] = curriculum.state_dict()
        return original_save(path, infos=merged)

    runner.save = save_with_difficulty


def restore_curriculum_checkpoint_difficulty(curriculum, checkpoint_infos, *, allow_missing=False):
    """Missing state is allowed only for an explicitly declared fresh warm start."""
    if checkpoint_infos is not None and not isinstance(checkpoint_infos, dict):
        raise ValueError("Curriculum checkpoint infos must be a mapping or None")
    if LoadedWalkCurriculum.STATE_SCHEMA not in (checkpoint_infos or {}):
        if not allow_missing:
            raise ValueError("Strict curriculum resume requires checkpoint difficulty state")
        return {"restored": False, "reason": "explicit_fresh_warm_start_without_difficulty_state"}
    return curriculum.load_state_dict(checkpoint_infos[LoadedWalkCurriculum.STATE_SCHEMA])
