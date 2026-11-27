"""Evaluation-only residual fade after measured corridor standstill.

No simulator imports or physical setters. The sole intervention is the issued
12D leg-residual request; upper commands, teacher history, navigation, joint
limits, physical parameters and task predicates remain owned by the saved task.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import sys
import torch


@dataclass(frozen=True)
class StallFadeConfig:
    enabled: bool = False
    window_seconds: float = 10.
    fade_seconds: float = .5
    maximum_xy_excursion_m: float = .02
    maximum_yaw_excursion_rad: float = .05
    minimum_command_xy_m_s: float = .08
    minimum_digit_normal_N: float = .5


def measured_snapshot(raw):
    """Read current actual state without advancing task/controller/manager ticks."""
    right = sys.modules.get("single_bottle.mdp")
    if right is None or not hasattr(raw, "_right_state"):
        raise RuntimeError("Stall fade requires the already initialized loaded right-bottle task")
    m, state = right.measure(raw), raw._right_state
    root = raw.scene["robot"].data
    q = root.root_quat_w
    yaw = torch.atan2(2*(q[:, 0]*q[:, 3]+q[:, 1]*q[:, 2]),
                      1-2*(q[:, 2].square()+q[:, 3].square()))
    lower = raw.action_manager.get_term("lower_body_joint_pos")
    return {"root_xy": root.root_pos_w[:, :2], "root_yaw": yaw,
        "command_xy": lower.residual.command[:, :2], "phase": state["phase"],
        "waypoint": state["waypoint"], "finite": m["finite"],
        "grasped": m["grasped"], "upright": m["upright"], "compact": m["compact"],
        "supported": m["supported"], "lift": m["lift"], "digit_normal": m["digit_normal"],
        "hard_failure": lower.residual.hard_failure}


class CorridorStallResidualFade:
    def __init__(self, num_envs, device, dt, selected_envs=None, config=None):
        self.config = config or StallFadeConfig()
        c = self.config
        if num_envs < 1 or not math.isfinite(dt) or dt <= 0:
            raise ValueError("Positive control interval and environment count required")
        for value in asdict(c).values():
            if isinstance(value, float) and (not math.isfinite(value) or value <= 0):
                raise ValueError("Finite positive stall/fade thresholds required")
        self.dt, self.calls = float(dt), 0
        self.window_steps = math.ceil(c.window_seconds/self.dt)
        self.capacity = self.window_steps+1
        self.pose = torch.zeros(self.capacity, num_envs, 3, device=device)
        self.valid = torch.zeros(self.capacity, num_envs, dtype=torch.bool, device=device)
        self.count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.triggered = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.fade_elapsed = torch.zeros(num_envs, device=device)
        self.factor = torch.ones(num_envs, device=device)
        self.episode = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.selected = torch.zeros(num_envs, dtype=torch.bool, device=device)
        ids = list(range(num_envs)) if selected_envs is None else list(selected_envs)
        if len(set(ids)) != len(ids) or not ids or any(i < 0 or i >= num_envs for i in ids):
            raise ValueError("Selected fade environments must be unique valid indices")
        self.selected[ids] = True
        self.events, self.last = [], {}

    def apply(self, original_action, snapshot):
        c = self.config
        if not c.enabled:
            return original_action  # Exact default-off path.
        n = self.factor.shape[0]
        if original_action.shape != (n, 12) or not torch.isfinite(original_action).all():
            raise ValueError("Stall fade requires finite loaded-leg action[N,12]")
        self.calls += 1
        pos, yaw, command = snapshot["root_xy"], snapshot["root_yaw"], snapshot["command_xy"]
        if pos.shape != (n, 2) or yaw.shape != (n,) or command.shape != (n, 2):
            raise ValueError("Actual pose/command snapshot dimensions disagree")
        eligible = ((snapshot["phase"] == 4) & ((snapshot["waypoint"] == 5) | (snapshot["waypoint"] == 6))
            & snapshot["finite"] & snapshot["grasped"] & snapshot["upright"] & snapshot["compact"]
            & ~snapshot["supported"] & (snapshot["lift"] >= .08) & ~snapshot["hard_failure"]
            & (snapshot["digit_normal"] > c.minimum_digit_normal_N).all(-1)
            & torch.isfinite(pos).all(-1) & torch.isfinite(yaw) & torch.isfinite(command).all(-1)
            & (command.norm(dim=-1) >= c.minimum_command_xy_m_s))
        slot = (self.calls-1) % self.capacity
        self.pose[slot, :, :2].copy_(pos.detach())
        self.pose[slot, :, 2].copy_(yaw.detach())
        self.valid[slot].copy_(eligible.detach())
        self.count.add_(1).clamp_max_(self.capacity)
        excursion = (self.pose[:, :, :2].amax(0)-self.pose[:, :, :2].amin(0)).norm(dim=-1)
        angle = self.pose[:, :, 2]-yaw[None]
        relative_yaw = torch.atan2(angle.sin(), angle.cos())
        yaw_excursion = relative_yaw.amax(0)-relative_yaw.amin(0)
        measured_stall = ((self.count == self.capacity) & self.valid.all(0)
            & (excursion <= c.maximum_xy_excursion_m) & (yaw_excursion <= c.maximum_yaw_excursion_rad))
        new = measured_stall & self.selected & ~self.triggered
        # Fade uses actual control intervals and never resets teacher memory.
        self.fade_elapsed[self.triggered] += self.dt
        self.triggered |= new
        self.factor.copy_(torch.where(self.triggered, (1-self.fade_elapsed/c.fade_seconds).clamp(0., 1.), 1.))
        for i in new.nonzero(as_tuple=False).flatten().tolist():
            self.events.append({"env_index": i, "episode_index": int(self.episode[i]),
                "control_action_index": self.calls, "phase": int(snapshot["phase"][i]),
                "waypoint": int(snapshot["waypoint"][i]), "root_xy_world_m": pos[i].detach().cpu().tolist(),
                "executed_command_xy_m_s": command[i].detach().cpu().tolist(),
                "window_seconds": self.window_steps*self.dt,
                "maximum_xy_excursion_m": float(excursion[i]),
                "maximum_yaw_excursion_rad": float(yaw_excursion[i])})
        issued = original_action
        if self.triggered.any():
            issued = original_action.clone()
            issued[self.triggered] = original_action[self.triggered].clamp(-1., 1.)*self.factor[self.triggered, None]
        self.last = {"decision_timing": "before this sampled action enters physics",
            "control_action_index": self.calls, "eligible_physical_hold": eligible.detach().clone(),
            "measured_stall": measured_stall.detach().clone(), "new_trigger": new.detach().clone(),
            "selected_environments": self.selected.detach().clone(), "factor": self.factor.detach().clone(),
            "triggered": self.triggered.detach().clone(), "maximum_xy_excursion_m": excursion.detach().clone(),
            "maximum_yaw_excursion_rad": yaw_excursion.detach().clone(),
            "original_actor_action12": original_action.detach().clone(),
            "issued_actor_action12": issued.detach().clone()}
        return issued

    def reset(self, done):
        """Reset only this diagnostic's memory after the task's real reset."""
        ids = done.nonzero(as_tuple=False).flatten()
        self.valid[:, ids] = False
        self.count[ids] = 0
        self.triggered[ids] = False
        self.fade_elapsed[ids] = 0.
        self.factor[ids] = 1.
        self.episode[ids] += 1

    def metadata(self):
        return {"kind": "evaluation_only_measured_stall_leg_residual_fade",
            "config": asdict(self.config), "selected_envs": self.selected.nonzero(as_tuple=False).flatten().tolist(),
            "intervention": "Fade only bounded normalized leg12 requests to zero; retain all original task/teacher/controller history and physics",
            "events": list(self.events), "success_scope": "Diagnostic intervention, not unmodified saved-policy success"}
